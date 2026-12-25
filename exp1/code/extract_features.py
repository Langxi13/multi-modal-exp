"""Offline GPU feature extraction for all 6 pretrained multimodal models.

Extracts L2-normalized float32 embeddings for:
  - Image views: original (`img_emb_single`) and HFlip TTA (`img_emb_tta`)
  - Text prototypes: single template (`txt_emb_single`) and 80 ImageNet templates (`txt_emb_80`)

STRICT ACADEMIC INTEGRITY: Never parses or uses ImageNet synset IDs from filenames.
Only image pixel data and the 97 `annotation_cls` strings are passed to models.
"""

from __future__ import annotations

import os

# Enforce strict offline mode before importing transformers / open_clip
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Callable, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

from config import (
    IMAGE_DIR,
    INFOS_JSON,
    MODEL_OUTPUTS_DIR,
    MODELS,
    MODELS_DIR,
    ensure_output_dirs,
    get_imagenet_80_templates,
    get_single_template,
)


def l2_normalize(x: torch.Tensor) -> torch.Tensor:
    return F.normalize(x.float(), dim=-1, eps=1e-12)


def extract_feature_tensor(out) -> torch.Tensor:
    """Handle transformers 5.1.0 returning BaseModelOutputWithPooling vs Tensor."""
    if isinstance(out, torch.Tensor):
        return out
    if hasattr(out, "pooler_output") and out.pooler_output is not None:
        return out.pooler_output
    if isinstance(out, (tuple, list)) and len(out) > 1 and isinstance(out[1], torch.Tensor):
        return out[1]
    raise TypeError(f"Unexpected feature output type: {type(out)}")


def load_dataset_metadata() -> Tuple[List[dict], List[str], np.ndarray]:
    with open(INFOS_JSON, "r", encoding="utf-8") as f:
        infos = json.load(f)
    classes = sorted({item["annotation_cls"] for item in infos})
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    ann_indices = np.array([cls_to_idx[item["annotation_cls"]] for item in infos], dtype=np.int64)
    return infos, classes, ann_indices


def load_images(infos: List[dict]) -> Tuple[List[Image.Image], List[Image.Image]]:
    imgs_orig = []
    imgs_flip = []
    for item in infos:
        p = IMAGE_DIR / item["filename"]
        with Image.open(p) as im:
            rgb = im.convert("RGB")
            imgs_orig.append(rgb.copy())
            imgs_flip.append(ImageOps.mirror(rgb))
    return imgs_orig, imgs_flip


def detect_siglip_lowercase(model_dir: Path) -> bool:
    """Check SigLIP 2 README / tokenizer config to see whether lowercasing is specified."""
    tok_cfg_path = model_dir / "tokenizer_config.json"
    if tok_cfg_path.exists():
        try:
            tok_cfg = json.loads(tok_cfg_path.read_text(encoding="utf-8"))
            if tok_cfg.get("do_lower_case") is True:
                return True
        except Exception:
            pass
    readme_path = model_dir / "README.md"
    if readme_path.exists():
        txt = readme_path.read_text(encoding="utf-8", errors="ignore").lower()
        if "lowercase" in txt or "lower-case" in txt or "lower case" in txt:
            return True
    return False


def load_open_clip_local(model_dir: Path, device: torch.device):
    """Load OpenCLIP model strictly from local directory without network access."""
    import open_clip

    # Primary: open_clip local-dir loader (open_clip >= 2.26)
    try:
        model, _, preprocess = open_clip.create_model_and_transforms(
            f"local-dir:{model_dir}",
            device=device,
        )
        tokenizer = open_clip.get_tokenizer(f"local-dir:{model_dir}")
        return model, preprocess, tokenizer
    except Exception as exc:
        print(f"  [open_clip] local-dir loader fallback due to: {exc}", flush=True)

    cfg_path = model_dir / "open_clip_config.json"
    if not cfg_path.exists():
        raise RuntimeError(f"Missing {cfg_path} for fallback open_clip loading.")
    oc_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    model_cfg = oc_cfg.get("model_cfg", {})
    preprocess_cfg = oc_cfg.get("preprocess_cfg", {})

    # Locate local weight file
    weight_file = None
    for cand in ("open_clip_model.safetensors", "open_clip_pytorch_model.bin", "model.safetensors", "pytorch_model.bin"):
        p = model_dir / cand
        if p.exists() and p.stat().st_size > 10 * 1024 * 1024:
            weight_file = p
            break
    if weight_file is None:
        raise RuntimeError(f"No OpenCLIP weight file found in {model_dir}")

    # Disable nested timm pretrained download
    if "vision_cfg" in model_cfg and isinstance(model_cfg["vision_cfg"], dict):
        if "timm_model_pretrained" in model_cfg["vision_cfg"]:
            model_cfg["vision_cfg"]["timm_model_pretrained"] = False

    # Use directory name / vision_cfg to infer arch
    arch = "convnext_xxlarge"
    model, _, preprocess = open_clip.create_model_and_transforms(
        arch,
        pretrained=str(weight_file),
        device=device,
        force_image_size=model_cfg.get("vision_cfg", {}).get("image_size"),
        image_mean=preprocess_cfg.get("mean"),
        image_std=preprocess_cfg.get("std"),
    )
    tokenizer = open_clip.get_tokenizer(arch)
    return model, preprocess, tokenizer


@torch.inference_mode()
def encode_images_transformers(
    model,
    processor,
    images: List[Image.Image],
    batch_size: int,
    device: torch.device,
    amp_dtype: torch.dtype,
) -> torch.Tensor:
    feats = []
    for i in range(0, len(images), batch_size):
        batch = images[i : i + batch_size]
        inputs = processor(images=batch, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=device.type == "cuda"):
            out = model.get_image_features(pixel_values=pixel_values)
        vec = extract_feature_tensor(out)
        feats.append(l2_normalize(vec).cpu())
    return torch.cat(feats, dim=0)


@torch.inference_mode()
def encode_texts_transformers(
    model,
    processor,
    classes: List[str],
    templates: List[Callable[[str], str]],
    backend: str,
    device: torch.device,
    amp_dtype: torch.dtype,
    lowercase: bool = False,
) -> torch.Tensor:
    """Build L2-normalized class prototypes averaged across prompt templates."""
    # Some SigLIP models require exact max_length=64 padding as used during pretraining
    tok_max_len = 64
    if hasattr(model.config, "text_config") and hasattr(model.config.text_config, "max_position_embeddings"):
        tok_max_len = min(int(model.config.text_config.max_position_embeddings), 77)

    tokenizer = getattr(processor, "tokenizer", processor)
    proto_list = []
    for cls_name in classes:
        prompts = [tmpl(cls_name) for tmpl in templates]
        if lowercase:
            prompts = [p.lower() for p in prompts]

        if backend == "transformers_siglip":
            inputs = tokenizer(
                prompts,
                padding="max_length",
                max_length=tok_max_len,
                truncation=True,
                return_tensors="pt",
            )
        else:
            inputs = tokenizer(
                prompts,
                padding=True,
                max_length=tok_max_len,
                truncation=True,
                return_tensors="pt",
            )
        inputs = {k: v.to(device, non_blocking=True) for k, v in inputs.items()}
        with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=device.type == "cuda"):
            out = model.get_text_features(**inputs)
        vec = extract_feature_tensor(out)
        vec = l2_normalize(vec)
        proto = l2_normalize(vec.mean(dim=0, keepdim=True))
        proto_list.append(proto.cpu())
    return torch.cat(proto_list, dim=0)


@torch.inference_mode()
def encode_images_openclip(
    model,
    preprocess,
    images: List[Image.Image],
    batch_size: int,
    device: torch.device,
    amp_dtype: torch.dtype,
) -> torch.Tensor:
    feats = []
    for i in range(0, len(images), batch_size):
        batch = images[i : i + batch_size]
        pixel_values = torch.stack([preprocess(im) for im in batch], dim=0).to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=device.type == "cuda"):
            vec = model.encode_image(pixel_values)
        feats.append(l2_normalize(vec).cpu())
    return torch.cat(feats, dim=0)


@torch.inference_mode()
def encode_texts_openclip(
    model,
    tokenizer,
    classes: List[str],
    templates: List[Callable[[str], str]],
    device: torch.device,
    amp_dtype: torch.dtype,
) -> torch.Tensor:
    proto_list = []
    for cls_name in classes:
        prompts = [tmpl(cls_name) for tmpl in templates]
        tokens = tokenizer(prompts).to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=device.type == "cuda"):
            vec = model.encode_text(tokens)
        vec = l2_normalize(vec)
        proto = l2_normalize(vec.mean(dim=0, keepdim=True))
        proto_list.append(proto.cpu())
    return torch.cat(proto_list, dim=0)


def count_params_m(model: torch.nn.Module) -> float:
    return sum(p.numel() for p in model.parameters()) / 1e6


def run_model(
    cfg: dict,
    imgs_orig: List[Image.Image],
    imgs_flip: List[Image.Image],
    classes: List[str],
    ann_indices: np.ndarray,
    device: torch.device,
    siglip_lowercase_override: str = "auto",
) -> dict:
    key = cfg["key"]
    backend = cfg["backend"]
    model_dir = MODELS_DIR / key
    batch_size = int(cfg.get("batch_size", 16))
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    templates_1 = get_single_template()
    templates_80 = get_imagenet_80_templates()

    print(f"\n=== Extracting [{key}] ({cfg['desc']}) | backend={backend} | amp={amp_dtype} ===", flush=True)
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    t_load0 = time.time()
    lowercase = False
    if backend == "transformers_siglip":
        from transformers import AutoProcessor, SiglipModel

        processor = AutoProcessor.from_pretrained(str(model_dir), local_files_only=True)
        model = SiglipModel.from_pretrained(
            str(model_dir),
            local_files_only=True,
            torch_dtype=amp_dtype,
        ).to(device).eval()
        if siglip_lowercase_override == "true":
            lowercase = True
        elif siglip_lowercase_override == "false":
            lowercase = False
        else:
            lowercase = detect_siglip_lowercase(model_dir)
        print(f"  [SigLIP] lowercase={lowercase}", flush=True)
    elif backend == "transformers_clip":
        from transformers import AutoProcessor, CLIPModel

        processor = AutoProcessor.from_pretrained(str(model_dir), local_files_only=True)
        model = CLIPModel.from_pretrained(
            str(model_dir),
            local_files_only=True,
            torch_dtype=amp_dtype,
        ).to(device).eval()
    elif backend == "open_clip_local":
        model, preprocess, tokenizer = load_open_clip_local(model_dir, device)
        model = model.eval()
    else:
        raise ValueError(f"Unknown backend: {backend}")

    load_sec = time.time() - t_load0
    params_m = count_params_m(model)

    # Extract scale & bias
    with torch.no_grad():
        logit_scale = float(model.logit_scale.float().exp().item())
        logit_bias = float(model.logit_bias.float().item()) if hasattr(model, "logit_bias") and model.logit_bias is not None else 0.0

    if device.type == "cuda":
        torch.cuda.synchronize()
    t_inf0 = time.time()

    if backend in ("transformers_siglip", "transformers_clip"):
        img_orig = encode_images_transformers(model, processor, imgs_orig, batch_size, device, amp_dtype)
        img_flip = encode_images_transformers(model, processor, imgs_flip, batch_size, device, amp_dtype)
        txt_1 = encode_texts_transformers(model, processor, classes, templates_1, backend, device, amp_dtype, lowercase=lowercase)
        txt_80 = encode_texts_transformers(model, processor, classes, templates_80, backend, device, amp_dtype, lowercase=lowercase)
    else:
        img_orig = encode_images_openclip(model, preprocess, imgs_orig, batch_size, device, amp_dtype)
        img_flip = encode_images_openclip(model, preprocess, imgs_flip, batch_size, device, amp_dtype)
        txt_1 = encode_texts_openclip(model, tokenizer, classes, templates_1, device, amp_dtype)
        txt_80 = encode_texts_openclip(model, tokenizer, classes, templates_80, device, amp_dtype)

    if device.type == "cuda":
        torch.cuda.synchronize()
    inf_sec = time.time() - t_inf0
    peak_vram_mb = float(torch.cuda.max_memory_allocated(device) / (1024 ** 2)) if device.type == "cuda" else 0.0

    img_tta = l2_normalize(img_orig + img_flip)

    # Convert to numpy float32 and sanity-check
    arrs = {
        "img_emb_single": img_orig.numpy().astype(np.float32),
        "img_emb_tta": img_tta.numpy().astype(np.float32),
        "txt_emb_single": txt_1.numpy().astype(np.float32),
        "txt_emb_80": txt_80.numpy().astype(np.float32),
        "logit_scale": np.array(logit_scale, dtype=np.float32),
        "logit_bias": np.array(logit_bias, dtype=np.float32),
    }

    for name, a in arrs.items():
        assert np.isfinite(a).all(), f"{key}: Non-finite values in {name}"
    for name in ("img_emb_single", "img_emb_tta", "txt_emb_single", "txt_emb_80"):
        norms = np.linalg.norm(arrs[name], axis=-1)
        assert np.allclose(norms, 1.0, atol=1e-3), f"{key}: Bad norms in {name}: [{norms.min():.4f}, {norms.max():.4f}]"

    out_npz = MODEL_OUTPUTS_DIR / f"{key}.npz"
    np.savez_compressed(out_npz, **arrs)

    # Quick diagnostic disagreement check
    sim_80_tta = arrs["img_emb_tta"] @ arrs["txt_emb_80"].T
    sim_1_single = arrs["img_emb_single"] @ arrs["txt_emb_single"].T
    disagree_80_tta = int((sim_80_tta.argmax(axis=1) != ann_indices).sum())
    disagree_1_single = int((sim_1_single.argmax(axis=1) != ann_indices).sum())

    meta = {
        "key": key,
        "repo_id": cfg["repo_id"],
        "short_name": cfg["short_name"],
        "desc": cfg["desc"],
        "backend": backend,
        "in_ensemble": bool(cfg["in_ensemble"]),
        "prior_in1k_zs": float(cfg["prior_in1k_zs"]),
        "embed_dim": int(arrs["img_emb_tta"].shape[1]),
        "params_m": round(params_m, 2),
        "logit_scale": round(logit_scale, 4),
        "logit_bias": round(logit_bias, 4),
        "lowercase_text": lowercase,
        "amp_dtype": str(amp_dtype),
        "load_sec": round(load_sec, 2),
        "inference_sec": round(inf_sec, 2),
        "peak_vram_mb": round(peak_vram_mb, 1),
        "disagree_1_single": disagree_1_single,
        "disagree_80_tta": disagree_80_tta,
        "npz_path": str(out_npz),
    }

    print(
        f"  dim={meta['embed_dim']} | params={meta['params_m']:.1f}M | scale={logit_scale:.2f} | bias={logit_bias:.2f} "
        f"| VRAM={peak_vram_mb:.0f}MB | inf={inf_sec:.1f}s | disagree(1,noTTA)={disagree_1_single}/441 | disagree(80,TTA)={disagree_80_tta}/441",
        flush=True,
    )

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    gc.collect()
    return meta


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="*", default=None, help="Optional subset of model keys.")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--siglip-lowercase", choices=["auto", "true", "false"], default="auto")
    args = parser.parse_args()

    ensure_output_dirs()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | CUDA available: {torch.cuda.is_available()}", flush=True)
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(device)}", flush=True)

    infos, classes, ann_indices = load_dataset_metadata()
    print(f"Loaded metadata: {len(infos)} images, {len(classes)} unique classes.", flush=True)
    imgs_orig, imgs_flip = load_images(infos)

    selected = MODELS if not args.models else [m for m in MODELS if m["key"] in set(args.models)]
    bench_path = MODEL_OUTPUTS_DIR / "benchmark.json"
    existing = {}
    if bench_path.exists():
        try:
            for item in json.loads(bench_path.read_text(encoding="utf-8")):
                existing[item["key"]] = item
        except Exception:
            pass

    for cfg in selected:
        meta = run_model(cfg, imgs_orig, imgs_flip, classes, ann_indices, device, args.siglip_lowercase)
        existing[meta["key"]] = meta

    ordered = [existing[m["key"]] for m in MODELS if m["key"] in existing]
    bench_path.write_text(json.dumps(ordered, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved benchmark metadata to {bench_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
