"""Vision-language dual-encoder backends: Transformers CLIP and OpenCLIP SigLIP 2."""

from __future__ import annotations

import os
from pathlib import Path
from typing import List

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from src.config import ModelSpec, Settings, resolve_model_path


def _extract_feature_tensor(out) -> torch.Tensor:
    if isinstance(out, torch.Tensor):
        return out
    if hasattr(out, "pooler_output") and out.pooler_output is not None:
        return out.pooler_output
    if isinstance(out, (tuple, list)) and len(out) > 1 and isinstance(out[1], torch.Tensor):
        return out[1]
    raise TypeError(f"Unexpected feature output type: {type(out)}")


def _l2_norm(x: torch.Tensor) -> torch.Tensor:
    return F.normalize(x.float(), dim=-1, eps=1e-12)


class BaseVisionEncoder:
    def encode_images(self, image_paths: List[Path], batch_size: int = 16) -> np.ndarray:
        raise NotImplementedError

    def encode_texts(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        raise NotImplementedError

    def unload(self) -> None:
        pass


class TransformersCLIPVisionEncoder(BaseVisionEncoder):
    def __init__(self, spec: ModelSpec, settings: Settings, device: str):
        from transformers import AutoProcessor, CLIPModel

        self.device = device
        self.dtype = torch.bfloat16 if (device.startswith("cuda") and torch.cuda.is_bf16_supported()) else torch.float32
        path, local_only = resolve_model_path(spec, settings)
        try:
            self.processor = AutoProcessor.from_pretrained(path, local_files_only=local_only)
            self.model = CLIPModel.from_pretrained(
                path,
                dtype=self.dtype,
                local_files_only=local_only,
            ).to(device).eval()
        except Exception as exc:
            offline = os.environ.get("HF_HUB_OFFLINE") == "1" or os.environ.get("TRANSFORMERS_OFFLINE") == "1"
            raise RuntimeError(
                f"Failed to load vision encoder '{spec.local_key}' from '{path}' "
                f"(local_only={local_only}, offline={offline}). "
                f"Expected local directory: {settings.models_dir / spec.local_key}. "
                "Please download the weights per README or unset HF_HUB_OFFLINE/TRANSFORMERS_OFFLINE "
                f"to allow online download. Original error: {exc}"
            ) from exc

    @torch.inference_mode()
    def encode_images(self, image_paths: List[Path], batch_size: int = 32) -> np.ndarray:
        if not image_paths:
            return np.zeros((0, 1), dtype=np.float32)
        feats = []
        for i in range(0, len(image_paths), batch_size):
            imgs = [Image.open(p).convert("RGB") for p in image_paths[i : i + batch_size]]
            inputs = self.processor(images=imgs, return_tensors="pt")
            pv = inputs["pixel_values"].to(self.device)
            with torch.autocast("cuda", dtype=self.dtype, enabled=self.device.startswith("cuda")):
                out = self.model.get_image_features(pixel_values=pv)
            feats.append(_l2_norm(_extract_feature_tensor(out)).cpu())
        return torch.cat(feats, dim=0).numpy().astype(np.float32)

    @torch.inference_mode()
    def encode_texts(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        if not texts:
            return np.zeros((0, 1), dtype=np.float32)
        tok = getattr(self.processor, "tokenizer", self.processor)
        feats = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            inputs = tok(batch, padding=True, truncation=True, max_length=77, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            with torch.autocast("cuda", dtype=self.dtype, enabled=self.device.startswith("cuda")):
                out = self.model.get_text_features(**inputs)
            feats.append(_l2_norm(_extract_feature_tensor(out)).cpu())
        return torch.cat(feats, dim=0).numpy().astype(np.float32)

    def unload(self) -> None:
        del self.model
        del self.processor


class OpenCLIPSiglip2Encoder(BaseVisionEncoder):
    def __init__(self, spec: ModelSpec, settings: Settings, device: str):
        import open_clip

        self.device = device
        self.dtype = torch.bfloat16 if (device.startswith("cuda") and torch.cuda.is_bf16_supported()) else torch.float32
        path, local_only = resolve_model_path(spec, settings)
        if local_only:
            model_ref = f"local-dir:{path}"
        elif path.startswith(("hf-hub:", "local-dir:")):
            model_ref = path
        else:
            model_ref = f"hf-hub:{path}"
        try:
            self.model, _, self.preprocess = open_clip.create_model_and_transforms(model_ref, device=device)
            self.model.eval()
            self.tokenizer = open_clip.get_tokenizer(model_ref)
        except Exception as exc:
            offline = os.environ.get("HF_HUB_OFFLINE") == "1" or os.environ.get("TRANSFORMERS_OFFLINE") == "1"
            raise RuntimeError(
                f"Failed to load vision encoder '{spec.local_key}' (model_ref='{model_ref}', "
                f"local_only={local_only}, offline={offline}). "
                f"Expected local weights in: {settings.models_dir / spec.local_key}. "
                "Download the weights into that directory per README, unset "
                "HF_HUB_OFFLINE/TRANSFORMERS_OFFLINE to allow downloading from Hugging Face Hub, "
                f"or try --profile lite. Original error: {exc}"
            ) from exc

    @torch.inference_mode()
    def encode_images(self, image_paths: List[Path], batch_size: int = 16) -> np.ndarray:
        if not image_paths:
            return np.zeros((0, 1), dtype=np.float32)
        feats = []
        for i in range(0, len(image_paths), batch_size):
            imgs = [self.preprocess(Image.open(p).convert("RGB")) for p in image_paths[i : i + batch_size]]
            pv = torch.stack(imgs, dim=0).to(self.device)
            with torch.autocast("cuda", dtype=self.dtype, enabled=self.device.startswith("cuda")):
                vec = self.model.encode_image(pv)
            feats.append(_l2_norm(vec).cpu())
        return torch.cat(feats, dim=0).numpy().astype(np.float32)

    @torch.inference_mode()
    def encode_texts(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        if not texts:
            return np.zeros((0, 1), dtype=np.float32)
        feats = []
        for i in range(0, len(texts), batch_size):
            batch = [t.lower().strip() for t in texts[i : i + batch_size]]
            toks = self.tokenizer(batch).to(self.device)
            with torch.autocast("cuda", dtype=self.dtype, enabled=self.device.startswith("cuda")):
                vec = self.model.encode_text(toks)
            feats.append(_l2_norm(vec).cpu())
        return torch.cat(feats, dim=0).numpy().astype(np.float32)

    def unload(self) -> None:
        del self.model


def build_vision_encoder(spec: ModelSpec, settings: Settings, device: str) -> BaseVisionEncoder:
    if spec.backend == "open_clip_siglip2":
        return OpenCLIPSiglip2Encoder(spec, settings, device=device)
    return TransformersCLIPVisionEncoder(spec, settings, device=device)
