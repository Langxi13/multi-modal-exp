"""Ensemble noisy label detection, ablation analysis, and visual contact-sheet auditing.

Reads ONLY cached feature matrices (`outputs/model_outputs/*.npz`) and `experiment_1_infos.json`.
STRICT ACADEMIC INTEGRITY: Never parses or uses ImageNet synset prefixes from filenames.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from config import (
    ALL_6_KEYS,
    ENSEMBLE_5_KEYS,
    EPS,
    FIGURES_DIR,
    IMAGE_DIR,
    INFOS_JSON,
    MODEL_MAP,
    MODEL_OUTPUTS_DIR,
    NUM_NOISY_TARGET,
    RESULTS_DIR,
    ensure_output_dirs,
)


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x_shift = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(x_shift)
    return e / np.sum(e, axis=axis, keepdims=True)


def zscore_rows(x: np.ndarray) -> np.ndarray:
    mu = x.mean(axis=1, keepdims=True)
    sd = x.std(axis=1, keepdims=True) + 1e-8
    return (x - mu) / sd


def log_odds_anomaly(probs: np.ndarray, ann_indices: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute log-odds anomaly score A_i = log(max_{c!=y_i} P_{i,c} + eps) - log(P_{i,y_i} + eps).

    Returns (anomaly_score, best_alt_idx, best_alt_prob).
    """
    n, num_cls = probs.shape
    row_idx = np.arange(n)
    p_ann = probs[row_idx, ann_indices]

    probs_masked = probs.copy()
    probs_masked[row_idx, ann_indices] = -1.0
    best_alt_idx = probs_masked.argmax(axis=1)
    best_alt_prob = probs_masked[row_idx, best_alt_idx]

    anomaly = np.log(best_alt_prob + EPS) - np.log(p_ann + EPS)
    return anomaly, best_alt_idx, best_alt_prob


def zscore_anomaly(zmat: np.ndarray, ann_indices: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    n = zmat.shape[0]
    row_idx = np.arange(n)
    z_ann = zmat[row_idx, ann_indices]
    z_masked = zmat.copy()
    z_masked[row_idx, ann_indices] = -1e9
    best_alt_idx = z_masked.argmax(axis=1)
    best_alt_z = z_masked[row_idx, best_alt_idx]
    return best_alt_z - z_ann, best_alt_idx


def fleiss_kappa(preds_matrix: np.ndarray, num_categories: int) -> float:
    """Compute Fleiss' kappa across M raters (shape: N x M) with integer category labels."""
    n, m = preds_matrix.shape
    if n == 0 or m < 2:
        return 0.0
    counts = np.zeros((n, num_categories), dtype=np.float64)
    for i in range(n):
        for r in range(m):
            counts[i, int(preds_matrix[i, r])] += 1.0
    p_i = (np.sum(counts ** 2, axis=1) - m) / (m * (m - 1))
    p_bar = float(np.mean(p_i))
    p_j = np.sum(counts, axis=0) / (n * m)
    p_e = float(np.sum(p_j ** 2))
    if abs(1.0 - p_e) < 1e-12:
        return 1.0
    return (p_bar - p_e) / (1.0 - p_e)


def jaccard_set(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def compute_loo_visual_posterior(
    img_emb: np.ndarray,
    prior_probs: np.ndarray,
    logit_scale: float,
    conf_thresh: float = 0.25,
) -> np.ndarray:
    """Compute leave-one-out confidence-weighted visual prototype posterior for each image.

    For image i and class c, prototype u_{c}^{(-i)} uses only images j != i with
    zero-shot ensemble probability P_{j,c} >= conf_thresh, weighted by P_{j,c}^2.
    Falls back to prior_probs[i, c] if no confident support exists for class c.
    """
    n, d = img_emb.shape
    num_cls = prior_probs.shape[1]

    weights = np.where(prior_probs >= conf_thresh, prior_probs ** 2, 0.0)  # (N, C)
    total_w = weights.sum(axis=0, keepdims=True)  # (1, C)
    weighted_sum = weights.T @ img_emb  # (C, D)

    vis_probs = np.zeros((n, num_cls), dtype=np.float64)
    # Use a moderated scale for image-image cosine similarity (typically narrower than img-txt)
    vis_scale = float(np.clip(logit_scale * 0.25, 10.0, 25.0))

    for i in range(n):
        w_loo = total_w[0] - weights[i]  # (C,)
        valid_mask = w_loo > 1e-8
        sum_loo = weighted_sum - weights[i : i + 1].T * img_emb[i : i + 1]  # (C, D)
        norms = np.linalg.norm(sum_loo, axis=1, keepdims=True)
        proto = sum_loo / np.maximum(norms, 1e-12)
        sims = proto @ img_emb[i]  # (C,)

        if not valid_mask.all():
            # Fallback: for classes with zero confident other samples, use mean valid sim
            fallback = float(sims[valid_mask].mean()) if valid_mask.any() else 0.0
            sims = np.where(valid_mask, sims, fallback)
        vis_probs[i] = softmax(sims * vis_scale, axis=-1)

    return vis_probs


def short_label(name: str, max_len: int = 26) -> str:
    s = name.split(",")[0].strip()
    if len(s) > max_len:
        s = s[: max_len - 1] + "…"
    return s


def load_font(size: int) -> ImageFont.ImageFont:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ]
    for p in candidates:
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def render_contact_sheet(
    indices: List[int],
    infos: List[dict],
    classes: List[str],
    anomaly: np.ndarray,
    probs: np.ndarray,
    pred_alt: np.ndarray,
    per_model_preds: Dict[str, np.ndarray],
    ranks_map: Dict[int, int],
    disagree_votes: np.ndarray,
    title: str,
    out_path: Path,
    cols: int = 5,
    thumb_size: int = 200,
    show_models: bool = False,
) -> None:
    rows = (len(indices) + cols - 1) // cols
    text_h = 135 if show_models else 86
    pad = 10
    header_h = 46
    cell_w = thumb_size + pad * 2
    cell_h = thumb_size + text_h + pad
    canvas_w = cols * cell_w + pad
    canvas_h = header_h + rows * cell_h + pad

    canvas = Image.new("RGB", (canvas_w, canvas_h), (248, 249, 250))
    draw = ImageDraw.Draw(canvas)
    f_title = load_font(20)
    f_bold = load_font(12)
    f_small = load_font(11)

    draw.text((pad, 12), title, fill=(25, 25, 25), font=f_title)

    for pos, idx in enumerate(indices):
        r = pos // cols
        c = pos % cols
        x0 = pad + c * cell_w
        y0 = header_h + r * cell_h

        rank = ranks_map[idx]
        dv = int(disagree_votes[idx])
        is_top50 = rank <= NUM_NOISY_TARGET
        border_color = (200, 50, 50) if (is_top50 and dv == 5) else (230, 140, 20) if is_top50 else (55, 135, 75)
        draw.rectangle([x0, y0, x0 + cell_w - pad, y0 + cell_h - pad], fill=(255, 255, 255), outline=border_color, width=2)

        img_path = IMAGE_DIR / infos[idx]["filename"]
        with Image.open(img_path) as im:
            rgb = im.convert("RGB")
            rgb.thumbnail((thumb_size - 4, thumb_size - 4), Image.Resampling.LANCZOS)
            tx = x0 + (cell_w - pad - rgb.width) // 2
            ty = y0 + 4 + (thumb_size - 4 - rgb.height) // 2
            canvas.paste(rgb, (tx, ty))

        yt = y0 + thumb_size + 4
        ann_str = short_label(infos[idx]["annotation_cls"], 24)
        pred_cls = classes[int(pred_alt[idx])]
        pred_str = short_label(pred_cls, 24)
        p_ann = float(probs[idx, classes.index(infos[idx]["annotation_cls"])])
        p_alt = float(probs[idx, int(pred_alt[idx])])

        draw.text((x0 + 6, yt), f"#{rank}  vote:{dv}/5  A={anomaly[idx]:+.2f}", fill=border_color, font=f_bold)
        draw.text((x0 + 6, yt + 16), f"{infos[idx]['filename']}", fill=(80, 80, 80), font=f_small)
        draw.text((x0 + 6, yt + 32), f"ANN: {ann_str} ({p_ann:.2f})", fill=(170, 40, 40), font=f_small)
        draw.text((x0 + 6, yt + 48), f"TOP: {pred_str} ({p_alt:.2f})", fill=(20, 105, 50), font=f_small)

        if show_models:
            ym = yt + 66
            for mk in ENSEMBLE_5_KEYS:
                sn = MODEL_MAP[mk]["short_name"][:10]
                m_idx = int(per_model_preds[mk][idx])
                m_str = short_label(classes[m_idx], 16)
                m_ok = classes[m_idx] != infos[idx]["annotation_cls"]
                col_txt = (180, 50, 40) if m_ok else (35, 110, 60)
                draw.text((x0 + 6, ym), f"{sn}: {m_str}", fill=col_txt, font=f_small)
                ym += 12

    canvas.save(out_path, optimize=True)
    print(f"Saved contact sheet: {out_path} ({len(indices)} items)", flush=True)


def evaluate_method(
    name: str,
    scores: np.ndarray,
    probs_or_none: np.ndarray | None,
    pred_alt_idx: np.ndarray,
    ann_indices: np.ndarray,
) -> dict:
    order = np.argsort(-scores)
    top50 = [int(i) for i in order[:NUM_NOISY_TARGET]]
    top50_set = set(top50)
    natural_disagree = int((scores > 0.0).sum())
    s50 = float(scores[order[NUM_NOISY_TARGET - 1]])
    s51 = float(scores[order[NUM_NOISY_TARGET]])
    cliff = s50 - s51

    res = {
        "name": name,
        "natural_disagree_count": natural_disagree,
        "score_rank_48": round(float(scores[order[47]]), 4),
        "score_rank_49": round(float(scores[order[48]]), 4),
        "score_rank_50": round(s50, 4),
        "score_rank_51": round(s51, 4),
        "score_rank_52": round(float(scores[order[51]]), 4),
        "score_rank_53": round(float(scores[order[52]]), 4),
        "cliff_50_51": round(cliff, 4),
        "top50_indices": top50,
        "top50_set": top50_set,
        "order": order,
    }
    if probs_or_none is not None:
        max_p = probs_or_none.max(axis=1)
        res["mean_top1_prob"] = round(float(max_p.mean()), 4)
        res["median_top1_prob"] = round(float(np.median(max_p)), 4)
        res["top50_mean_alt_prob"] = round(float(probs_or_none[top50, pred_alt_idx[top50]].mean()), 4)
        res["top50_mean_ann_prob"] = round(float(probs_or_none[top50, ann_indices[top50]].mean()), 4)
    return res


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--primary-method",
        default="ens5_proto_fused",
        choices=["ens5_equal_prob", "ens5_weighted_prob", "ens5_proto_fused", "ens6_equal_prob", "ens5_zscore"],
    )
    parser.add_argument("--proto-alpha", type=float, default=0.20)
    args = parser.parse_args()

    ensure_output_dirs()
    with open(INFOS_JSON, "r", encoding="utf-8") as f:
        infos = json.load(f)
    classes = sorted({x["annotation_cls"] for x in infos})
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    ann_indices = np.array([cls_to_idx[x["annotation_cls"]] for x in infos], dtype=np.int64)
    n_imgs, n_cls = len(infos), len(classes)

    # Load benchmark metadata & cached embeddings
    bench_list = json.loads((MODEL_OUTPUTS_DIR / "benchmark.json").read_text(encoding="utf-8"))
    bench_map = {b["key"]: b for b in bench_list}

    data = {}
    for key in ALL_6_KEYS:
        npz = np.load(MODEL_OUTPUTS_DIR / f"{key}.npz")
        data[key] = {k: npz[k] for k in npz.files}

    # Per-model similarities, raw logits, and closed-set posteriors (for multiple ablations)
    # Note: Closed-set softmax is invariant to constant additive logit_bias!
    # We keep logit_scale as-is (native model calibration) for raw posterior AND compute
    # an entropy/temperature-standardized version for comparison.
    probs_80_tta_rawscale: Dict[str, np.ndarray] = {}
    probs_80_tta: Dict[str, np.ndarray] = {}
    probs_80_single: Dict[str, np.ndarray] = {}
    probs_1_tta: Dict[str, np.ndarray] = {}
    probs_1_single: Dict[str, np.ndarray] = {}
    sim_80_tta: Dict[str, np.ndarray] = {}
    z_80_tta: Dict[str, np.ndarray] = {}
    vis_probs_80_tta: Dict[str, np.ndarray] = {}
    per_model_top1: Dict[str, np.ndarray] = {}
    per_model_scale_raw: Dict[str, float] = {}
    per_model_scale_used: Dict[str, float] = {}

    for key in ALL_6_KEYS:
        d = data[key]
        raw_scale = float(d["logit_scale"])
        # Note: Apple's HF-converted DFN5B checkpoint keeps the default init logit_scale
        # (exp(2.6592) = 14.24) instead of the trained OpenCLIP scale (~100.0).
        # Standardize anomalous uninitialized CLIP scales (< 30.0) to 100.0 for fair
        # posterior fusion, while reporting raw-scale fusion separately in ablation.
        eff_scale = 100.0 if raw_scale < 30.0 else raw_scale
        per_model_scale_raw[key] = raw_scale
        per_model_scale_used[key] = eff_scale

        s_80_tta = (d["img_emb_tta"] @ d["txt_emb_80"].T).astype(np.float64)
        s_80_sgl = (d["img_emb_single"] @ d["txt_emb_80"].T).astype(np.float64)
        s_1_tta = (d["img_emb_tta"] @ d["txt_emb_single"].T).astype(np.float64)
        s_1_sgl = (d["img_emb_single"] @ d["txt_emb_single"].T).astype(np.float64)

        sim_80_tta[key] = s_80_tta
        z_80_tta[key] = zscore_rows(s_80_tta)

        probs_80_tta_rawscale[key] = softmax(s_80_tta * raw_scale, axis=-1)
        probs_80_tta[key] = softmax(s_80_tta * eff_scale, axis=-1)
        probs_80_single[key] = softmax(s_80_sgl * eff_scale, axis=-1)
        probs_1_tta[key] = softmax(s_1_tta * eff_scale, axis=-1)
        probs_1_single[key] = softmax(s_1_sgl * eff_scale, axis=-1)
        per_model_top1[key] = probs_80_tta[key].argmax(axis=1)

    # Also compute a fixed-temperature (tau=50) calibrated posterior ablation to check temperature sensitivity
    probs_80_tta_t50 = {k: softmax(sim_80_tta[k] * 50.0, axis=-1) for k in ALL_6_KEYS}

    # Build 5-model & 6-model ensemble posteriors
    p_ens5_rawscale = np.mean([probs_80_tta_rawscale[k] for k in ENSEMBLE_5_KEYS], axis=0)
    p_ens5_eq = np.mean([probs_80_tta[k] for k in ENSEMBLE_5_KEYS], axis=0)
    p_ens5_t50 = np.mean([probs_80_tta_t50[k] for k in ENSEMBLE_5_KEYS], axis=0)
    p_ens5_1_sgl = np.mean([probs_1_single[k] for k in ENSEMBLE_5_KEYS], axis=0)
    p_ens5_1_tta = np.mean([probs_1_tta[k] for k in ENSEMBLE_5_KEYS], axis=0)
    p_ens5_80_sgl = np.mean([probs_80_single[k] for k in ENSEMBLE_5_KEYS], axis=0)
    p_ens6_eq = np.mean([probs_80_tta[k] for k in ALL_6_KEYS], axis=0)

    # Prior-weighted fusion (softmax of published IN-1k ZS accuracy margin, mild weighting)
    priors = np.array([MODEL_MAP[k]["prior_in1k_zs"] for k in ENSEMBLE_5_KEYS], dtype=np.float64)
    w_prior = softmax((priors - priors.mean()) / 3.0)
    p_ens5_wt = np.tensordot(w_prior, np.stack([probs_80_tta[k] for k in ENSEMBLE_5_KEYS], axis=0), axes=([0], [0]))

    # Z-score fusion across 5 ensemble models
    z_ens5 = np.mean([z_80_tta[k] for k in ENSEMBLE_5_KEYS], axis=0)

    # Leave-one-out visual prototype consistency across the 5 ensemble models
    for key in ENSEMBLE_5_KEYS:
        vis_probs_80_tta[key] = compute_loo_visual_posterior(
            data[key]["img_emb_tta"].astype(np.float64),
            p_ens5_eq,
            logit_scale=float(data[key]["logit_scale"]),
            conf_thresh=0.25,
        )
    p_vis_ens5 = np.mean([vis_probs_80_tta[k] for k in ENSEMBLE_5_KEYS], axis=0)
    alpha = float(args.proto_alpha)
    p_ens5_proto = (1.0 - alpha) * p_ens5_eq + alpha * p_vis_ens5

    # Evaluate all methods
    evals: Dict[str, dict] = {}
    method_probs: Dict[str, np.ndarray] = {}
    method_scores: Dict[str, np.ndarray] = {}
    method_alt: Dict[str, np.ndarray] = {}

    # Single models
    for key in ALL_6_KEYS:
        a, alt, _ = log_odds_anomaly(probs_80_tta[key], ann_indices)
        evals[key] = evaluate_method(key, a, probs_80_tta[key], alt, ann_indices)
        method_probs[key], method_scores[key], method_alt[key] = probs_80_tta[key], a, alt

    # Prompt & TTA ablations on 5-model ensemble
    for tag, pmat in [
        ("ens5_raw_scale", p_ens5_rawscale),
        ("ens5_1tmpl_noTTA", p_ens5_1_sgl),
        ("ens5_1tmpl_TTA", p_ens5_1_tta),
        ("ens5_80tmpl_noTTA", p_ens5_80_sgl),
        ("ens5_equal_prob", p_ens5_eq),
        ("ens5_equal_t50", p_ens5_t50),
        ("ens5_weighted_prob", p_ens5_wt),
        ("ens5_proto_fused", p_ens5_proto),
        ("ens6_equal_prob", p_ens6_eq),
    ]:
        a, alt, _ = log_odds_anomaly(pmat, ann_indices)
        evals[tag] = evaluate_method(tag, a, pmat, alt, ann_indices)
        method_probs[tag], method_scores[tag], method_alt[tag] = pmat, a, alt

    z_a, z_alt = zscore_anomaly(z_ens5, ann_indices)
    evals["ens5_zscore"] = evaluate_method("ens5_zscore", z_a, None, z_alt, ann_indices)
    method_probs["ens5_zscore"], method_scores["ens5_zscore"], method_alt["ens5_zscore"] = p_ens5_eq, z_a, z_alt

    # Print summary comparison table
    print("\n=== METHOD COMPARISON SUMMARY (441 images, 97 classes) ===")
    print(f"{'Method':24s} {'Disag':>6s} {'R50':>8s} {'R51':>8s} {'Cliff':>8s} {'MeanP1':>7s} {'Top50AltP':>9s} {'Top50AnnP':>9s}")
    print("-" * 88)
    for k in ALL_6_KEYS + [
        "ens5_raw_scale",
        "ens5_1tmpl_noTTA",
        "ens5_1tmpl_TTA",
        "ens5_80tmpl_noTTA",
        "ens5_equal_prob",
        "ens5_equal_t50",
        "ens5_weighted_prob",
        "ens5_zscore",
        "ens5_proto_fused",
        "ens6_equal_prob",
    ]:
        e = evals[k]
        mp1 = f"{e['mean_top1_prob']:.4f}" if "mean_top1_prob" in e else "   -   "
        ap = f"{e['top50_mean_alt_prob']:.4f}" if "top50_mean_alt_prob" in e else "    -    "
        np_ = f"{e['top50_mean_ann_prob']:.4f}" if "top50_mean_ann_prob" in e else "    -    "
        print(
            f"{k:24s} {e['natural_disagree_count']:6d} {e['score_rank_50']:+8.3f} {e['score_rank_51']:+8.3f} "
            f"{e['cliff_50_51']:8.3f} {mp1:>7s} {ap:>9s} {np_:>9s}"
        )

    # Compare prior weights
    print("\nPrior weights for ens5_weighted_prob:", {k: round(float(w), 4) for k, w in zip(ENSEMBLE_5_KEYS, w_prior)})

    # Hard voting counts from the 5 diverse ensemble models
    disagree_votes = np.zeros(n_imgs, dtype=np.int64)
    for key in ENSEMBLE_5_KEYS:
        disagree_votes += (per_model_top1[key] != ann_indices).astype(np.int64)

    disagree_votes_6 = np.zeros(n_imgs, dtype=np.int64)
    for key in ALL_6_KEYS:
        disagree_votes_6 += (per_model_top1[key] != ann_indices).astype(np.int64)

    # Select primary method
    primary = args.primary_method
    p_prim = method_probs[primary]
    a_prim = method_scores[primary]
    alt_prim = method_alt[primary]
    order_prim = evals[primary]["order"]
    ranks_map = {int(idx): r + 1 for r, idx in enumerate(order_prim)}
    top50_idx = [int(i) for i in order_prim[:NUM_NOISY_TARGET]]
    top50_set = set(top50_idx)

    # Agreement with primary ensemble predicted top-1 class
    pred_agreement_votes = np.zeros(n_imgs, dtype=np.int64)
    for key in ENSEMBLE_5_KEYS:
        pred_agreement_votes += (per_model_top1[key] == alt_prim).astype(np.int64)

    # Pairwise Jaccard matrix of Top-50 sets
    jmat_keys = ALL_6_KEYS + ["ens5_equal_prob", "ens5_weighted_prob", "ens5_zscore", "ens5_proto_fused", "ens6_equal_prob"]
    jaccard_mat = np.zeros((len(jmat_keys), len(jmat_keys)), dtype=np.float64)
    for i, ki in enumerate(jmat_keys):
        for j, kj in enumerate(jmat_keys):
            jaccard_mat[i, j] = jaccard_set(evals[ki]["top50_set"], evals[kj]["top50_set"])

    print("\n=== TOP-50 SET OVERLAP vs PRIMARY (", primary, ") ===")
    for k in jmat_keys:
        ov = len(top50_set & evals[k]["top50_set"])
        diff_in = sorted(top50_set - evals[k]["top50_set"])
        diff_out = sorted(evals[k]["top50_set"] - top50_set)
        jc = jaccard_set(top50_set, evals[k]["top50_set"])
        print(f"  {k:24s}: overlap={ov:2d}/50  Jaccard={jc:.4f}  only_prim={len(diff_in)} only_other={len(diff_out)}")

    # Fleiss' kappa across the 5 ensemble models
    preds_5_mat = np.stack([per_model_top1[k] for k in ENSEMBLE_5_KEYS], axis=1)  # (441, 5)
    preds_6_mat = np.stack([per_model_top1[k] for k in ALL_6_KEYS], axis=1)  # (441, 6)
    kappa_5_all = fleiss_kappa(preds_5_mat, n_cls)
    kappa_5_top50 = fleiss_kappa(preds_5_mat[top50_idx], n_cls)
    kappa_6_all = fleiss_kappa(preds_6_mat, n_cls)
    kappa_6_top50 = fleiss_kappa(preds_6_mat[top50_idx], n_cls)
    print(f"\nFleiss' kappa (5-model): all_441={kappa_5_all:.4f}, top50={kappa_5_top50:.4f}")
    print(f"Fleiss' kappa (6-model): all_441={kappa_6_all:.4f}, top50={kappa_6_top50:.4f}")

    # Hard-vote distribution across all 441 images
    print("\n5-model disagree vote distribution across 441 images:")
    for v in range(6):
        cnt = int((disagree_votes == v).sum())
        cnt_t50 = int((disagree_votes[top50_idx] == v).sum())
        print(f"  votes={v}/5: total={cnt:3d}, in_top50={cnt_t50:2d}")

    # Print Rank 40-60 boundary table
    print(f"\n=== BOUNDARY AUDIT (Ranks 40-60, method={primary}) ===")
    for r in range(39, 60):
        idx = int(order_prim[r])
        dv = int(disagree_votes[idx])
        pav = int(pred_agreement_votes[idx])
        ann_s = short_label(infos[idx]["annotation_cls"], 22)
        alt_s = short_label(classes[int(alt_prim[idx])], 22)
        print(
            f"  #{r+1:2d} {infos[idx]['filename']:22s} A={a_prim[idx]:+7.3f} "
            f"vote={dv}/5 agree={pav}/5 | ANN={ann_s:22s} ({p_prim[idx, ann_indices[idx]]:.3f}) "
            f"-> ALT={alt_s:22s} ({p_prim[idx, alt_prim[idx]]:.3f})"
        )

    # Identify any disagreements or borderline items (Top-50 with <5 votes, or outside Top-50 with >=1 vote)
    disputed_idx = [
        int(i) for i in order_prim
        if (ranks_map[int(i)] <= NUM_NOISY_TARGET and disagree_votes[int(i)] < 5)
        or (ranks_map[int(i)] > NUM_NOISY_TARGET and disagree_votes[int(i)] >= 1)
    ]
    print(f"\nDisputed / partial-vote samples across full dataset: {len(disputed_idx)}")
    for idx in disputed_idx:
        print(f"  Rank #{ranks_map[idx]:3d} {infos[idx]['filename']} vote={disagree_votes[idx]}/5 A={a_prim[idx]:+.3f}")

    # Render diagnostic contact sheets
    render_contact_sheet(
        top50_idx,
        infos,
        classes,
        a_prim,
        p_prim,
        alt_prim,
        per_model_top1,
        ranks_map,
        disagree_votes,
        f"Audit Contact Sheet: Top-50 Detected Noisy Labels ({primary})",
        FIGURES_DIR / "audit_top50.png",
        cols=5,
        thumb_size=200,
        show_models=False,
    )

    border_idx = sorted(set([int(order_prim[r]) for r in range(44, 60)] + disputed_idx), key=lambda i: ranks_map[i])
    render_contact_sheet(
        border_idx,
        infos,
        classes,
        a_prim,
        p_prim,
        alt_prim,
        per_model_top1,
        ranks_map,
        disagree_votes,
        f"Boundary (Ranks 45-60) & Partial-Vote Audit ({primary})",
        FIGURES_DIR / "audit_borderline_45_60.png",
        cols=5,
        thumb_size=195,
        show_models=True,
    )

    # Export clean submission JSON & CSV
    noisy_simple = []
    noisy_detailed = []
    csv_rows = []
    for rank, idx in enumerate(top50_idx, start=1):
        fname = infos[idx]["filename"]
        ann_cls = infos[idx]["annotation_cls"]
        true_cls = classes[int(alt_prim[idx])]
        assert true_cls != ann_cls, f"Predicted true_label equals annotation_cls for {fname}"

        p_ann = float(p_prim[idx, ann_indices[idx]])
        p_pred = float(p_prim[idx, int(alt_prim[idx])])
        p_vis_pred = float(p_vis_ens5[idx, int(alt_prim[idx])])
        p_txt_pred = float(p_ens5_eq[idx, int(alt_prim[idx])])
        anom = float(a_prim[idx])
        dv5 = int(disagree_votes[idx])
        dv6 = int(disagree_votes_6[idx])
        pav5 = int(pred_agreement_votes[idx])

        noisy_simple.append({
            "filename": fname,
            "true_label": true_cls,
            "annotation_cls": ann_cls,
        })

        csv_rows.append({
            "rank": rank,
            "filename": fname,
            "annotation_cls": ann_cls,
            "true_label": true_cls,
            "anomaly_score": round(anom, 6),
            "ensemble_pred_prob": round(p_pred, 6),
            "annotated_cls_prob": round(p_ann, 6),
            "disagree_votes": dv5,
            "pred_agreement_votes": pav5,
        })

        per_model_detail = {}
        for k in ALL_6_KEYS:
            pm = probs_80_tta[k]
            m_top_idx = int(pm[idx].argmax())
            per_model_detail[k] = {
                "short_name": MODEL_MAP[k]["short_name"],
                "in_ensemble": bool(MODEL_MAP[k]["in_ensemble"]),
                "top1_label": classes[m_top_idx],
                "top1_prob": round(float(pm[idx, m_top_idx]), 6),
                "annotated_cls_prob": round(float(pm[idx, ann_indices[idx]]), 6),
                "true_label_prob": round(float(pm[idx, int(alt_prim[idx])]), 6),
                "disagrees_with_annotation": bool(m_top_idx != int(ann_indices[idx])),
                "agrees_with_ensemble": bool(m_top_idx == int(alt_prim[idx])),
            }

        noisy_detailed.append({
            "rank": rank,
            "filename": fname,
            "annotation_cls": ann_cls,
            "true_label": true_cls,
            "anomaly_score": round(anom, 6),
            "ensemble_pred_prob": round(p_pred, 6),
            "ensemble_text_prob": round(p_txt_pred, 6),
            "ensemble_vis_proto_prob": round(p_vis_pred, 6),
            "annotated_cls_prob": round(p_ann, 6),
            "disagree_votes_5": dv5,
            "disagree_votes_6": dv6,
            "pred_agreement_votes_5": pav5,
            "per_model": per_model_detail,
        })

    (RESULTS_DIR / "noisy_labels.json").write_text(json.dumps(noisy_simple, indent=2, ensure_ascii=False), encoding="utf-8")
    (RESULTS_DIR / "noisy_labels_detailed.json").write_text(json.dumps(noisy_detailed, indent=2, ensure_ascii=False), encoding="utf-8")

    with open(RESULTS_DIR / "noisy_labels.csv", "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "rank",
                "filename",
                "annotation_cls",
                "true_label",
                "anomaly_score",
                "ensemble_pred_prob",
                "annotated_cls_prob",
                "disagree_votes",
                "pred_agreement_votes",
            ],
        )
        writer.writeheader()
        writer.writerows(csv_rows)

    # Save complete ablation & diagnostics JSON for figure generation & report writing
    all_samples_summary = []
    for r, idx in enumerate(order_prim, start=1):
        all_samples_summary.append({
            "rank": r,
            "idx": int(idx),
            "filename": infos[int(idx)]["filename"],
            "annotation_cls": infos[int(idx)]["annotation_cls"],
            "pred_alt_cls": classes[int(alt_prim[idx])],
            "anomaly_score": round(float(a_prim[idx]), 6),
            "pred_prob": round(float(p_prim[idx, int(alt_prim[idx])]), 6),
            "ann_prob": round(float(p_prim[idx, ann_indices[idx]]), 6),
            "disagree_votes_5": int(disagree_votes[idx]),
            "disagree_votes_6": int(disagree_votes_6[idx]),
            "pred_agreement_votes_5": int(pred_agreement_votes[idx]),
            "per_model_top1": {k: classes[int(per_model_top1[k][idx])] for k in ALL_6_KEYS},
            "per_model_ann_prob": {k: round(float(probs_80_tta[k][idx, ann_indices[idx]]), 6) for k in ALL_6_KEYS},
            "per_model_alt_prob": {k: round(float(probs_80_tta[k][idx, int(alt_prim[idx])]), 6) for k in ALL_6_KEYS},
        })

    # Clean serializable evals (drop numpy arrays & sets)
    evals_serial = {}
    for k, v in evals.items():
        evals_serial[k] = {
            kk: vv for kk, vv in v.items() if kk not in ("order", "top50_set")
        }

    # Check overlap of each method with primary
    overlap_with_primary = {}
    for k in jmat_keys:
        overlap_with_primary[k] = {
            "overlap_count": len(top50_set & evals[k]["top50_set"]),
            "jaccard": round(jaccard_set(top50_set, evals[k]["top50_set"]), 4),
            "only_in_primary": [infos[i]["filename"] for i in sorted(top50_set - evals[k]["top50_set"])],
            "only_in_other": [infos[i]["filename"] for i in sorted(evals[k]["top50_set"] - top50_set)],
        }

    ablation_summary = {
        "primary_method": primary,
        "proto_alpha": alpha,
        "num_images": n_imgs,
        "num_classes": n_cls,
        "num_noisy_target": NUM_NOISY_TARGET,
        "prior_weights_ens5": {k: round(float(w), 6) for k, w in zip(ENSEMBLE_5_KEYS, w_prior)},
        "model_scales_raw": {k: round(float(v), 4) for k, v in per_model_scale_raw.items()},
        "model_scales_used": {k: round(float(v), 4) for k, v in per_model_scale_used.items()},
        "fleiss_kappa": {
            "ens5_all_441": round(kappa_5_all, 4),
            "ens5_top50": round(kappa_5_top50, 4),
            "ens6_all_441": round(kappa_6_all, 4),
            "ens6_top50": round(kappa_6_top50, 4),
        },
        "vote_distribution_ens5": {
            str(v): {
                "total": int((disagree_votes == v).sum()),
                "in_top50": int((disagree_votes[top50_idx] == v).sum()),
            }
            for v in range(6)
        },
        "jaccard_keys": jmat_keys,
        "jaccard_matrix": np.round(jaccard_mat, 4).tolist(),
        "overlap_with_primary": overlap_with_primary,
        "methods": evals_serial,
        "disputed_indices": disputed_idx,
        "benchmark": [bench_map[k] for k in ALL_6_KEYS if k in bench_map],
    }

    (RESULTS_DIR / "ablation_summary.json").write_text(
        json.dumps(ablation_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (RESULTS_DIR / "all_441_scored.json").write_text(
        json.dumps(all_samples_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\nSaved outputs to {RESULTS_DIR}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
