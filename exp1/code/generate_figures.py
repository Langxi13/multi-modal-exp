"""Generate publication-grade 300-DPI figures (PDF + PNG) for Experiment 1 report.

Uses verified CJK fonts (Noto Sans CJK SC on Linux, Microsoft YaHei / SimHei on Windows)
and reads strictly from cached dataset metadata and ensemble output JSON files.
"""

from __future__ import annotations

import json
import os
from collections import Counter
from pathlib import Path
from typing import List

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image

from config import (
    ALL_6_KEYS,
    ENSEMBLE_5_KEYS,
    FIGURES_DIR,
    IMAGE_DIR,
    INFOS_JSON,
    MODEL_MAP,
    RESULTS_DIR,
    ensure_output_dirs,
)

# Palette (clean academic blues, slate, teal, coral)
C_BLUE = "#1F4E79"
C_STEEL = "#3B75AF"
C_TEAL = "#1B9E77"
C_ORANGE = "#D95F02"
C_RED = "#C0392B"
C_GRAY = "#5D6D7E"
C_LIGHT = "#EAECEE"
C_BG = "#F8F9FA"


def configure_fonts() -> str:
    """Register and select the best available CJK font on Linux or Windows."""
    preferred_files = [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
        "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/simhei.ttf",
    ]
    chosen_name = None
    for fpath in preferred_files:
        p = Path(fpath)
        if p.exists():
            try:
                fm.fontManager.addfont(str(p))
                prop = fm.FontProperties(fname=str(p))
                chosen_name = prop.get_name()
                break
            except Exception:
                continue

    if chosen_name is None:
        chosen_name = "DejaVu Sans"

    # Prefer Noto Sans CJK SC explicitly if registered
    avail = {f.name for f in fm.fontManager.ttflist}
    for cand in ["Noto Sans CJK SC", "Microsoft YaHei", "SimHei", "Noto Sans CJK JP"]:
        if cand in avail:
            chosen_name = cand
            break

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [chosen_name, "DejaVu Sans"],
            "axes.unicode_minus": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.8,
            "xtick.color": "#333333",
            "ytick.color": "#333333",
            "text.color": "#222222",
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
        }
    )
    print(f"Using matplotlib font: {chosen_name}", flush=True)
    return chosen_name


def short_cls(name: str, max_len: int = 22) -> str:
    s = name.split(",")[0].strip()
    return s if len(s) <= max_len else s[: max_len - 1] + "…"


def save_fig(fig: plt.Figure, stem: str, also_png: bool = True, dpi: int = 300) -> None:
    pdf_path = FIGURES_DIR / f"{stem}.pdf"
    fig.savefig(pdf_path, bbox_inches="tight", dpi=dpi)
    if also_png:
        png_path = FIGURES_DIR / f"{stem}.png"
        fig.savefig(png_path, bbox_inches="tight", dpi=dpi)
    plt.close(fig)
    print(f"Saved {stem}.pdf" + (" + .png" if also_png else ""), flush=True)


def center_crop_square(img: Image.Image) -> Image.Image:
    w, h = img.size
    m = min(w, h)
    left = (w - m) // 2
    top = (h - m) // 2
    return img.crop((left, top, left + m, top + m))


def make_cover_examples(detailed: List[dict]) -> None:
    """Create 2 representative side-by-side noisy examples for the report cover."""
    # Pick two visually clear, high-confidence, distinct-class examples from top 15
    picks = []
    seen_ann = set()
    seen_pred = set()
    for item in detailed[:25]:
        a = item["annotation_cls"]
        t = item["true_label"]
        if item["disagree_votes_5"] == 5 and item["pred_agreement_votes_5"] == 5 and a not in seen_ann and t not in seen_pred:
            # Prefer moderate-aspect-ratio images for clean square crop
            p = IMAGE_DIR / item["filename"]
            with Image.open(p) as im:
                w, h = im.size
            if 0.65 <= w / max(h, 1) <= 1.55 and min(w, h) >= 240:
                picks.append(item)
                seen_ann.add(a)
                seen_pred.add(t)
        if len(picks) == 2:
            break
    if len(picks) < 2:
        picks = detailed[:2]

    fig, axes = plt.subplots(1, 2, figsize=(5.8, 3.0), dpi=300)
    fig.subplots_adjust(wspace=0.14, left=0.02, right=0.98, top=0.96, bottom=0.22)
    for ax, item in zip(axes, picks):
        with Image.open(IMAGE_DIR / item["filename"]) as im:
            sq = center_crop_square(im.convert("RGB")).resize((420, 420), Image.Resampling.LANCZOS)
        ax.imshow(sq)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#CCCCCC")
            sp.set_linewidth(0.8)
        ann_s = short_cls(item["annotation_cls"], 30)
        true_s = short_cls(item["true_label"], 30)
        ax.set_xlabel(f"原标：{ann_s}\n检测：{true_s}", fontsize=7.8, labelpad=6, linespacing=1.35)

    out_png = FIGURES_DIR / "fig_cover_examples.png"
    fig.savefig(out_png, dpi=300, facecolor="white")
    plt.close(fig)
    print(f"Saved fig_cover_examples.png using {[x['filename'] for x in picks]}", flush=True)


def make_class_distribution(infos: List[dict]) -> None:
    counts = Counter(x["annotation_cls"] for x in infos)
    vals = list(counts.values())
    syn_counts = [len(c.split(",")) for c in counts.keys()]
    n_multi = sum(1 for k in syn_counts if k > 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.6), gridspec_kw={"width_ratios": [1.0, 1.35]})

    # (a) Histogram of images per class
    bins = np.arange(min(vals) - 0.5, max(vals) + 1.5, 1.0)
    hist, edges = np.histogram(vals, bins=bins)
    centers = 0.5 * (edges[:-1] + edges[1:])
    bars = ax1.bar(centers, hist, width=0.72, color=C_STEEL, edgecolor="white", linewidth=0.7)
    for x, h in zip(centers, hist):
        if h > 0:
            ax1.text(x, h + 0.6, f"{int(h)}", ha="center", va="bottom", fontsize=7.5, color="#333333")
    ax1.axvline(np.mean(vals), color=C_RED, linestyle="--", linewidth=1.2, label=f"均值 {np.mean(vals):.2f} 张/类")
    ax1.set_xticks(range(min(vals), max(vals) + 1))
    ax1.set_xlabel("单个类别的标注样本数")
    ax1.set_ylabel("类别数量（共 97 类）")
    ax1.set_title(f"(a) 类别样本数分布（总计 {len(infos)} 张）", fontsize=10, fontweight="bold", pad=8)
    ax1.set_ylim(0, max(hist) + 5)
    ax1.grid(axis="y", linestyle=":", alpha=0.5)
    ax1.legend(frameon=False, fontsize=8, loc="upper right")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # (b) Top 8 & Bottom 4 classes (horizontal bars)
    sorted_cls = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    show_items = sorted_cls[:8] + [("…", 0)] + sorted_cls[-4:]
    labels = [short_cls(k, 26) if k != "…" else "⋯（其余 85 类）" for k, _ in show_items][::-1]
    ys = np.arange(len(show_items))
    xs = [v for _, v in show_items][::-1]
    colors = [C_ORANGE if v <= 2 else (C_LIGHT if v == 0 else C_BLUE if v >= 7 else C_STEEL) for v in xs]
    ax2.barh(ys, xs, height=0.66, color=colors, edgecolor="none")
    for y, x, lbl in zip(ys, xs, labels):
        if x > 0:
            ax2.text(x + 0.18, y, f"{x}", va="center", fontsize=7.5)
    ax2.set_yticks(ys)
    ax2.set_yticklabels(labels, fontsize=7.5)
    ax2.set_xlabel("标注图像数量")
    ax2.set_xlim(0, max(vals) + 1.8)
    ax2.set_title(f"(b) 频次最高/最低类别（多同义词类 {n_multi}/97）", fontsize=10, fontweight="bold", pad=8)
    ax2.grid(axis="x", linestyle=":", alpha=0.5)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout(w_pad=2.2)
    save_fig(fig, "fig_class_distribution")


def draw_box(ax, x, y, w, h, title, body="", fc="#FFFFFF", ec=C_BLUE, lw=1.1, title_fs=8.3, body_fs=7.0):
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.015",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
    )
    ax.add_patch(box)
    if body:
        ax.text(x + w / 2, y + h * 0.66, title, ha="center", va="center", fontsize=title_fs, fontweight="bold", color="#1A252F")
        ax.text(x + w / 2, y + h * 0.30, body, ha="center", va="center", fontsize=body_fs, color="#424949", linespacing=1.25)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=title_fs, fontweight="bold", color="#1A252F")


def draw_arrow(ax, x1, y1, x2, y2, color="#444444", lw=1.1):
    arr = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=11, linewidth=lw, color=color)
    ax.add_patch(arr)


def make_pipeline_architecture() -> None:
    fig, ax = plt.subplots(figsize=(10.2, 4.1))
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 0.44)
    ax.axis("off")

    # Inputs
    draw_box(ax, 0.015, 0.25, 0.145, 0.11, "图像输入 (441张)", "原始视图 + 水平翻转\n(HFlip TTA)", fc="#EBF5FB", ec=C_BLUE)
    draw_box(ax, 0.015, 0.08, 0.145, 0.11, "类别文本 (97类)", "保留完整同义词组\n80 个 ImageNet 模板", fc="#E8F8F5", ec=C_TEAL)

    # 5 heterogeneous models container
    outer = FancyBboxPatch(
        (0.20, 0.045),
        0.25,
        0.35,
        boxstyle="round,pad=0.008,rounding_size=0.015",
        facecolor="#F4F6F7",
        edgecolor="#95A5A6",
        linewidth=1.0,
        linestyle="--",
    )
    ax.add_patch(outer)
    ax.text(0.325, 0.382, "五模型异构预训练特征提取", ha="center", va="center", fontsize=8.4, fontweight="bold", color=C_BLUE)

    model_labels = [
        ("SigLIP 2 Giant/16 (384px)", "#D6EAF8", C_BLUE),
        ("DFN5B-CLIP ViT-H/14 (378px)", "#D6EAF8", C_BLUE),
        ("SigLIP 2 SO400M/14 (384px)", "#D6EAF8", C_BLUE),
        ("MetaCLIP ViT-H/14 (224px)", "#E8DAEF", "#6C3483"),
        ("OpenCLIP ConvNeXt-XXL (256px)", "#FDEBD0", C_ORANGE),
    ]
    ys = [0.305, 0.242, 0.179, 0.116, 0.053]
    for (lbl, fc, ec), y in zip(model_labels, ys):
        draw_box(ax, 0.215, y, 0.22, 0.048, lbl, fc=fc, ec=ec, lw=0.9, title_fs=7.2)

    draw_arrow(ax, 0.16, 0.305, 0.20, 0.26, C_BLUE)
    draw_arrow(ax, 0.16, 0.135, 0.20, 0.17, C_TEAL)

    # Fusion column
    draw_box(ax, 0.495, 0.235, 0.155, 0.12, "图文闭集后验融合", r"余弦相似度 × 温度尺度" + "\n" + r"五模型等权平均 $\bar{P}$", fc="#EBF5FB", ec=C_STEEL)
    draw_box(ax, 0.495, 0.075, 0.155, 0.12, "留一视觉原型修正", r"置信度加权类中心 $\mathbf{u}_c^{(-i)}$" + "\n排除自身防噪声泄漏", fc="#E8F8F5", ec=C_TEAL)

    draw_arrow(ax, 0.45, 0.285, 0.495, 0.295, C_STEEL)
    draw_arrow(ax, 0.45, 0.135, 0.495, 0.135, C_TEAL)
    draw_arrow(ax, 0.572, 0.235, 0.572, 0.195, "#555555", lw=0.9)

    # Scoring & Voting
    draw_box(ax, 0.695, 0.155, 0.14, 0.13, "联合后验与\n异常打分", r"$P_f = (1-\alpha)\bar{P} + \alpha P_{\mathrm{vis}}$" + "\n" + r"对数几率差 $A_i$", fc="#FEF5E7", ec=C_ORANGE)
    draw_arrow(ax, 0.65, 0.295, 0.695, 0.245, C_STEEL)
    draw_arrow(ax, 0.65, 0.135, 0.695, 0.195, C_TEAL)

    # Final output
    draw_box(ax, 0.87, 0.23, 0.115, 0.115, "Top-50\n噪声检出", "异常分降序\n+ 预测真实类别", fc="#FDEDEC", ec=C_RED)
    draw_box(ax, 0.87, 0.08, 0.115, 0.11, "投票共识\n与审计", "5模型硬投票\n边界样本复核", fc="#EAECEE", ec=C_GRAY)
    draw_arrow(ax, 0.835, 0.24, 0.87, 0.28, C_RED)
    draw_arrow(ax, 0.835, 0.195, 0.87, 0.145, C_GRAY)

    # Baseline note at bottom
    ax.text(
        0.50,
        0.015,
        "注：另以 OpenAI CLIP ViT-L/14@336px 作为单模型基线对照。",
        ha="center",
        va="center",
        fontsize=7.5,
        color="#555555",
    )

    save_fig(fig, "fig_pipeline_architecture")


def make_anomaly_cliff(all_scored: List[dict], ablation: dict) -> None:
    ranks = np.array([x["rank"] for x in all_scored])
    scores = np.array([x["anomaly_score"] for x in all_scored])
    votes = np.array([x["disagree_votes_5"] for x in all_scored])

    fig, ax = plt.subplots(figsize=(9.2, 4.1))
    cmap_pts = {
        5: (C_RED, "5/5 模型反对原标注"),
        4: (C_ORANGE, "4/5 模型反对原标注"),
        3: ("#F1C40F", "3/5 模型反对原标注"),
        2: ("#85C1E9", "2/5 模型反对原标注"),
        1: ("#3498DB", "1/5 模型反对原标注"),
        0: (C_TEAL, "0/5 模型反对（一致认可）"),
    }

    ax.plot(ranks, scores, color="#BDC3C7", linewidth=0.9, zorder=1)
    for v in [0, 1, 2, 3, 4, 5]:
        mask = votes == v
        if mask.any():
            col, lbl = cmap_pts[v]
            ax.scatter(ranks[mask], scores[mask], s=18 if v >= 4 else 11, color=col, label=lbl, zorder=3, edgecolors="none", alpha=0.9)

    ax.axhline(0.0, color="#444444", linestyle=":", linewidth=0.9, zorder=2)
    ax.axvline(50.5, color=C_RED, linestyle="--", linewidth=1.2, zorder=2)
    ax.text(54, scores.max() * 0.88, "Top-50 截断线\n(Rank 50 → 51)", fontsize=8, color=C_RED, va="top")

    ax.set_xlabel("按异常分数降序排列的样本排名 (1–441)")
    ax.set_ylabel("对数几率异常分数 $A_i$")
    ax.set_title(f"全部 441 张图像的异常分数曲线与 Top-50 断崖分布（{ablation['primary_method']}）", fontsize=10.5, fontweight="bold", pad=8)
    ax.grid(True, linestyle=":", alpha=0.4)
    ax.legend(frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=7.5, loc="lower left")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Zoomed inset for Ranks 40–65
    inset = ax.inset_axes([0.48, 0.44, 0.48, 0.46])
    mask_z = (ranks >= 40) & (ranks <= 65)
    rz, sz, vz = ranks[mask_z], scores[mask_z], votes[mask_z]
    inset.plot(rz, sz, color="#7F8C8D", linewidth=1.0, zorder=1)
    for v in range(6):
        m = vz == v
        if m.any():
            inset.scatter(rz[m], sz[m], s=28, color=cmap_pts[v][0], edgecolors="white", linewidth=0.4, zorder=3)
    inset.axhline(0.0, color="#444444", linestyle=":", linewidth=0.8)
    inset.axvline(50.5, color=C_RED, linestyle="--", linewidth=1.1)

    s50 = scores[49]
    s51 = scores[50]
    cliff = s50 - s51
    inset.annotate(
        f"#50: {s50:+.2f}",
        xy=(50, s50),
        xytext=(41.2, s50 - 3.3),
        fontsize=7.3,
        color=C_RED,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_RED, lw=0.85),
    )
    inset.annotate(
        f"#51: {s51:+.2f}",
        xy=(51, s51),
        xytext=(54.5, s51 + 2.0),
        fontsize=7.3,
        color=C_TEAL,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.85),
    )
    inset.set_title(f"边界放大：Rank 40–65（断崖 Δ = {cliff:.2f}）", fontsize=8.0, pad=4)
    inset.set_xlim(39.3, 65.7)
    pad_y = max(1.5, (sz.max() - sz.min()) * 0.16)
    inset.set_ylim(sz.min() - pad_y, sz.max() + pad_y)
    inset.grid(True, linestyle=":", alpha=0.4)
    inset.tick_params(labelsize=7)

    save_fig(fig, "fig_anomaly_cliff")


def make_model_agreement_heatmap(ablation: dict, all_scored: List[dict]) -> None:
    name_map = {m["key"]: m["short_name"] for m in MODEL_MAP.values()}
    name_map.update(
        {
            "ens5_raw_scale": "Ens5-RawScale",
            "ens5_equal_prob": "Ens5-Equal",
            "ens5_proto_fused": "Ens5-Proto*",
            "ens6_equal_prob": "Ens6-All",
        }
    )

    # Compute Full-441 Top-1 Prediction Agreement Matrix across the 6 single models + primary ensemble
    # For each image, ensemble top-1 is pred_alt_cls if A_i > 0 else annotation_cls
    ens_preds = [x["pred_alt_cls"] if x["anomaly_score"] > 0 else x["annotation_cls"] for x in all_scored]
    pred_dict = {
        k: [x["per_model_top1"][k] for x in all_scored]
        for k in ALL_6_KEYS
    }
    pred_dict[ablation["primary_method"]] = ens_preds
    mat_keys = ALL_6_KEYS + [ablation["primary_method"]]
    labels = [name_map.get(k, k) for k in mat_keys]
    amat = np.zeros((len(mat_keys), len(mat_keys)), dtype=np.float64)
    n_total = len(all_scored)
    for i, ki in enumerate(mat_keys):
        for j, kj in enumerate(mat_keys):
            amat[i, j] = sum(a == b for a, b in zip(pred_dict[ki], pred_dict[kj])) / n_total

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.4), gridspec_kw={"width_ratios": [1.22, 1.05]})

    im = ax1.imshow(amat, cmap="YlGnBu", vmin=0.970, vmax=1.000)
    ax1.set_xticks(range(len(labels)))
    ax1.set_yticks(range(len(labels)))
    ax1.set_xticklabels(labels, rotation=36, ha="right", fontsize=7.6)
    ax1.set_yticklabels(labels, fontsize=7.6)
    for i in range(len(labels)):
        for j in range(len(labels)):
            val = amat[i, j]
            txt_col = "white" if val >= 0.990 else "#1A252F"
            ax1.text(j, i, f"{val:.3f}", ha="center", va="center", fontsize=6.7, color=txt_col)
    cbar = fig.colorbar(im, ax=ax1, fraction=0.044, pad=0.03)
    cbar.ax.tick_params(labelsize=7.4)
    cbar.set_label("全集 441 张 Top-1 预测一致率", fontsize=8)
    ax1.set_title("(a) 全集 Top-1 一致率（Top-50 Jaccard 均为 1.000）", fontsize=9.4, fontweight="bold", pad=8)

    # (b) Single-model & ensemble Rank 50->51 cliff vs GPU inference latency
    bench_map = {b["key"]: b for b in ablation["benchmark"]}
    methods = ablation["methods"]
    bar_keys = ALL_6_KEYS + ["ens5_raw_scale", "ens5_equal_prob", "ens5_proto_fused"]
    bar_labels = [name_map[k] for k in bar_keys]
    cliffs = [methods[k]["cliff_50_51"] for k in bar_keys]
    colors = [
        C_RED if k == ablation["primary_method"]
        else (C_TEAL if k == "ens5_equal_prob"
              else (C_ORANGE if k == "ens5_raw_scale"
                    else (C_GRAY if k == "openai_clip_vit_l_336" else C_STEEL)))
        for k in bar_keys
    ]

    ys = np.arange(len(bar_keys))[::-1]
    ax2.barh(ys, cliffs, height=0.62, color=colors)
    for y, c_val, bk in zip(ys, cliffs, bar_keys):
        extra = f" ({bench_map[bk]['inference_sec']:.1f}s)" if bk in bench_map else " (融合)"
        ax2.text(c_val + 0.12, y, f"{c_val:.2f}{extra}", va="center", fontsize=7.1)
    ax2.set_yticks(ys)
    ax2.set_yticklabels(bar_labels, fontsize=7.7)
    ax2.set_xlabel("Rank 50 → 51 异常分断崖 ΔA")
    ax2.set_xlim(0, max(cliffs) * 1.40)
    ax2.set_title("(b) 边界分离度与 GPU 推理耗时", fontsize=9.6, fontweight="bold", pad=8)
    ax2.grid(axis="x", linestyle=":", alpha=0.5)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout(w_pad=2.1)
    save_fig(fig, "fig_model_agreement_heatmap")


def make_ablation_comparison(ablation: dict) -> None:
    methods = ablation["methods"]
    abl_items = [
        ("openai_clip_vit_l_336", "基线 CLIP-L/14-336"),
        ("ens5_raw_scale", "Ens5 未校准尺度"),
        ("ens5_1tmpl_noTTA", "Ens5 单模板·无TTA"),
        ("ens5_1tmpl_TTA", "Ens5 单模板·HFlip TTA"),
        ("ens5_80tmpl_noTTA", "Ens5 80模板·无TTA"),
        ("ens5_equal_prob", "Ens5 80模板·TTA (图文)"),
        ("ens5_weighted_prob", "Ens5 先验加权 (图文)"),
        ("ens6_equal_prob", "Ens6 含基线 (图文)"),
        ("ens5_proto_fused", "Ens5 图文+视觉原型*"),
    ]
    labels = [lbl for _, lbl in abl_items]
    cliffs = [methods[k]["cliff_50_51"] for k, _ in abl_items]
    top50_alt_p = [methods[k].get("top50_mean_alt_prob", 0.0) for k, _ in abl_items]
    mean_p1 = [methods[k].get("mean_top1_prob", 0.0) for k, _ in abl_items]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 4.35))
    ys = np.arange(len(abl_items))[::-1]
    colors = [
        C_RED if k == ablation["primary_method"]
        else (C_ORANGE if k == "ens5_raw_scale"
              else (C_GRAY if k == "openai_clip_vit_l_336"
                    else (C_TEAL if k == "ens5_equal_prob" else C_STEEL)))
        for k, _ in abl_items
    ]

    ax1.barh(ys, cliffs, height=0.60, color=colors)
    for y, v in zip(ys, cliffs):
        ax1.text(v + 0.12, y, f"{v:.3f}", va="center", fontsize=7.3)
    ax1.set_yticks(ys)
    ax1.set_yticklabels(labels, fontsize=7.7)
    ax1.set_xlabel("Rank 50 → 51 分离断崖 ΔA（越高越稳健）")
    ax1.set_xlim(0, max(cliffs) * 1.24)
    ax1.set_title("(a) 各配置边界分离度对比", fontsize=9.8, fontweight="bold", pad=8)
    ax1.grid(axis="x", linestyle=":", alpha=0.5)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    ax2.scatter(mean_p1, ys + 0.13, color=C_BLUE, s=42, label="全集 441 张平均 Top-1 置信度", zorder=3)
    ax2.scatter(top50_alt_p, ys - 0.13, color=C_ORANGE, marker="D", s=34, label="Top-50 修正类别平均置信度", zorder=3)
    for y, p1, pa in zip(ys, mean_p1, top50_alt_p):
        ax2.plot([min(p1, pa), max(p1, pa)], [y, y], color="#CCCCCC", linewidth=0.9, zorder=1)
        ax2.text(p1 + 0.006, y + 0.13, f"{p1:.3f}", va="center", fontsize=6.5, color=C_BLUE)
        ax2.text(pa - 0.006, y - 0.13, f"{pa:.3f}", va="center", ha="right", fontsize=6.5, color=C_ORANGE)
    ax2.set_yticks(ys)
    ax2.set_yticklabels([""] * len(labels))
    ax2.set_xlabel("后验概率置信度")
    ax2.set_xlim(0.76, 1.035)
    ax2.set_title("(b) 全局与 Top-50 预测置信度对比", fontsize=9.8, fontweight="bold", pad=8)
    ax2.grid(axis="x", linestyle=":", alpha=0.5)
    ax2.legend(frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=7.2, loc="upper left")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout(w_pad=1.6)
    save_fig(fig, "fig_ablation_comparison")


def make_typical_cases(detailed: List[dict]) -> None:
    """Grid of 6 diverse representative noisy cases with per-model probability bars."""
    # Pick 6 well-spread cases across different ranks and categories (exclude cover examples if easy)
    picks = []
    used_ann = set()
    used_pred = set()
    target_ranks = [1, 6, 14, 24, 34, 46]
    by_rank = {d["rank"]: d for d in detailed}
    for r in target_ranks:
        if r in by_rank:
            cand = by_rank[r]
            if cand["annotation_cls"] not in used_ann and cand["true_label"] not in used_pred:
                picks.append(cand)
                used_ann.add(cand["annotation_cls"])
                used_pred.add(cand["true_label"])
    # Fill remaining if needed
    for cand in detailed:
        if len(picks) >= 6:
            break
        if cand not in picks and cand["annotation_cls"] not in used_ann:
            picks.append(cand)
            used_ann.add(cand["annotation_cls"])

    fig = plt.figure(figsize=(10.2, 6.6))
    outer_gs = fig.add_gridspec(2, 3, wspace=0.16, hspace=0.40, left=0.11, right=0.98, top=0.84, bottom=0.05)
    m_keys = ALL_6_KEYS
    m_names = [MODEL_MAP[k]["short_name"].replace("-L/14-336", "-L14*") for k in m_keys]

    for slot, item in enumerate(picks):
        sub_gs = outer_gs[slot // 3, slot % 3].subgridspec(2, 1, height_ratios=[1.35, 1.0], hspace=0.22)
        ax_img = fig.add_subplot(sub_gs[0])
        ax_bar = fig.add_subplot(sub_gs[1])

        with Image.open(IMAGE_DIR / item["filename"]) as im:
            rgb = im.convert("RGB")
            rgb.thumbnail((420, 320), Image.Resampling.LANCZOS)
        ax_img.imshow(rgb)
        ax_img.set_xticks([])
        ax_img.set_yticks([])
        for sp in ax_img.spines.values():
            sp.set_edgecolor("#CCCCCC")
            sp.set_linewidth(0.7)
        ann_s = short_cls(item["annotation_cls"], 24)
        true_s = short_cls(item["true_label"], 24)
        ax_img.set_title(
            f"#{item['rank']}  {item['filename']} (投票 {item['disagree_votes_5']}/5)\n原标：{ann_s} → 检测：{true_s}",
            fontsize=7.2,
            pad=5,
            linespacing=1.30,
        )

        ys = np.arange(len(m_keys))[::-1]
        p_true = [item["per_model"][k]["true_label_prob"] for k in m_keys]
        p_ann = [item["per_model"][k]["annotated_cls_prob"] for k in m_keys]
        ax_bar.barh(ys + 0.16, p_true, height=0.30, color=C_TEAL, label="检测类别概率")
        ax_bar.barh(ys - 0.16, p_ann, height=0.30, color=C_RED, alpha=0.85, label="原标类别概率")
        ax_bar.set_yticks(ys)
        if slot % 3 == 0:
            ax_bar.set_yticklabels(m_names, fontsize=6.8)
        else:
            ax_bar.set_yticklabels([])
        ax_bar.set_xlim(0, 1.04)
        ax_bar.tick_params(axis="x", labelsize=6.5)
        ax_bar.grid(axis="x", linestyle=":", alpha=0.4)
        ax_bar.spines["top"].set_visible(False)
        ax_bar.spines["right"].set_visible(False)

    legend_handles = [
        mpatches.Patch(color=C_TEAL, label="检测类别概率"),
        mpatches.Patch(color=C_RED, alpha=0.85, label="原标类别概率"),
    ]
    fig.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.54, 0.935), ncol=2, frameon=False, fontsize=8.2)
    fig.suptitle("典型检出噪声样本及其六模型后验概率对比（带 * 为基线 OpenAI CLIP ViT-L/14-336）", fontsize=10.5, fontweight="bold", y=0.975)
    save_fig(fig, "fig_typical_cases")


def make_disagreement_borderline(all_scored: List[dict]) -> None:
    """Deep-dive into Rank #48-#52 boundary plus top model-disagreement cases."""
    # Show 4 boundary samples (#49, #50, #51, #52) + #44 (single-model error corrected by ensemble) + #53 (close fruit ambiguity)
    by_rank = {x["rank"]: x for x in all_scored}
    disag_top = [x for x in all_scored[:50] if x["pred_agreement_votes_5"] < 5]
    picks = []
    for r in [49, 50, 51, 52]:
        if r in by_rank:
            picks.append(by_rank[r])
    for cand in disag_top[:1]:
        if cand["rank"] not in {p["rank"] for p in picks}:
            picks.append(cand)
    if 53 in by_rank and 53 not in {p["rank"] for p in picks}:
        picks.append(by_rank[53])
    # Sort by rank for clean reading
    picks = sorted(picks, key=lambda x: x["rank"])
    ncols = 3
    nrows = int(np.ceil(len(picks) / ncols))
    fig = plt.figure(figsize=(10.2, 3.45 * nrows))
    outer_gs = fig.add_gridspec(nrows, ncols, wspace=0.16, hspace=0.40, left=0.11, right=0.98, top=0.84, bottom=0.05)

    m_keys = ALL_6_KEYS
    m_names = [MODEL_MAP[k]["short_name"].replace("-L/14-336", "-L14*") for k in m_keys]

    for slot, item in enumerate(picks):
        sub_gs = outer_gs[slot // ncols, slot % ncols].subgridspec(2, 1, height_ratios=[1.35, 1.0], hspace=0.22)
        ax_img = fig.add_subplot(sub_gs[0])
        ax_bar = fig.add_subplot(sub_gs[1])

        is_top50 = item["rank"] <= 50
        with Image.open(IMAGE_DIR / item["filename"]) as im:
            rgb = im.convert("RGB")
            rgb.thumbnail((420, 320), Image.Resampling.LANCZOS)
        ax_img.imshow(rgb)
        ax_img.set_xticks([])
        ax_img.set_yticks([])
        edge = C_RED if is_top50 else C_TEAL
        for sp in ax_img.spines.values():
            sp.set_edgecolor(edge)
            sp.set_linewidth(1.5)

        tag = "检出噪声" if is_top50 else "保留干净"
        ann_s = short_cls(item["annotation_cls"], 24)
        alt_s = short_cls(item["pred_alt_cls"], 24)
        ax_img.set_title(
            f"#{item['rank']} [{tag}] A={item['anomaly_score']:+.2f} 票:{item['disagree_votes_5']}/5\n原标：{ann_s} | 最高异类：{alt_s}",
            fontsize=6.9,
            pad=5,
            color="#222222",
            linespacing=1.30,
        )

        ys = np.arange(len(m_keys))[::-1]
        p_alt = [item["per_model_alt_prob"][k] for k in m_keys]
        p_ann = [item["per_model_ann_prob"][k] for k in m_keys]
        ax_bar.barh(ys + 0.16, p_alt, height=0.30, color=C_STEEL, label="最高异类概率")
        ax_bar.barh(ys - 0.16, p_ann, height=0.30, color=C_RED, alpha=0.82, label="原标类别概率")
        ax_bar.set_yticks(ys)
        if slot % ncols == 0:
            ax_bar.set_yticklabels(m_names, fontsize=6.8)
        else:
            ax_bar.set_yticklabels([])
        ax_bar.set_xlim(0, 1.04)
        ax_bar.tick_params(axis="x", labelsize=6.5)
        ax_bar.grid(axis="x", linestyle=":", alpha=0.4)
        ax_bar.spines["top"].set_visible(False)
        ax_bar.spines["right"].set_visible(False)

    legend_handles = [
        mpatches.Patch(color=C_STEEL, label="最高异类概率"),
        mpatches.Patch(color=C_RED, alpha=0.82, label="原标类别概率"),
    ]
    fig.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.54, 0.935), ncol=2, frameon=False, fontsize=8.2)
    fig.suptitle("单模型分歧修正样本（#44）与 Top-50 截断边界样本（#49–#53）对比", fontsize=10.5, fontweight="bold", y=0.975)
    save_fig(fig, "fig_disagreement_borderline")


def main() -> int:
    ensure_output_dirs()
    configure_fonts()

    infos = json.loads(INFOS_JSON.read_text(encoding="utf-8"))
    ablation = json.loads((RESULTS_DIR / "ablation_summary.json").read_text(encoding="utf-8"))
    detailed = json.loads((RESULTS_DIR / "noisy_labels_detailed.json").read_text(encoding="utf-8"))
    all_scored = json.loads((RESULTS_DIR / "all_441_scored.json").read_text(encoding="utf-8"))

    make_cover_examples(detailed)
    make_class_distribution(infos)
    make_pipeline_architecture()
    make_anomaly_cliff(all_scored, ablation)
    make_model_agreement_heatmap(ablation, all_scored)
    make_ablation_comparison(ablation)
    make_typical_cases(detailed)
    make_disagreement_borderline(all_scored)

    print("All publication figures generated successfully.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
