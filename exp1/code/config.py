"""Configuration for Experiment 1: High-Accuracy Multimodal Ensemble Noisy Label Detection."""

from __future__ import annotations

import os
from pathlib import Path

# Base paths (overridable via EXP1_ROOT environment variable)
CODE_DIR = Path(__file__).resolve().parent
EXP1_ROOT = Path(os.environ.get("EXP1_ROOT", str(CODE_DIR.parent))).resolve()

DATA_DIR = EXP1_ROOT / "data"
IMAGE_DIR = DATA_DIR / "Experiment1_Image"
INFOS_JSON = DATA_DIR / "experiment_1_infos.json"
MODELS_DIR = EXP1_ROOT / "models"
OUTPUTS_DIR = EXP1_ROOT / "outputs"
MODEL_OUTPUTS_DIR = OUTPUTS_DIR / "model_outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
RESULTS_DIR = OUTPUTS_DIR / "results"
LOGS_DIR = EXP1_ROOT / "logs"

# Task configuration
NUM_NOISY_TARGET = 50
EPS = 1e-7

# 6-model high-accuracy multimodal suite
# - 5 diverse SOTA models form the primary ensemble (in_ensemble=True)
# - OpenAI CLIP ViT-L/14@336px serves as the README baseline (and 6-model ablation)
MODELS = [
    {
        "key": "siglip2_giant_384",
        "repo_id": "google/siglip2-giant-opt-patch16-384",
        "backend": "transformers_siglip",
        "in_ensemble": True,
        "prior_in1k_zs": 85.5,
        "short_name": "SigLIP2-G/16",
        "desc": "SigLIP 2 Giant-opt/16 (384px, WebLI)",
        "family": "SigLIP 2 (Sigmoid Loss)",
        "arch": "ViT-Giant/16 @ 384px",
        "data": "WebLI (Multilingual)",
        "ignore": ["*.h5", "*.ot", "*.msgpack"],
        "batch_size": 16,
    },
    {
        "key": "dfn5b_vit_h_378",
        "repo_id": "apple/DFN5B-CLIP-ViT-H-14-378",
        "backend": "transformers_clip",
        "in_ensemble": True,
        "prior_in1k_zs": 84.4,
        "short_name": "DFN5B-H/14",
        "desc": "DFN5B-CLIP ViT-H/14 (378px, DFN-5B)",
        "family": "DFN-CLIP (Filtered Data)",
        "arch": "ViT-H/14 @ 378px",
        "data": "DFN-5B",
        "ignore": ["open_clip_pytorch_model.bin", "*.h5", "*.ot", "*.msgpack"],
        "batch_size": 16,
    },
    {
        "key": "siglip2_so400m_384",
        "repo_id": "google/siglip2-so400m-patch14-384",
        "backend": "transformers_siglip",
        "in_ensemble": True,
        "prior_in1k_zs": 84.1,
        "short_name": "SigLIP2-SO400M",
        "desc": "SigLIP 2 SO400M/14 (384px, WebLI)",
        "family": "SigLIP 2 (Sigmoid Loss)",
        "arch": "ViT-SO400M/14 @ 384px",
        "data": "WebLI (Multilingual)",
        "ignore": ["*.h5", "*.ot", "*.msgpack"],
        "batch_size": 16,
    },
    {
        "key": "metaclip_vit_h_224",
        "repo_id": "facebook/metaclip-h14-fullcc2.5b",
        "backend": "transformers_clip",
        "in_ensemble": True,
        "prior_in1k_zs": 80.5,
        "short_name": "MetaCLIP-H/14",
        "desc": "MetaCLIP ViT-H/14 (224px, CC-2.5B)",
        "family": "MetaCLIP (Balanced Metadata)",
        "arch": "ViT-H/14 @ 224px",
        "data": "CommonCrawl-2.5B",
        "ignore": ["*.bin", "*.h5", "*.ot", "*.msgpack"],
        "batch_size": 32,
    },
    {
        "key": "openclip_convnext_xxl",
        "repo_id": "laion/CLIP-convnext_xxlarge-laion2B-s34B-b82K-augreg-soup",
        "backend": "open_clip_local",
        "in_ensemble": True,
        "prior_in1k_zs": 79.5,
        "short_name": "ConvNeXt-XXL",
        "desc": "OpenCLIP ConvNeXt-XXL (256px, LAION-2B)",
        "family": "OpenCLIP (Pure CNN)",
        "arch": "ConvNeXt-XXL @ 256px",
        "data": "LAION-2B",
        "ignore": ["*.h5", "*.ot", "*.msgpack"],
        "batch_size": 24,
    },
    {
        "key": "openai_clip_vit_l_336",
        "repo_id": "openai-mirror/clip-vit-large-patch14-336",
        "backend": "transformers_clip",
        "in_ensemble": False,
        "prior_in1k_zs": 76.6,
        "short_name": "CLIP-L/14-336",
        "desc": "OpenAI CLIP ViT-L/14 (336px, WIT-400M)",
        "family": "OpenAI CLIP (Baseline)",
        "arch": "ViT-L/14 @ 336px",
        "data": "WIT-400M",
        "ignore": ["tf_model.h5", "*.ot", "*.msgpack"],
        "batch_size": 32,
    },
]

MODEL_MAP = {m["key"]: m for m in MODELS}
ENSEMBLE_5_KEYS = [m["key"] for m in MODELS if m["in_ensemble"]]
ALL_6_KEYS = [m["key"] for m in MODELS]


def get_single_template():
    """Single prompt baseline template."""
    return [lambda c: f"a photo of a {c}."]


def get_imagenet_80_templates():
    """Load the standard 80 ImageNet prompt templates from open_clip."""
    from open_clip.zero_shot_metadata import OPENAI_IMAGENET_TEMPLATES

    return list(OPENAI_IMAGENET_TEMPLATES)


def ensure_output_dirs() -> None:
    """Create required output directories if they do not exist."""
    for d in (MODELS_DIR, OUTPUTS_DIR, MODEL_OUTPUTS_DIR, FIGURES_DIR, RESULTS_DIR, LOGS_DIR):
        d.mkdir(parents=True, exist_ok=True)
