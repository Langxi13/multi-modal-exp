"""Configuration, Pydantic settings, and 4-profile model definitions."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def _default_home() -> Path:
    env_home = os.environ.get("EXP2_HOME")
    if env_home:
        return Path(env_home).resolve()
    return Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    exp2_home: Path = _default_home()
    exp2_profile: str = "pro"
    exp2_vram_budget_gb: float = 18.0
    exp2_device: Optional[str] = None

    # OpenAI-compatible LLM / VLM / Embedding API settings
    llm_api_key: Optional[str] = None
    llm_base_url: Optional[str] = "https://api.deepseek.com/v1"
    llm_model: str = "deepseek-chat"

    vlm_api_key: Optional[str] = None
    vlm_base_url: Optional[str] = None
    vlm_model: Optional[str] = None

    embed_api_key: Optional[str] = None
    embed_base_url: Optional[str] = None
    embed_model: str = "text-embedding-3-small"

    # Chunking defaults
    chunk_size: int = 1000
    chunk_overlap: int = 180

    @field_validator("exp2_home")
    @classmethod
    def _canonical_home(cls, path: Path) -> Path:
        # All aliases of a database must share the same manifest key and operation lock.
        return path.resolve()

    @property
    def data_dir(self) -> Path:
        return self.exp2_home / "data"

    @property
    def models_dir(self) -> Path:
        return self.exp2_home / "models"

    @property
    def storage_dir(self) -> Path:
        return self.exp2_home / "storage"

    @property
    def chroma_dir(self) -> Path:
        return self.storage_dir / "chroma"

    @property
    def bm25_dir(self) -> Path:
        return self.storage_dir / "bm25"

    @property
    def manifests_dir(self) -> Path:
        return self.storage_dir / "manifests"

    @property
    def journals_dir(self) -> Path:
        return self.storage_dir / "journals"

    @property
    def caption_cache_path(self) -> Path:
        return self.storage_dir / "image_captions.json"

    @property
    def outputs_dir(self) -> Path:
        return self.exp2_home / "outputs"

    def ensure_dirs(self) -> None:
        for d in (
            self.storage_dir,
            self.chroma_dir,
            self.bm25_dir,
            self.manifests_dir,
            self.journals_dir,
            self.outputs_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class ModelSpec:
    local_key: str
    hf_repo: str
    backend: str
    est_vram_gb: float
    query_instruction: Optional[str] = None
    extra: Dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class ProfileConfig:
    name: str
    description: str
    embedder: ModelSpec
    reranker: Optional[ModelSpec]
    vision: ModelSpec
    llm: Optional[ModelSpec]
    use_bm25: bool = True
    use_caption_hybrid: bool = False
    classify_mode: str = "embedding"  # embedding | reranker | llm


MODEL_REGISTRY: Dict[str, ModelSpec] = {
    # Text embedders
    "all-MiniLM-L6-v2": ModelSpec(
        local_key="all-MiniLM-L6-v2",
        hf_repo="sentence-transformers/all-MiniLM-L6-v2",
        backend="sentence_transformers",
        est_vram_gb=0.5,
    ),
    "paraphrase-multilingual-MiniLM-L12-v2": ModelSpec(
        local_key="paraphrase-multilingual-MiniLM-L12-v2",
        hf_repo="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        backend="sentence_transformers",
        est_vram_gb=1.0,
    ),
    "bge-m3": ModelSpec(
        local_key="bge-m3",
        hf_repo="BAAI/bge-m3",
        backend="sentence_transformers",
        est_vram_gb=2.5,
    ),
    "qwen3-embedding-4b": ModelSpec(
        local_key="qwen3-embedding-4b",
        hf_repo="Qwen/Qwen3-Embedding-4B",
        backend="sentence_transformers_qwen3",
        est_vram_gb=8.5,
        query_instruction=(
            "Given a user search query (which may be in Chinese or English), "
            "retrieve relevant academic paper passages that answer or match the query"
        ),
    ),
    "api-embed": ModelSpec(
        local_key="api-embed",
        hf_repo="api",
        backend="openai_api",
        est_vram_gb=0.0,
    ),
    # Rerankers
    "bge-reranker-v2-m3": ModelSpec(
        local_key="bge-reranker-v2-m3",
        hf_repo="BAAI/bge-reranker-v2-m3",
        backend="cross_encoder",
        est_vram_gb=2.5,
    ),
    "qwen3-reranker-4b": ModelSpec(
        local_key="qwen3-reranker-4b",
        hf_repo="Qwen/Qwen3-Reranker-4B",
        backend="qwen3_reranker",
        est_vram_gb=8.5,
        query_instruction=(
            "Given a search query (in Chinese or English), judge whether the academic "
            "paper passage is directly relevant and helpful to answer the query."
        ),
    ),
    # Vision-Language dual encoders
    "clip-vit-base-patch32": ModelSpec(
        local_key="clip-vit-base-patch32",
        hf_repo="openai/clip-vit-base-patch32",
        backend="transformers_clip",
        est_vram_gb=0.8,
    ),
    "siglip2-so400m-14-378": ModelSpec(
        local_key="siglip2-so400m-14-378",
        hf_repo="timm/ViT-SO400M-14-SigLIP2-378",
        backend="open_clip_siglip2",
        est_vram_gb=3.5,
    ),
    "siglip2-so400m-16-384": ModelSpec(
        local_key="siglip2-so400m-16-384",
        hf_repo="timm/ViT-SO400M-16-SigLIP2-384",
        backend="open_clip_siglip2",
        est_vram_gb=3.5,
    ),
    # Unified LLM / VLM generators
    "qwen3.5-0.8b": ModelSpec(
        local_key="qwen3.5-0.8b",
        hf_repo="Qwen/Qwen3.5-0.8B",
        backend="qwen3_5",
        est_vram_gb=2.5,
    ),
    "qwen3.5-4b": ModelSpec(
        local_key="qwen3.5-4b",
        hf_repo="Qwen/Qwen3.5-4B",
        backend="qwen3_5",
        est_vram_gb=9.5,
    ),
    "qwen3.5-9b": ModelSpec(
        local_key="qwen3.5-9b",
        hf_repo="Qwen/Qwen3.5-9B",
        backend="qwen3_5",
        est_vram_gb=19.0,
    ),
    "api-llm": ModelSpec(
        local_key="api-llm",
        hf_repo="api",
        backend="openai_api",
        est_vram_gb=0.0,
    ),
}


PROFILES: Dict[str, ProfileConfig] = {
    "lite": ProfileConfig(
        name="lite",
        description="Lightweight baseline (all-MiniLM-L6-v2 + CLIP ViT-B/32, CPU/8GB-friendly)",
        embedder=MODEL_REGISTRY["all-MiniLM-L6-v2"],
        reranker=None,
        vision=MODEL_REGISTRY["clip-vit-base-patch32"],
        llm=None,
        use_bm25=False,
        use_caption_hybrid=False,
        classify_mode="embedding",
    ),
    "mid": ProfileConfig(
        name="mid",
        description="Multilingual hybrid (bge-m3 + BM25 + bge-reranker-v2-m3 + SigLIP2 + Qwen3.5-4B)",
        embedder=MODEL_REGISTRY["bge-m3"],
        reranker=MODEL_REGISTRY["bge-reranker-v2-m3"],
        vision=MODEL_REGISTRY["siglip2-so400m-14-378"],
        llm=MODEL_REGISTRY["qwen3.5-4b"],
        use_bm25=True,
        use_caption_hybrid=False,
        classify_mode="reranker",
    ),
    "pro": ProfileConfig(
        name="pro",
        description="Flagship local GPU (Qwen3-Emb-4B + BM25 + Qwen3-Reranker-4B + SigLIP2 + Qwen3.5-9B)",
        embedder=MODEL_REGISTRY["qwen3-embedding-4b"],
        reranker=MODEL_REGISTRY["qwen3-reranker-4b"],
        vision=MODEL_REGISTRY["siglip2-so400m-14-378"],
        llm=MODEL_REGISTRY["qwen3.5-9b"],
        use_bm25=True,
        use_caption_hybrid=True,
        classify_mode="llm",
    ),
    "api": ProfileConfig(
        name="api",
        description="OpenAI-compatible API mode (OpenAI / DeepSeek / DashScope / OpenRouter / Ollama / vLLM)",
        embedder=MODEL_REGISTRY["api-embed"],
        reranker=None,
        vision=MODEL_REGISTRY["siglip2-so400m-14-378"],
        llm=MODEL_REGISTRY["api-llm"],
        use_bm25=True,
        use_caption_hybrid=True,
        classify_mode="llm",
    ),
}


def resolve_model_path(spec: ModelSpec, settings: Settings) -> tuple[str, bool]:
    """Return (path_or_repo_id, local_files_only)."""
    if spec.backend == "openai_api":
        return spec.hf_repo, False
    local_dir = settings.models_dir / spec.local_key
    if local_dir.exists() and any(local_dir.iterdir()):
        return str(local_dir.resolve()), True
    return spec.hf_repo, False


def get_profile(profile_name: Optional[str], settings: Settings) -> ProfileConfig:
    key = (profile_name or settings.exp2_profile or "pro").strip().lower()
    if key not in PROFILES:
        raise ValueError(f"Unknown profile '{key}'. Available: {', '.join(PROFILES)}")
    return PROFILES[key]


def get_device(settings: Settings) -> str:
    if settings.exp2_device:
        return settings.exp2_device
    import torch

    if torch.cuda.is_available():
        return "cuda:0"
    return "cpu"
