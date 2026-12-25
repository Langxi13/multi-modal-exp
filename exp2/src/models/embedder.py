"""Text embedding backends: SentenceTransformers (incl. Qwen3-Embedding) & OpenAI-compatible API."""

from __future__ import annotations

from typing import List

import numpy as np
import torch
from openai import OpenAI
from sentence_transformers import SentenceTransformer

from src.config import ModelSpec, Settings, resolve_model_path
from src.similarity import unit_vectors


class BaseEmbedder:
    """Return FP32 unit vectors for nonempty batches, including direct classification calls."""

    def encode_documents(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        raise NotImplementedError

    def encode_queries(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        raise NotImplementedError

    def unload(self) -> None:
        pass


class SentenceTransformerEmbedder(BaseEmbedder):
    def __init__(self, spec: ModelSpec, settings: Settings, device: str):
        self.spec = spec
        self.device = device
        import os

        path, local_only = resolve_model_path(spec, settings)
        model_kwargs = {}
        if device.startswith("cuda") and spec.backend == "sentence_transformers_qwen3":
            model_kwargs["dtype"] = torch.bfloat16
        try:
            self.model = SentenceTransformer(
                path,
                device=device,
                model_kwargs=model_kwargs if model_kwargs else None,
                local_files_only=local_only,
            )
        except Exception as exc:
            offline = os.environ.get("HF_HUB_OFFLINE") == "1" or os.environ.get("TRANSFORMERS_OFFLINE") == "1"
            raise RuntimeError(
                f"Failed to load text embedder '{spec.local_key}' from '{path}' "
                f"(local_only={local_only}, offline={offline}). "
                f"Expected local directory: {settings.models_dir / spec.local_key}. "
                "Download the weights per README, unset HF_HUB_OFFLINE/TRANSFORMERS_OFFLINE "
                f"for online download, or try --profile lite. Original error: {exc}"
            ) from exc
        # Keep sequence length balanced for academic chunks
        if spec.backend == "sentence_transformers_qwen3":
            self.model.max_seq_length = 1024
        elif "bge-m3" in spec.local_key:
            self.model.max_seq_length = 1024

    def _format_query(self, q: str) -> str:
        if self.spec.query_instruction:
            return f"Instruct: {self.spec.query_instruction}\nQuery:{q}"
        return q

    def encode_documents(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        if not texts:
            return np.zeros((0, 1), dtype=np.float32)
        bs = 8 if self.spec.backend == "sentence_transformers_qwen3" else batch_size
        emb = self.model.encode(
            texts,
            batch_size=bs,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return unit_vectors(emb)

    def encode_queries(self, texts: List[str], batch_size: int = 16) -> np.ndarray:
        if not texts:
            return np.zeros((0, 1), dtype=np.float32)
        formatted = [self._format_query(t) for t in texts]
        bs = 8 if self.spec.backend == "sentence_transformers_qwen3" else batch_size
        emb = self.model.encode(
            formatted,
            batch_size=bs,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return unit_vectors(emb)

    def unload(self) -> None:
        del self.model


class OpenAIEmbedder(BaseEmbedder):
    def __init__(self, settings: Settings):
        api_key = settings.embed_api_key or settings.llm_api_key
        base_url = settings.embed_base_url or settings.llm_base_url
        if not api_key:
            raise RuntimeError(
                "EMBED_API_KEY (or LLM_API_KEY) is not set. Configure .env for api profile "
                "or switch to --profile pro|mid|lite."
            )
        self.model_name = settings.embed_model
        self.client = OpenAI(api_key=api_key, base_url=base_url, timeout=60.0)

    def _embed(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        if not texts:
            return np.zeros((0, 1), dtype=np.float32)
        vecs = []
        for i in range(0, len(texts), batch_size):
            batch = [t if t.strip() else " " for t in texts[i : i + batch_size]]
            resp = self.client.embeddings.create(model=self.model_name, input=batch)
            for item in sorted(resp.data, key=lambda d: d.index):
                vecs.append(item.embedding)
        return unit_vectors(np.asarray(vecs, dtype=np.float32))

    def encode_documents(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        return self._embed(texts, batch_size=batch_size)

    def encode_queries(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        return self._embed(texts, batch_size=batch_size)


def build_embedder(spec: ModelSpec, settings: Settings, device: str) -> BaseEmbedder:
    if spec.backend == "openai_api":
        return OpenAIEmbedder(settings)
    return SentenceTransformerEmbedder(spec, settings, device=device)
