"""Reranker backends: BGE CrossEncoder and Qwen3-Reranker CausalLM yes/no scorer."""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
import torch
from sentence_transformers import CrossEncoder
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.config import ModelSpec, Settings, resolve_model_path


class BaseReranker:
    def score(self, query: str, documents: List[str], instruction: Optional[str] = None) -> List[float]:
        raise NotImplementedError

    def unload(self) -> None:
        pass


class CrossEncoderReranker(BaseReranker):
    def __init__(self, spec: ModelSpec, settings: Settings, device: str):
        import os

        path, local_only = resolve_model_path(spec, settings)
        try:
            self.model = CrossEncoder(
                path,
                device=device,
                max_length=512,
                local_files_only=local_only,
            )
        except Exception as exc:
            offline = os.environ.get("HF_HUB_OFFLINE") == "1" or os.environ.get("TRANSFORMERS_OFFLINE") == "1"
            raise RuntimeError(
                f"Failed to load reranker '{spec.local_key}' from '{path}' "
                f"(local_only={local_only}, offline={offline}). "
                f"Expected local directory: {settings.models_dir / spec.local_key}. "
                "Download the weights per README, unset HF_HUB_OFFLINE/TRANSFORMERS_OFFLINE "
                f"for online download, or use --no-rerank / --profile lite. Original error: {exc}"
            ) from exc

    def score(self, query: str, documents: List[str], instruction: Optional[str] = None) -> List[float]:
        if not documents:
            return []
        pairs: List[Tuple[str, str]] = [(query, d) for d in documents]
        raw = self.model.predict(pairs, batch_size=16, show_progress_bar=False)
        arr = np.asarray(raw, dtype=np.float64)
        # Apply sigmoid if logits are outside [0, 1]
        if arr.min() < 0.0 or arr.max() > 1.0:
            arr = 1.0 / (1.0 + np.exp(-arr))
        return [float(x) for x in arr]

    def unload(self) -> None:
        del self.model


class Qwen3Reranker(BaseReranker):
    """Official yes/no log-probability reranker for Qwen/Qwen3-Reranker-*."""

    def __init__(self, spec: ModelSpec, settings: Settings, device: str):
        import os

        self.spec = spec
        self.device = device
        path, local_only = resolve_model_path(spec, settings)
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(path, padding_side="left", local_files_only=local_only)
            dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
            self.model = AutoModelForCausalLM.from_pretrained(
                path,
                dtype=dtype,
                local_files_only=local_only,
            ).to(device).eval()
        except Exception as exc:
            offline = os.environ.get("HF_HUB_OFFLINE") == "1" or os.environ.get("TRANSFORMERS_OFFLINE") == "1"
            raise RuntimeError(
                f"Failed to load reranker '{spec.local_key}' from '{path}' "
                f"(local_only={local_only}, offline={offline}). "
                f"Expected local directory: {settings.models_dir / spec.local_key}. "
                "Download the weights per README, unset HF_HUB_OFFLINE/TRANSFORMERS_OFFLINE "
                f"for online download, or use --no-rerank / --profile lite. Original error: {exc}"
            ) from exc

        self.token_false_id = self.tokenizer.convert_tokens_to_ids("no")
        self.token_true_id = self.tokenizer.convert_tokens_to_ids("yes")
        self.max_length = 2048
        prefix = (
            '<|im_start|>system\n'
            'Judge whether the Document meets the requirements based on the Query and the Instruct provided. '
            'Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n'
        )
        suffix = '<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
        self.prefix_tokens = self.tokenizer.encode(prefix, add_special_tokens=False)
        self.suffix_tokens = self.tokenizer.encode(suffix, add_special_tokens=False)

    @torch.inference_mode()
    def score(
        self,
        query: str,
        documents: List[str],
        instruction: Optional[str] = None,
        batch_size: int = 4,
    ) -> List[float]:
        if not documents:
            return []
        inst = instruction or self.spec.query_instruction or (
            "Given a search query, retrieve relevant passages that answer the query."
        )
        pairs = [f"<Instruct>: {inst}\n<Query>: {query}\n<Document>: {d[:1800]}" for d in documents]
        body_max = self.max_length - len(self.prefix_tokens) - len(self.suffix_tokens)
        scores: List[float] = []

        for i in range(0, len(pairs), batch_size):
            batch_txt = pairs[i : i + batch_size]
            enc = self.tokenizer(
                batch_txt,
                padding=False,
                truncation=True,
                return_attention_mask=False,
                max_length=body_max,
            )
            enc["input_ids"] = [self.prefix_tokens + ids + self.suffix_tokens for ids in enc["input_ids"]]
            padded = self.tokenizer.pad(enc, padding=True, return_tensors="pt")
            padded = {k: v.to(self.device) for k, v in padded.items()}
            logits = self.model(**padded).logits[:, -1, :]
            true_v = logits[:, self.token_true_id]
            false_v = logits[:, self.token_false_id]
            pair_logits = torch.stack([false_v, true_v], dim=1).float()
            probs = torch.softmax(pair_logits, dim=1)[:, 1]
            scores.extend([float(x) for x in probs.cpu().tolist()])

        return scores

    def unload(self) -> None:
        del self.model
        del self.tokenizer


def build_reranker(spec: ModelSpec, settings: Settings, device: str) -> BaseReranker:
    if spec.backend == "qwen3_reranker":
        return Qwen3Reranker(spec, settings, device=device)
    return CrossEncoderReranker(spec, settings, device=device)
