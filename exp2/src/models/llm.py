"""Unified LLM/VLM backends: local Qwen3.5 (text+image) & OpenAI-compatible SDK client."""

from __future__ import annotations

import base64
import json
import math
import mimetypes
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from openai import OpenAI

from src.config import ModelSpec, Settings, resolve_model_path


def _no_dup_pairs_hook(pairs: List[Tuple[str, Any]]) -> dict:
    obj: dict = {}
    for k, v in pairs:
        if k in obj:
            raise ValueError(f"Duplicate JSON key: {k!r}")
        obj[k] = v
    return obj


def _loads_strict_json_object(raw: str) -> Tuple[Optional[dict], Optional[str]]:
    """Parse a plain or fenced JSON object with unique keys."""
    s = (raw or "").strip()
    if not s:
        return None, None
    fence = re.fullmatch(r"```(?:json)?\s*\n?(.*?)\n?\s*```", s, flags=re.IGNORECASE | re.DOTALL)
    candidate = fence.group(1).strip() if fence else s
    if not (candidate.startswith("{") and candidate.endswith("}")):
        return None, None
    def _reject_constant(val: str) -> Any:
        raise ValueError(f"Invalid JSON numeric constant: {val}")

    try:
        obj = json.loads(
            candidate,
            object_pairs_hook=_no_dup_pairs_hook,
            parse_constant=_reject_constant,
        )
    except ValueError as exc:
        return None, str(exc)
    except Exception:
        return None, None
    if not isinstance(obj, dict):
        return None, "Expected a JSON object"
    return obj, None


def parse_json_object(raw: str) -> Optional[dict]:
    """Return a valid JSON object or None."""
    obj, err = _loads_strict_json_object(raw)
    if err is not None:
        return None
    return obj


def _encode_image_data_uri(image_path: Path) -> str:
    mime, _ = mimetypes.guess_type(str(image_path))
    mime = mime or "image/jpeg"
    b64 = base64.b64encode(Path(image_path).read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


class BaseMultimodalLLM:
    def generate_text(
        self,
        prompt: str,
        system: Optional[str] = None,
        max_new_tokens: int = 512,
        enable_thinking: bool = False,
    ) -> str:
        raise NotImplementedError

    def generate_with_image(
        self,
        image_path: Path,
        prompt: str,
        system: Optional[str] = None,
        max_new_tokens: int = 256,
        enable_thinking: bool = False,
    ) -> str:
        raise NotImplementedError

    def classify_paper(
        self,
        title: str,
        abstract: str,
        excerpt: str,
        topics: List[str],
    ) -> Dict[str, Any]:
        topic_str = ", ".join(topics)
        system = (
            "You are an expert academic librarian. Classify the research paper into EXACTLY ONE "
            "topic from the user-provided candidate list. Output strictly valid JSON with keys: "
            '{"topic": "<exact topic from list>", "confidence": <0.0-1.0>, "reason": "<brief 1-sentence reason>"}.'
        )
        prompt = (
            f"Candidate topics: [{topic_str}]\n\n"
            f"Paper Title: {title}\n\n"
            f"Abstract: {abstract[:1400]}\n\n"
            f"Opening Excerpt: {excerpt[:1000]}\n\n"
            "Select the single best-matching topic from the candidate list above."
        )
        raw = self.generate_text(prompt, system=system, max_new_tokens=160, enable_thinking=False)
        parsed, parse_err = _loads_strict_json_object(raw)
        if parse_err is not None:
            return {
                "ok": False,
                "topic": None,
                "confidence": 0.0,
                "reason": "",
                "error": f"Invalid structured output: {parse_err}",
                "raw": raw,
            }
        if parsed is not None:
            # Read the label from the topic field, keeping the explanation separate.
            cand_raw = parsed.get("topic")
            if isinstance(cand_raw, str):
                cand = cand_raw.strip()
                for t in topics:
                    if cand.lower() == t.lower():
                        raw_conf = parsed.get("confidence", 0.8)
                        if isinstance(raw_conf, bool):
                            return {
                                "ok": False,
                                "topic": None,
                                "confidence": 0.0,
                                "reason": str(parsed.get("reason", "")).strip(),
                                "error": f"Invalid confidence value: {raw_conf!r}",
                                "raw": raw,
                            }
                        try:
                            conf = float(raw_conf)
                        except (TypeError, ValueError):
                            return {
                                "ok": False,
                                "topic": None,
                                "confidence": 0.0,
                                "reason": str(parsed.get("reason", "")).strip(),
                                "error": f"Invalid confidence value: {raw_conf!r}",
                                "raw": raw,
                            }
                        if not math.isfinite(conf) or conf < 0.0 or conf > 1.0:
                            return {
                                "ok": False,
                                "topic": None,
                                "confidence": 0.0,
                                "reason": str(parsed.get("reason", "")).strip(),
                                "error": f"Out-of-range or non-finite confidence: {raw_conf!r}",
                                "raw": raw,
                            }
                        return {
                            "ok": True,
                            "topic": t,
                            "confidence": conf,
                            "reason": str(parsed.get("reason", "")).strip(),
                            "error": None,
                            "raw": raw,
                        }
            return {
                "ok": False,
                "topic": None,
                "confidence": 0.0,
                "reason": str(parsed.get("reason", "")).strip(),
                "error": f"Invalid or null topic in structured output: {cand_raw!r}",
                "raw": raw,
            }
        # Plain text must match a complete candidate label.
        cleaned_reply = raw.strip().strip('"\'` .。:：').strip()
        for t in topics:
            if cleaned_reply.lower() == t.lower():
                return {
                    "ok": True,
                    "topic": t,
                    "confidence": 0.5,
                    "reason": "exact plain-text topic match",
                    "error": None,
                    "raw": raw,
                }
        return {
            "ok": False,
            "topic": None,
            "confidence": 0.0,
            "reason": "",
            "error": "Unable to parse valid topic from model output",
            "raw": raw,
        }

    def caption_image(self, image_path: Path) -> str:
        prompt = (
            "用简洁准确的中文和英文描述这张图片中的主要物体、场景、动作以及任何可见文字。"
            "格式：\n中文：<1-2句描述>\nEnglish: <1-2 sentence description>\nOCR: <visible text or none>"
        )
        return self.generate_with_image(image_path, prompt, max_new_tokens=160, enable_thinking=False)

    def unload(self) -> None:
        pass


class Qwen35LocalLLM(BaseMultimodalLLM):
    def __init__(self, spec: ModelSpec, settings: Settings, device: str):
        from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

        import os

        path, local_only = resolve_model_path(spec, settings)
        self.device = device
        try:
            self.processor = AutoProcessor.from_pretrained(
                path,
                local_files_only=local_only,
                size={"shortest_edge": 4 * 32 * 32, "longest_edge": 256 * 32 * 32},
            )
            self.processor.tokenizer.padding_side = "left"
            dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
            self.model = Qwen3_5ForConditionalGeneration.from_pretrained(
                path,
                dtype=dtype,
                attn_implementation="sdpa",
                device_map={"": device},
                local_files_only=local_only,
            ).eval()
        except Exception as exc:
            offline = os.environ.get("HF_HUB_OFFLINE") == "1" or os.environ.get("TRANSFORMERS_OFFLINE") == "1"
            raise RuntimeError(
                f"Failed to load LLM/VLM '{spec.local_key}' from '{path}' "
                f"(local_only={local_only}, offline={offline}). "
                f"Expected local directory: {settings.models_dir / spec.local_key}. "
                "Please download the weights per README, unset HF_HUB_OFFLINE/TRANSFORMERS_OFFLINE "
                "for online download, or switch to --profile lite (no local LLM required). "
                f"Original error: {exc}"
            ) from exc

    @torch.inference_mode()
    def _run_messages(
        self,
        messages: List[dict],
        max_new_tokens: int = 512,
        enable_thinking: bool = False,
    ) -> str:
        inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
            return_dict=True,
            return_tensors="pt",
        ).to(self.model.device)
        out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        gen_ids = out[:, inputs["input_ids"].shape[1] :]
        return self.processor.batch_decode(gen_ids, skip_special_tokens=True)[0].strip()

    def generate_text(
        self,
        prompt: str,
        system: Optional[str] = None,
        max_new_tokens: int = 512,
        enable_thinking: bool = False,
    ) -> str:
        msgs: List[dict] = []
        if system:
            msgs.append({"role": "system", "content": [{"type": "text", "text": system}]})
        msgs.append({"role": "user", "content": [{"type": "text", "text": prompt}]})
        return self._run_messages(msgs, max_new_tokens=max_new_tokens, enable_thinking=enable_thinking)

    def generate_with_image(
        self,
        image_path: Path,
        prompt: str,
        system: Optional[str] = None,
        max_new_tokens: int = 256,
        enable_thinking: bool = False,
    ) -> str:
        msgs: List[dict] = []
        if system:
            msgs.append({"role": "system", "content": [{"type": "text", "text": system}]})
        msgs.append(
            {
                "role": "user",
                "content": [
                    {"type": "image", "path": str(Path(image_path).resolve())},
                    {"type": "text", "text": prompt},
                ],
            }
        )
        return self._run_messages(msgs, max_new_tokens=max_new_tokens, enable_thinking=enable_thinking)

    def unload(self) -> None:
        del self.model
        del self.processor


class OpenAICompatLLM(BaseMultimodalLLM):
    """Client for OpenAI-compatible endpoints."""

    def __init__(self, settings: Settings):
        if not settings.llm_api_key:
            raise RuntimeError(
                "LLM_API_KEY is not set. Configure .env (copy from .env.example) for --profile api, "
                "or use a local GPU profile (--profile pro|mid|lite)."
            )
        self.llm_model = settings.llm_model
        self.llm_client = OpenAI(
            api_key=settings.llm_api_key,
            base_url=settings.llm_base_url,
            timeout=90.0,
        )
        vlm_key = settings.vlm_api_key or settings.llm_api_key
        vlm_url = settings.vlm_base_url or settings.llm_base_url
        self.vlm_model = settings.vlm_model or settings.llm_model
        self.vlm_client = OpenAI(api_key=vlm_key, base_url=vlm_url, timeout=90.0)

    def generate_text(
        self,
        prompt: str,
        system: Optional[str] = None,
        max_new_tokens: int = 512,
        enable_thinking: bool = False,
    ) -> str:
        msgs = []
        if system:
            msgs.append({"role": "system", "content": system})
        msgs.append({"role": "user", "content": prompt})
        resp = self.llm_client.chat.completions.create(
            model=self.llm_model,
            messages=msgs,
            temperature=0.0,
            max_tokens=max_new_tokens,
        )
        return (resp.choices[0].message.content or "").strip()

    def generate_with_image(
        self,
        image_path: Path,
        prompt: str,
        system: Optional[str] = None,
        max_new_tokens: int = 256,
        enable_thinking: bool = False,
    ) -> str:
        data_uri = _encode_image_data_uri(Path(image_path))
        msgs = []
        if system:
            msgs.append({"role": "system", "content": system})
        msgs.append(
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": data_uri}},
                    {"type": "text", "text": prompt},
                ],
            }
        )
        resp = self.vlm_client.chat.completions.create(
            model=self.vlm_model,
            messages=msgs,
            temperature=0.0,
            max_tokens=max_new_tokens,
        )
        return (resp.choices[0].message.content or "").strip()


def build_llm(spec: ModelSpec, settings: Settings, device: str) -> BaseMultimodalLLM:
    if spec.backend == "openai_api":
        return OpenAICompatLLM(settings)
    return Qwen35LocalLLM(spec, settings, device=device)
