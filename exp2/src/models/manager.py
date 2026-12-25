"""Manage model lifetimes within a single GPU memory budget."""

from __future__ import annotations

import gc
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional

import torch


@dataclass
class _LoadedEntry:
    key: str
    signature: str
    est_vram_gb: float
    obj: Any
    last_used: int


class ModelManager:
    """Caches loaded models and evicts LRU entries whenever estimated VRAM exceeds budget."""

    def __init__(self, vram_budget_gb: float = 18.0, device: str = "cuda:0"):
        self.vram_budget_gb = float(vram_budget_gb)
        self.device = device
        self._entries: Dict[str, _LoadedEntry] = {}
        self._tick = 0

    @property
    def est_used_gb(self) -> float:
        return sum(e.est_vram_gb for e in self._entries.values())

    def _free_gpu(self) -> None:
        gc.collect()
        if self.device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()

    def evict(self, slot: str) -> None:
        entry = self._entries.pop(slot, None)
        if entry is not None:
            if hasattr(entry.obj, "unload"):
                try:
                    entry.obj.unload()
                except Exception:
                    pass
            del entry
            self._free_gpu()

    def evict_all(self) -> None:
        for slot in list(self._entries.keys()):
            self.evict(slot)

    def get(
        self,
        slot: str,
        signature: str,
        est_vram_gb: float,
        loader: Callable[[], Any],
    ) -> Any:
        self._tick += 1
        existing = self._entries.get(slot)
        if existing is not None and existing.signature == signature:
            existing.last_used = self._tick
            return existing.obj

        # Evict same slot if replacing with another model
        if existing is not None:
            self.evict(slot)

        # Ensure VRAM budget fits before loading new GPU model
        if self.device.startswith("cuda") and est_vram_gb > 0:
            while self._entries and (self.est_used_gb + est_vram_gb > self.vram_budget_gb):
                lru_slot = min(self._entries.keys(), key=lambda s: self._entries[s].last_used)
                self.evict(lru_slot)

        obj = loader()
        self._entries[slot] = _LoadedEntry(
            key=slot,
            signature=signature,
            est_vram_gb=est_vram_gb,
            obj=obj,
            last_used=self._tick,
        )
        return obj

    def loaded_summary(self) -> Dict[str, Optional[str]]:
        return {slot: f"{e.signature} (~{e.est_vram_gb:.1f}GB)" for slot, e in self._entries.items()}
