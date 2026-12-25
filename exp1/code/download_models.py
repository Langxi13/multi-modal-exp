"""Download pretrained multimodal models from ModelScope into local models/ directory."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from modelscope import snapshot_download

from config import MODELS, MODELS_DIR, ensure_output_dirs


def dir_size_gb(path: Path) -> float:
    total = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return total / (1024 ** 3)


def has_weight_file(path: Path) -> bool:
    for ext in ("*.safetensors", "*.bin", "*.pt"):
        for p in path.glob(ext):
            if p.is_file() and p.stat().st_size > 10 * 1024 * 1024:
                return True
    return False


def download_one(cfg: dict) -> None:
    key = cfg["key"]
    repo_id = cfg["repo_id"]
    local_dir = MODELS_DIR / key
    local_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n=== [{key}] {repo_id} -> {local_dir} ===", flush=True)
    t0 = time.time()
    snapshot_download(
        model_id=repo_id,
        local_dir=str(local_dir),
        ignore_file_pattern=cfg.get("ignore", []),
    )
    elapsed = time.time() - t0

    if not has_weight_file(local_dir):
        raise RuntimeError(f"No valid weight file (>10MB) found in {local_dir}")

    print(f"Done [{key}] in {elapsed:.1f}s | total size: {dir_size_gb(local_dir):.2f} GB", flush=True)
    for p in sorted(local_dir.iterdir()):
        if p.is_file():
            sz = p.stat().st_size / (1024 ** 2)
            print(f"  {p.name:48s} {sz:8.1f} MB", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="*", default=None, help="Optional subset of model keys to download.")
    args = parser.parse_args()

    ensure_output_dirs()
    selected = MODELS if not args.models else [m for m in MODELS if m["key"] in set(args.models)]
    if not selected:
        print("No matching models found.", file=sys.stderr)
        return 1

    for cfg in selected:
        download_one(cfg)

    print("\nAll requested models downloaded and verified.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
