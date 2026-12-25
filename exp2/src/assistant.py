"""Paper classification, multimodal search and question answering."""

from __future__ import annotations

from functools import wraps
from contextlib import contextmanager
import hashlib
import io
import json
import math
import os
import re
import shutil
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.config import (
    MODEL_REGISTRY,
    ProfileConfig,
    Settings,
    get_device,
    get_profile,
)
from src.models.embedder import BaseEmbedder, build_embedder
from src.models.llm import BaseMultimodalLLM, build_llm
from src.models.manager import ModelManager
from src.models.reranker import BaseReranker, build_reranker
from src.models.vision_encoder import BaseVisionEncoder, build_vision_encoder
from src.pdf_parser import ParsedPaper, parse_pdf
from src.similarity import minmax
from src.vector_store import (
    EXACT_GALLERY_LIMIT, PAPER_CANDIDATES, VectorStore, _interprocess_lock, paper_digest, reciprocal_rank_fusion,
)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def _local_session(func):
    """Keep local queries on a live client while another UI request refreshes its handles."""
    @wraps(func)
    def guarded(self, *args, **kwargs):
        with self.store.session_lock:
            return func(self, *args, **kwargs)
    return guarded


def _serialized_write(func):
    """Keep a complete scan, file transaction or recovery exclusive across UI/CLI writers."""
    @wraps(func)
    def guarded(self, *args, **kwargs):
        with self.store.session_lock, _interprocess_lock(self.settings.storage_dir / "operations.lock"):
            self.store.refresh()
            if func.__name__ in {"add_paper", "organize_papers", "index_papers"}:
                pending = self._list_pending_journals()
                if pending:
                    raise RuntimeError(
                        f"Unresolved paper operations {pending}. Inspect the journals and run "
                        f"python main.py recover -p {self.profile.name} before continuing."
                    )
            return func(self, *args, **kwargs)
    return guarded


def _pdf_files(root: Path, recursive: bool) -> List[Path]:
    paths = root.rglob("*") if recursive else root.iterdir()
    return sorted(p for p in paths if p.suffix.lower() == ".pdf" and p.is_file())


def _compute_file_id(path: Path) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        while True:
            blk = f.read(1024 * 1024)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest()[:16]


def _matches_index(path: Path, expected: str) -> bool:
    try:
        return path.is_file() and _compute_file_id(path) == expected
    except OSError:
        return False


def _validate_dir_path(dir_path: Path | str | None) -> Path:
    """Reject blank paths before resolution maps them to the working directory."""
    if dir_path is None or not str(dir_path).strip():
        raise ValueError("Directory path cannot be empty or whitespace.")
    root = Path(str(dir_path).strip()).resolve()
    if not root.exists():
        raise FileNotFoundError(f"Directory not found: {root}")
    if not root.is_dir():
        raise NotADirectoryError(f"Expected a directory, got file: {root}")
    return root


def _validate_file_path(file_path: Path | str | None) -> Path:
    """Resolve and validate a file path."""
    if file_path is None or not str(file_path).strip():
        raise ValueError("File path cannot be empty or whitespace.")
    fp = Path(str(file_path).strip()).resolve()
    if not fp.exists():
        raise FileNotFoundError(f"File not found: {fp}")
    if not fp.is_file():
        raise ValueError(f"Expected a file, got directory: {fp}")
    return fp


def validate_output_path(
    out_path: Path | str | None,
    allowed_exts: Optional[set[str]] = None,
    forbidden_paths: Optional[Sequence[Path | str]] = None,
) -> Path:
    """Check the output location, extension and filename conflicts."""
    if out_path is None or not str(out_path).strip():
        raise ValueError("Output path cannot be empty or whitespace.")
    requested = Path(str(out_path).strip())
    if requested.is_symlink():
        raise FileExistsError(f"Output path is a symbolic link: {requested}")
    target = requested.resolve()
    if target.exists() and target.is_dir():
        raise IsADirectoryError(f"Output path is a directory, expected a file: {target}")
    if allowed_exts:
        norm_exts = {e.lower() for e in allowed_exts}
        if target.suffix.lower() not in norm_exts:
            raise ValueError(
                f"Invalid output file extension '{target.suffix}' for {target.name}. "
                f"Allowed: {', '.join(sorted(norm_exts))}"
            )
    if forbidden_paths:
        forbidden_resolved = set()
        for fp in forbidden_paths:
            if fp and str(fp).strip():
                try:
                    forbidden_resolved.add(Path(str(fp)).resolve())
                except Exception:
                    pass
        if target in forbidden_resolved:
            raise FileExistsError(
                f"Output path matches an input or indexed file: {target}"
            )
    if target.exists():
        raise FileExistsError(
            f"File already exists: {target}. Choose a new output path."
        )
    if target.parent.exists() and not target.parent.is_dir():
        raise NotADirectoryError(f"Output parent is not a directory: {target.parent}")
    return target


@contextmanager
def exclusive_output(path: Path):
    """Reserve a new output file before processing begins."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as fh:
        created = os.fstat(fh.fileno())
        try:
            yield fh
            fh.flush()
            os.fsync(fh.fileno())
            if not os.path.samestat(created, path.lstat()):
                raise RuntimeError(f"Output was replaced during writing: {path}")
        except BaseException:
            fh.close()
            try:
                if os.path.samestat(created, path.lstat()):
                    path.unlink()
            except OSError:
                pass
            raise


def write_bytes_exclusive(path: Path, data: bytes) -> Path:
    with exclusive_output(path) as fh:
        fh.write(data)
    return path


def _atomic_write_json_file(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(f"{path.suffix}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        with open(tmp_path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=2)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except Exception:
            pass
        raise


def _journal_file_path(value: str) -> Path:
    """Allow Windows short directory names in old journals without following redirected paths."""
    path = Path(value)
    invalid = "Unrecognized or redirected file paths in journal"
    if not path.is_absolute() or ".." in path.parts or path.is_symlink():
        raise ValueError(invalid)
    resolved = path.resolve()
    if path == resolved:
        return resolved
    # An absent source may still have an 8.3 parent (e.g. the default Windows TEMP).
    # Compare directory entries without following links.
    if (os.name != "nt" or path.name != resolved.name or path.anchor != resolved.anchor
            or len(path.parts) != len(resolved.parts)):
        raise ValueError(invalid)
    for original, canonical in zip(path.parents, resolved.parents):
        if original.name.casefold() != canonical.name.casefold():
            if "~" not in original.name or not os.path.samestat(original.lstat(), canonical.lstat()):
                raise ValueError(invalid)
    return resolved


def _place_file_exclusive(
    src: Path,
    desired_dest: Path,
    expected_hash: str,
    copy: bool = False,
    on_create: Optional[Callable[[Path, os.stat_result], None]] = None,
    rename_on_conflict: bool = True,
) -> Path:
    """Verify the new copy and both file identities before completing a move."""
    src = Path(src).absolute()
    desired_dest = Path(desired_dest).absolute()
    if src.resolve() != src or src.is_symlink() or _compute_file_id(src) != expected_hash:
        raise RuntimeError(f"Source file changed before placement: {src}")
    if src == desired_dest:
        return src
    folder = desired_dest.parent
    folder.mkdir(parents=True, exist_ok=True)
    if folder.resolve() != folder:
        raise RuntimeError(f"Archive folder changed before placement: {folder}")
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_BINARY", 0)
    idx = 0
    while True:
        cand = desired_dest if not idx else folder / f"{desired_dest.stem}_{idx}{desired_dest.suffix}"
        try:
            fd = os.open(str(cand), flags, 0o644)
            break
        except FileExistsError:
            if not rename_on_conflict:
                raise
            idx += 1

    created = os.fstat(fd)
    complete = False
    try:
        with os.fdopen(fd, "wb") as wf:
            if on_create:
                on_create(cand, created)
            with src.open("rb") as rf:
                source_stat = os.fstat(rf.fileno())
                shutil.copyfileobj(rf, wf, length=1024 * 1024)
            wf.flush()
            os.fsync(wf.fileno())
        complete = True
        if not os.path.samestat(created, cand.lstat()) or _compute_file_id(cand) != expected_hash:
            raise RuntimeError(f"Destination changed during transfer: {cand}")
        if not os.path.samestat(source_stat, src.lstat()) or _compute_file_id(src) != expected_hash:
            raise RuntimeError(f"Source file changed during transfer: {src}")
        try:
            shutil.copystat(src, cand, follow_symlinks=False)
        except OSError:
            pass
        if not copy:
            if not os.path.samestat(created, cand.lstat()) or not os.path.samestat(source_stat, src.lstat()):
                raise RuntimeError("Source or destination was replaced during transfer.")
            src.unlink()
        return cand
    except Exception:
        # Clean up our own destination only while the original remains intact.
        try:
            if (os.path.samestat(created, cand.lstat()) and src.is_file()
                    and _compute_file_id(src) == expected_hash
                    and (not complete or _compute_file_id(cand) == expected_hash)):
                cand.unlink()
        except OSError:
            pass
        raise


def _is_within_scope(path: Path, root: Path, recursive: bool) -> bool:
    p_res = path.resolve()
    r_res = root.resolve()
    if recursive:
        try:
            p_res.relative_to(r_res)
            return True
        except ValueError:
            return False
    return p_res.parent == r_res


def _get_cached_caption(entry: Optional[dict], target_model: str) -> str:
    """Look up the caption for the requested model."""
    if not isinstance(entry, dict):
        return ""
    by_model = entry.get("by_model")
    if isinstance(by_model, dict) and target_model in by_model:
        caption = by_model[target_model]
    elif target_model and entry.get("model") == target_model:
        caption = entry.get("caption")
    else:
        return ""
    return caption.strip() if isinstance(caption, str) else ""


def _sanitize_topic_dirname(topic: str) -> str:
    """Keep clean folder names across Linux/Windows while preserving Chinese/English chars."""
    bad = '<>:"/\\|?*'
    cleaned = "".join("_" if ch in bad else ch for ch in topic.strip())
    cleaned = cleaned.strip().strip(".")
    return cleaned or "Uncategorized"


def _find_cjk_font(size: int = 16) -> ImageFont.ImageFont:
    candidates = [
        os.environ.get("EXP2_FONT_PATH", ""),
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
        "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/simhei.ttf",
        "/System/Library/Fonts/PingFang.ttc",
    ]
    for fp in candidates:
        if fp and Path(fp).exists():
            try:
                return ImageFont.truetype(fp, size=size)
            except Exception:
                continue
    # PyMuPDF already bundles a CJK font for machines without Chinese system fonts.
    import pymupdf

    try:
        return ImageFont.truetype(io.BytesIO(pymupdf.Font(fontname="china-s").buffer), size=size)
    except (OSError, RuntimeError, ValueError):
        return ImageFont.load_default()


# Expand abbreviations for scoring and keep the original labels for folder names.
_TOPIC_ABBREV_GLOSS: Dict[str, str] = {
    "cv": "Computer Vision",
    "nlp": "Natural Language Processing",
    "rl": "Reinforcement Learning",
    "embodied": "Embodied AI and Robotics",
    "multimodal": "Multimodal Learning and Vision-Language Models",
    "generative": "Generative Models, Diffusion and Flow Matching",
    "ml": "Machine Learning",
    "dl": "Deep Learning",
    "vlm": "Vision-Language Models",
    "vla": "Vision-Language-Action Models",
    "llm": "Large Language Models",
    "ir": "Information Retrieval",
    "gnn": "Graph Neural Networks",
    "asr": "Automatic Speech Recognition",
    "tts": "Text-to-Speech Synthesis",
    "hci": "Human-Computer Interaction",
    "robotics": "Robotics and Control",
    "audio": "Audio and Speech Processing",
    "speech": "Speech Processing",
    "security": "Security and Privacy",
    "systems": "Systems and Architecture",
    "theory": "Machine Learning Theory",
}


def _expand_topic_for_scoring(topic: str) -> str:
    """Expand common academic abbreviations for scoring without altering the output label."""
    raw = topic.strip()
    tokens = [tok for tok in re.split(r"[\s_/\-]+", raw) if tok]
    if not tokens:
        return raw
    glossed: List[str] = []
    raw_lower = raw.lower()
    for tok in tokens:
        exp = _TOPIC_ABBREV_GLOSS.get(tok.lower())
        if exp and exp.lower() not in raw_lower and exp not in glossed:
            glossed.append(exp)
    if glossed:
        return f"{raw} ({', '.join(glossed)})"
    return raw


def _render_image_grid(
    results: List[dict],
    query: str,
    save_path: Path,
    cols: int = 3,
    thumb_size: Tuple[int, int] = (360, 270),
) -> Path:
    save_path = Path(save_path).resolve()
    n = len(results)
    if n == 0:
        img = Image.new("RGB", (600, 140), (248, 250, 252))
        draw = ImageDraw.Draw(img)
        draw.text((20, 50), f"No results for: {query}", fill=(30, 41, 59), font=_find_cjk_font(18))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return write_bytes_exclusive(save_path, buf.getvalue())

    cols = min(cols, max(1, n))
    rows = math.ceil(n / cols)
    pad = 16
    header_h = 56
    label_h = 54
    tw, th = thumb_size
    canvas_w = pad + cols * (tw + pad)
    canvas_h = header_h + pad + rows * (th + label_h + pad)

    canvas = Image.new("RGB", (canvas_w, canvas_h), (245, 247, 250))
    draw = ImageDraw.Draw(canvas)
    title_font = _find_cjk_font(20)
    label_font = _find_cjk_font(14)
    small_font = _find_cjk_font(12)

    draw.rectangle([0, 0, canvas_w, header_h], fill=(30, 41, 59))
    draw.text((pad, 16), f"Query: {query}  (Top-{n})", fill=(255, 255, 255), font=title_font)

    for idx, item in enumerate(results):
        r = idx // cols
        c = idx % cols
        x = pad + c * (tw + pad)
        y = header_h + pad + r * (th + label_h + pad)

        # Card background
        draw.rectangle([x, y, x + tw, y + th + label_h], fill=(255, 255, 255), outline=(203, 213, 225), width=1)
        fp = Path(item["file_path"])
        try:
            with Image.open(fp) as im:
                im = im.convert("RGB")
                im.thumbnail((tw - 8, th - 8), Image.Resampling.LANCZOS)
                ox = x + (tw - im.width) // 2
                oy = y + (th - im.height) // 2
                canvas.paste(im, (ox, oy))
        except Exception:
            draw.text((x + 12, y + th // 2 - 8), "Failed to load", fill=(220, 38, 38), font=label_font)

        fname = fp.name
        score_line = f"#{idx + 1} {fname}  score={item['score']:.4f}"
        parts = []
        if item.get("visual_score") is not None:
            parts.append(f"vis={item['visual_score']:.3f}")
        if item.get("caption_score") is not None:
            parts.append(f"cap={item['caption_score']:.3f}")
        detail_line = " | ".join(parts) if parts else ""
        draw.text((x + 8, y + th + 6), score_line[:46], fill=(15, 23, 42), font=label_font)
        if detail_line:
            draw.text((x + 8, y + th + 28), detail_line[:52], fill=(71, 85, 105), font=small_font)

    fmt = "JPEG" if save_path.suffix.lower() in (".jpg", ".jpeg") else (
        "WEBP" if save_path.suffix.lower() == ".webp" else "PNG"
    )
    buf = io.BytesIO()
    canvas.save(buf, format=fmt)
    return write_bytes_exclusive(save_path, buf.getvalue())


def _minmax_norm(values: Dict[str, float]) -> Dict[str, float]:
    if not values:
        return {}
    return dict(zip(values, minmax(np.fromiter(values.values(), dtype=np.float32)).tolist()))


def _make_snippet(text: str, query: str, max_len: int = 280) -> str:
    flat = " ".join((text or "").split())
    if len(flat) <= max_len:
        return flat
    q_low = (query or "").lower()
    terms = [t for t in q_low.split() if len(t) >= 2]
    hit_pos = -1
    f_low = flat.lower()
    for term in terms:
        p = f_low.find(term)
        if p != -1:
            hit_pos = p
            break
    if hit_pos == -1:
        return flat[:max_len].rstrip() + "..."
    start = max(0, hit_pos - max_len // 3)
    end = min(len(flat), start + max_len)
    prefix = "..." if start > 0 else ""
    suffix = "..." if end < len(flat) else ""
    return prefix + flat[start:end].strip() + suffix


class MultimodalAssistant:
    """High-level facade for paper/image indexing, hybrid retrieval, classification, and VQA."""

    def __init__(
        self,
        profile_name: Optional[str] = None,
        settings: Optional[Settings] = None,
        device: Optional[str] = None,
    ):
        self.settings = settings or Settings()
        self.settings.ensure_dirs()
        self.profile: ProfileConfig = get_profile(profile_name, self.settings)
        self.device = device or get_device(self.settings)
        self.store = VectorStore(self.settings, self.profile.name)
        self.manager = ModelManager(
            vram_budget_gb=self.settings.exp2_vram_budget_gb,
            device=self.device,
        )

    # ------------------------------------------------------------------
    # Lazy model accessors (managed by single-GPU VRAM budget)
    # ------------------------------------------------------------------
    def _get_embedder(self) -> BaseEmbedder:
        spec = self.profile.embedder
        return self.manager.get(
            slot="embedder",
            signature=spec.local_key,
            est_vram_gb=spec.est_vram_gb,
            loader=lambda: build_embedder(spec, self.settings, self.device),
        )

    def _get_reranker(self) -> Optional[BaseReranker]:
        spec = self.profile.reranker
        if spec is None:
            return None
        return self.manager.get(
            slot="reranker",
            signature=spec.local_key,
            est_vram_gb=spec.est_vram_gb,
            loader=lambda: build_reranker(spec, self.settings, self.device),
        )

    def _get_vision(self) -> BaseVisionEncoder:
        spec = self.profile.vision
        return self.manager.get(
            slot="vision",
            signature=spec.local_key,
            est_vram_gb=spec.est_vram_gb,
            loader=lambda: build_vision_encoder(spec, self.settings, self.device),
        )

    def _get_llm(self, override_key: Optional[str] = None) -> Optional[BaseMultimodalLLM]:
        spec = MODEL_REGISTRY[override_key] if override_key else self.profile.llm
        if spec is None:
            return None
        return self.manager.get(
            slot="llm",
            signature=spec.local_key,
            est_vram_gb=spec.est_vram_gb,
            loader=lambda: build_llm(spec, self.settings, self.device),
        )

    # ------------------------------------------------------------------
    # Caption cache helpers
    # ------------------------------------------------------------------
    def _load_caption_cache(self) -> Dict[str, dict]:
        p = self.settings.caption_cache_path
        if not p.exists():
            return {}
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                raise ValueError("expected a JSON object")
            return data
        except (OSError, ValueError) as exc:
            raise RuntimeError(f"Unreadable caption cache at {p}: {exc}") from exc

    def _save_caption_cache(self, cache: Dict[str, dict]) -> None:
        _atomic_write_json_file(self.settings.caption_cache_path, cache)

    # ------------------------------------------------------------------
    # Paper Indexing
    # ------------------------------------------------------------------
    @_serialized_write
    def index_papers(
        self,
        dir_path: Path | str,
        rebuild: bool = False,
        recursive: bool = True,
        max_pages: Optional[int] = None,
        progress_cb: Optional[Callable[[str], None]] = None,
    ) -> dict:
        t0 = time.perf_counter()
        root = _validate_dir_path(dir_path)

        if max_pages is not None and max_pages < 1:
            raise ValueError("max_pages must be positive.")
        pdfs = _pdf_files(root, recursive)
        if not pdfs:
            return {
                "profile": self.profile.name,
                "embedder": self.profile.embedder.local_key,
                "total_pdfs": 0,
                "indexed": 0,
                "skipped": 0,
                "duplicates": 0,
                "relocated": 0,
                "pruned": 0,
                "chunks": 0,
                "failed": [],
                "rebuilt": False,
                "preserved_existing": bool(rebuild),
                "warning": "No PDF files found; existing index preserved.",
                "elapsed_s": round(time.perf_counter() - t0, 2),
            }

        # Reuse documents whose chunks and metadata match the manifest, ChromaDB and BM25.
        complete_docs, bm25_drift_docs = ({}, {}) if rebuild else self.store.get_paper_index_state()
        relocations: List[Tuple[str, Path, str]] = []
        all_existing_docs = {} if rebuild else self.store.get_indexed_docs()
        seen_batch_ids: set[str] = set()
        parsed_new: List[Tuple[ParsedPaper, str]] = []
        skipped = 0
        duplicates = 0
        relocated = 0
        pruned = 0
        bm25_repaired = 0
        bm25_needs_repair = False
        failed: List[dict] = []

        for idx, pdf in enumerate(pdfs, start=1):
            try:
                parsed = parse_pdf(
                    pdf,
                    chunk_size=self.settings.chunk_size,
                    overlap=self.settings.chunk_overlap,
                    max_pages=max_pages,
                )
            except Exception as exc:
                failed.append({"file": str(pdf), "filename": pdf.name, "error": str(exc)})
                continue
            if not parsed.chunks:
                failed.append(
                    {
                        "file": str(pdf),
                        "filename": pdf.name,
                        "error": "No extractable text in PDF (blank or scanned image-only PDF)",
                    }
                )
                continue

            # Deduplicate identical PDFs within this scan.
            if parsed.doc_id in seen_batch_ids:
                duplicates += 1
                continue

            rel_parent = pdf.parent.relative_to(root)
            topic = "" if str(rel_parent) in ("", ".") else rel_parent.parts[0]
            parsed_chunk_ids = {c.chunk_id for c in parsed.chunks}

            if parsed.doc_id in complete_docs or parsed.doc_id in bm25_drift_docs:
                in_drift = parsed.doc_id in bm25_drift_docs
                old_meta = bm25_drift_docs[parsed.doc_id] if in_drift else complete_docs[parsed.doc_id]
                old_chunk_ids = set(old_meta.get("expected_chunk_ids") or [])
                # Same PDF and chunk IDs can still have different titles or boundaries after a parser update.
                same_text = old_chunk_ids == parsed_chunk_ids and old_meta["index_digest"] == paper_digest(parsed.chunks)
                if same_text or (max_pages and parsed_chunk_ids < old_chunk_ids):
                    old_path = Path(old_meta["file_path"]) if old_meta.get("file_path") else None
                    cur_path = pdf.resolve()
                    # Check whether the old path still holds the same content.
                    old_still_same = (
                        old_path is not None
                        and old_path.exists()
                        and _compute_file_id(old_path) == parsed.doc_id
                    )
                    if old_path is not None and old_path.resolve() != cur_path and not old_still_same:
                        new_topic = topic if topic else old_meta.get("topic", "")
                        relocations.append((parsed.doc_id, cur_path, new_topic))
                        if in_drift:
                            bm25_repaired += 1
                    elif in_drift:
                        bm25_needs_repair = True
                        bm25_repaired += 1
                    else:
                        skipped += 1
                    seen_batch_ids.add(parsed.doc_id)
                    continue

            seen_batch_ids.add(parsed.doc_id)
            parsed_new.append((parsed, topic))
            if progress_cb and (idx % 10 == 0 or idx == len(pdfs)):
                progress_cb(f"Parsed {idx}/{len(pdfs)} PDFs")

        # Prune stale documents within the scanned directories.
        stale_ids: List[str] = []
        if not rebuild:
            for old_did, meta in all_existing_docs.items():
                if old_did in seen_batch_ids:
                    continue
                old_fp_str = meta.get("file_path") or ""
                if not old_fp_str:
                    continue
                old_fp = Path(old_fp_str)
                if not _is_within_scope(old_fp, root, recursive):
                    continue
                if not old_fp.exists() or _compute_file_id(old_fp) != old_did:
                    stale_ids.append(old_did)

        # Apply all relocations before embedding to keep BM25 paths in sync.
        if relocations or bm25_needs_repair:
            try:
                for did, path, new_topic in relocations:
                    if _compute_file_id(path) != did:
                        raise RuntimeError(f"Paper changed during scan: {path}")
                    if not self.store.update_paper_location(did, path, new_topic, rebuild_bm25=False):
                        raise RuntimeError(f"Relocated paper missing from index: {did}")
                    relocated += 1
            finally:
                self.store.rebuild_bm25_index()
        if not parsed_new:
            if stale_ids:
                pruned = self.store.remove_paper_docs(stale_ids, rebuild_bm25=True)
            return {
                "profile": self.profile.name,
                "embedder": self.profile.embedder.local_key,
                "total_pdfs": len(pdfs),
                "indexed": 0,
                "skipped": skipped,
                "duplicates": duplicates,
                "relocated": relocated,
                "pruned": pruned,
                "bm25_repaired": bm25_repaired,
                "chunks": 0,
                "failed": failed,
                "rebuilt": False,
                "preserved_existing": bool(rebuild),
                "warning": (
                    "No valid PDFs parsed; existing index preserved."
                    if rebuild
                    else None
                ),
                "elapsed_s": round(time.perf_counter() - t0, 2),
            }

        # Embed all new chunks before replacing or pruning any documents.
        all_chunks = []
        topics_per_chunk: List[str] = []
        doc_slices: List[Tuple[int, int, str]] = []
        for parsed, topic in parsed_new:
            s = len(all_chunks)
            for ch in parsed.chunks:
                all_chunks.append(ch)
                topics_per_chunk.append(topic)
            doc_slices.append((s, len(all_chunks), topic))

        if progress_cb:
            progress_cb(f"Embedding {len(all_chunks)} chunks with {self.profile.embedder.local_key}...")
        embedder = self._get_embedder()
        texts = [f"Title: {c.title}\n{c.text}" for c in all_chunks]
        embs = embedder.encode_documents(texts)

        for paper, _ in parsed_new:
            if _compute_file_id(Path(paper.file_path)) != paper.doc_id:
                raise RuntimeError(f"Paper changed while embedding: {paper.file_path}")
        if rebuild:
            self.store.replace_papers_atomic(all_chunks, embs, topics_per_chunk)
        else:
            changed = False
            try:
                # Commit each document after verifying its batches.
                for s, e, topic in doc_slices:
                    if e > s:
                        self.store.upsert_paper_doc_incremental(
                            all_chunks[s:e], embs[s:e], topic=topic
                        )
                        changed = True
                if stale_ids:
                    pruned = self.store.remove_paper_docs(stale_ids, rebuild_bm25=False)
                    changed = changed or pruned > 0
            finally:
                if changed:
                    self.store.rebuild_bm25_index()

        return {
            "profile": self.profile.name,
            "embedder": self.profile.embedder.local_key,
            "total_pdfs": len(pdfs),
            "indexed": len(parsed_new),
            "skipped": skipped,
            "duplicates": duplicates,
            "relocated": relocated,
            "pruned": pruned,
            "bm25_repaired": bm25_repaired,
            "chunks": len(all_chunks),
            "failed": failed,
            "rebuilt": bool(rebuild),
            "preserved_existing": False,
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }

    # ------------------------------------------------------------------
    # Image Indexing (staged passes to avoid VRAM thrashing)
    # ------------------------------------------------------------------
    @_serialized_write
    def index_images(
        self,
        dir_path: Path | str,
        caption: Optional[bool] = None,
        rebuild: bool = False,
        recursive: bool = True,
        caption_limit: Optional[int] = None,
        caption_model_override: Optional[str] = None,
        progress_cb: Optional[Callable[[str], None]] = None,
    ) -> dict:
        t0 = time.perf_counter()
        root = _validate_dir_path(dir_path)

        if caption_limit is not None and caption_limit < 0:
            raise ValueError("caption_limit must be nonnegative.")
        imgs_raw = sorted(
            p for p in (root.rglob("*") if recursive else root.glob("*"))
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not imgs_raw:
            return {
                "profile": self.profile.name,
                "vision_model": self.profile.vision.local_key,
                "total_images": 0,
                "indexed": 0,
                "duplicates": 0,
                "pruned": 0,
                "captioned_new": 0,
                "captions_total": 0,
                "failed": [],
                "rebuilt": False,
                "preserved_existing": bool(rebuild),
                "warning": "No image files found; existing index preserved.",
                "elapsed_s": round(time.perf_counter() - t0, 2),
            }

        # Verify readability and group identical images by content hash.
        imgs: List[Path] = []
        image_ids: List[str] = []
        seen_img_ids: set[str] = set()
        duplicates = 0
        failed: List[dict] = []
        for p in imgs_raw:
            try:
                with Image.open(p) as im:
                    im.verify()
            except Exception as exc:
                failed.append({"file": str(p), "filename": p.name, "error": str(exc)})
                continue
            iid = _compute_file_id(p)
            if iid in seen_img_ids:
                duplicates += 1
                continue
            seen_img_ids.add(iid)
            imgs.append(p)
            image_ids.append(iid)

        if not imgs:
            return {
                "profile": self.profile.name,
                "vision_model": self.profile.vision.local_key,
                "total_images": len(imgs_raw),
                "indexed": 0,
                "duplicates": duplicates,
                "pruned": 0,
                "captioned_new": 0,
                "captions_total": 0,
                "failed": failed,
                "rebuilt": False,
                "preserved_existing": bool(rebuild),
                "warning": "No readable image files found; existing index preserved.",
                "elapsed_s": round(time.perf_counter() - t0, 2),
            }

        want_caption = (self.profile.use_caption_hybrid or bool(caption_model_override)) if caption is None else bool(caption)
        if caption_model_override and (
            caption_model_override not in MODEL_REGISTRY
            or (MODEL_REGISTRY[caption_model_override].backend != "qwen3_5" and caption_model_override != "api-llm")
        ):
            raise ValueError(f"Unknown caption model override: {caption_model_override}")
        cap_model_name = caption_model_override or (self.profile.llm.local_key if self.profile.llm else "")
        if want_caption and not cap_model_name:
            raise ValueError("This profile has no caption model. Set --caption-model or use --no-caption.")

        metadatas = [
            {
                "image_id": iid,
                "filename": p.name,
                "file_path": str(p),
                "folder": str(p.parent.name),
            }
            for iid, p in zip(image_ids, imgs)
        ]

        # Encode images before updating the index.
        if progress_cb:
            progress_cb(f"Encoding {len(imgs)} images with {self.profile.vision.local_key}...")
        vision = self._get_vision()
        vis_embs = vision.encode_images(imgs)

        # Cache bilingual captions by model.
        cache = self._load_caption_cache() if want_caption else {}
        captioned_new = 0
        if want_caption and cap_model_name:
            missing_indices = [
                i for i, iid in enumerate(image_ids)
                if not _get_cached_caption(cache.get(iid), cap_model_name)
            ]
            if caption_limit is not None:
                missing_indices = missing_indices[: max(0, caption_limit)]
            if missing_indices:
                llm = self._get_llm(override_key=caption_model_override)
                if llm is not None:
                    if progress_cb:
                        progress_cb(f"Generating captions for {len(missing_indices)} images with {cap_model_name}...")
                    for step, i in enumerate(missing_indices, start=1):
                        p = imgs[i]
                        iid = image_ids[i]
                        cap = llm.caption_image(p)
                        if not isinstance(cap, str) or not cap.strip():
                            failed.append({"file": str(p), "filename": p.name, "error": "Empty image caption"})
                            continue
                        if not _matches_index(p, iid):
                            raise RuntimeError(f"Image changed during caption generation: {p}")
                        entry = cache.get(iid) if isinstance(cache.get(iid), dict) else {}
                        by_model = entry.get("by_model") if isinstance(entry.get("by_model"), dict) else {}
                        # Preserve legacy caption if it existed under another model name
                        if entry.get("model") and entry.get("caption") and entry["model"] not in by_model:
                            by_model[entry["model"]] = entry["caption"]
                        by_model[cap_model_name] = cap
                        cache[iid] = {
                            "filename": p.name,
                            "caption": cap,
                            "model": cap_model_name,
                            "by_model": by_model,
                        }
                        captioned_new += 1
                        if step % 10 == 0 or step == len(missing_indices):
                            self._save_caption_cache(cache)
                            if progress_cb:
                                progress_cb(f"Captioned {step}/{len(missing_indices)} images")
                    self._save_caption_cache(cache)

        # Embed captions from the selected model.
        cap_ids, cap_texts, cap_docs, cap_metas = [], [], [], []
        cap_embs = None
        if want_caption:
            for iid, p, meta in zip(image_ids, imgs, metadatas):
                cap_txt = _get_cached_caption(cache.get(iid), cap_model_name)
                if cap_txt:
                    cap_ids.append(iid)
                    cap_texts.append(f"{p.stem}\n{cap_txt}")
                    cap_docs.append(cap_txt)
                    cap_metas.append({**meta, "caption_model": cap_model_name})
            if cap_ids:
                if progress_cb:
                    progress_cb(f"Embedding {len(cap_ids)} image captions with {self.profile.embedder.local_key}...")
                embedder = self._get_embedder()
                cap_embs = embedder.encode_documents(cap_texts)

        for path, iid in zip(imgs, image_ids):
            if not _matches_index(path, iid):
                raise RuntimeError(f"Image changed while indexing: {path}")
        # Find outdated images in the incremental scan.
        pruned = 0
        stale_img_ids: List[str] = []
        if not rebuild:
            existing_imgs = self.store.get_indexed_images()
            for old_iid, meta in existing_imgs.items():
                if old_iid in seen_img_ids:
                    continue
                old_fp_str = meta.get("file_path") or ""
                if not old_fp_str:
                    continue
                old_fp = Path(old_fp_str)
                if not _is_within_scope(old_fp, root, recursive):
                    continue
                if not old_fp.exists() or _compute_file_id(old_fp) != old_iid:
                    stale_img_ids.append(old_iid)

        docs = [
            (_get_cached_caption(cache.get(iid), cap_model_name) if want_caption else "") or p.name
            for iid, p in zip(image_ids, imgs)
        ]
        cap_prune_info = {"pruned_orphans": 0, "pruned_mismatched": 0}
        if rebuild:
            self.store.replace_images_atomic(
                ids=image_ids,
                embeddings=vis_embs,
                metadatas=metadatas,
                documents=docs,
                cap_ids=(cap_ids if (cap_ids and want_caption and cap_embs is not None) else None),
                cap_embs=(cap_embs if (cap_ids and want_caption and cap_embs is not None) else None),
                captions=(cap_docs if (cap_ids and want_caption and cap_embs is not None) else None),
                cap_metas=(cap_metas if (cap_ids and want_caption and cap_embs is not None) else None),
            )
        else:
            self.store.upsert_images(ids=image_ids, embeddings=vis_embs, metadatas=metadatas, documents=docs)
            if cap_ids and want_caption and cap_embs is not None:
                self.store.upsert_image_captions(
                    ids=cap_ids,
                    embeddings=cap_embs,
                    captions=cap_docs,
                    metadatas=cap_metas,
                )
            if stale_img_ids:
                pruned = self.store.remove_image_ids(stale_img_ids)
            # Remove orphaned and outdated captions within the scan.
            live_after = set(self.store.get_indexed_images().keys())
            cap_prune_info = self.store.prune_orphan_and_mismatched_captions(
                valid_img_ids=live_after,
                expected_model=(cap_model_name if (want_caption and cap_model_name) else None),
                scope_ids=(set(image_ids) if want_caption else None),
            )

        return {
            "profile": self.profile.name,
            "vision_model": self.profile.vision.local_key,
            "total_images": len(imgs_raw),
            "indexed": len(imgs),
            "duplicates": duplicates,
            "pruned": pruned,
            "captions_pruned_orphans": cap_prune_info["pruned_orphans"],
            "captions_pruned_mismatched": cap_prune_info["pruned_mismatched"],
            "captioned_new": captioned_new,
            "captions_total": len(cap_ids) if want_caption else 0,
            "caption_model": cap_model_name if want_caption else None,
            "caption_cache": str(self.settings.caption_cache_path),
            "failed": failed,
            "rebuilt": bool(rebuild),
            "preserved_existing": False,
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }

    # ------------------------------------------------------------------
    # Paper Semantic Search (Dense + BM25 + RRF + Rerank)
    # ------------------------------------------------------------------
    @_local_session
    def search_paper(
        self,
        query: str,
        top_k: int = 5,
        files_only: bool = False,
        use_bm25: Optional[bool] = None,
        use_rerank: Optional[bool] = None,
        dense_top_k: int = PAPER_CANDIDATES,
        bm25_top_k: int = PAPER_CANDIDATES,
        rerank_top_k: int = 24,
    ) -> List[dict]:
        if not query.strip() or top_k < 1:
            raise ValueError("Provide a nonempty search query and a positive top_k.")
        self.store.refresh()
        if self.store.papers_col.count() == 0:
            return []

        do_bm25 = self.profile.use_bm25 if use_bm25 is None else bool(use_bm25)
        do_rerank = (self.profile.reranker is not None) if use_rerank is None else bool(use_rerank)

        embedder = self._get_embedder()
        q_emb = embedder.encode_queries([query])[0]
        dense_hits = self.store.query_papers_dense(q_emb, n_results=dense_top_k, min_docs=top_k)
        bm25_hits = self.store.query_papers_bm25(query, n_results=bm25_top_k) if do_bm25 else []

        chunk_map: Dict[str, dict] = {}
        for h in dense_hits:
            chunk_map[h["chunk_id"]] = {
                "chunk_id": h["chunk_id"],
                "text": h["text"],
                "meta": h["meta"],
                "dense_score": h["dense_score"],
                "bm25_score": None,
                "rrf_score": None,
                "rerank_score": None,
            }
        for h in bm25_hits:
            if h["chunk_id"] in chunk_map:
                chunk_map[h["chunk_id"]]["bm25_score"] = h["bm25_score"]
            else:
                chunk_map[h["chunk_id"]] = {
                    "chunk_id": h["chunk_id"],
                    "text": h["text"],
                    "meta": h["meta"],
                    "dense_score": None,
                    "bm25_score": h["bm25_score"],
                    "rrf_score": None,
                    "rerank_score": None,
                }

        if do_bm25 and bm25_hits:
            fused = reciprocal_rank_fusion(
                [[h["chunk_id"] for h in dense_hits], [h["chunk_id"] for h in bm25_hits]],
                weights=[1.0, 0.7],
                k=60,
            )
            ranked_ids = sorted(fused.keys(), key=lambda cid: -fused[cid])
            for cid in ranked_ids:
                chunk_map[cid]["rrf_score"] = fused[cid]
            candidates = [chunk_map[cid] for cid in ranked_ids]
        else:
            candidates = sorted(
                chunk_map.values(),
                key=lambda x: x["dense_score"] if x["dense_score"] is not None else -1.0,
                reverse=True,
            )

        base_score_key = "rrf_score" if (do_bm25 and bm25_hits) else "dense_score"
        base_score_source = "rrf" if (do_bm25 and bm25_hits) else "dense"
        for c in candidates:
            c["reranked"] = False

        if do_rerank and self.profile.reranker is not None and candidates:
            reranker = self._get_reranker()
            if reranker is not None:
                # Give each document one reranking slot before adding more chunks.
                pool_size = max(rerank_top_k, top_k * 4)
                selected: List[dict] = []
                seen_ids: set[str] = set()
                seen_docs: set[str] = set()
                for c in candidates:
                    did = c["meta"]["doc_id"]
                    if did not in seen_docs:
                        selected.append(c)
                        seen_ids.add(c["chunk_id"])
                        seen_docs.add(did)
                        if len(selected) >= pool_size:
                            break
                if len(selected) < pool_size:
                    for c in candidates:
                        if c["chunk_id"] not in seen_ids:
                            selected.append(c)
                            seen_ids.add(c["chunk_id"])
                            if len(selected) >= pool_size:
                                break
                docs = [f"Title: {c['meta'].get('title','')}\n{c['text']}" for c in selected]
                r_scores = reranker.score(query, docs)
                for c, s in zip(selected, r_scores):
                    c["rerank_score"] = s
                    c["reranked"] = True

        # Aggregate by document and rank each scoring tier separately.
        by_doc: Dict[str, dict] = {}
        for c in candidates:
            meta = c["meta"]
            did = meta["doc_id"]
            is_rr = bool(c.get("reranked"))
            if is_rr:
                sc = float(c["rerank_score"])
                src_label = "rerank"
            else:
                raw_sc = c[base_score_key]
                sc = float(raw_sc if raw_sc is not None else (c["dense_score"] or 0.0))
                src_label = base_score_source
            page_num = int(meta.get("page_num", 0))
            if did not in by_doc:
                by_doc[did] = {
                    "doc_id": did,
                    "filename": meta.get("filename", ""),
                    "file_path": meta.get("file_path", ""),
                    "title": meta.get("title", ""),
                    "topic": meta.get("topic", ""),
                    "page_num": page_num,
                    "matched_pages": [page_num] if page_num else [],
                    "snippet": _make_snippet(c["text"], query),
                    "chunk_text": c["text"],
                    "score": sc,
                    "score_source": src_label,
                    "reranked": is_rr,
                    "dense_score": c["dense_score"],
                    "bm25_score": c["bm25_score"],
                    "rerank_score": c["rerank_score"],
                }
            else:
                if page_num and page_num not in by_doc[did]["matched_pages"]:
                    by_doc[did]["matched_pages"].append(page_num)
                cur = by_doc[did]
                # Promote chunk if it is in a higher tier (reranked > unreranked) or scores higher in same tier
                if (is_rr and not cur["reranked"]) or (is_rr == cur["reranked"] and sc > cur["score"]):
                    cur["page_num"] = page_num
                    cur["snippet"] = _make_snippet(c["text"], query)
                    cur["chunk_text"] = c["text"]
                    cur["score"] = sc
                    cur["score_source"] = src_label
                    cur["reranked"] = is_rr
                    cur["dense_score"] = c["dense_score"]
                    cur["bm25_score"] = c["bm25_score"]
                    cur["rerank_score"] = c["rerank_score"]

        # Reranked documents precede the fallback tier.
        candidates_by_doc = sorted(
            by_doc.values(),
            key=lambda d: (1 if d["reranked"] else 0, d["score"]),
            reverse=True,
        )
        ranked_docs = []
        for hit in candidates_by_doc:
            if _matches_index(Path(hit["file_path"]), hit["doc_id"]):
                ranked_docs.append(hit)
                if len(ranked_docs) == top_k:
                    break
        for d in ranked_docs:
            # Keep the cited snippet's page visible even when a client truncates the list.
            d["matched_pages"].sort(key=lambda page, best=d["page_num"]: (page != best, page))
            if files_only:
                d["snippet"] = ""
                d["chunk_text"] = ""
        return ranked_docs

    # ------------------------------------------------------------------
    # Text-to-Image Search (Visual + Optional Caption Hybrid)
    # ------------------------------------------------------------------
    @_local_session
    def get_image_caption_coverage(self, expected_model: Optional[str] = None) -> dict:
        """Count indexed images with captions from the selected model."""
        target_model = (
            expected_model
            if expected_model is not None
            else (self.profile.llm.local_key if self.profile.llm else "")
        )
        live_imgs = set(self.store.get_indexed_images().keys())
        cap_records = self.store.get_caption_records()
        orphan_count = 0
        mismatch_count = 0
        effective_count = 0
        models: Dict[str, int] = {}
        for iid, rec in cap_records.items():
            if iid not in live_imgs:
                orphan_count += 1
                continue
            if not str(rec.get("caption") or "").strip():
                continue
            m = str((rec.get("meta") or {}).get("caption_model") or "unknown")
            models[m] = models.get(m, 0) + 1
            if target_model and m != target_model:
                mismatch_count += 1
            else:
                effective_count += 1
        img_cnt = len(live_imgs)
        threshold = max(1, math.ceil(0.8 * img_cnt))
        return {
            "image_count": img_cnt,
            "raw_caption_count": len(cap_records),
            "effective_caption_count": effective_count,
            "orphan_caption_count": orphan_count,
            "model_mismatch_count": mismatch_count,
            "target_model": target_model or None,
            "models": dict(sorted(models.items())),
            "hybrid_threshold": threshold,
            "hybrid_eligible": bool(img_cnt > 0 and effective_count >= threshold),
        }

    @_local_session
    def search_image(
        self,
        query: str,
        top_k: int = 5,
        save_grid: Optional[Path | str] = None,
        visual_weight: float = 0.65,
        use_caption: Optional[bool] = None,
    ) -> List[dict]:
        if not query.strip() or top_k < 1:
            raise ValueError("Provide a nonempty search query and a positive top_k.")
        if not math.isfinite(visual_weight) or not 0 <= visual_weight <= 1:
            raise ValueError("visual_weight must be a finite number from 0 to 1.")
        live_img_map = self.store.get_indexed_images()
        live_img_ids = set(live_img_map.keys())
        total_imgs = len(live_img_ids)

        # Validate the output path before running the search.
        validated_grid_path: Optional[Path] = None
        if save_grid is not None:
            forbidden = [
                m.get("file_path", "")
                for m in live_img_map.values()
                if m.get("file_path")
            ]
            validated_grid_path = validate_output_path(
                save_grid,
                allowed_exts={".png", ".jpg", ".jpeg", ".webp"},
                forbidden_paths=forbidden,
            )

        if total_imgs == 0:
            return []

        # For modest local galleries, score the full pool so visual+caption blending has no missing entries
        pool_k = total_imgs if total_imgs <= EXACT_GALLERY_LIMIT else min(max(top_k * 6, 40), total_imgs)
        target_model = self.profile.llm.local_key if self.profile.llm else ""
        cov = self.get_image_caption_coverage(expected_model=target_model)
        do_caption = (
            self.profile.use_caption_hybrid and cov["hybrid_eligible"]
            if use_caption is None
            else (bool(use_caption) and cov["effective_caption_count"] > 0)
        )
        do_caption = do_caption and visual_weight < 1.0
        vis_hits = []
        if visual_weight > 0 or not do_caption:
            v_q = self._get_vision().encode_texts([query])[0]
            vis_hits = self.store.query_images_visual(v_q, n_results=pool_k)
        cap_hits: List[dict] = []
        if do_caption:
            raw_cap_total = self.store.captions_col.count()
            cap_k = raw_cap_total if raw_cap_total <= EXACT_GALLERY_LIMIT else max(pool_k, min(raw_cap_total, 2000))
            embedder = self._get_embedder()
            t_q = embedder.encode_queries([query])[0]
            raw_cap_hits = self.store.query_images_caption(t_q, n_results=cap_k)
            # Match captions by image ID and model.
            for h in raw_cap_hits:
                if h["image_id"] not in live_img_ids or not str(h.get("caption") or "").strip():
                    continue
                if target_model and (h.get("meta") or {}).get("caption_model") != target_model:
                    continue
                cap_hits.append(h)

        meta_map: Dict[str, dict] = {}
        caption_map: Dict[str, str] = {}
        vis_raw: Dict[str, float] = {}
        cap_raw: Dict[str, float] = {}

        records = self.store.get_caption_records()
        for h in vis_hits:
            iid = h["image_id"]
            if iid not in live_img_map:
                continue
            meta_map[iid] = live_img_map[iid]
            record = records.get(iid, {})
            if not target_model or (record.get("meta") or {}).get("caption_model") == target_model:
                caption_map[iid] = record.get("caption") or ""
            vis_raw[iid] = h["visual_score"]
        for h in cap_hits:
            iid = h["image_id"]
            meta_map.setdefault(iid, live_img_map[iid])
            if h.get("caption"):
                caption_map[iid] = h["caption"]
            cap_raw[iid] = h["caption_score"]

        all_ids = list(meta_map.keys())
        if do_caption and cap_raw:
            vw = float(visual_weight)
            cw = 1.0 - vw
            v_norm = _minmax_norm(vis_raw)
            c_norm = _minmax_norm(cap_raw)
            scores = {}
            for iid in all_ids:
                has_v = iid in v_norm
                has_c = iid in c_norm
                if has_v and has_c:
                    scores[iid] = vw * v_norm[iid] + cw * c_norm[iid]
                elif has_v:
                    scores[iid] = v_norm[iid]
                else:
                    scores[iid] = cw * c_norm.get(iid, 0.0)
        else:
            scores = {iid: vis_raw.get(iid, 0.0) for iid in all_ids}

        ranked = []
        for iid in sorted(all_ids, key=lambda iid: (-scores[iid], meta_map[iid].get("filename", ""), iid)):
            if _matches_index(Path(meta_map[iid]["file_path"]), iid):
                ranked.append(iid)
                if len(ranked) == top_k:
                    break
        results = [
            {
                "image_id": iid,
                "filename": meta_map[iid].get("filename", ""),
                "file_path": meta_map[iid].get("file_path", ""),
                "score": float(scores[iid]),
                "visual_score": vis_raw.get(iid),
                "caption_score": cap_raw.get(iid),
                "caption": caption_map.get(iid, ""),
            }
            for iid in ranked
        ]

        if validated_grid_path is not None and results:
            _render_image_grid(results, query=query, save_path=validated_grid_path)

        return results

    # ------------------------------------------------------------------
    # Paper Classification (Staged Single-Load Batch)
    # ------------------------------------------------------------------
    def classify_papers_batch(
        self,
        papers: Sequence[ParsedPaper],
        topics: Sequence[str],
        mode: Optional[str] = None,
        expand_abbrevs: bool = True,
        progress_cb: Optional[Callable[[str], None]] = None,
    ) -> List[Dict[str, Any]]:
        clean_topics = [t.strip() for t in topics if t.strip()]
        if not clean_topics:
            raise ValueError("At least one topic must be specified.")
        if not papers:
            return []

        eff_mode = (mode or self.profile.classify_mode or "embedding").strip().lower()
        if eff_mode not in {"llm", "reranker", "embedding"}:
            raise ValueError(f"Unknown classification mode: {eff_mode}")
        if eff_mode == "llm" and self.profile.llm is None:
            eff_mode = "reranker" if self.profile.reranker is not None else "embedding"
        if eff_mode == "reranker" and self.profile.reranker is None:
            eff_mode = "embedding"

        # Identify unreadable or empty PDFs before loading models.
        out_by_idx: Dict[int, Dict[str, Any]] = {}
        valid_pairs: List[Tuple[int, ParsedPaper]] = []
        for idx, p in enumerate(papers):
            if not p.chunks:
                out_by_idx[idx] = {
                    "ok": False,
                    "doc_id": p.doc_id,
                    "filename": p.filename,
                    "title": p.title,
                    "topic": None,
                    "confidence": 0.0,
                    "reason": "",
                    "error": "No extractable text in PDF (blank or scanned image-only PDF)",
                    "method": eff_mode,
                }
            else:
                valid_pairs.append((idx, p))

        if not valid_pairs:
            return [out_by_idx[i] for i in range(len(papers))]

        scored_topics = [
            _expand_topic_for_scoring(t) if expand_abbrevs else t
            for t in clean_topics
        ]

        if eff_mode == "llm":
            llm = self._get_llm()
            assert llm is not None
            if progress_cb:
                progress_cb(
                    f"Classifying {len(valid_pairs)} paper(s) with {self.profile.llm.local_key}..."
                )
            for step, (orig_idx, p) in enumerate(valid_pairs, start=1):
                try:
                    res = llm.classify_paper(
                        title=p.title,
                        abstract=p.abstract,
                        excerpt=p.summary_text,
                        topics=clean_topics,
                    )
                    ok = bool(res.get("ok")) and isinstance(res.get("topic"), str) and res["topic"] in clean_topics
                    out_by_idx[orig_idx] = {
                        "ok": ok,
                        "doc_id": p.doc_id,
                        "filename": p.filename,
                        "title": p.title,
                        "topic": res.get("topic") if ok else None,
                        "confidence": float(res.get("confidence", 0.0)) if ok else 0.0,
                        "reason": res.get("reason", ""),
                        "error": None if ok else (res.get("error") or "Classification failed"),
                        "method": f"llm:{self.profile.llm.local_key}",
                    }
                except Exception as exc:
                    out_by_idx[orig_idx] = {
                        "ok": False,
                        "doc_id": p.doc_id,
                        "filename": p.filename,
                        "title": p.title,
                        "topic": None,
                        "confidence": 0.0,
                        "reason": "",
                        "error": str(exc),
                        "method": f"llm:{self.profile.llm.local_key}",
                    }
                if progress_cb and (step % 10 == 0 or step == len(valid_pairs)):
                    progress_cb(f"Classified {step}/{len(valid_pairs)} papers")
            return [out_by_idx[i] for i in range(len(papers))]

        if eff_mode == "reranker":
            reranker = self._get_reranker()
            assert reranker is not None
            if progress_cb:
                progress_cb(
                    f"Classifying {len(valid_pairs)} paper(s) with reranker {self.profile.reranker.local_key}..."
                )
            topic_descs = [f"Academic research paper about {st}." for st in scored_topics]
            for step, (orig_idx, p) in enumerate(valid_pairs, start=1):
                try:
                    q = f"Title: {p.title}\nAbstract: {p.abstract[:900]}"
                    scores = reranker.score(
                        query=q,
                        documents=topic_descs,
                        instruction="Judge whether this research paper belongs to the given topic category.",
                    )
                    best_i = int(np.argmax(scores))
                    out_by_idx[orig_idx] = {
                        "ok": True,
                        "doc_id": p.doc_id,
                        "filename": p.filename,
                        "title": p.title,
                        "topic": clean_topics[best_i],
                        "confidence": float(scores[best_i]),
                        "reason": f"reranker top score ({scores[best_i]:.3f})",
                        "error": None,
                        "method": f"reranker:{self.profile.reranker.local_key}",
                    }
                except Exception as exc:
                    out_by_idx[orig_idx] = {
                        "ok": False,
                        "doc_id": p.doc_id,
                        "filename": p.filename,
                        "title": p.title,
                        "topic": None,
                        "confidence": 0.0,
                        "reason": "",
                        "error": str(exc),
                        "method": f"reranker:{self.profile.reranker.local_key}",
                    }
                if progress_cb and (step % 10 == 0 or step == len(valid_pairs)):
                    progress_cb(f"Classified {step}/{len(valid_pairs)} papers")
            return [out_by_idx[i] for i in range(len(papers))]

        # Embedding cosine similarity mode (uses expanded abbreviation gloss for scoring only)
        embedder = self._get_embedder()
        if progress_cb:
            progress_cb(
                f"Classifying {len(valid_pairs)} paper(s) with embedder {self.profile.embedder.local_key}..."
            )
        topic_texts = [f"Research topic: {st}. Academic papers on {st}." for st in scored_topics]
        t_embs = embedder.encode_documents(topic_texts)
        p_texts = [f"Title: {p.title}\nAbstract: {p.abstract[:1200]}" for _, p in valid_pairs]
        p_embs = embedder.encode_documents(p_texts)
        sim = p_embs @ t_embs.T
        for row_i, (orig_idx, p) in enumerate(valid_pairs):
            row = sim[row_i]
            best_i = int(np.argmax(row))
            ex = np.exp((row - row.max()) * 10.0)
            probs = ex / ex.sum()
            out_by_idx[orig_idx] = {
                "ok": True,
                "doc_id": p.doc_id,
                "filename": p.filename,
                "title": p.title,
                "topic": clean_topics[best_i],
                "confidence": float(probs[best_i]),
                "reason": f"cosine={float(row[best_i]):.3f}",
                "error": None,
                "method": f"embedding:{self.profile.embedder.local_key}",
            }
        return [out_by_idx[i] for i in range(len(papers))]

    def _resolve_dest_path(
        self,
        src: Path,
        dest_dir: Path,
        topic: str,
        reserved: Optional[set[Path]] = None,
    ) -> Path:
        """Choose a distinct destination for each source, including identical copies."""
        folder = dest_dir.resolve() / _sanitize_topic_dirname(topic)
        if folder.resolve().parent != dest_dir.resolve() or folder.is_symlink():
            raise ValueError(f"Archive folder must remain under the selected root: {folder}")
        src_res = src.resolve()
        dest = folder / src.name
        if src_res == dest:
            if reserved is not None:
                reserved.add(dest)
            return dest
        stem, suf = dest.stem, dest.suffix
        idx = 1
        while True:
            taken_in_batch = reserved is not None and dest in reserved
            taken_on_disk = dest.is_symlink() or (dest.exists() and dest != src_res)
            if not taken_in_batch and not taken_on_disk:
                break
            dest = folder / f"{stem}_{idx}{suf}"
            idx += 1
        if reserved is not None:
            reserved.add(dest)
        return dest

    def _move_action_flags(
        self,
        src: Path,
        final_path: Path,
        copy: bool,
        dry_run: bool,
    ) -> dict:
        """Return the planned action and flags for completed file operations."""
        same = src.resolve() == final_path.resolve()
        if same:
            return {"action": "unchanged", "moved": False, "copied": False}
        if copy:
            return {"action": "copy", "moved": False, "copied": (not dry_run)}
        return {"action": "move", "moved": (not dry_run), "copied": False}

    def _list_pending_journals(self) -> List[str]:
        pending: List[str] = []
        for jp in sorted(self.settings.journals_dir.glob("*.json")):
            try:
                data = json.loads(jp.read_text(encoding="utf-8"))
                if data.get("profile") not in (None, self.profile.name):
                    continue
                if data.get("status") in ("in_progress", "rollback_incomplete"):
                    pending.append(jp.name)
            except (OSError, ValueError, AttributeError):
                pending.append(jp.name)
        return pending

    @staticmethod
    def _undo_file(op: dict) -> None:
        src, dest = _journal_file_path(op["src"]), _journal_file_path(op["dest"])
        did = op["doc_id"]
        if not did or src == dest:
            raise ValueError("Unrecognized or redirected file paths in journal")
        if src.exists() and _compute_file_id(src) != did:
            raise RuntimeError(f"Origin contains different content: {src}")
        if not dest.exists():
            if not src.is_file():
                raise RuntimeError(f"Neither copy exists: {src}, {dest}")
            return  # Already restored in an earlier attempt.
        stat = dest.lstat()
        if "identity" in op and [stat.st_dev, stat.st_ino] != op["identity"]:
            raise RuntimeError(f"Destination was replaced: {dest}")
        if _compute_file_id(dest) != did:
            raise RuntimeError(f"Destination is incomplete or edited: {dest}")
        if op.get("kind") == "copy" or op.get("copy"):
            if not src.is_file():
                raise RuntimeError(f"Original missing, keeping the last copy: {dest}")
            dest.unlink()
        elif src.exists():
            if op.get("placing") and "identity" in op:
                # Interrupted between creating the verified destination and unlinking the source.
                dest.unlink()
            else:
                raise RuntimeError(f"Origin already exists: {src}")
        else:
            _place_file_exclusive(dest, src, did, rename_on_conflict=False)
        if not src.is_file() or _compute_file_id(src) != did or dest.exists():
            raise RuntimeError(f"File restoration could not be verified: {src}")

    def _undo_journal_state(self, journal: dict) -> List[str]:
        """Verify journal ownership, then roll back recorded operations."""
        if journal.get("profile") != self.profile.name:
            # Legacy journals omit the profile, so ownership requires a single profile.
            profiles = {f.stem for f in self.settings.manifests_dir.glob("*.json")}
            if journal.get("profile") is not None or profiles != {self.profile.name}:
                return ["Journal has no unambiguous profile. Verify its owner before recovery."]
        collection = self.store.manifest["papers"]["collection"]
        if journal.get("collection", collection) != collection:
            return ["Active paper collection changed since interruption. Manual check required."]
        pre = journal.get("pre_state") or {}
        new = list(dict.fromkeys(journal.get("created_docs") or []))
        updated = journal.get("index_updates")
        if updated is None:
            updated = [did for did, st in pre.items() if st.get("was_complete")]
        if any(did not in pre or pre[did].get("was_complete") for did in new):
            return ["Unexpected document ID in journal. Recovery stopped."]
        snapshots = {did: pre[did]["old_entry"] for did in updated}
        if any(not snap or not snap.get("file_path") for snap in snapshots.values()):
            return ["Missing previous document location in journal."]
        executed = list(journal.get("executed") or [])
        if journal.get("placing"):
            executed.append({**journal["placing"], "placing": True})
        if any(op.get("doc_id") not in pre for op in executed):
            return ["Unexpected file operation in journal."]
        errors: List[str] = []
        for op in reversed(executed):
            try:
                self._undo_file(op)
            except Exception as exc:
                errors.append(f"File rollback failed for {op.get('dest')}: {exc}")
        if errors:
            return errors  # Leave index metadata untouched until the files can be restored.
        try:
            if new:
                self.store.remove_paper_docs(new, rebuild_bm25=False)
            for did, snap in snapshots.items():
                self.store.update_paper_location(
                    did, Path(snap["file_path"]), topic=snap.get("topic", ""), rebuild_bm25=False
                )
            if not new and not snapshots:
                return []
            self.store.rebuild_bm25_index()
            complete = self.store.get_complete_indexed_docs()
            live = self.store.get_indexed_doc_ids()
            bm25 = self.store._load_bm25()
            if bm25 is None:
                raise RuntimeError("BM25 verification failed")
            bm25_docs = {m["doc_id"] for m in bm25["metas"]}
            manifest_docs = self.store.manifest["papers"]["completed_docs"]
            for did in new:
                if did in live or did in bm25_docs or did in manifest_docs:
                    errors.append(f"New doc {did} still indexed")
            for did, snap in snapshots.items():
                current = complete.get(did, {})
                old_path = Path(snap["file_path"])
                if (current.get("file_path") != str(old_path.resolve())
                        or current.get("topic") != snap.get("topic", "")
                        or set(current.get("expected_chunk_ids", [])) != set(snap.get("expected_chunk_ids", []))
                        or not old_path.is_file() or _compute_file_id(old_path) != did):
                    errors.append(f"Original file or index mismatch for {did}: {old_path}")
        except Exception as exc:
            errors.append(f"Index rollback failed: {exc}")
        return errors

    @_serialized_write
    def recover_pending_journals(self, mode: str = "rollback") -> dict:
        """Restore interrupted paper operations for this profile alone."""
        if mode != "rollback":
            raise ValueError(f"Unsupported recovery mode: {mode}")
        summary = {"processed": 0, "rolled_back": 0, "incomplete": 0, "unrecovered": []}
        for name in self._list_pending_journals():
            jp = self.settings.journals_dir / name
            summary["processed"] += 1
            try:
                journal = json.loads(jp.read_text(encoding="utf-8"))
                if journal.get("op") not in {"add_paper", "organize_papers"}:
                    raise ValueError("Unknown journal operation")
                errors = self._undo_journal_state(journal)
                journal.update(status="rollback_incomplete" if errors else "rolled_back", unrecovered=errors)
                _atomic_write_json_file(jp, journal)
            except Exception as exc:
                errors = [f"Cannot recover journal {name}: {exc}"]
            if errors:
                summary["incomplete"] += 1
                summary["unrecovered"].extend(errors)
            else:
                summary["rolled_back"] += 1
        return summary

    def _commit_archive(
        self,
        op: str,
        root: Path,
        moves: List[Tuple[ParsedPaper, Path, Path, str, int]],
        copy: bool,
        progress_cb: Optional[Callable[[str], None]] = None,
    ) -> Dict[int, Path]:
        """Use the same write-ahead journal for single and batch filing."""
        complete, drift = self.store.get_paper_index_state()
        if any(p.doc_id in drift for p, *_ in moves):
            self.store.rebuild_bm25_index()
            complete = self.store.get_complete_indexed_docs()
        existing = self.store.get_indexed_doc_ids() | set(self.store.manifest["papers"]["completed_docs"])
        papers = {p.doc_id: p for p, *_ in moves}
        pre = {}
        chunks, spans = [], {}
        upgrades = set()
        for did, paper in papers.items():
            if did in existing and did not in complete:
                raise RuntimeError(
                    f"Inconsistent index for {paper.filename}. Run index_papers on the source folder "
                    f"with -p {self.profile.name} before filing."
                )
            if did in complete and complete[did]["index_digest"] != paper_digest(paper.chunks):
                upgrades.add(did)
            if did not in complete or did in upgrades:
                if not paper.chunks:
                    raise ValueError(f"No extractable text: {paper.filename}")
                start = len(chunks)
                chunks.extend(paper.chunks)
                spans[did] = slice(start, len(chunks))
        embeddings = {}
        if chunks:
            if progress_cb:
                progress_cb(f"Pre-embedding {len(spans)} new paper(s) before moving files...")
            vectors = self._get_embedder().encode_documents([f"Title: {c.title}\n{c.text}" for c in chunks])
            if len(vectors) != len(chunks):
                raise RuntimeError("Incomplete embedding batch. Files remain unchanged.")
            embeddings = {did: vectors[span] for did, span in spans.items()}

        # Upgrade a partial scan or an older title parser in place before the first file move.
        if upgrades:
            try:
                for did in sorted(upgrades):
                    paper = papers[did]
                    old = complete[did]
                    path = Path(old["file_path"])
                    if not _matches_index(path, did):
                        path = Path(paper.file_path)
                    if not _matches_index(path, did):
                        raise RuntimeError(f"Paper changed before filing: {path}")
                    for chunk in paper.chunks:
                        chunk.file_path, chunk.filename = str(path), path.name
                    self.store.upsert_paper_doc_incremental(paper.chunks, embeddings.pop(did), topic=old["topic"])
            finally:
                self.store.rebuild_bm25_index()
            complete = self.store.get_complete_indexed_docs()
            if not upgrades.issubset(complete):
                raise RuntimeError("Cannot verify upgraded document index before filing.")
        for did in papers:
            pre[did] = {"was_complete": did in complete, "old_entry": complete.get(did)}

        jp = self.settings.journals_dir / f"{op}_{time.time_ns()}_{uuid.uuid4().hex[:6]}.json"
        journal = {
            "op": op, "profile": self.profile.name, "collection": self.store.manifest["papers"]["collection"],
            "root": str(root), "copy": copy, "status": "in_progress", "pre_state": pre,
            "planned": [
                {"doc_id": p.doc_id, "src": str(s), "dest": str(d), "topic": t}
                for p, s, d, t, _ in moves
            ],
            "executed": [], "created_docs": [], "index_updates": [],
        }
        _atomic_write_json_file(jp, journal)
        actual: Dict[int, Path] = {}
        try:
            for paper, src, dest, topic, idx in moves:
                def record_placement(path: Path, stat: os.stat_result, source=src, did=paper.doc_id) -> None:
                    journal["placing"] = {
                        "kind": "copy" if copy else "move", "doc_id": did, "src": str(source),
                        "dest": str(path), "copy": copy, "identity": [stat.st_dev, stat.st_ino],
                    }
                    _atomic_write_json_file(jp, journal)

                # Destination planning reserves source paths to handle rename cycles.
                actual[idx] = _place_file_exclusive(src, dest, paper.doc_id, copy, on_create=record_placement)
                if "placing" in journal:
                    journal["executed"].append(journal.pop("placing"))
                    _atomic_write_json_file(jp, journal)

            # A byte-identical duplicate is preserved on disk but indexed only once.
            seen = set()
            single = op == "add_paper"
            for paper, src, _, topic, idx in moves:
                did, dest = paper.doc_id, actual[idx]
                if _compute_file_id(dest) != did:
                    raise RuntimeError(f"Placed file changed before indexing: {dest}")
                if did in seen:
                    continue
                seen.add(did)
                if did in complete:
                    journal["index_updates"].append(did)
                    _atomic_write_json_file(jp, journal)
                    if not self.store.update_paper_location(did, dest, topic=topic, rebuild_bm25=single):
                        raise RuntimeError(f"Existing paper disappeared during filing: {did}")
                else:
                    journal["created_docs"].append(did)
                    _atomic_write_json_file(jp, journal)
                    for chunk in paper.chunks:
                        chunk.file_path = str(dest)
                        chunk.filename = dest.name
                    write = self.store.upsert_paper_chunks if single else self.store.upsert_paper_doc_incremental
                    write(paper.chunks, embeddings[did], topic=topic)
            if not single:
                self.store.rebuild_bm25_index()
            if not seen.issubset(self.store.get_complete_indexed_docs()):
                raise RuntimeError("Filed documents failed index verification.")
            journal["status"] = "committed"
            _atomic_write_json_file(jp, journal)
        except Exception as exc:
            errors = self._undo_journal_state(journal)
            journal.update(status="rollback_incomplete" if errors else "rolled_back", unrecovered=errors, error=str(exc))
            _atomic_write_json_file(jp, journal)
            raise RuntimeError(f"{op} failed ({journal['status']}). Journal saved at {jp}. Cause: {exc}") from exc
        try:
            jp.unlink(missing_ok=True)
        except OSError:
            pass  # Recovery skips committed journals.
        return actual

    @_serialized_write
    def add_paper(
        self,
        pdf_path: Path | str,
        topics: Sequence[str],
        target_dir: Optional[Path | str] = None,
        dry_run: bool = False,
        copy: bool = False,
        classify_mode: Optional[str] = None,
    ) -> dict:
        if pdf_path and Path(str(pdf_path).strip()).is_symlink():
            raise ValueError(f"Select a PDF instead of a symbolic link: {pdf_path}")
        src = _validate_file_path(pdf_path)
        parsed = parse_pdf(src, chunk_size=self.settings.chunk_size, overlap=self.settings.chunk_overlap)
        cls = self.classify_papers_batch([parsed], topics, mode=classify_mode)[0]
        # Leave unclassified papers in their original locations.
        if not cls.get("ok") or not cls.get("topic"):
            return {
                **cls,
                "ok": False,
                "src_path": str(src),
                "dest_path": str(src),
                "moved": False,
                "copied": False,
                "dry_run": dry_run,
                "action": "none",
            }
        dest_root = _validate_dir_path(target_dir) if target_dir is not None else src.parent
        planned_dest = self._resolve_dest_path(src, dest_root, cls["topic"])
        actual_dest = planned_dest

        if not dry_run:
            actual_dest = self._commit_archive(
                "add_paper", dest_root, [(parsed, src, planned_dest, cls["topic"], 0)], copy
            )[0]

        flags = self._move_action_flags(src, actual_dest, copy=copy, dry_run=dry_run)
        return {
            **cls,
            "ok": True,
            "src_path": str(src),
            "dest_path": str(actual_dest),
            "dry_run": dry_run,
            **flags,
        }

    @_serialized_write
    def organize_papers(
        self,
        dir_path: Path | str,
        topics: Sequence[str],
        dry_run: bool = False,
        copy: bool = False,
        recursive: bool = False,
        classify_mode: Optional[str] = None,
        progress_cb: Optional[Callable[[str], None]] = None,
    ) -> dict:
        t0 = time.perf_counter()
        root = _validate_dir_path(dir_path)

        pdfs = _pdf_files(root, recursive)
        if not pdfs:
            return {
                "profile": self.profile.name,
                "resolved_dir": str(root),
                "recursive": bool(recursive),
                "total": 0,
                "succeeded": 0,
                "failed": [],
                "items": [],
                "counts": {},
                "dry_run": dry_run,
                "elapsed_s": 0.0,
            }

        if progress_cb:
            progress_cb(f"Parsing {len(pdfs)} PDFs in {root} (recursive={recursive})...")
        parsed_list: List[ParsedPaper] = []
        failed: List[dict] = []
        for p in pdfs:
            try:
                if p.is_symlink() or not p.resolve().is_relative_to(root):
                    raise ValueError(f"Expected a regular PDF inside the selected folder: {p}")
                parsed_list.append(
                    parse_pdf(p, chunk_size=self.settings.chunk_size, overlap=self.settings.chunk_overlap)
                )
            except Exception as exc:
                failed.append({"file": str(p), "filename": p.name, "error": str(exc)})

        # Classify the batch in one model session.
        cls_list = self.classify_papers_batch(parsed_list, topics, mode=classify_mode, progress_cb=progress_cb)

        # Reserve paths of papers already in place before assigning new destinations.
        reserved: set[Path] = set()
        dest_by_idx: Dict[int, Path] = {}
        ok_indices: List[int] = []
        for idx, (parsed, cls) in enumerate(zip(parsed_list, cls_list)):
            if cls.get("ok") and cls.get("topic"):
                ok_indices.append(idx)
                src = Path(parsed.file_path).resolve()
                ideal = root / _sanitize_topic_dirname(cls["topic"]) / src.name
                if ideal == src:
                    dest_by_idx[idx] = src
                    reserved.add(src)
        for idx in ok_indices:
            if idx in dest_by_idx:
                continue
            src = Path(parsed_list[idx].file_path).resolve()
            dest_by_idx[idx] = self._resolve_dest_path(src, root, cls_list[idx]["topic"], reserved=reserved)

        items: List[dict] = []
        counts: Dict[str, int] = {}
        planned_moves: List[Tuple[ParsedPaper, Path, Path, str, int]] = []
        succeeded = 0

        for idx, (parsed, cls) in enumerate(zip(parsed_list, cls_list)):
            src = Path(parsed.file_path).resolve()
            if not cls.get("ok") or not cls.get("topic"):
                err_msg = cls.get("error") or "Classification failed"
                failed.append({"file": str(src), "filename": parsed.filename, "error": err_msg})
                items.append(
                    {
                        **cls,
                        "ok": False,
                        "src_path": str(src),
                        "dest_path": str(src),
                        "moved": False,
                        "copied": False,
                        "dry_run": dry_run,
                        "action": "none",
                    }
                )
                continue

            topic = cls["topic"]
            final_path = dest_by_idx[idx]
            flags = self._move_action_flags(src, final_path, copy=copy, dry_run=dry_run)
            counts[topic] = counts.get(topic, 0) + 1
            succeeded += 1
            item_idx = len(items)
            planned_moves.append((parsed, src, final_path, topic, item_idx))
            items.append(
                {
                    **cls,
                    "ok": True,
                    "src_path": str(src),
                    "dest_path": str(final_path),
                    "dry_run": dry_run,
                    **flags,
                }
            )

        if not dry_run and planned_moves:
            actual = self._commit_archive("organize_papers", root, planned_moves, copy, progress_cb)
            for _, src, _, _, item_idx in planned_moves:
                dest = actual[item_idx]
                items[item_idx]["dest_path"] = str(dest)
                items[item_idx].update(self._move_action_flags(src, dest, copy=copy, dry_run=False))

        return {
            "profile": self.profile.name,
            "resolved_dir": str(root),
            "recursive": bool(recursive),
            "total": len(pdfs),
            "succeeded": succeeded,
            "counts": dict(sorted(counts.items())),
            "dry_run": dry_run,
            "failed": failed,
            "items": items,
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }

    # ------------------------------------------------------------------
    # RAG Paper QA & Multimodal Image VQA
    # ------------------------------------------------------------------
    @_local_session
    def ask_paper(
        self,
        question: str,
        top_k: int = 5,
        enable_thinking: bool = False,
    ) -> dict:
        if self.profile.llm is None:
            raise RuntimeError(
                f"Profile '{self.profile.name}' does not include an LLM. Use --profile pro|mid|api."
            )
        # Retrieve before loading the generator to avoid an extra model swap.
        hits = self.search_paper(question, top_k=top_k)
        if not hits:
            return {"answer": "知识库中未检索到相关论文内容，请先运行 index_papers 建立索引。", "sources": []}
        llm = self._get_llm()
        assert llm is not None

        context_blocks = []
        for h in hits:
            context_blocks.append(
                f"[{h['filename']}, p.{h['page_num']}] (title: {h['title']})\n{h['chunk_text']}"
            )
        context = "\n\n".join(context_blocks)
        system = (
            "You are a helpful research assistant. Answer the user's question strictly based on the "
            "retrieved paper excerpts. Cite sources inline as [filename, p.X]. Reply in the same "
            "language as the user's question."
        )
        prompt = f"Question: {question}\n\nRetrieved Paper Excerpts:\n{context}\n\nAnswer concisely and accurately:"
        answer = llm.generate_text(
            prompt,
            system=system,
            max_new_tokens=640,
            enable_thinking=enable_thinking,
        )
        return {
            "answer": answer,
            "sources": [
                {
                    "filename": h["filename"],
                    "file_path": h["file_path"],
                    "title": h["title"],
                    "page_num": h["page_num"],
                    "matched_pages": h["matched_pages"],
                    "score": h["score"],
                    "snippet": h["snippet"],
                }
                for h in hits
            ],
        }

    @_local_session
    def ask_image(
        self,
        image_path: Path | str,
        question: str,
        enable_thinking: bool = False,
    ) -> str:
        if not question.strip():
            raise ValueError("Image question cannot be blank.")
        p = _validate_file_path(image_path)
        with Image.open(p) as img:
            img.verify()
        llm = self._get_llm()
        if llm is None:
            raise RuntimeError(
                f"Profile '{self.profile.name}' does not include a VLM. Use --profile pro|mid|api."
            )
        return llm.generate_with_image(
            p,
            prompt=question,
            max_new_tokens=512,
            enable_thinking=enable_thinking,
        )

    # ------------------------------------------------------------------
    # Stats & cleanup
    # ------------------------------------------------------------------
    @_local_session
    def stats(self) -> dict:
        s = self.store.get_stats()
        cov = self.get_image_caption_coverage()
        s.update(
            {
                "profile_description": self.profile.description,
                "device": self.device,
                "embedder": self.profile.embedder.local_key,
                "reranker": self.profile.reranker.local_key if self.profile.reranker else None,
                "vision": self.profile.vision.local_key,
                "llm": self.profile.llm.local_key if self.profile.llm else None,
                "use_bm25": self.profile.use_bm25,
                "use_caption_hybrid": self.profile.use_caption_hybrid,
                "classify_mode": self.profile.classify_mode,
                "effective_caption_count": cov["effective_caption_count"],
                "caption_model": cov["target_model"],
                "caption_models": cov["models"],
                "pending_journals": self._list_pending_journals(),
                "loaded_models": self.manager.loaded_summary(),
            }
        )
        return s

    def close(self) -> None:
        with self.store.session_lock:
            self.manager.evict_all()
