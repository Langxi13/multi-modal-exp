"""ChromaDB and BM25 indexes with a versioned manifest per profile.

Rebuilds stage new collections, verify their IDs and atomically update the
corresponding manifest section under a profile lock. Incremental scans compare
chunk IDs and metadata to decide which documents need reindexing.
"""

from __future__ import annotations

import contextlib
from functools import wraps
import hashlib
import json
import os
import re
import threading
import time
import uuid
import weakref
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import chromadb
from chromadb.errors import InternalError
import numpy as np
from rank_bm25 import BM25Okapi

from src.config import Settings
from src.pdf_parser import PaperChunk
from src.similarity import unit_vectors

try:
    from filelock import FileLock as _FileLock
except ImportError:
    _FileLock = None  # type: ignore[assignment]

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]")


def _read_vectors(read, **kwargs):
    """A just-created Chroma HNSW reader can briefly be unavailable on first use."""
    for delay in (0.025, 0.075, 0.2):
        try:
            return read(**kwargs)
        except InternalError as exc:
            if "Error creating hnsw segment reader: Nothing found on disk" not in str(exc):
                raise
            time.sleep(delay)
    # Propagate the last read error to the caller.
    return read(**kwargs)


def _index_digest(rows) -> str:
    """Compare the exact input that was embedded, even when stable chunk IDs are reused."""
    h = hashlib.sha256()
    for cid, title, text in sorted(rows):
        h.update(json.dumps([cid, title, text], ensure_ascii=False).encode("utf-8"))
    return h.hexdigest()


def paper_digest(chunks: Sequence[PaperChunk]) -> str:
    return _index_digest((c.chunk_id, c.title, c.text) for c in chunks)


PAPER_CANDIDATES = 150
EXACT_GALLERY_LIMIT = 500
_MAX_EXACT_ROWS = 10_000
_MAX_EXACT_BYTES = 96 * 1024 * 1024


def dense_candidates(scores, chunk_ids, doc_ids, limit=PAPER_CANDIDATES, min_docs=5) -> list[int]:
    """Break ties by stable chunk ID and widen the pool if a long paper crowds out others."""
    order = np.lexsort((chunk_ids, -scores))
    width = min(len(order), limit)
    if width < 1:
        return []
    while width < len(order) and len({doc_ids[i] for i in order[:width]}) < min_docs:
        width = min(len(order), 2 * width)
    return order[:width].tolist()


def tokenize_multilingual(text: str) -> List[str]:
    """Simple multilingual tokenizer handling both English words and Chinese characters/bigrams."""
    tokens = [t.lower() for t in _TOKEN_RE.findall(text or "")]
    if not tokens:
        return []
    out = list(tokens)
    cjk_runs = re.findall(r"[\u4e00-\u9fff]{2,}", text or "")
    for run in cjk_runs:
        for i in range(len(run) - 1):
            out.append(run[i : i + 2])
    return out


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[str]],
    weights: Optional[Sequence[float]] = None,
    k: int = 60,
) -> Dict[str, float]:
    if weights is None:
        weights = [1.0] * len(ranked_lists)
    scores: Dict[str, float] = {}
    for lst, w in zip(ranked_lists, weights):
        for rank, item_id in enumerate(lst, start=1):
            scores[item_id] = scores.get(item_id, 0.0) + w / (k + rank)
    return scores


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(f"{path.suffix}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        with open(tmp_path, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except Exception:
            pass
        raise


def _atomic_write_json(path: Path, payload: dict) -> None:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    _atomic_write_bytes(path, data)


def _stat_sig(path: Path) -> Optional[Tuple[int, int, int]]:
    try:
        st = path.stat()
        return (st.st_mtime_ns, st.st_size, int(getattr(st, "st_ino", 0)))
    except FileNotFoundError:
        return None


@contextlib.contextmanager
def _interprocess_lock(lock_path: Path, timeout: float = 60.0) -> Iterator[None]:
    """Cross-process lock using filelock when available, else stdlib fcntl/msvcrt."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    if _FileLock is not None:
        with _FileLock(str(lock_path), timeout=timeout):
            yield
        return

    fh = open(lock_path, "a+b")
    try:
        deadline = time.monotonic() + timeout
        if os.name == "nt":
            import msvcrt

            fh.seek(0, os.SEEK_END)
            if fh.tell() == 0:
                fh.write(b"\0")
                fh.flush()
            while True:
                try:
                    fh.seek(0)
                    msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError:
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f"Timed out acquiring lock: {lock_path}") from None
                    time.sleep(0.05)
            try:
                yield
            finally:
                try:
                    fh.seek(0)
                    msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
                except OSError:
                    pass
        else:
            import fcntl

            while True:
                try:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f"Timed out acquiring lock: {lock_path}") from None
                    time.sleep(0.05)
            try:
                yield
            finally:
                try:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
                except OSError:
                    pass
    finally:
        fh.close()


class _LocalChroma:
    """One client per local database. Chroma caches vector segments across client handles."""

    _instances = weakref.WeakValueDictionary()
    _lock = threading.Lock()

    @classmethod
    def open(cls, path: Path):
        with cls._lock:
            path = path.resolve()
            shared = cls._instances.get(path)
            if shared is None:
                shared = cls(path)
                cls._instances[path] = shared
            return shared

    def __init__(self, path: Path):
        self.path = path
        self.lock = threading.RLock()
        self.signatures = {}
        self._connect()

    def _connect(self):
        self.client = chromadb.PersistentClient(path=str(self.path))
        close = getattr(self.client, "close", None)
        self._close = weakref.finalize(self, close) if close else None

    def observe(self, path: Path, signature) -> None:
        """After a foreign commit, get_collection alone still sees the old in-memory HNSW graph."""
        if path in self.signatures and self.signatures[path] != signature:
            if self._close is None:
                raise RuntimeError("External index update. Restart this process or use chromadb 1.5.9 or later.")
            self._close()
            self._connect()
            self.signatures.clear()
        self.signatures[path] = signature


def _store_session(method):
    """Hold the shared database lock for the call, ahead of any profile lock."""
    @wraps(method)
    def guarded(self, *args, **kwargs):
        with self.session_lock:
            return method(self, *args, **kwargs)
    return guarded


class VectorStore:
    """Manages profile-isolated ChromaDB collections + BM25 behind an atomic version manifest."""

    def __init__(self, settings: Settings, profile_name: str):
        self.settings = settings
        self.profile_name = profile_name
        settings.ensure_dirs()
        self._db = _LocalChroma.open(settings.chroma_dir)
        self.session_lock = self._db.lock
        self.manifest_path = settings.manifests_dir / f"{profile_name}.json"
        self.manifest_backup_path = settings.manifests_dir / f"{profile_name}.json.bak"
        self.lock_path = settings.manifests_dir / f"{profile_name}.lock"
        self._manifest_sig: Optional[Tuple[int, int, int]] = None
        self._paper_vectors = None
        self._image_vectors = {}

        with self.session_lock, self._profile_lock():
            self.manifest = self._load_or_bootstrap_manifest_locked()
            self._db.observe(self.manifest_path, self._manifest_sig)
            self._bind_active_handles()

    @property
    def client(self):
        return self._db.client

    # ------------------------------------------------------------------
    # Profile locks, manifest validation and refresh
    # ------------------------------------------------------------------
    def _profile_lock(self, timeout: float = 60.0):
        return _interprocess_lock(self.lock_path, timeout=timeout)

    def _validate_manifest_dict(self, data: object) -> dict:
        if not isinstance(data, dict) or data.get("schema_version") != 2:
            raise ValueError("Missing or unsupported schema_version (expected 2).")
        p_cfg = data.get("papers")
        i_cfg = data.get("images")
        if not isinstance(p_cfg, dict) or not p_cfg.get("collection") or not p_cfg.get("bm25_file"):
            raise ValueError("Manifest 'papers' section missing required fields.")
        if (
            not isinstance(i_cfg, dict)
            or not i_cfg.get("collection")
            or not i_cfg.get("captions_collection")
        ):
            raise ValueError("Manifest 'images' section missing required fields.")
        if data.get("profile") != self.profile_name:
            raise ValueError("Manifest profile mismatch.")
        if not isinstance(p_cfg.get("completed_docs"), dict):
            raise ValueError("Invalid or missing completed_docs.")
        for section, fields in (
            (p_cfg, {"collection": "papers", "bm25_file": "papers"}),
            (i_cfg, {"collection": "images", "captions_collection": "image_captions"}),
        ):
            version = section.get("active_version")
            if not isinstance(version, str) or not re.fullmatch(r"legacy|v_init|v_[a-zA-Z0-9]+", version):
                raise ValueError("Invalid or missing active_version.")
            suffix = "" if version in {"legacy", "v_init"} else f"_{version}"
            for key, prefix in fields.items():
                expected = f"{prefix}_{self.profile_name}{suffix}" + (".json" if key == "bm25_file" else "")
                if section[key] != expected:
                    raise ValueError(f"Unexpected {key} for {self.profile_name}: {section[key]}")
        return data

    def _read_manifest_strict(self) -> Optional[dict]:
        """Return validated manifest dict, None if missing, or raise RuntimeError if corrupt."""
        if not self.manifest_path.exists():
            return None
        try:
            raw = self.manifest_path.read_text(encoding="utf-8")
            parsed = json.loads(raw)
            return self._validate_manifest_dict(parsed)
        except Exception as exc:
            bak_exists = self.manifest_backup_path.exists()
            bak_hint = (
                f"Check the backup at {self.manifest_backup_path}."
                if bak_exists
                else "No backup (.json.bak) found."
            )
            raise RuntimeError(
                f"Corrupt index manifest at {self.manifest_path}: {exc}. {bak_hint}"
            ) from exc

    def _existing_collection_names(self) -> set[str]:
        out: set[str] = set()
        for col in self.client.list_collections():
            out.add(col if isinstance(col, str) else col.name)
        return out

    def _safe_delete_collection(self, name: str) -> None:
        if not name:
            return
        try:
            self.client.delete_collection(name)
        except Exception:
            pass

    def _commit_manifest_locked(self, new_manifest: dict) -> None:
        """Back up previous valid manifest, atomically commit new manifest, update sig."""
        validated = self._validate_manifest_dict(new_manifest)
        if self.manifest_path.exists():
            try:
                old_bytes = self.manifest_path.read_bytes()
                # Only back up if current manifest is valid JSON schema v2
                self._validate_manifest_dict(json.loads(old_bytes.decode("utf-8")))
                _atomic_write_bytes(self.manifest_backup_path, old_bytes)
            except Exception as exc:
                raise RuntimeError(
                    f"Existing manifest at {self.manifest_path} is corrupt; aborting write: {exc}"
                ) from exc
        _atomic_write_json(self.manifest_path, validated)
        self._paper_vectors = None
        self.manifest = validated
        self._manifest_sig = _stat_sig(self.manifest_path)
        self._db.signatures[self.manifest_path] = self._manifest_sig

    def _mark_images_changed_locked(self) -> None:
        self._image_vectors.clear()
        new = dict(self.manifest)
        new["images"] = {**new["images"], "revision": uuid.uuid4().hex}
        self._commit_manifest_locked(new)

    def _bind_active_handles(self) -> None:
        p_cfg = self.manifest["papers"]
        i_cfg = self.manifest["images"]
        try:
            papers = self.client.get_collection(name=p_cfg["collection"])
            images = self.client.get_collection(name=i_cfg["collection"])
            captions = self.client.get_collection(name=i_cfg["captions_collection"])
        except Exception as exc:
            raise RuntimeError(
                f"Cannot open active collections for {self.manifest_path}. Check storage and .json.bak. "
                f"No empty replacement was created. {exc}"
            ) from exc
        self._bound_client = self.client
        self._paper_vectors = None
        self._image_vectors.clear()
        self.papers_col, self.images_col, self.captions_col = papers, images, captions
        self.bm25_path = self.settings.bm25_dir / p_cfg["bm25_file"]

    def _refresh_locked(self) -> bool:
        """Re-read manifest from disk if modified or missing in memory; re-bind handles if changed."""
        cur_sig = _stat_sig(self.manifest_path)
        if cur_sig is None:
            raise RuntimeError(
                f"Missing index manifest at {self.manifest_path}."
            )
        if cur_sig == self._manifest_sig and self._bound_client is self.client:
            return False
        fresh = self._read_manifest_strict()
        assert fresh is not None
        self._db.observe(self.manifest_path, cur_sig)
        self.manifest = fresh
        self._bind_active_handles()
        self._manifest_sig = cur_sig
        return True

    def _refresh_if_stale(self) -> None:
        cur_sig = _stat_sig(self.manifest_path)
        if cur_sig != self._manifest_sig or self._bound_client is not self.client:
            with self.session_lock, self._profile_lock():
                self._refresh_locked()

    @_store_session
    def refresh(self) -> None:
        self._refresh_if_stale()

    def _build_completed_docs_from_col(self, col) -> Dict[str, dict]:
        res = col.get(include=["metadatas"])
        ids = res.get("ids") or []
        metas = res.get("metadatas") or []
        grouped: Dict[str, dict] = {}
        for cid, m in zip(ids, metas):
            if not m or "doc_id" not in m:
                continue
            did = m["doc_id"]
            if did not in grouped:
                grouped[did] = {
                    "file_path": m.get("file_path", ""),
                    "filename": m.get("filename", ""),
                    "topic": m.get("topic", ""),
                    "expected_chunk_ids": [],
                    "complete": True,
                }
            grouped[did]["expected_chunk_ids"].append(cid)
        return grouped

    def _load_or_bootstrap_manifest_locked(self) -> dict:
        existing_manifest = self._read_manifest_strict()
        if existing_manifest is not None:
            self._manifest_sig = _stat_sig(self.manifest_path)
            return existing_manifest

        # Adopt unversioned collections when creating the first manifest.
        existing = self._existing_collection_names()
        legacy_papers = f"papers_{self.profile_name}"
        legacy_images = f"images_{self.profile_name}"
        legacy_caps = f"image_captions_{self.profile_name}"
        legacy_bm25 = f"papers_{self.profile_name}.json"

        prefixes = tuple(f"{s}_v_" for s in (legacy_papers, legacy_images, legacy_caps))
        if self.manifest_backup_path.exists() or any(name.startswith(prefixes) for name in existing):
            raise RuntimeError(
                f"Missing manifest at {self.manifest_path} for an existing versioned index. "
                f"Check {self.manifest_backup_path} and active collections before restoring."
            )
        papers_col_name = legacy_papers
        papers_col = self.client.get_or_create_collection(
            name=papers_col_name, metadata={"hnsw:space": "cosine"}
        )
        completed_docs = self._build_completed_docs_from_col(papers_col) if papers_col.count() > 0 else {}

        images_col_name = legacy_images
        caps_col_name = legacy_caps
        self.client.get_or_create_collection(name=images_col_name, metadata={"hnsw:space": "cosine"})
        self.client.get_or_create_collection(name=caps_col_name, metadata={"hnsw:space": "cosine"})

        manifest = {
            "schema_version": 2,
            "profile": self.profile_name,
            "papers": {
                "active_version": "legacy" if legacy_papers in existing else "v_init",
                "collection": papers_col_name,
                "bm25_file": legacy_bm25,
                "completed_docs": completed_docs,
                "previous": None,
            },
            "images": {
                "active_version": "legacy" if legacy_images in existing else "v_init",
                "collection": images_col_name,
                "captions_collection": caps_col_name,
                "previous": None,
            },
        }
        _atomic_write_json(self.manifest_path, manifest)
        self._manifest_sig = _stat_sig(self.manifest_path)
        return manifest

    def _retire_version(self, previous: Optional[dict]) -> None:
        """Remove unreferenced collections and BM25 data from the retired version."""
        if not previous or not str(previous.get("active_version", "")).startswith("v_"):
            return
        version = previous["active_version"]
        if not re.fullmatch(r"v_[a-zA-Z0-9]+", version):
            return
        for key, prefix in (("collection", "papers" if "bm25_file" in previous else "images"),
                            ("captions_collection", "image_captions")):
            expected = f"{prefix}_{self.profile_name}_{version}"
            if previous.get(key) == expected and all(
                expected not in (cfg.get(key), (cfg.get("previous") or {}).get(key))
                for cfg in (self.manifest["papers"], self.manifest["images"])
            ):
                self._safe_delete_collection(expected)
        name = f"papers_{self.profile_name}_{version}.json"
        if previous.get("bm25_file") == name and name not in {
            self.manifest["papers"]["bm25_file"], (self.manifest["papers"].get("previous") or {}).get("bm25_file"),
        }:
            try:
                (self.settings.bm25_dir / name).unlink(missing_ok=True)
            except OSError:
                pass

    def _write_bm25_atomic(self, payload: dict, path: Optional[Path] = None) -> None:
        _atomic_write_json(path or self.bm25_path, payload)

    def _build_bm25_payload(self, ids: List[str], docs: List[str], metas: List[dict]) -> dict:
        return {
            "ids": ids,
            "docs": docs,
            "metas": metas,
            "tokens": [tokenize_multilingual(f"{m.get('title','')} {d}") for d, m in zip(docs, metas)],
        }

    # ------------------------------------------------------------------
    # Reset helpers (section-scoped & locked)
    # ------------------------------------------------------------------
    @_store_session
    def reset_papers(self) -> None:
        ver = f"v_{uuid.uuid4().hex[:10]}"
        new_col = f"papers_{self.profile_name}_{ver}"
        new_bm25 = f"papers_{self.profile_name}_{ver}.json"
        self.client.create_collection(name=new_col, metadata={"hnsw:space": "cosine"})
        _atomic_write_json(self.settings.bm25_dir / new_bm25, self._build_bm25_payload([], [], []))
        with self._profile_lock():
            self._refresh_locked()
            new_m = json.loads(json.dumps(self.manifest))
            new_m["papers"] = {
                "active_version": ver,
                "collection": new_col,
                "bm25_file": new_bm25,
                "completed_docs": {},
                "previous": {
                    "active_version": self.manifest["papers"]["active_version"],
                    "collection": self.manifest["papers"]["collection"],
                    "bm25_file": self.manifest["papers"]["bm25_file"],
                },
            }
            self._commit_manifest_locked(new_m)
            self._bind_active_handles()

    @_store_session
    def reset_images(self) -> None:
        ver = f"v_{uuid.uuid4().hex[:10]}"
        new_img = f"images_{self.profile_name}_{ver}"
        new_cap = f"image_captions_{self.profile_name}_{ver}"
        self.client.create_collection(name=new_img, metadata={"hnsw:space": "cosine"})
        self.client.create_collection(name=new_cap, metadata={"hnsw:space": "cosine"})
        with self._profile_lock():
            self._refresh_locked()
            new_m = json.loads(json.dumps(self.manifest))
            new_m["images"] = {
                "active_version": ver,
                "collection": new_img,
                "captions_collection": new_cap,
                "previous": {
                    "active_version": self.manifest["images"]["active_version"],
                    "collection": self.manifest["images"]["collection"],
                    "captions_collection": self.manifest["images"]["captions_collection"],
                },
            }
            self._commit_manifest_locked(new_m)
            self._bind_active_handles()

    # ------------------------------------------------------------------
    # Atomic updates to individual manifest sections
    # ------------------------------------------------------------------
    @_store_session
    def replace_papers_atomic(
        self,
        chunks: List[PaperChunk],
        embeddings: np.ndarray,
        topics_per_chunk: List[str],
        batch_size: int = 256,
    ) -> None:
        """Write brand-new versioned Chroma collection + BM25, verify IDs, then atomically flip `papers` section."""
        if not chunks:
            raise ValueError("Rebuilding the paper index requires at least one text chunk.")
        ver = f"v_{uuid.uuid4().hex[:10]}"
        new_col_name = f"papers_{self.profile_name}_{ver}"
        new_bm25_name = f"papers_{self.profile_name}_{ver}.json"
        new_bm25_path = self.settings.bm25_dir / new_bm25_name
        new_col = self.client.create_collection(name=new_col_name, metadata={"hnsw:space": "cosine"})
        try:
            ids = [c.chunk_id for c in chunks]
            docs = [c.text for c in chunks]
            metas = [
                {
                    "doc_id": c.doc_id,
                    "filename": c.filename,
                    "file_path": c.file_path,
                    "title": c.title,
                    "page_num": int(c.page_num),
                    "chunk_idx": int(c.chunk_idx),
                    "topic": t,
                }
                for c, t in zip(chunks, topics_per_chunk)
            ]
            emb_list = embeddings.astype(np.float32).tolist()
            for i in range(0, len(ids), batch_size):
                new_col.upsert(
                    ids=ids[i : i + batch_size],
                    embeddings=emb_list[i : i + batch_size],
                    documents=docs[i : i + batch_size],
                    metadatas=metas[i : i + batch_size],
                )
            actual_ids = set(new_col.get(include=[])["ids"] or [])
            if actual_ids != set(ids):
                raise RuntimeError(
                    f"Staging paper collection ID mismatch: got {len(actual_ids)}, expected {len(set(ids))}"
                )
            bm25_payload = self._build_bm25_payload(ids, docs, metas)
            self._write_bm25_atomic(bm25_payload, path=new_bm25_path)

            completed_docs: Dict[str, dict] = {}
            for c, t in zip(chunks, topics_per_chunk):
                entry = completed_docs.get(c.doc_id)
                if entry is None:
                    entry = {
                        "file_path": c.file_path,
                        "filename": c.filename,
                        "topic": t,
                        "expected_chunk_ids": [],
                        "complete": True,
                    }
                    completed_docs[c.doc_id] = entry
                entry["expected_chunk_ids"].append(c.chunk_id)

            # Take the interprocess lock only for the merge so other processes can stage images.
            with self._profile_lock():
                self._refresh_locked()
                retired = self.manifest["papers"].get("previous")
                prev_snapshot = {
                    "active_version": self.manifest["papers"]["active_version"],
                    "collection": self.manifest["papers"]["collection"],
                    "bm25_file": self.manifest["papers"]["bm25_file"],
                }
                new_manifest = json.loads(json.dumps(self.manifest))
                new_manifest["papers"] = {
                    "active_version": ver,
                    "collection": new_col_name,
                    "bm25_file": new_bm25_name,
                    "completed_docs": completed_docs,
                    "previous": prev_snapshot,
                }
                self._commit_manifest_locked(new_manifest)
                self._bind_active_handles()
                self._retire_version(retired)
        except Exception:
            if self.manifest["papers"]["collection"] == new_col_name:
                self._manifest_sig = None  # Retry binding without deleting the committed collection.
                raise
            self._safe_delete_collection(new_col_name)
            try:
                new_bm25_path.unlink(missing_ok=True)
            except Exception:
                pass
            raise

    @_store_session
    def replace_images_atomic(
        self,
        ids: List[str],
        embeddings: np.ndarray,
        metadatas: List[dict],
        documents: List[str],
        cap_ids: Optional[List[str]] = None,
        cap_embs: Optional[np.ndarray] = None,
        captions: Optional[List[str]] = None,
        cap_metas: Optional[List[dict]] = None,
        batch_size: int = 256,
    ) -> None:
        """Write brand-new versioned image + caption collections, verify IDs, then atomically flip `images` section."""
        if not ids:
            raise ValueError("Rebuilding the image index requires at least one image.")
        ver = f"v_{uuid.uuid4().hex[:10]}"
        new_img_name = f"images_{self.profile_name}_{ver}"
        new_cap_name = f"image_captions_{self.profile_name}_{ver}"
        new_img = self.client.create_collection(name=new_img_name, metadata={"hnsw:space": "cosine"})
        new_cap = self.client.create_collection(name=new_cap_name, metadata={"hnsw:space": "cosine"})
        try:
            emb_list = embeddings.astype(np.float32).tolist()
            for i in range(0, len(ids), batch_size):
                new_img.upsert(
                    ids=ids[i : i + batch_size],
                    embeddings=emb_list[i : i + batch_size],
                    documents=documents[i : i + batch_size],
                    metadatas=metadatas[i : i + batch_size],
                )
            actual_img_ids = set(new_img.get(include=[])["ids"] or [])
            if actual_img_ids != set(ids):
                raise RuntimeError(
                    f"Staging image collection ID mismatch: got {len(actual_img_ids)}, expected {len(set(ids))}"
                )
            if cap_ids and cap_embs is not None and captions is not None and cap_metas is not None:
                cemb_list = cap_embs.astype(np.float32).tolist()
                for i in range(0, len(cap_ids), batch_size):
                    new_cap.upsert(
                        ids=cap_ids[i : i + batch_size],
                        embeddings=cemb_list[i : i + batch_size],
                        documents=captions[i : i + batch_size],
                        metadatas=cap_metas[i : i + batch_size],
                    )
                actual_cap_ids = set(new_cap.get(include=[])["ids"] or [])
                if actual_cap_ids != set(cap_ids):
                    raise RuntimeError(
                        f"Staging caption collection ID mismatch: got {len(actual_cap_ids)}, expected {len(set(cap_ids))}"
                    )

            # Take the interprocess lock only for the merge so other processes can stage papers.
            with self._profile_lock():
                self._refresh_locked()
                retired = self.manifest["images"].get("previous")
                prev_snapshot = {
                    "active_version": self.manifest["images"]["active_version"],
                    "collection": self.manifest["images"]["collection"],
                    "captions_collection": self.manifest["images"]["captions_collection"],
                }
                new_manifest = json.loads(json.dumps(self.manifest))
                new_manifest["images"] = {
                    "active_version": ver,
                    "collection": new_img_name,
                    "captions_collection": new_cap_name,
                    "previous": prev_snapshot,
                }
                self._commit_manifest_locked(new_manifest)
                self._bind_active_handles()
                self._retire_version(retired)
        except Exception:
            if self.manifest["images"]["collection"] == new_img_name:
                self._manifest_sig = None
                raise
            self._safe_delete_collection(new_img_name)
            self._safe_delete_collection(new_cap_name)
            raise

    # ------------------------------------------------------------------
    # Incremental paper indexing
    # ------------------------------------------------------------------
    def get_indexed_doc_ids(self) -> set[str]:
        return set(self.get_indexed_docs().keys())

    @_store_session
    def get_indexed_docs(self) -> Dict[str, dict]:
        """Return doc_id -> representative file metadata from active Chroma collection."""
        self._refresh_if_stale()
        res = self.papers_col.get(include=["metadatas"])
        docs: Dict[str, dict] = {}
        for m in res.get("metadatas") or []:
            if not m or "doc_id" not in m:
                continue
            did = m["doc_id"]
            if did not in docs:
                docs[did] = {
                    "doc_id": did,
                    "file_path": m.get("file_path", ""),
                    "filename": m.get("filename", ""),
                    "topic": m.get("topic", ""),
                }
        return docs

    @_store_session
    def get_paper_doc_manifest_entry(self, doc_id: str) -> Optional[dict]:
        self._refresh_if_stale()
        entry = self.manifest.get("papers", {}).get("completed_docs", {}).get(doc_id)
        if not isinstance(entry, dict):
            return None
        return json.loads(json.dumps(entry))

    @_store_session
    def get_paper_index_state(self) -> Tuple[Dict[str, dict], Dict[str, dict]]:
        """Check exact per-document chunk sets once. Separate BM25-only repairs from re-encoding."""
        self._refresh_if_stale()
        bm = self._load_bm25_no_refresh() or {}
        completed = self.manifest["papers"]["completed_docs"]
        if not completed:
            return {}, {}
        raw = self.papers_col.get(include=["metadatas", "documents"])

        def by_doc(ids, metas, texts):
            result = {}
            for cid, meta, text in zip(ids, metas, texts):
                if not meta or not meta.get("doc_id"):
                    continue
                result.setdefault(meta["doc_id"], {})[cid] = (
                    meta.get("file_path", ""), meta.get("topic", ""), meta.get("filename", ""),
                    meta.get("page_num"), meta.get("chunk_idx"), meta.get("title"), text,
                )
            return result

        dense = by_doc(raw.get("ids") or [], raw.get("metadatas") or [], raw.get("documents") or [])
        sparse = by_doc(bm.get("ids", []), bm.get("metas", []), bm.get("docs", []))
        # A truncated or stale token list makes sparse search incorrect even if IDs still match.
        bad_tokens = {
            m["doc_id"] for m, text, tokens in zip(bm.get("metas", []), bm.get("docs", []), bm.get("tokens", []))
            if tokens != tokenize_multilingual(f"{m.get('title', '')} {text}")
        }
        verified, drifted = {}, {}
        orphans = not sparse.keys() <= dense.keys()
        for did, entry in completed.items():
            if not isinstance(entry, dict) or not entry.get("complete"):
                continue
            ids = entry.get("expected_chunk_ids") or []
            rows = dense.get(did, {})
            if not ids or len(ids) != len(rows) or set(ids) != rows.keys():
                continue
            target = (entry.get("file_path", ""), entry.get("topic", ""), entry.get("filename", ""))
            if any(row[:3] != target for row in rows.values()):
                continue
            group = verified if not orphans and did not in bad_tokens and sparse.get(did) == rows else drifted
            group[did] = {
                "doc_id": did, "file_path": target[0], "topic": target[1], "filename": target[2],
                "expected_chunk_ids": list(ids),
                "index_digest": _index_digest((cid, row[-2], row[-1]) for cid, row in rows.items()),
            }
        return verified, drifted

    def get_complete_indexed_docs(self) -> Dict[str, dict]:
        return self.get_paper_index_state()[0]

    def get_bm25_out_of_sync_docs(self) -> Dict[str, dict]:
        return self.get_paper_index_state()[1]

    @_store_session
    def upsert_paper_doc_incremental(
        self,
        chunks: List[PaperChunk],
        embeddings: np.ndarray,
        topic: str = "",
        batch_size: int = 256,
    ) -> None:
        """Verify all batches before marking the document complete."""
        if not chunks:
            return
        doc_id = chunks[0].doc_id
        with self._profile_lock():
            self._refresh_locked()
            if len(embeddings) != len(chunks) or any(c.doc_id != doc_id for c in chunks):
                raise ValueError("Expected one complete document with one vector per chunk.")
            old = _read_vectors(
                self.papers_col.get,
                where={"doc_id": doc_id}, include=["documents", "metadatas", "embeddings"]
            )
            old_ids = set(old["ids"])
            ids = [c.chunk_id for c in chunks]
            docs = [c.text for c in chunks]
            metas = [
                {
                    "doc_id": c.doc_id,
                    "filename": c.filename,
                    "file_path": c.file_path,
                    "title": c.title,
                    "page_num": int(c.page_num),
                    "chunk_idx": int(c.chunk_idx),
                    "topic": topic,
                }
                for c in chunks
            ]
            def write(keys, vectors, texts, metadata):
                for start in range(0, len(keys), batch_size):
                    batch = slice(start, start + batch_size)
                    self.papers_col.upsert(
                        ids=keys[batch], embeddings=vectors[batch].tolist(),
                        documents=texts[batch], metadatas=metadata[batch],
                    )

            try:
                write(ids, embeddings.astype(np.float32), docs, metas)
                obsolete = old_ids.difference(ids)
                if obsolete:
                    self.papers_col.delete(ids=list(obsolete))
                actual = set(self.papers_col.get(where={"doc_id": doc_id}, include=[])["ids"] or [])
                if actual != set(ids):
                    raise RuntimeError(f"Incomplete write for doc_id={doc_id}: {len(actual)}/{len(ids)} chunks")
                new_m = json.loads(json.dumps(self.manifest))
                new_m["papers"]["completed_docs"][doc_id] = {
                    "file_path": chunks[0].file_path,
                    "filename": chunks[0].filename,
                    "topic": topic,
                    "expected_chunk_ids": ids,
                    "complete": True,
                }
                self._commit_manifest_locked(new_m)
            except Exception:
                # Keep the previous pages available for rollback.
                current = set(self.papers_col.get(where={"doc_id": doc_id}, include=[])["ids"] or [])
                if current - old_ids:
                    self.papers_col.delete(ids=list(current - old_ids))
                if old_ids:
                    write(old["ids"], np.asarray(old["embeddings"]), old["documents"], old["metadatas"])
                raise

    @_store_session
    def upsert_paper_chunks(
        self,
        chunks: List[PaperChunk],
        embeddings: np.ndarray,
        topic: str = "",
        batch_size: int = 256,
    ) -> None:
        if not chunks:
            return
        self.upsert_paper_doc_incremental(chunks, embeddings, topic=topic, batch_size=batch_size)
        self.rebuild_bm25_index()

    @_store_session
    def remove_paper_docs(self, doc_ids: Sequence[str], rebuild_bm25: bool = True) -> int:
        if not doc_ids:
            return 0
        with self._profile_lock():
            self._refresh_locked()
            removed = 0
            new_m = json.loads(json.dumps(self.manifest))
            comp = new_m["papers"].setdefault("completed_docs", {})
            for did in doc_ids:
                res = self.papers_col.get(where={"doc_id": did}, include=[])
                ids = res.get("ids") or []
                if ids:
                    self.papers_col.delete(ids=ids)
                    removed += 1
                comp.pop(did, None)
            self._commit_manifest_locked(new_m)
        if rebuild_bm25:
            self.rebuild_bm25_index()
        return removed

    def _rebuild_bm25_index_locked(self) -> None:
        res = self.papers_col.get(include=["documents", "metadatas"])
        ids = res.get("ids") or []
        docs = res.get("documents") or []
        metas = res.get("metadatas") or []
        self._write_bm25_atomic(self._build_bm25_payload(ids, docs, metas))

    @_store_session
    def rebuild_bm25_index(self) -> None:
        with self._profile_lock():
            self._refresh_locked()
            self._rebuild_bm25_index_locked()

    def _load_bm25_no_refresh(self) -> Optional[dict]:
        if not self.bm25_path.exists():
            # A missing cache makes this a write. Recheck after acquiring the profile lock.
            with self._profile_lock():
                self._refresh_locked()
                if not self.bm25_path.exists():
                    if not self.papers_col.count():
                        return None
                    self._rebuild_bm25_index_locked()
        try:
            payload = json.loads(self.bm25_path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict):
                return None
            # Validate parallel arrays before sparse ranking.
            fields = ("ids", "metas", "docs", "tokens")
            if not all(isinstance(payload.get(k), list) for k in fields):
                return None
            size = len(payload["ids"])
            if (any(len(payload[k]) != size for k in fields)
                    or len(set(payload["ids"])) != size
                    or not all(isinstance(m, dict) and m.get("doc_id") for m in payload["metas"])
                    or not all(isinstance(s, str) for s in payload["docs"])
                    or not all(isinstance(t, list) for t in payload["tokens"])):
                return None
            return payload
        except (OSError, ValueError, TypeError):
            return None

    @_store_session
    def _load_bm25(self) -> Optional[dict]:
        self._refresh_if_stale()
        return self._load_bm25_no_refresh()

    @_store_session
    def update_paper_location(self, doc_id: str, new_path: Path, topic: str, rebuild_bm25: bool = True) -> int:
        """Keep ChromaDB, manifest, and BM25 metadata synchronized after moving a PDF."""
        resolved = str(Path(new_path).resolve())
        fname = Path(new_path).name
        with self._profile_lock():
            self._refresh_locked()
            res = self.papers_col.get(where={"doc_id": doc_id}, include=["metadatas"])
            ids = res.get("ids") or []
            metas = res.get("metadatas") or []
            if not ids:
                return 0
            new_metas = []
            for m in metas:
                updated = dict(m)
                updated["file_path"] = resolved
                updated["filename"] = fname
                updated["topic"] = topic
                new_metas.append(updated)
            self.papers_col.update(ids=ids, metadatas=new_metas)
            new_m = json.loads(json.dumps(self.manifest))
            comp = new_m["papers"].setdefault("completed_docs", {})
            if doc_id in comp:
                comp[doc_id]["file_path"] = resolved
                comp[doc_id]["filename"] = fname
                comp[doc_id]["topic"] = topic
            self._commit_manifest_locked(new_m)
        if rebuild_bm25:
            self.rebuild_bm25_index()
        return len(ids)

    def _small_paper_index(self, total: int, dim: int):
        """Read actual stored vectors in bounded batches. Invalidate on every local or external commit."""
        if self._paper_vectors is not None:
            ids, doc_ids, matrix = self._paper_vectors
            if matrix.shape == (total, dim):
                return ids, doc_ids, matrix
        ids, doc_ids = [], []
        matrix = np.empty((total, dim), dtype=np.float32)
        batch_size = max(1, min(2048, 1_048_576 // dim))
        for start in range(0, total, batch_size):
            batch = _read_vectors(
                self.papers_col.get,
                limit=batch_size, offset=start, include=["embeddings", "metadatas"]
            )
            vectors = np.asarray(batch["embeddings"], dtype=np.float32)
            if vectors.shape != (min(batch_size, total - start), dim) or not np.isfinite(vectors).all():
                raise RuntimeError("Invalid or changed paper vectors. Check the embedding model and re-index.")
            vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
            matrix[start:start + len(vectors)] = vectors
            ids.extend(batch["ids"])
            doc_ids.extend(m["doc_id"] for m in batch["metadatas"])
        if len(set(ids)) != total or len(doc_ids) != total or self._manifest_sig != _stat_sig(self.manifest_path):
            raise RuntimeError("Paper index changed during reading. Retry the search.")
        self._paper_vectors = (ids, doc_ids, matrix)
        return self._paper_vectors

    @_store_session
    def query_papers_dense(self, query_emb: np.ndarray, n_results: int = 30, min_docs: int = 1) -> List[dict]:
        self._refresh_if_stale()
        total = self.papers_col.count()
        if total == 0 or n_results <= 0:
            return []
        q = np.asarray(query_emb, dtype=np.float32)
        if q.ndim != 1 or not q.size or not np.isfinite(q).all():
            raise ValueError("Expected a nonempty finite query vector.")
        k = min(n_results, total)
        min_docs = min(min_docs, len(self.manifest["papers"]["completed_docs"]))
        if total <= _MAX_EXACT_ROWS and total * q.nbytes <= _MAX_EXACT_BYTES:
            # Use exact scores for small indexes to keep retrieval stable across processes.
            ids, doc_ids, matrix = self._small_paper_index(total, q.size)
            scores = np.einsum("ij,j->i", matrix, q / max(float(np.linalg.norm(q)), 1e-12))
            indices = dense_candidates(scores, ids, doc_ids, k, min_docs)
            selected = [ids[i] for i in indices]
            result = self.papers_col.get(ids=selected, include=["documents", "metadatas"])
            rows = {cid: (doc, meta) for cid, doc, meta in zip(
                result["ids"], result["documents"], result["metadatas"]
            )}
            if len(rows) != len(selected) or self._manifest_sig != _stat_sig(self.manifest_path):
                raise RuntimeError("Paper index changed during reading. Retry the search.")
            return [
                {"chunk_id": ids[i], "text": rows[ids[i]][0],
                 "meta": rows[ids[i]][1], "dense_score": float(scores[i])}
                for i in indices
            ]

        # Keep approximate retrieval for large libraries without materializing their embeddings.
        while True:
            res = _read_vectors(
                self.papers_col.query,
                query_embeddings=[q.tolist()], n_results=k,
                include=["documents", "metadatas", "distances"],
            )
            out = [
                {"chunk_id": cid, "text": doc, "meta": meta, "dense_score": float(1.0 - dist)}
                for cid, doc, meta, dist in zip(
                    res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]
                )
            ]
            if k >= total or len({h["meta"]["doc_id"] for h in out}) >= min_docs:
                return sorted(out, key=lambda h: (-h["dense_score"], h["chunk_id"]))
            k = min(total, 2 * k)

    @_store_session
    def query_papers_bm25(self, query: str, n_results: int = 30) -> List[dict]:
        payload = self._load_bm25()
        if not payload or not payload["ids"]:
            return []
        q_tokens = tokenize_multilingual(query)
        if not q_tokens:
            return []
        bm25 = BM25Okapi(payload["tokens"])
        scores = bm25.get_scores(q_tokens)
        top_idx = np.lexsort((payload["ids"], -scores))[: min(n_results, len(scores))]
        out = []
        for i in top_idx:
            if scores[i] <= 0:
                continue
            out.append(
                {
                    "chunk_id": payload["ids"][i],
                    "text": payload["docs"][i],
                    "meta": payload["metas"][i],
                    "bm25_score": float(scores[i]),
                }
            )
        return out

    # ------------------------------------------------------------------
    # Images and bilingual captions
    # ------------------------------------------------------------------
    @_store_session
    def get_indexed_images(self) -> Dict[str, dict]:
        self._refresh_if_stale()
        res = self.images_col.get(include=["metadatas"])
        ids = res.get("ids") or []
        metas = res.get("metadatas") or []
        return {iid: (m or {}) for iid, m in zip(ids, metas)}

    @_store_session
    def get_caption_records(self) -> Dict[str, dict]:
        self._refresh_if_stale()
        res = self.captions_col.get(include=["documents", "metadatas"])
        ids = res.get("ids") or []
        docs = res.get("documents") or []
        metas = res.get("metadatas") or []
        return {
            iid: {"caption": doc or "", "meta": meta or {}}
            for iid, doc, meta in zip(ids, docs, metas)
        }

    @_store_session
    def get_effective_caption_ids(self, expected_model: Optional[str] = None) -> set[str]:
        self._refresh_if_stale()
        live_imgs = set(self.images_col.get(include=[])["ids"] or [])
        if not live_imgs:
            return set()
        cap_res = self.captions_col.get(include=["metadatas"])
        out: set[str] = set()
        for iid, meta in zip(cap_res.get("ids") or [], cap_res.get("metadatas") or []):
            if iid not in live_imgs:
                continue
            if expected_model and (meta or {}).get("caption_model") != expected_model:
                continue
            out.add(iid)
        return out

    @_store_session
    def remove_image_ids(self, image_ids: Sequence[str]) -> int:
        """Delete matching images and captions and return the number of images removed."""
        if not image_ids:
            return 0
        id_list = list(dict.fromkeys(image_ids))
        with self._profile_lock():
            self._refresh_locked()
            existing_img = set(self.images_col.get(ids=id_list, include=[])["ids"] or [])
            existing_cap = set(self.captions_col.get(ids=id_list, include=[])["ids"] or [])
            if existing_cap:
                self.captions_col.delete(ids=sorted(existing_cap))
            if existing_img:
                self.images_col.delete(ids=sorted(existing_img))
            if existing_cap or existing_img:
                self._mark_images_changed_locked()
            return len(existing_img)

    @_store_session
    def prune_orphan_and_mismatched_captions(
        self,
        valid_img_ids: set[str],
        expected_model: Optional[str] = None,
        scope_ids: Optional[set[str]] = None,
    ) -> dict:
        """Remove orphaned captions and those from a different model when specified."""
        with self._profile_lock():
            self._refresh_locked()
            cap_res = self.captions_col.get(include=["metadatas"])
            orphan_ids: List[str] = []
            mismatch_ids: List[str] = []
            for iid, meta in zip(cap_res.get("ids") or [], cap_res.get("metadatas") or []):
                if iid not in valid_img_ids:
                    orphan_ids.append(iid)
                elif expected_model and (scope_ids is None or iid in scope_ids):
                    if (meta or {}).get("caption_model") != expected_model:
                        mismatch_ids.append(iid)
            to_delete = list(dict.fromkeys(orphan_ids + mismatch_ids))
            if to_delete:
                self.captions_col.delete(ids=to_delete)
                self._mark_images_changed_locked()
            return {
                "pruned_orphans": len(orphan_ids),
                "pruned_mismatched": len(mismatch_ids),
            }

    @_store_session
    def upsert_images(
        self,
        ids: List[str],
        embeddings: np.ndarray,
        metadatas: List[dict],
        documents: Optional[List[str]] = None,
    ) -> None:
        if not ids:
            return
        with self._profile_lock():
            self._refresh_locked()
            docs = documents if documents is not None else [m.get("filename", "") for m in metadatas]
            self.images_col.upsert(
                ids=ids,
                embeddings=embeddings.astype(np.float32).tolist(),
                documents=docs,
                metadatas=metadatas,
            )
            self._mark_images_changed_locked()

    @_store_session
    def upsert_image_captions(
        self,
        ids: List[str],
        embeddings: np.ndarray,
        captions: List[str],
        metadatas: List[dict],
    ) -> None:
        if not ids:
            return
        with self._profile_lock():
            self._refresh_locked()
            self.captions_col.upsert(
                ids=ids,
                embeddings=embeddings.astype(np.float32).tolist(),
                documents=captions,
                metadatas=metadatas,
            )
            self._mark_images_changed_locked()

    def _query_images(self, col, text_emb: np.ndarray, n_results: int, score_key: str) -> List[dict]:
        total = col.count()
        if not total or n_results <= 0:
            return []
        q = np.asarray(text_emb, dtype=np.float32)
        if q.ndim != 1 or not q.size:
            raise ValueError("Expected a nonempty image query vector.")
        q = unit_vectors(q)
        k = min(n_results, total)

        # Score the entire small gallery to set the range for min-max fusion.
        if total <= EXACT_GALLERY_LIMIT and total * q.nbytes <= _MAX_EXACT_BYTES:
            cached = self._image_vectors.get(col.name)
            if cached is None or cached[3].shape != (total, q.size):
                rows = _read_vectors(col.get, include=["embeddings", "documents", "metadatas"])
                ids, docs, metas = rows["ids"], rows["documents"], rows["metadatas"]
                matrix = np.asarray(rows["embeddings"], dtype=np.float32)
                if (matrix.shape != (total, q.size) or len(set(ids)) != total
                        or len(docs) != total or len(metas) != total):
                    raise RuntimeError("Incomplete or incompatible gallery vectors. Check the image index.")
                if self._manifest_sig != _stat_sig(self.manifest_path):
                    raise RuntimeError("Gallery changed during reading. Retry the search.")
                cached = (ids, docs, metas, unit_vectors(matrix))
                self._image_vectors[col.name] = cached
            ids, docs, metas, matrix = cached
            scores = matrix @ q
            order = sorted(range(total), key=lambda i: (-scores[i], metas[i].get("filename", ""), ids[i]))
            return [
                {"image_id": ids[i], "caption": docs[i], "meta": dict(metas[i]), score_key: float(scores[i])}
                for i in order[:k]
            ]

        res = _read_vectors(
            col.query,
            query_embeddings=[q.tolist()], n_results=k, include=["documents", "metadatas", "distances"]
        )
        return [
            {"image_id": iid, "caption": doc, "meta": meta, score_key: float(1.0 - distance)}
            for iid, doc, meta, distance in zip(
                res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]
            )
        ]

    @_store_session
    def query_images_visual(self, text_emb: np.ndarray, n_results: int = 50) -> List[dict]:
        self._refresh_if_stale()
        return self._query_images(self.images_col, text_emb, n_results, "visual_score")

    @_store_session
    def query_images_caption(self, text_emb: np.ndarray, n_results: int = 50) -> List[dict]:
        self._refresh_if_stale()
        return self._query_images(self.captions_col, text_emb, n_results, "caption_score")

    # ------------------------------------------------------------------
    # Stats
    # ------------------------------------------------------------------
    @_store_session
    def get_stats(self) -> dict:
        self._refresh_if_stale()
        p_res = self.papers_col.get(include=["metadatas"])
        p_metas = p_res.get("metadatas") or []
        docs: Dict[str, dict] = {}
        for m in p_metas:
            if m and "doc_id" in m and m["doc_id"] not in docs:
                docs[m["doc_id"]] = m
        topics: Dict[str, int] = {}
        for m in docs.values():
            t = m.get("topic") or "(unassigned)"
            topics[t] = topics.get(t, 0) + 1
        live_img_ids = set(self.images_col.get(include=[])["ids"] or [])
        cap_ids = list(self.captions_col.get(include=[])["ids"] or [])
        orphan_caps = sum(1 for cid in cap_ids if cid not in live_img_ids)
        return {
            "profile": self.profile_name,
            "paper_count": len(docs),
            "chunk_count": len(p_metas),
            "topics": dict(sorted(topics.items())),
            "image_count": len(live_img_ids),
            "caption_count": len(cap_ids),
            "orphan_caption_count": orphan_caps,
            "papers_version": self.manifest["papers"]["active_version"],
            "images_version": self.manifest["images"]["active_version"],
            "storage_dir": str(self.settings.chroma_dir),
        }
