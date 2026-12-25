"""Download and verify the papers in papers.csv and the COCO128 images.

Keep original PDFs in papers_raw and working copies in papers_workspace.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import time
import tempfile
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PAPER_LIST = Path(__file__).resolve().with_name("papers.csv")
EXP2_HOME = Path(os.environ.get("EXP2_HOME", str(PROJECT_ROOT))).resolve()
DATA_DIR = EXP2_HOME / "data"
PAPERS_RAW_DIR = DATA_DIR / "papers_raw"
PAPERS_WS_DIR = DATA_DIR / "papers_workspace"
IMAGES_DIR = DATA_DIR / "images"
COCO_ZIP = DATA_DIR / "coco128.zip"
COCO_URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip"

EXPECTED_DOMAINS = [
    ("CV", 10),
    ("NLP", 10),
    ("Multimodal", 10),
    ("Generative", 10),
    ("RL_Embodied", 10),
]

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"
)


def slugify_title(title: str, max_len: int = 80) -> str:
    # Normalize special characters for filenames.
    cleaned = title.replace("π₀", "pi0").replace("π", "pi").replace("₀", "0")
    cleaned = re.sub(r"[^A-Za-z0-9]+", "_", cleaned).strip("_")
    if len(cleaned) > max_len:
        cleaned = cleaned[:max_len].rstrip("_")
    return cleaned or "paper"


def load_papers(path: Path) -> List[dict]:
    """Load the papers in the appendix order used for classification groups."""
    with path.open(encoding="utf-8-sig", newline="") as source:
        rows = list(csv.DictReader(source))
    domain_list = [name for name, count in EXPECTED_DOMAINS for _ in range(count)]
    if len(rows) != len(domain_list):
        raise ValueError(f"Expected {len(domain_list)} papers in {path}, found {len(rows)}")

    papers = []
    seen = set()
    for idx, (row, exp_domain) in enumerate(zip(rows, domain_list), start=1):
        arxiv_id = (row.get("arxiv_id") or "").strip()
        title = (row.get("title") or "").strip()
        if not re.fullmatch(r"\d{4}\.\d{4,5}", arxiv_id) or arxiv_id in seen or not title or None in row:
            raise ValueError(f"Invalid or duplicate paper in {path} at row {idx + 1}")
        seen.add(arxiv_id)
        filename = f"{arxiv_id}_{slugify_title(title)}.pdf"
        papers.append(
            {
                "index": idx,
                "arxiv_id": arxiv_id,
                "title": title,
                "url": f"https://arxiv.org/pdf/{arxiv_id}",
                "filename": filename,
                "expected_domain": exp_domain,
            }
        )
    return papers


def build_opener(proxy: Optional[str]) -> urllib.request.OpenerDirector:
    handlers = []
    if proxy:
        handlers.append(urllib.request.ProxyHandler({"http": proxy, "https": proxy}))
    return urllib.request.build_opener(*handlers)


def validate_pdf(path: Path, min_bytes: int = 20_000) -> Tuple[bool, str, int]:
    if not path.exists():
        return False, "missing", 0
    size = path.stat().st_size
    if size < min_bytes:
        return False, f"too_small({size})", size
    with open(path, "rb") as f:
        header = f.read(16)
    if not header.startswith(b"%PDF-"):
        return False, f"bad_header({header[:8]!r})", size
    return True, "ok", size


def count_pdf_pages(path: Path) -> Optional[int]:
    try:
        import fitz  # PyMuPDF

        with fitz.open(path) as doc:
            return len(doc)
    except Exception:
        pass
    try:
        from pypdf import PdfReader

        return len(PdfReader(str(path)).pages)
    except Exception:
        return None


def download_file_with_retry(
    url: str,
    dest: Path,
    opener: urllib.request.OpenerDirector,
    is_pdf: bool = False,
    min_bytes: int = 20_000,
    max_retries: int = 4,
    timeout: int = 60,
) -> Dict:
    if is_pdf:
        ok, reason, size = validate_pdf(dest, min_bytes=min_bytes)
        if ok:
            return {"status": "cached", "bytes": size, "attempts": 0, "error": None}
    elif dest.exists() and dest.stat().st_size >= min_bytes:
        return {"status": "cached", "bytes": dest.stat().st_size, "attempts": 0, "error": None}

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    last_err = None

    for attempt in range(1, max_retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with opener.open(req, timeout=timeout) as resp:
                status_code = getattr(resp, "status", 200)
                if status_code >= 400:
                    raise urllib.error.HTTPError(url, status_code, f"HTTP {status_code}", resp.headers, None)
                with open(tmp, "wb") as out:
                    shutil.copyfileobj(resp, out, length=64 * 1024)

            if is_pdf:
                ok, reason, size = validate_pdf(tmp, min_bytes=min_bytes)
                if not ok:
                    raise ValueError(f"PDF validation failed: {reason}")
            else:
                size = tmp.stat().st_size
                if size < min_bytes:
                    raise ValueError(f"File too small: {size} bytes")

            os.replace(tmp, dest)
            return {"status": "downloaded", "bytes": size, "attempts": attempt, "error": None}
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"
            if tmp.exists():
                tmp.unlink(missing_ok=True)
            if attempt < max_retries:
                time.sleep(min(2.0 ** attempt, 12.0))

    return {"status": "failed", "bytes": 0, "attempts": max_retries, "error": last_err}


def _sha1_file(path: Path) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        while True:
            blk = f.read(1024 * 1024)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest()


def _replace_with_copy(src: Path, dst: Path) -> None:
    with tempfile.NamedTemporaryFile(dir=dst.parent, delete=False) as fh:
        temp = Path(fh.name)
    try:
        shutil.copy2(src, temp)
        os.replace(temp, dst)
    finally:
        temp.unlink(missing_ok=True)


def sync_workspace_copy(papers: List[dict], reset: bool = False) -> Dict[str, List[str]]:
    """Sync source PDFs while preserving edited and archived copies by default."""
    PAPERS_WS_DIR.mkdir(parents=True, exist_ok=True)
    existing_by_name: Dict[str, List[Path]] = {}
    by_size: Dict[int, List[Path]] = {}
    for fp in sorted(PAPERS_WS_DIR.rglob("*")):
        if fp.suffix.lower() == ".pdf" and fp.is_file() and not fp.is_symlink():
            existing_by_name.setdefault(fp.name, []).append(fp)
            by_size.setdefault(fp.stat().st_size, []).append(fp)

    stats: Dict[str, List[str]] = {
        "copied": [],
        "unchanged": [],
        "preserved_modified": [],
        "preserved_archived": [],
        "missing_raw": [],
    }
    for p in papers:
        fname = p["filename"]
        src = PAPERS_RAW_DIR / fname
        dst = PAPERS_WS_DIR / fname
        if dst.is_symlink():
            stats["preserved_modified"].append(fname)
            continue
        if not src.exists():
            stats["missing_raw"].append(fname)
            continue
        if reset:
            if not dst.exists() or dst.stat().st_size != src.stat().st_size or _sha1_file(dst) != _sha1_file(src):
                _replace_with_copy(src, dst)
                stats["copied"].append(fname)
            else:
                stats["unchanged"].append(fname)
            continue

        matches = existing_by_name.get(fname, [])
        if not matches and not dst.exists():
            # Match renamed files by size and content.
            matches = [fp for fp in by_size.get(src.stat().st_size, []) if _sha1_file(fp) == _sha1_file(src)]
        if dst.is_file():
            if dst.stat().st_size == src.stat().st_size and _sha1_file(dst) == _sha1_file(src):
                stats["unchanged"].append(fname)
            else:
                stats["preserved_modified"].append(fname)
        elif matches:
            # Keep the existing copy in its topic folder.
            stats["preserved_archived"].append(str(matches[0].relative_to(PAPERS_WS_DIR)))
        else:
            try:
                with src.open("rb") as inp, dst.open("xb") as out:
                    shutil.copyfileobj(inp, out)
            except FileExistsError:
                stats["preserved_modified"].append(fname)
            else:
                stats["copied"].append(fname)
    return stats


def extract_and_verify_coco128(zip_path: Path, out_dir: Path) -> Dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    extracted = 0
    preserved_modified = []
    unchanged = 0
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            norm = info.filename.replace("\\", "/")
            if info.is_dir():
                continue
            if "images/train2017/" in norm and norm.lower().endswith((".jpg", ".jpeg", ".png")):
                fname = Path(norm).name
                target = out_dir / fname
                content = zf.read(info)
                try:
                    with target.open("xb") as dst:
                        dst.write(content)
                    extracted += 1
                except FileExistsError:
                    if target.is_symlink() or not target.is_file() or target.read_bytes() != content:
                        preserved_modified.append(fname)
                    else:
                        unchanged += 1

    img_files = sorted(p for p in out_dir.iterdir() if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    readable = 0
    bad_files = []
    for p in img_files:
        try:
            with Image.open(p) as im:
                im.verify()
            readable += 1
        except Exception as exc:
            bad_files.append({"filename": p.name, "error": str(exc)})

    total_bytes = sum(p.stat().st_size for p in img_files)
    return {
        "extracted_count": extracted,
        "unchanged_count": unchanged,
        "preserved_modified": preserved_modified,
        "disk_count": len(img_files),
        "readable_count": readable,
        "bad_files": bad_files,
        "total_bytes": total_bytes,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Download and verify Experiment 2 test datasets.")
    parser.add_argument("--proxy", default=None, help="Optional HTTP/HTTPS proxy URL, e.g. http://127.0.0.1:7892")
    parser.add_argument("--workers", type=int, default=4, help="Concurrent download workers for arXiv PDFs.")
    parser.add_argument("--skip-images", action="store_true")
    parser.add_argument("--skip-papers", action="store_true")
    parser.add_argument(
        "--reset-workspace",
        action="store_true",
        help="Explicitly overwrite modified workspace PDFs with raw master copies.",
    )
    args = parser.parse_args()

    proxy = args.proxy or os.environ.get("HTTPS_PROXY") or os.environ.get("HTTP_PROXY")
    opener = build_opener(proxy)
    print(f"Proxy configured: {bool(proxy)}", flush=True)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    PAPERS_RAW_DIR.mkdir(parents=True, exist_ok=True)

    papers = load_papers(PAPER_LIST)
    manifest_path = DATA_DIR / "papers_manifest.json"
    manifest_path.write_text(json.dumps(papers, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Parsed {len(papers)} papers -> {manifest_path}", flush=True)

    paper_results: List[Dict] = []
    ws_sync = None
    if not args.skip_papers:
        print(f"\n=== Downloading {len(papers)} arXiv PDFs (workers={args.workers}) ===", flush=True)
        t0 = time.time()

        def worker(entry: dict) -> Dict:
            dest = PAPERS_RAW_DIR / entry["filename"]
            res = download_file_with_retry(
                entry["url"],
                dest,
                opener=opener,
                is_pdf=True,
                min_bytes=20_000,
                max_retries=4,
                timeout=90,
            )
            pages = count_pdf_pages(dest) if res["status"] in ("downloaded", "cached") else None
            return {
                "index": entry["index"],
                "arxiv_id": entry["arxiv_id"],
                "title": entry["title"],
                "url": entry["url"],
                "filename": entry["filename"],
                "expected_domain": entry["expected_domain"],
                "pages": pages,
                **res,
            }

        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            futs = [pool.submit(worker, p) for p in papers]
            done = 0
            for fut in as_completed(futs):
                rec = fut.result()
                paper_results.append(rec)
                done += 1
                sz_mb = rec["bytes"] / (1024 ** 2)
                pg = f"{rec['pages']}p" if rec["pages"] is not None else "n/a"
                if rec["status"] == "failed":
                    print(f"  [{done:2d}/50] FAIL  {rec['arxiv_id']} | {rec['error']}", flush=True)
                else:
                    print(f"  [{done:2d}/50] {rec['status']:10s} {rec['arxiv_id']} ({sz_mb:5.2f} MB, {pg}) | {rec['title'][:52]}", flush=True)

        paper_results.sort(key=lambda r: r["index"])
        ws_sync = sync_workspace_copy(papers, reset=args.reset_workspace)
        ok_cnt = sum(1 for r in paper_results if r["status"] in ("downloaded", "cached"))
        fail_cnt = len(paper_results) - ok_cnt
        total_mb = sum(r["bytes"] for r in paper_results) / (1024 ** 2)
        print(
            f"Papers done in {time.time() - t0:.1f}s | OK={ok_cnt}/50 | FAIL={fail_cnt} | "
            f"Total={total_mb:.2f} MB | ws copied={len(ws_sync['copied'])} "
            f"unchanged={len(ws_sync['unchanged'])} preserved_modified={len(ws_sync['preserved_modified'])} "
            f"preserved_archived={len(ws_sync['preserved_archived'])}",
            flush=True,
        )
        if ws_sync["preserved_modified"]:
            print(f"  Preserved modified workspace PDFs: {ws_sync['preserved_modified']}", flush=True)
        if ws_sync["preserved_archived"]:
            print(f"  Preserved archived workspace PDFs: {ws_sync['preserved_archived']}", flush=True)

    image_summary = None
    if not args.skip_images:
        print(f"\n=== Downloading COCO128 from {COCO_URL} ===", flush=True)
        t1 = time.time()
        coco_dl = download_file_with_retry(
            COCO_URL,
            COCO_ZIP,
            opener=opener,
            is_pdf=False,
            min_bytes=1_000_000,
            max_retries=4,
            timeout=120,
        )
        print(f"COCO128 zip: {coco_dl}", flush=True)
        if coco_dl["status"] == "failed":
            image_summary = {"download": coco_dl, "extract": None}
        else:
            ext = extract_and_verify_coco128(COCO_ZIP, IMAGES_DIR)
            image_summary = {"download": coco_dl, "extract": ext}
            if ext["preserved_modified"]:
                print(f"Preserved modified gallery images: {ext['preserved_modified']}", flush=True)
            print(
                f"Images done in {time.time() - t1:.1f}s | extracted={ext['extracted_count']} | "
                f"readable={ext['readable_count']}/{ext['disk_count']} | "
                f"bad={len(ext['bad_files'])} | size={ext['total_bytes'] / (1024 ** 2):.2f} MB",
                flush=True,
            )

    report = {
        "papers": {
            "total": len(papers),
            "ok": sum(1 for r in paper_results if r["status"] in ("downloaded", "cached")),
            "failed": sum(1 for r in paper_results if r["status"] == "failed"),
            "total_bytes": sum(r["bytes"] for r in paper_results),
            "failed_items": [r for r in paper_results if r["status"] == "failed"],
            "items": paper_results,
            "workspace_sync": ws_sync,
        },
        "images": image_summary,
    }
    report_path = DATA_DIR / "download_report.json"
    if report_path.is_file() and (args.skip_papers or args.skip_images):
        previous = json.loads(report_path.read_text(encoding="utf-8"))
        for key, skipped in (("papers", args.skip_papers), ("images", args.skip_images)):
            if skipped and key in previous:
                report[key] = previous[key]
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved download report -> {report_path}", flush=True)

    papers_bad = (not args.skip_papers) and report["papers"]["failed"] > 0
    imgs_bad = (not args.skip_images) and (
        image_summary is None
        or image_summary["extract"] is None
        or image_summary["extract"]["readable_count"] != 128
        or len(image_summary["extract"]["bad_files"]) > 0
        or bool(image_summary["extract"]["preserved_modified"])
    )
    return 1 if (papers_bad or imgs_bad) else 0


if __name__ == "__main__":
    raise SystemExit(main())
