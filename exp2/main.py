"""Paper and image management CLI. JSON goes to stdout and diagnostics to stderr."""

from __future__ import annotations

from contextlib import nullcontext
import json
import sys
from pathlib import Path
from typing import List, Optional

import typer
from chromadb.errors import ChromaError
from typer.core import TyperGroup
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

# Resolve project imports when launched from another directory.
_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.assistant import MultimodalAssistant, _validate_dir_path, exclusive_output, validate_output_path  # noqa: E402
from src.config import PROFILES  # noqa: E402

class JsonGroup(TyperGroup):
    """Preserve the JSON contract for errors raised before the command callback."""
    def main(self, args=None, **kwargs):
        argv = list(sys.argv[1:] if args is None else args)
        if "--json" not in argv or "--help" in argv or not kwargs.get("standalone_mode", True):
            return super().main(args=args, **kwargs)
        kwargs["standalone_mode"] = False
        try:
            code = super().main(args=argv, **kwargs)
        except Exception as exc:
            message = exc.format_message() if hasattr(exc, "format_message") else str(exc)
            _print_json({"ok": False, "error": message or type(exc).__name__})
            raise SystemExit(2) from None
        if code:
            raise SystemExit(code)
        return code


app = typer.Typer(
    cls=JsonGroup,
    name="multimodal-agent",
    help="Local Multimodal AI Agent for Paper Management, Semantic Search, Image Retrieval & VQA.",
    no_args_is_help=True,
    add_completion=False,
)
console = Console()
err_console = Console(stderr=True)


def _parse_topics(topics: str) -> List[str]:
    normalized = topics.replace("，", ",")
    parsed = [t.strip() for t in normalized.split(",") if t.strip()]
    if not parsed:
        raise typer.BadParameter('Please provide at least one topic via --topics "Topic1,Topic2".')
    return parsed


def _make_assistant(profile: Optional[str]) -> MultimodalAssistant:
    return MultimodalAssistant(profile_name=profile)


def _print_json(data: object) -> None:
    """Write a single JSON document to stdout."""
    print(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False))


def _handle_cli_error(exc: Exception, json_out: bool) -> None:
    if json_out:
        _print_json({"ok": False, "error": str(exc)})
    else:
        err_console.print(Text.assemble(("Error: ", "bold red"), str(exc)))
    raise typer.Exit(code=1)


def _print_failed_table(title: str, failed: list[dict]) -> None:
    if not failed:
        return
    ft = Table(title=title, border_style="red")
    ft.add_column("File", style="yellow")
    ft.add_column("Reason", style="red")
    for item in failed:
        fname = item.get("filename") or Path(item.get("file", "")).name or item.get("file", "")
        ft.add_row(str(fname), str(item.get("error", "")))
    console.print(ft)


_CLI_HANDLED_ERRORS = (
    ChromaError,
    OSError,
    ValueError,
    RuntimeError,
    typer.BadParameter,
)


@app.command("index_papers")
def cmd_index_papers(
    dir_path: str = typer.Argument(..., help="Directory containing PDF papers to index."),
    profile: Optional[str] = typer.Option(None, "--profile", "-p", help=f"Profile: {'|'.join(PROFILES)}"),
    rebuild: bool = typer.Option(False, "--rebuild", help="Atomically rebuild paper index via versioned manifest swap."),
    recursive: bool = typer.Option(True, "--recursive/--no-recursive", help="Scan subdirectories recursively."),
    json_out: bool = typer.Option(False, "--json", help="Print raw JSON output."),
) -> None:
    """Index academic PDF papers into ChromaDB + BM25."""
    assistant: Optional[MultimodalAssistant] = None
    try:
        assistant = _make_assistant(profile)
        res = assistant.index_papers(
            dir_path=dir_path,
            rebuild=rebuild,
            recursive=recursive,
            progress_cb=(None if json_out else lambda msg: err_console.print(f"[dim]{msg}[/dim]")),
        )
        if json_out:
            _print_json(res)
            return
        table = Table(title=f"Paper Index Summary ({res.get('profile')})")
        table.add_column("Metric", style="cyan")
        table.add_column("Value", style="green")
        for k in ("embedder", "total_pdfs", "indexed", "skipped", "duplicates", "relocated", "pruned", "bm25_repaired", "chunks", "elapsed_s"):
            if k in res:
                table.add_row(k, str(res[k]))
        if res.get("failed"):
            table.add_row("failed", f"[red]{len(res['failed'])}[/red]")
        console.print(table)
        if res.get("warning"):
            console.print(f"[yellow]{res['warning']}[/yellow]")
        _print_failed_table("Failed / Skipped PDFs", res.get("failed") or [])
    except typer.Exit:
        raise
    except _CLI_HANDLED_ERRORS as exc:
        _handle_cli_error(exc, json_out)
    finally:
        if assistant is not None:
            assistant.close()


@app.command("index_images")
def cmd_index_images(
    dir_path: str = typer.Argument(..., help="Directory containing images to index."),
    profile: Optional[str] = typer.Option(None, "--profile", "-p", help=f"Profile: {'|'.join(PROFILES)}"),
    caption: Optional[bool] = typer.Option(
        None,
        "--caption/--no-caption",
        help="Generate & index bilingual VLM captions (defaults to profile setting).",
    ),
    caption_limit: Optional[int] = typer.Option(None, "--caption-limit", help="Max new captions to generate in this run."),
    caption_model: Optional[str] = typer.Option(
        None,
        "--caption-model",
        help="Optional VLM override for captioning (e.g. qwen3.5-4b or qwen3.5-9b).",
    ),
    rebuild: bool = typer.Option(False, "--rebuild", help="Atomically rebuild image index via versioned manifest swap."),
    recursive: bool = typer.Option(True, "--recursive/--no-recursive", help="Scan subdirectories recursively."),
    json_out: bool = typer.Option(False, "--json", help="Print raw JSON output."),
) -> None:
    """Index local images with CLIP/SigLIP2 visual embeddings and optional VLM bilingual captions."""
    assistant: Optional[MultimodalAssistant] = None
    try:
        assistant = _make_assistant(profile)
        res = assistant.index_images(
            dir_path=dir_path,
            caption=caption,
            rebuild=rebuild,
            recursive=recursive,
            caption_limit=caption_limit,
            caption_model_override=caption_model,
            progress_cb=(None if json_out else lambda msg: err_console.print(f"[dim]{msg}[/dim]")),
        )
        if json_out:
            _print_json(res)
            return
        table = Table(title=f"Image Index Summary ({res.get('profile')})")
        table.add_column("Metric", style="cyan")
        table.add_column("Value", style="green")
        for k in ("vision_model", "total_images", "indexed", "duplicates", "pruned", "captioned_new", "captions_total", "elapsed_s"):
            if k in res:
                table.add_row(k, str(res[k]))
        if res.get("failed"):
            table.add_row("failed", f"[red]{len(res['failed'])}[/red]")
        console.print(table)
        if res.get("warning"):
            console.print(f"[yellow]{res['warning']}[/yellow]")
        _print_failed_table("Failed / Unreadable Images", res.get("failed") or [])
    except typer.Exit:
        raise
    except _CLI_HANDLED_ERRORS as exc:
        _handle_cli_error(exc, json_out)
    finally:
        if assistant is not None:
            assistant.close()


@app.command("search_paper")
def cmd_search_paper(
    query: str = typer.Argument(..., help="Natural language search query (Chinese or English)."),
    profile: Optional[str] = typer.Option(None, "--profile", "-p", help=f"Profile: {'|'.join(PROFILES)}"),
    top_k: int = typer.Option(5, "--top-k", "-k", help="Number of papers to return."),
    files_only: bool = typer.Option(False, "--files-only", help="Print only matched file paths (JSON array with --json)."),
    use_bm25: Optional[bool] = typer.Option(None, "--bm25/--no-bm25", help="Override BM25 hybrid fusion."),
    use_rerank: Optional[bool] = typer.Option(None, "--rerank/--no-rerank", help="Override cross-encoder/Qwen3 reranker."),
    json_out: bool = typer.Option(False, "--json", help="Print raw JSON output."),
) -> None:
    """Semantic + hybrid search over indexed academic papers."""
    assistant: Optional[MultimodalAssistant] = None
    try:
        assistant = _make_assistant(profile)
        hits = assistant.search_paper(
            query=query,
            top_k=top_k,
            files_only=files_only,
            use_bm25=use_bm25,
            use_rerank=use_rerank,
        )
        if files_only:
            if json_out:
                _print_json([h["file_path"] for h in hits])
                return
            if not hits:
                err_console.print("[yellow]No matching papers found. Run index_papers first.[/yellow]")
                return
            for h in hits:
                print(h["file_path"])
            return
        if json_out:
            _print_json(hits)
            return
        if not hits:
            console.print("[yellow]No matching papers found. Run index_papers first.[/yellow]")
            return

        console.print(Panel.fit(Text.assemble(
            ("Query: ", "bold"), query, "  |  ", (f"profile={assistant.profile.name}", "cyan")
        )))
        for i, h in enumerate(hits, start=1):
            pages = ",".join(str(p) for p in h["matched_pages"][:6])
            topic_badge = f" [{h['topic']}]" if h.get("topic") else ""
            src_tag = h.get("score_source", "")
            # Panel titles are clipped to one line. Keep all data in the wrapping body.
            body = Text.assemble(
                ("File: ", "bold"), h["filename"], topic_badge, "\n",
                (f"score={h['score']:.4f} ({src_tag})", "cyan"), f"   pages=[{pages}]\n",
                ("Title: ", "bold"), h.get("title") or h["filename"], "\n",
                ("Path: ", "bold"), h["file_path"], "\n",
                (f"Snippet (p.{h['page_num']}): ", "bold"), h["snippet"],
            )
            console.print(Panel(body, title=f"#{i}", title_align="left", border_style="blue"))
    except typer.Exit:
        raise
    except _CLI_HANDLED_ERRORS as exc:
        _handle_cli_error(exc, json_out)
    finally:
        if assistant is not None:
            assistant.close()


@app.command("search_image")
def cmd_search_image(
    query: str = typer.Argument(..., help="Natural language image description (Chinese or English)."),
    profile: Optional[str] = typer.Option(None, "--profile", "-p", help=f"Profile: {'|'.join(PROFILES)}"),
    top_k: int = typer.Option(5, "--top-k", "-k", help="Number of images to return."),
    save_grid: Optional[str] = typer.Option(None, "--save-grid", help="Save contact-sheet visualization PNG to this path."),
    visual_weight: float = typer.Option(0.65, "--visual-weight", help="Weight for visual encoder vs caption similarity."),
    use_caption: Optional[bool] = typer.Option(None, "--caption-hybrid/--no-caption-hybrid", help="Override caption hybrid search."),
    json_out: bool = typer.Option(False, "--json", help="Print raw JSON output."),
) -> None:
    """Text-to-image semantic search (with optional VLM caption hybrid fusion)."""
    assistant: Optional[MultimodalAssistant] = None
    try:
        assistant = _make_assistant(profile)
        hits = assistant.search_image(
            query=query,
            top_k=top_k,
            save_grid=save_grid,
            visual_weight=visual_weight,
            use_caption=use_caption,
        )
        if json_out:
            _print_json(hits)
            return
        if not hits:
            console.print("[yellow]No matching images found. Run index_images first.[/yellow]")
            return

        table = Table(title=Text(f"Image Search Results: {query} (profile={assistant.profile.name})"))
        table.add_column("#", style="dim", width=3)
        table.add_column("File", style="cyan")
        table.add_column("Score", style="green")
        table.add_column("Visual", style="magenta")
        table.add_column("Caption", style="yellow")
        table.add_column("Path")
        for i, h in enumerate(hits, start=1):
            vis = f"{h['visual_score']:.4f}" if h.get("visual_score") is not None else "-"
            cap = f"{h['caption_score']:.4f}" if h.get("caption_score") is not None else "-"
            table.add_row(str(i), h["filename"], f"{h['score']:.4f}", vis, cap, h["file_path"])
        console.print(table)
        if save_grid:
            console.print(f"[green]Saved contact sheet:[/green] {save_grid}")
    except typer.Exit:
        raise
    except _CLI_HANDLED_ERRORS as exc:
        _handle_cli_error(exc, json_out)
    finally:
        if assistant is not None:
            assistant.close()


@app.command("add_paper")
def cmd_add_paper(
    pdf_path: str = typer.Argument(..., help="Path to a single PDF paper."),
    topics: str = typer.Option(..., "--topics", "-t", help='Comma-separated topic list, e.g. "CV,NLP,RL".'),
    profile: Optional[str] = typer.Option(None, "--profile", "-p", help=f"Profile: {'|'.join(PROFILES)}"),
    target_dir: Optional[str] = typer.Option(None, "--target-dir", help="Destination root folder (defaults to PDF parent)."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Preview classification without moving files."),
    copy: bool = typer.Option(False, "--copy", help="Copy instead of moving the PDF."),
    classify_mode: Optional[str] = typer.Option(None, "--mode", help="Override classify mode: llm|reranker|embedding."),
    json_out: bool = typer.Option(False, "--json", help="Print raw JSON output."),
) -> None:
    """Classify a single PDF into one topic, archive it into its subfolder, and update the index."""
    assistant: Optional[MultimodalAssistant] = None
    try:
        assistant = _make_assistant(profile)
        parsed_topics = _parse_topics(topics)
        res = assistant.add_paper(
            pdf_path=pdf_path,
            topics=parsed_topics,
            target_dir=target_dir,
            dry_run=dry_run,
            copy=copy,
            classify_mode=classify_mode,
        )
        if json_out:
            _print_json(res)
            if not res.get("ok"):
                raise typer.Exit(code=1)
            return
        if not res.get("ok"):
            err_console.print(
                Panel(
                    f"[bold]File:[/bold] {res['src_path']}\n"
                    f"[bold]Error:[/bold] [red]{res.get('error') or 'Classification failed'}[/red]\n"
                    "[dim]Original file was left untouched.[/dim]",
                    title="add_paper FAILED",
                    border_style="red",
                )
            )
            raise typer.Exit(code=1)
        tag = " (DRY RUN)" if dry_run else ""
        console.print(
            Panel(
                f"[bold]Title:[/bold] {res['title']}\n"
                f"[bold]Topic:[/bold] [green]{res['topic']}[/green]  (conf={res['confidence']:.3f}, method={res['method']})\n"
                f"[bold]Action:[/bold] {res.get('action')} (moved={res.get('moved')}, copied={res.get('copied')})\n"
                f"[bold]Reason:[/bold] {res.get('reason', '')}\n"
                f"[bold]From:[/bold] {res['src_path']}\n"
                f"[bold]To:[/bold]   {res['dest_path']}",
                title=f"add_paper{tag}",
                border_style="green",
            )
        )
    except typer.Exit:
        raise
    except _CLI_HANDLED_ERRORS as exc:
        _handle_cli_error(exc, json_out)
    finally:
        if assistant is not None:
            assistant.close()


@app.command("organize_papers")
def cmd_organize_papers(
    dir_path: str = typer.Argument(..., help="Directory containing PDFs to organize."),
    topics: str = typer.Option(..., "--topics", "-t", help='Comma-separated topic list, e.g. "CV,NLP,Multimodal,Generative,RL".'),
    profile: Optional[str] = typer.Option(None, "--profile", "-p", help=f"Profile: {'|'.join(PROFILES)}"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Preview topic assignments without moving files."),
    copy: bool = typer.Option(False, "--copy", help="Copy PDFs instead of moving them."),
    recursive: bool = typer.Option(False, "--recursive", help="Scan subdirectories recursively."),
    classify_mode: Optional[str] = typer.Option(None, "--mode", help="Override classify mode: llm|reranker|embedding."),
    save_report: Optional[str] = typer.Option(None, "--save-report", help="Optional path to save JSON report (new .json file)."),
    json_out: bool = typer.Option(False, "--json", help="Print raw JSON output."),
) -> None:
    """Batch-classify PDFs into topic subfolders and synchronize the search index."""
    assistant: Optional[MultimodalAssistant] = None
    try:
        assistant = _make_assistant(profile)
        parsed_topics = _parse_topics(topics)
        report_path: Optional[Path] = None
        if save_report is not None:
            # Validate the report path before filing begins.
            root_p = _validate_dir_path(dir_path)
            paths = root_p.rglob("*") if recursive else root_p.iterdir()
            forbidden = [p for p in paths if p.suffix.lower() == ".pdf"]
            report_path = validate_output_path(
                save_report,
                allowed_exts={".json"},
                forbidden_paths=forbidden,
            )

        with exclusive_output(report_path) if report_path else nullcontext() as report:
            res = assistant.organize_papers(
                dir_path=dir_path,
                topics=parsed_topics,
                dry_run=dry_run,
                copy=copy,
                recursive=recursive,
                classify_mode=classify_mode,
                progress_cb=(None if json_out else lambda msg: err_console.print(f"[dim]{msg}[/dim]")),
            )
            if report is not None:
                report.write(json.dumps(res, ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8"))
        if json_out:
            _print_json(res)
            return

        summary = Table(title=f"Organize Summary ({res['profile']}{' - DRY RUN' if dry_run else ''})")
        summary.add_column("Topic", style="cyan")
        summary.add_column("Count", style="green")
        for topic, cnt in res["counts"].items():
            summary.add_row(topic, str(cnt))
        summary.add_row("[bold]SUCCEEDED[/bold]", f"[bold]{res.get('succeeded', 0)} / {res['total']}[/bold]  ({res['elapsed_s']}s)")
        if res.get("failed"):
            summary.add_row("[bold red]FAILED[/bold red]", f"[bold red]{len(res['failed'])}[/bold red]")
        console.print(summary)

        ok_items = [it for it in res["items"] if it.get("ok", True)]
        if ok_items:
            detail = Table(title="Per-Paper Classification (first 20)")
            detail.add_column("File", style="cyan")
            detail.add_column("Topic", style="green")
            detail.add_column("Conf", style="magenta")
            detail.add_column("Action", style="dim")
            for item in ok_items[:20]:
                detail.add_row(item["filename"], str(item["topic"]), f"{item['confidence']:.2f}", str(item.get("action", "")))
            console.print(detail)

        _print_failed_table("Failed / Kept Untouched PDFs", res.get("failed") or [])
    except typer.Exit:
        raise
    except _CLI_HANDLED_ERRORS as exc:
        _handle_cli_error(exc, json_out)
    finally:
        if assistant is not None:
            assistant.close()


@app.command("ask_paper")
def cmd_ask_paper(
    question: str = typer.Argument(..., help="Question about the indexed papers."),
    profile: Optional[str] = typer.Option(None, "--profile", "-p", help=f"Profile: {'|'.join(PROFILES)}"),
    top_k: int = typer.Option(5, "--top-k", "-k", help="Number of papers to retrieve as context."),
    think: bool = typer.Option(False, "--think", help="Enable Qwen3.5 thinking mode."),
) -> None:
    """Grounded RAG Q&A over indexed papers with citations."""
    assistant: Optional[MultimodalAssistant] = None
    try:
        assistant = _make_assistant(profile)
        res = assistant.ask_paper(question=question, top_k=top_k, enable_thinking=think)
        console.print(Panel(res["answer"], title=f"Answer ({assistant.profile.name})", border_style="green"))
        if res["sources"]:
            table = Table(title="Sources")
            table.add_column("File", style="cyan")
            table.add_column("Page", style="yellow")
            table.add_column("Score", style="green")
            for s in res["sources"]:
                table.add_row(s["filename"], str(s["page_num"]), f"{s['score']:.4f}")
            console.print(table)
    except typer.Exit:
        raise
    except _CLI_HANDLED_ERRORS as exc:
        _handle_cli_error(exc, False)
    finally:
        if assistant is not None:
            assistant.close()


@app.command("ask_image")
def cmd_ask_image(
    image_path: str = typer.Argument(..., help="Path to an image file."),
    question: str = typer.Argument(..., help="Question about the image."),
    profile: Optional[str] = typer.Option(None, "--profile", "-p", help=f"Profile: {'|'.join(PROFILES)}"),
    think: bool = typer.Option(False, "--think", help="Enable Qwen3.5 thinking mode."),
) -> None:
    """Direct multimodal VQA on a local image."""
    assistant: Optional[MultimodalAssistant] = None
    try:
        assistant = _make_assistant(profile)
        ans = assistant.ask_image(image_path=image_path, question=question, enable_thinking=think)
        console.print(Panel(ans, title=f"VQA ({Path(image_path).name})", border_style="magenta"))
    except typer.Exit:
        raise
    except _CLI_HANDLED_ERRORS as exc:
        _handle_cli_error(exc, False)
    finally:
        if assistant is not None:
            assistant.close()


@app.command("recover")
def cmd_recover(
    profile: Optional[str] = typer.Option(None, "--profile", "-p", help="Profile owning the interrupted operation."),
    json_out: bool = typer.Option(False, "--json", help="Print raw JSON output."),
) -> None:
    """Roll back this profile's interrupted filing operations. Check stats first."""
    assistant = None
    try:
        assistant = _make_assistant(profile)
        result = assistant.recover_pending_journals()
        result["ok"] = not result["incomplete"]
        if json_out:
            _print_json(result)
        else:
            console.print(result)
        if not result["ok"]:
            raise typer.Exit(code=1)
    except typer.Exit:
        raise
    except _CLI_HANDLED_ERRORS as exc:
        _handle_cli_error(exc, json_out)
    finally:
        if assistant is not None:
            assistant.close()


@app.command("stats")
def cmd_stats(
    profile: Optional[str] = typer.Option(None, "--profile", "-p", help=f"Profile: {'|'.join(PROFILES)}"),
    json_out: bool = typer.Option(False, "--json", help="Print raw JSON output."),
) -> None:
    """Show index statistics and active profile configuration."""
    assistant: Optional[MultimodalAssistant] = None
    try:
        assistant = _make_assistant(profile)
        st = assistant.stats()
        if json_out:
            _print_json(st)
            return
        table = Table(title=f"Assistant Stats (profile={st['profile']})")
        table.add_column("Key", style="cyan")
        table.add_column("Value", style="green")
        for k in (
            "profile_description",
            "device",
            "embedder",
            "reranker",
            "vision",
            "llm",
            "use_bm25",
            "use_caption_hybrid",
            "classify_mode",
            "paper_count",
            "chunk_count",
            "image_count",
            "caption_count",
            "effective_caption_count",
            "orphan_caption_count",
            "papers_version",
            "images_version",
            "pending_journals",
            "storage_dir",
        ):
            table.add_row(k, str(st.get(k)))
        console.print(table)
        if st["topics"]:
            tt = Table(title="Paper Topics")
            tt.add_column("Topic", style="cyan")
            tt.add_column("Count", style="green")
            for t, c in st["topics"].items():
                tt.add_row(t, str(c))
            console.print(tt)
    except typer.Exit:
        raise
    except _CLI_HANDLED_ERRORS as exc:
        _handle_cli_error(exc, json_out)
    finally:
        if assistant is not None:
            assistant.close()


@app.command("ui")
def cmd_ui(
    host: str = typer.Option("127.0.0.1", "--host", help="Bind host for Gradio UI."),
    port: int = typer.Option(7860, "--port", help="Bind port for Gradio UI."),
    profile: Optional[str] = typer.Option(None, "--profile", "-p", help="Default profile in the Web UI."),
    share: bool = typer.Option(False, "--share", help="Create a public Gradio share link."),
) -> None:
    """Launch the interactive Gradio Web UI."""
    try:
        from app import build_ui, get_launch_kwargs  # type: ignore
    except ImportError:
        err_console.print("[yellow]Could not import the web interface. Check the packages in requirements.txt.[/yellow]")
        raise typer.Exit(code=1) from None
    from src.config import Settings, get_profile
    demo = build_ui(default_profile=get_profile(profile, Settings()).name)
    kwargs = get_launch_kwargs()
    demo.launch(server_name=host, server_port=port, share=share, **kwargs)


if __name__ == "__main__":
    app()
