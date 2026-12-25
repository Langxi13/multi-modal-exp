"""Gradio interface for paper and image management."""

from __future__ import annotations

import html
import json
import math
import os
import threading
from pathlib import Path
from typing import Dict, List, Optional

import gradio as gr
import pandas as pd
from PIL import Image, ImageOps

from src.assistant import IMAGE_EXTENSIONS, MultimodalAssistant
from src.config import PROFILES, Settings

CUSTOM_CSS = """
.app-header {
    padding: 14px 18px;
    border-radius: 12px;
    background: linear-gradient(120deg, #1e293b 0%, #0f4c5c 100%);
    color: #f8fafc;
    margin-bottom: 10px;
}
.app-header h1 {
    margin: 0 0 4px 0;
    font-size: 1.45rem;
    font-weight: 700;
    color: #ffffff;
}
.app-header p {
    margin: 0;
    font-size: 0.92rem;
    color: #cbd5e1;
}
.result-card {
    border: 1px solid #cbd5e1;
    border-radius: 10px;
    padding: 12px 14px;
    margin-bottom: 10px;
    background: #ffffff;
    overflow-wrap: anywhere;
}
.app-header p, .app-header h1 { line-height: 1.55; }
#profile-info { align-self: center; flex: 3; min-width: min(100%, 285px); }
.gradio-container { min-width: 0 !important; width: 100% !important; max-width: 1280px !important; margin: auto; }
.gradio-container .main { min-width: 0 !important; padding-inline: clamp(10px, 8vw - 30px, 32px) !important; }
@media (max-width: 760px) {
    .column, .row, .tabs { min-width: 0 !important; }
    .row > *, .form > * {
        flex-basis: 100% !important;
        min-width: 0 !important;
        width: 100% !important;
    }
    .form { flex-wrap: wrap !important; }
    #profile-info { flex: 1 0 100% !important; }
    #retrieved-images .grid-wrap .grid { grid-template-columns: 1fr !important; }
    .app-header { padding: 12px; }
    .app-header h1 { font-size: 1rem !important; text-wrap: balance; }
}
.badge {
    display: inline-block;
    padding: 2px 8px;
    border-radius: 999px;
    font-size: 0.78rem;
    background: #e2e8f0;
    color: #1e293b;
    margin-right: 6px;
}
.badge-blue { background: #dbeafe; color: #1d4ed8; }
.badge-green { background: #dcfce7; color: #15803d; }
.badge-amber { background: #fef3c7; color: #b45309; }
"""


class AssistantHolder:
    """Thread-safe lazy singleton that cleanly evicts models when switching profiles."""

    def __init__(self, default_profile: str = "pro"):
        self._lock = threading.Lock()
        self.base_settings = Settings()
        self.active_profile = default_profile if default_profile in PROFILES else "pro"
        self.api_overrides: Dict[str, str] = {}
        self._assistant: Optional[MultimodalAssistant] = None

    def _build_settings(self) -> Settings:
        data = self.base_settings.model_dump()
        for k, v in self.api_overrides.items():
            if v:
                data[k] = v
        return Settings(**data)

    def get(self, profile_name: Optional[str] = None) -> MultimodalAssistant:
        target = (profile_name or self.active_profile).strip().lower()
        if target not in PROFILES:
            raise ValueError(f"未知配置：{target}")
        with self._lock:
            if self._assistant is not None and self.active_profile == target:
                return self._assistant
            if self._assistant is not None:
                try:
                    self._assistant.close()
                except Exception:
                    pass
                self._assistant = None
            self.active_profile = target
            self._assistant = MultimodalAssistant(
                profile_name=target,
                settings=self._build_settings(),
            )
            return self._assistant

    def update_api_config(
        self,
        llm_base_url: str,
        llm_api_key: str,
        llm_model: str,
        vlm_model: str,
        embed_model: str,
    ) -> str:
        with self._lock:
            self.api_overrides = {
                "llm_base_url": llm_base_url.strip(),
                "llm_api_key": llm_api_key.strip(),
                "llm_model": llm_model.strip(),
                "vlm_model": (vlm_model.strip() or llm_model.strip()),
                "embed_model": embed_model.strip(),
            }
            if self._assistant is not None and self.active_profile == "api":
                self._assistant.close()
                self._assistant = None
        return "已更新当前进程的 API 配置。"


def _format_paper_cards(hits: List[dict], files_only: bool = False) -> str:
    if not hits:
        return "未检索到匹配论文，请先在「索引管理与状态」中建库。"
    if files_only:
        items = "\n".join(html.escape(h["file_path"]) for h in hits)
        return (
            f'<div class="result-card">'
            f'<div style="font-weight:600;color:#0f172a;margin-bottom:6px;">匹配文件路径（{len(hits)} 份）</div>'
            f'<pre style="margin:0;white-space:pre-wrap;word-break:break-all;font-size:0.84rem;color:#1e293b;">{items}</pre>'
            f'</div>'
        )
    blocks = []
    for i, h in enumerate(hits, start=1):
        pages = html.escape(", ".join(str(p) for p in h.get("matched_pages", [])[:8]))
        src_badge = html.escape(h.get("score_source", ""))
        topic = html.escape(h.get("topic") or "未分类")
        title = html.escape(h.get("title") or h["filename"])
        filename = html.escape(h["filename"])
        snippet = html.escape(h.get("snippet", ""))
        blocks.append(
            f"""<div class="result-card">
<div>
  <span class="badge badge-blue">#{i}</span>
  <span class="badge badge-green">score={h['score']:.4f} ({src_badge})</span>
  <span class="badge badge-amber">主题: {topic}</span>
  <span class="badge">匹配页 {pages}</span>
</div>
<div style="margin-top:6px;font-weight:600;color:#0f172a;">{title}</div>
<div style="font-size:0.84rem;color:#475569;margin-top:2px;"><code>{filename}</code></div>
<div style="font-size:0.88rem;color:#1e293b;margin-top:6px;line-height:1.45;"><b>片段 (p.{html.escape(str(h['page_num']))})：</b>{snippet}</div>
</div>"""
        )
    return "\n".join(blocks)


_CHARTS = ("paper_retrieval", "paper_classification", "image_retrieval")


def _benchmark_file(settings: Settings) -> Path:
    # Load the metrics and charts from the same directory.
    local = settings.outputs_dir / "benchmarks"
    if local.is_dir():
        return local / "benchmark_results.json"
    return Path(__file__).resolve().parent / "result/benchmarks/benchmark_summary.json"


def _chart_paths(folder: Path) -> list[Path]:
    return [folder / f"{task}_comparison.png" for task in _CHARTS]


def _load_benchmark_bundle(settings: Settings) -> tuple:
    jpath = _benchmark_file(settings)
    try:
        data = json.loads(jpath.read_text(encoding="utf-8-sig"))
        for task in _CHARTS:
            if not isinstance(data[task], dict) or not data[task]:
                raise ValueError(f"缺少 {task} 的记录")
        tables = _benchmark_tables(data)
        charts = [str(p) if p.is_file() else None for p in _chart_paths(jpath.parent)]
        return (*charts, *tables)
    except FileNotFoundError:
        note = f"未找到评测数据，请确认 `{jpath.name}` 和三张对比图位于同一目录。"
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        note = f"评测结果不完整或暂不可读，请检查 `{jpath.name}`。{exc}"
    return None, None, None, pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), note


def _benchmark_tables(data: dict) -> tuple:
    meta = data["meta"]
    for name in ("num_papers", "num_chunks", "num_paper_queries", "num_images", "num_image_queries"):
        if type(meta[name]) is not int or meta[name] <= 0:
            raise ValueError(f"样本数异常 {name}")

    def metric(row, name):
        value = row[name]
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"指标异常 {name}")
        if name != "avg_single_query_ms" and value > 1:
            raise ValueError(f"指标异常 {name}")
        return value

    pr_rows = []
    for name, item in data["paper_retrieval"].items():
        m = item["metrics"]
        ov = m["overall"]
        pr_rows.append({
            "配置": name,
            "EN Hit@1": metric(m["en"], "hit_at_1"),
            "ZH Hit@1": metric(m["zh"], "hit_at_1"),
            "综合 Hit@1": metric(ov, "hit_at_1"),
            "综合 Recall@5": metric(ov, "recall_at_5"),
            "综合 MRR@5": metric(ov, "mrr_at_5"),
            "平均检索耗时 (ms)": metric(ov, "avg_single_query_ms"),
        })

    pc_rows = []
    for name, item in data["paper_classification"].items():
        m = item["metrics"]
        pdr = m.get("per_domain_recall", {})
        pc_rows.append({
            "方法": name,
            "吻合数": f"{m['agreement_count']}/{m['total']}",
            "吻合率": f"{metric(m, 'agreement_rate'):.1%}",
            "Macro-F1": metric(m, "macro_f1"),
            "解析失败": m["parse_failures"],
            "耗时(s)": item.get("elapsed_s"),
            "CV/NLP/MM/Gen/RL": "/".join(
                f"{pdr.get(t, {}).get('hit', '–')}" for t in ("CV", "NLP", "Multimodal", "Generative", "RL_Embodied")
            ),
        })

    ir_rows = []
    for name, item in data["image_retrieval"].items():
        m = item["metrics"]
        ov = m["overall"]
        ir_rows.append({
            "配置": name,
            "EN P@5": metric(m["en"], "p_at_5"),
            "ZH P@5": metric(m["zh"], "p_at_5"),
            "综合 P@5": metric(ov, "p_at_5"),
            "Recall@5 (full)": metric(ov, "recall_at_5_full"),
            "综合 MRR@10": metric(ov, "mrr_at_10"),
            "平均检索耗时 (ms)": metric(ov, "avg_single_query_ms"),
        })

    note = (
        f"**评测数据**　{meta['num_papers']} 篇论文 · {meta['num_paper_queries']} 条论文查询　"
        f"{meta['num_images']} 张图片 · {meta['num_image_queries']} 条搜图查询"
    )
    return pd.DataFrame(pr_rows), pd.DataFrame(pc_rows), pd.DataFrame(ir_rows), note


def get_launch_kwargs() -> dict:
    return {
        "theme": gr.themes.Soft(primary_hue="teal", secondary_hue="slate",
                                font=["system-ui", "sans-serif"], font_mono=["Consolas", "monospace"]),
        "css": CUSTOM_CSS,
        "allowed_paths": [str(p) for p in _chart_paths(_benchmark_file(Settings()).parent)],
    }


def _profile_info(name: str) -> str:
    return {
        "lite": "**轻量模式**　MiniLM 与 CLIP 支持本地检索、分类和搜图。",
        "mid": "**多语种模式**　BGE-M3 与重排器支持论文检索，SigLIP2 用于搜图，Qwen3.5-4B 负责问答。",
        "pro": "**本地高性能模式**　Qwen3 检索与重排，SigLIP2 与双语描述联合搜图，Qwen3.5-9B 负责问答。",
        "api": "**API 模式**　文档内容、图片和问题由配置的远程服务处理。",
    }[name]


def _classify_choices(name: str) -> list[str]:
    profile = PROFILES[name]
    choices = ["自动(随配置)"]
    if profile.llm:
        choices.append("llm")
    if profile.reranker:
        choices.append("reranker")
    return [*choices, "embedding"]


def _preview_image(path: str) -> Image.Image:
    # Return the requested pixels without granting file access to the source directory.
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def _render_stats_markdown(st: dict) -> str:
    topics = st.get("topics") or {}
    t_str = ", ".join(f"`{k}`: {v}" for k, v in topics.items()) if topics else "暂无"
    pending = st.get("pending_journals", [])
    recovery = f"。请先检查日志，再执行 `python main.py recover -p {st['profile']}`" if pending else ""
    return (
        f"### 当前配置：`{st['profile']}`\n"
        f"- **说明**：{st.get('profile_description','')}\n"
        f"- **设备**：`{st.get('device')}` | **分类模式**：`{st.get('classify_mode')}`\n"
        f"- **嵌入模型**：`{st.get('embedder')}` | **重排模型**：`{st.get('reranker')}`\n"
        f"- **视觉编码器**：`{st.get('vision')}` | **多模态 LLM**：`{st.get('llm')}`\n"
        f"- **BM25 混合**：`{st.get('use_bm25')}` | **图文描述混合**：`{st.get('use_caption_hybrid')}`\n"
        f"- **论文库**：**{st.get('paper_count', 0)}** 篇 / **{st.get('chunk_count', 0)}** chunks\n"
        f"- **图片库**：**{st.get('image_count', 0)}** 张 / 有效描述 **{st.get('effective_caption_count', st.get('caption_count', 0))}** 条\n"
        f"- **主题分布**：{t_str}\n"
        f"- **待恢复归档** {len(pending)} 份{recovery}\n"
        f"- **索引目录**：`{st.get('storage_dir','')}`"
    )


def build_ui(default_profile: str = "pro") -> gr.Blocks:
    holder = AssistantHolder(default_profile=default_profile)
    settings = holder.base_settings
    default_papers_dir = str((settings.data_dir / "papers_workspace").resolve())
    default_images_dir = str((settings.data_dir / "images").resolve())
    sample_images = sorted(
        str(p.resolve()) for p in (settings.data_dir / "images").glob("*")
        if not p.is_symlink() and p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )[:12] if (settings.data_dir / "images").exists() else []

    # All tabs use the same model holder. Do not evict a model while another event is using it.
    serial = {"concurrency_id": "assistant", "concurrency_limit": 1}
    with gr.Blocks(title="本地多模态 AI 智能文献与图像管理助手") as demo:
        gr.HTML(
            """<div class="app-header">
            <h1>本地多模态 AI 智能文献与图像管理助手</h1>
            <p>支持论文语义检索、自动分类归档、图文混合搜图、论文 RAG 与图片 VQA，以及多模型定量对比。</p>
            </div>"""
        )

        with gr.Row():
            profile_dd = gr.Dropdown(
                choices=list(PROFILES.keys()),
                value=holder.active_profile,
                label="运行配置（CPU 建议选 lite）",
                scale=2,
            )
            profile_info = gr.Markdown(_profile_info(holder.active_profile), elem_id="profile-info")

        with gr.Tabs():
            # ----------------------------------------------------------
            # Tab 1: Paper Semantic Search
            # ----------------------------------------------------------
            with gr.Tab("论文语义检索"):
                with gr.Row():
                    q_paper = gr.Textbox(
                        label="自然语言查询（支持中英文）",
                        placeholder="例如：Transformer 的核心架构是什么？",
                        scale=4,
                    )
                    btn_search_paper = gr.Button("检索论文", variant="primary", scale=1)
                with gr.Row():
                    p_topk = gr.Slider(1, 15, value=5, step=1, label="Top-K")
                    p_files_only = gr.Checkbox(value=False, label="仅返回文件路径 (--files-only)")
                    p_bm25 = gr.Radio(["默认", "开启", "关闭"], value="默认", label="BM25 混合")
                    p_rerank = gr.Radio(["默认", "开启", "关闭"], value="默认", label="重排器",
                                        interactive=PROFILES[holder.active_profile].reranker is not None)
                gr.Examples(
                    examples=[
                        ["Transformer 的核心架构是什么？"],
                        ["What is the main architecture of Transformer?"],
                        ["策略梯度中的近端策略优化"],
                        ["检索增强生成如何结合外部知识库？"],
                    ],
                    inputs=[q_paper], label="试试这些问题",
                )
                p_cards = gr.HTML(label="检索结果")
                p_paths_box = gr.Textbox(
                    label="仅文件路径列表（可一键复制）",
                    lines=5,
                    buttons=["copy"],
                    visible=False,
                    interactive=False,
                )
                p_df = gr.Dataframe(
                    headers=["排名", "文件名", "主题", "页码", "得分", "得分来源", "完整路径"],
                    label="结果明细",
                    interactive=False,
                )

                def run_paper_search(profile: str, query: str, top_k: int, files_only: bool, bm25_opt: str, rr_opt: str):
                    if not query or not query.strip():
                        return "请输入查询语句。", gr.update(value="", visible=False), pd.DataFrame()
                    try:
                        a = holder.get(profile)
                        bm25_flag = None if bm25_opt == "默认" else (bm25_opt == "开启")
                        rr_flag = None if rr_opt == "默认" else (rr_opt == "开启")
                        hits = a.search_paper(
                            query.strip(),
                            top_k=int(top_k),
                            files_only=bool(files_only),
                            use_bm25=bm25_flag,
                            use_rerank=rr_flag,
                        )
                        cards = _format_paper_cards(hits, files_only=bool(files_only))
                        if files_only:
                            path_lines = [h["file_path"] for h in hits]
                            df_only = pd.DataFrame([[p] for p in path_lines], columns=["文件路径"])
                            return cards, gr.update(value="\n".join(path_lines), visible=True), df_only
                        rows = [
                            [
                                i,
                                h["filename"],
                                h.get("topic") or "未分类",
                                ", ".join(str(p) for p in h.get("matched_pages", [])[:6]),
                                round(h["score"], 4),
                                h.get("score_source", ""),
                                h["file_path"],
                            ]
                            for i, h in enumerate(hits, start=1)
                        ]
                        return (
                            cards,
                            gr.update(value="", visible=False),
                            pd.DataFrame(rows, columns=["排名", "文件名", "主题", "页码", "得分", "得分来源", "完整路径"]),
                        )
                    except Exception as exc:
                        return (
                            f"<div style='color:#dc2626;'>错误：{html.escape(str(exc))}</div>",
                            gr.update(value="", visible=False),
                            pd.DataFrame(),
                        )

                gr.on([btn_search_paper.click, q_paper.submit],
                    run_paper_search,
                    inputs=[profile_dd, q_paper, p_topk, p_files_only, p_bm25, p_rerank],
                    outputs=[p_cards, p_paths_box, p_df], **serial,
                )

            # ----------------------------------------------------------
            # Tab 2: Paper Classification & Organize
            # ----------------------------------------------------------
            with gr.Tab("论文分类与整理"):
                gr.Markdown("确认分类和目标路径后，取消勾选「仅预览」即可归档。")
                topics_tb = gr.Textbox(
                    label="候选主题（逗号分隔）",
                    value="CV,NLP,Multimodal,Generative,RL_Embodied",
                )
                with gr.Row():
                    dry_run_cb = gr.Checkbox(value=True, label="仅预览 (--dry-run)")
                    copy_cb = gr.Checkbox(value=False, label="保留原件 (--copy)")
                    rec_cb = gr.Checkbox(value=False, label="递归扫描子目录 (--recursive)")
                    mode_dd = gr.Dropdown(
                        choices=_classify_choices(holder.active_profile),
                        value="自动(随配置)",
                        label="分类策略",
                    )
                with gr.Row():
                    single_pdf_tb = gr.Textbox(label="单篇 PDF 路径 (add_paper)", placeholder="/path/to/paper.pdf", scale=4)
                    btn_add_paper = gr.Button("分类单篇", variant="secondary", scale=1)
                with gr.Row():
                    org_dir_tb = gr.Textbox(label="批量整理目录 (organize_papers)", value=default_papers_dir, scale=4)
                    btn_org_papers = gr.Button("一键分类 / 预览", variant="primary", scale=1)

                org_summary = gr.Markdown()
                org_df = gr.Dataframe(
                    headers=["状态", "文件", "预测主题", "置信度", "方法", "目标路径", "备注/错误"],
                    label="分类结果明细",
                    interactive=False,
                )
                org_fail_df = gr.Dataframe(
                    headers=["文件", "失败/保留原位原因"],
                    label="失败与未移动文件",
                    interactive=False,
                )

                def _parse_topics_ui(raw: str) -> List[str]:
                    return [t.strip() for t in raw.replace("，", ",").split(",") if t.strip()]

                def run_single_add(profile: str, pdf_path: str, topics_str: str, dry_run: bool, copy: bool, mode: str):
                    if not pdf_path or not pdf_path.strip():
                        return "请输入 PDF 路径。", pd.DataFrame(), pd.DataFrame()
                    try:
                        topics = _parse_topics_ui(topics_str)
                        a = holder.get(profile)
                        eff_mode = None if mode == "自动(随配置)" else mode
                        res = a.add_paper(pdf_path.strip(), topics=topics, dry_run=dry_run, copy=copy, classify_mode=eff_mode)
                        ok = bool(res.get("ok"))
                        status = "成功" if ok else "失败(未移动)"
                        summary = (
                            f"**{status}** | 模式：`{'预览' if dry_run else ('复制' if copy else '移动')}` | "
                            f"主题：`{res.get('topic')}` | 置信度：`{res.get('confidence',0):.3f}`"
                        )
                        row = [[
                            status,
                            res.get("filename", ""),
                            res.get("topic") or "-",
                            round(float(res.get("confidence", 0.0)), 3),
                            res.get("method", ""),
                            res.get("dest_path", ""),
                            res.get("error") or res.get("reason", ""),
                        ]]
                        fails = [] if ok else [[res.get("src_path", ""), res.get("error") or "Classification failed"]]
                        return (
                            summary,
                            pd.DataFrame(row, columns=["状态", "文件", "预测主题", "置信度", "方法", "目标路径", "备注/错误"]),
                            pd.DataFrame(fails, columns=["文件", "失败/保留原位原因"]),
                        )
                    except Exception as exc:
                        return f"错误：{exc}", pd.DataFrame(), pd.DataFrame()

                def run_batch_org(profile: str, dir_path: str, topics_str: str, dry_run: bool, copy: bool, recursive: bool, mode: str):
                    if not dir_path or not dir_path.strip():
                        return "请输入待整理的目录。", pd.DataFrame(), pd.DataFrame()
                    try:
                        topics = _parse_topics_ui(topics_str)
                        a = holder.get(profile)
                        eff_mode = None if mode == "自动(随配置)" else mode
                        res = a.organize_papers(
                            dir_path.strip(),
                            topics=topics,
                            dry_run=dry_run,
                            copy=copy,
                            recursive=recursive,
                            classify_mode=eff_mode,
                        )
                        cnt_str = ", ".join(f"`{k}`: {v}" for k, v in (res.get("counts") or {}).items()) or "无"
                        scope_str = "含子目录（递归）" if res.get("recursive") else "仅顶层"
                        summary = (
                            f"**{'预览完成' if dry_run else '归档完成'}** | "
                            f"目录：`{res.get('resolved_dir', dir_path.strip())}` | 范围：**{scope_str}** | "
                            f"成功 **{res.get('succeeded', 0)}/{res.get('total', 0)}** | "
                            f"失败 **{len(res.get('failed') or [])}** | 耗时 `{res.get('elapsed_s', 0)}s`\n"
                            f"- 主题分布：{cnt_str}"
                        )
                        rows = [
                            [
                                "成功" if it.get("ok", True) else "失败(未移动)",
                                it.get("filename", ""),
                                it.get("topic") or "-",
                                round(float(it.get("confidence", 0.0)), 3),
                                it.get("method", ""),
                                it.get("dest_path", ""),
                                it.get("error") or it.get("reason", ""),
                            ]
                            for it in res.get("items", [])
                        ]
                        fails = [[f.get("filename") or f.get("file", ""), f.get("error", "")] for f in (res.get("failed") or [])]
                        return (
                            summary,
                            pd.DataFrame(rows, columns=["状态", "文件", "预测主题", "置信度", "方法", "目标路径", "备注/错误"]),
                            pd.DataFrame(fails, columns=["文件", "失败/保留原位原因"]),
                        )
                    except Exception as exc:
                        return f"错误：{exc}", pd.DataFrame(), pd.DataFrame()

                add_event = btn_add_paper.click(
                    run_single_add,
                    inputs=[profile_dd, single_pdf_tb, topics_tb, dry_run_cb, copy_cb, mode_dd],
                    outputs=[org_summary, org_df, org_fail_df], **serial,
                )
                org_event = btn_org_papers.click(
                    run_batch_org,
                    inputs=[profile_dd, org_dir_tb, topics_tb, dry_run_cb, copy_cb, rec_cb, mode_dd],
                    outputs=[org_summary, org_df, org_fail_df], **serial,
                )

            # ----------------------------------------------------------
            # Tab 3: Text-to-Image Search
            # ----------------------------------------------------------
            with gr.Tab("以文搜图"):
                with gr.Row():
                    q_img = gr.Textbox(
                        label="自然语言图像描述（中英文）",
                        placeholder="例如：街道上的公交车",
                        scale=4,
                    )
                    btn_search_img = gr.Button("搜索图片", variant="primary", scale=1)
                with gr.Row():
                    i_topk = gr.Slider(1, 20, value=6, step=1, label="Top-K")
                    i_hybrid = gr.Radio(["自动(随配置)", "开启", "关闭"], value="自动(随配置)", label="图文描述混合")
                    i_vw = gr.Slider(0.0, 1.0, value=0.65, step=0.05, label="视觉权重（仅混合时生效）")
                gr.Examples(
                    examples=[
                        ["街道上的公交车"],
                        ["a bus on the street"],
                        ["天空飞行或停在机场的飞机"],
                        ["树林旁边的长颈鹿"],
                        ["盘子或盒子里的披萨"],
                    ],
                    inputs=[q_img], label="试试这些描述",
                )
                img_mode_banner = gr.Markdown()
                img_gallery = gr.Gallery(
                    label="检索结果图库", interactive=False, columns=3, height=460,
                    object_fit="contain", elem_id="retrieved-images",
                )
                img_df = gr.Dataframe(
                    headers=["排名", "文件名", "融合得分", "视觉得分", "描述得分", "双语描述(摘要)"],
                    label="得分与描述详情",
                    interactive=False,
                )

                def run_img_search(profile: str, query: str, top_k: int, hybrid_opt: str, vw: float):
                    if not query or not query.strip():
                        return "请输入图像描述查询。", [], pd.DataFrame()
                    try:
                        a = holder.get(profile)
                        cov = a.get_image_caption_coverage()
                        img_cnt = cov["image_count"]
                        if not img_cnt:
                            return "当前图库为空。请到「索引管理与状态」为此配置建立图片索引。", [], pd.DataFrame()
                        eff_cap = cov["effective_caption_count"]
                        use_cap = None if hybrid_opt == "自动(随配置)" else (hybrid_opt == "开启")
                        active = (use_cap is True and eff_cap > 0) or (
                            use_cap is None and a.profile.use_caption_hybrid and cov["hybrid_eligible"]
                        )
                        coverage = f"有效描述覆盖 `{eff_cap}/{img_cnt}`"
                        if active and vw == 0:
                            banner = f"**描述检索**　{coverage}"
                        elif active and vw < 1:
                            banner = f"**图文混合检索**　视觉权重 `{vw:.2f}`，描述权重 `{1 - vw:.2f}`，{coverage}"
                        elif (use_cap is True or (use_cap is None and a.profile.use_caption_hybrid)) and vw < 1:
                            banner = f"**纯视觉检索**　{coverage}。补齐双语描述后可使用混合检索。"
                        else:
                            banner = "**纯视觉检索**　视觉权重 `1.00`"

                        hits = a.search_image(
                            query.strip(),
                            top_k=int(top_k),
                            visual_weight=float(vw),
                            use_caption=use_cap,
                        )
                        if not hits:
                            return "未找到可用图片，请到「索引管理与状态」检查图片路径并更新索引。", [], pd.DataFrame()
                        gallery_items = []
                        rows = []
                        for i, h in enumerate(hits, start=1):
                            cap = f"#{i}  {h['filename']}  ·  {h['score']:.3f}"
                            gallery_items.append((_preview_image(h["file_path"]), cap))
                            rows.append([
                                i,
                                h["filename"],
                                round(h["score"], 4),
                                round(h["visual_score"], 4) if h.get("visual_score") is not None else None,
                                round(h["caption_score"], 4) if h.get("caption_score") is not None else None,
                                (h.get("caption") or "").replace("\n", " ")[:140],
                            ])
                        return banner, gallery_items, pd.DataFrame(rows, columns=["排名", "文件名", "融合得分", "视觉得分", "描述得分", "双语描述(摘要)"])
                    except Exception as exc:
                        return f"错误：{exc}", [], pd.DataFrame([["-", f"错误: {exc}", None, None, None, ""]], columns=["排名", "文件名", "融合得分", "视觉得分", "描述得分", "双语描述(摘要)"])

                gr.on([btn_search_img.click, q_img.submit],
                    run_img_search,
                    inputs=[profile_dd, q_img, i_topk, i_hybrid, i_vw],
                    outputs=[img_mode_banner, img_gallery, img_df], **serial,
                )

            # ----------------------------------------------------------
            # Tab 4: Paper RAG & Image VQA
            # ----------------------------------------------------------
            with gr.Tab("论文 RAG & 图片 VQA"):
                with gr.Row():
                    with gr.Column(scale=1):
                        gr.Markdown("### 论文 RAG 问答")
                        rag_chat = gr.Chatbot(height=360, label="对话记录")
                        with gr.Row():
                            rag_input = gr.Textbox(placeholder="提问关于论文库的问题（需要 pro / mid / api）", scale=4, show_label=False)
                            rag_btn = gr.Button("提问", variant="primary", scale=1)
                        rag_topk = gr.Slider(1, 8, value=4, step=1, label="引用论文数 Top-K")
                        rag_sources = gr.Dataframe(
                            headers=["文件名", "页码", "得分", "片段"],
                            label="引用来源",
                            interactive=False,
                        )
                    with gr.Column(scale=1):
                        gr.Markdown("### 图片 VQA 问答")
                        vqa_img = gr.Image(type="filepath", label="上传图片", height=260)
                        if sample_images:
                            vqa_sample = gr.Dropdown(
                                choices=[(Path(p).name, p) for p in sample_images],
                                label="或选择测试图库样例", value=None,
                            )

                            def select_sample(path):
                                return _preview_image(path) if path in sample_images and Path(path).is_file() else None

                            vqa_sample.input(select_sample, inputs=vqa_sample, outputs=vqa_img)
                            gr.on([vqa_img.upload, vqa_img.clear], lambda: None, outputs=vqa_sample)
                        vqa_q = gr.Textbox(label="问题", value="用中文简要描述这张图片里的主要物体和场景。")
                        vqa_btn = gr.Button("分析图片", variant="primary")
                        vqa_out = gr.Markdown(label="模型回答")
                        vqa_img.change(lambda: "", outputs=vqa_out)

                def run_rag(profile: str, question: str, history: Optional[list], top_k: int):
                    hist = list(history or [])
                    if not question or not question.strip():
                        return hist, pd.DataFrame(), ""
                    if not PROFILES[profile].llm:
                        gr.Info("lite 不支持论文问答。请切换到 mid、pro 或已配置的 api。")
                        return hist, pd.DataFrame(), question
                    try:
                        a = holder.get(profile)
                        res = a.ask_paper(question.strip(), top_k=int(top_k))
                        hist.append({"role": "user", "content": question.strip()})
                        hist.append({"role": "assistant", "content": res["answer"]})
                        rows = [
                            [s["filename"], s["page_num"], round(s["score"], 4), s["snippet"][:180]]
                            for s in res.get("sources", [])
                        ]
                        return hist, pd.DataFrame(rows, columns=["文件名", "页码", "得分", "片段"]), ""
                    except Exception as exc:
                        hist.append({"role": "user", "content": question.strip()})
                        hist.append({"role": "assistant", "content": f"错误：{exc}"})
                        return hist, pd.DataFrame(), ""

                def run_vqa(profile: str, img_path: Optional[str], question: str):
                    if not question or not question.strip():
                        return "请输入问题。"
                    if not img_path:
                        return "请先上传或选择一张图片。"
                    if not PROFILES[profile].llm:
                        return "lite 不支持图片问答。请切换到 mid、pro 或配置好视觉模型的 api。"
                    try:
                        a = holder.get(profile)
                        return a.ask_image(img_path, question.strip())
                    except Exception as exc:
                        return f"错误：{exc}"

                gr.on([rag_btn.click, rag_input.submit],
                    run_rag,
                    inputs=[profile_dd, rag_input, rag_chat, rag_topk],
                    outputs=[rag_chat, rag_sources, rag_input], **serial,
                )
                gr.on([vqa_btn.click, vqa_q.submit],
                    run_vqa,
                    inputs=[profile_dd, vqa_img, vqa_q],
                    outputs=[vqa_out], **serial,
                )

            # ----------------------------------------------------------
            # Tab 5: Multi-Model Benchmark Dashboard
            # ----------------------------------------------------------
            with gr.Tab("多模型对比看板"):
                btn_refresh_bench = gr.Button("刷新对比结果", variant="secondary")
                bench_note = gr.Markdown()
                gr.Markdown("### 1. 论文语义检索对比")
                bench_p_img = gr.Image(type="filepath", label="论文检索对比图", interactive=False)
                bench_p_df = gr.Dataframe(label="论文检索指标表", interactive=False)
                gr.Markdown("### 2. 论文自动分类对比")
                bench_c_img = gr.Image(type="filepath", label="论文分类对比图", interactive=False)
                bench_c_df = gr.Dataframe(label="论文分类指标表", interactive=False)
                gr.Markdown("### 3. 以文搜图与混合权重消融")
                bench_i_img = gr.Image(type="filepath", label="以文搜图对比图", interactive=False)
                bench_i_df = gr.Dataframe(label="以文搜图指标表", interactive=False)

                def refresh_bench():
                    return _load_benchmark_bundle(holder.base_settings)

                btn_refresh_bench.click(
                    refresh_bench,
                    outputs=[bench_p_img, bench_c_img, bench_i_img, bench_p_df, bench_c_df, bench_i_df, bench_note],
                )

            # ----------------------------------------------------------
            # Tab 6: Index Management, Stats & API Config
            # ----------------------------------------------------------
            with gr.Tab("索引管理与状态"):
                with gr.Row():
                    btn_stats = gr.Button("刷新索引统计", variant="secondary")
                stats_md = gr.Markdown()
                with gr.Row():
                    with gr.Column():
                        idx_p_dir = gr.Textbox(label="论文目录", value=default_papers_dir)
                        idx_p_rebuild = gr.Checkbox(value=False, label="重建索引 (--rebuild)")
                        idx_p_rec = gr.Checkbox(value=True, label="递归扫描")
                        btn_idx_p = gr.Button("索引论文库", variant="primary")
                    with gr.Column():
                        idx_i_dir = gr.Textbox(label="图片目录", value=default_images_dir)
                        idx_i_cap = gr.Radio(
                            ["自动(随配置)", "生成双语描述", "仅视觉编码"],
                            value="仅视觉编码",
                            label="图像编码方式",
                        )
                        idx_i_rebuild = gr.Checkbox(value=False, label="重建索引 (--rebuild)")
                        btn_idx_i = gr.Button("索引图片库", variant="primary")
                idx_out = gr.JSON(label="操作结果")

                with gr.Accordion("OpenAI 兼容 API 配置", open=False):
                    api_url = gr.Textbox(label="LLM_BASE_URL", value=settings.llm_base_url or "https://api.deepseek.com/v1")
                    api_key = gr.Textbox(label="LLM_API_KEY", type="password", placeholder="仅当前进程有效")
                    api_llm = gr.Textbox(label="LLM_MODEL", value=settings.llm_model)
                    api_vlm = gr.Textbox(label="VLM_MODEL（可选）", value=settings.vlm_model or "")
                    api_emb = gr.Textbox(label="EMBED_MODEL", value=settings.embed_model)
                    btn_save_api = gr.Button("应用 API 配置")
                    api_msg = gr.Markdown()

                def on_stats(profile: str):
                    try:
                        return _render_stats_markdown(holder.get(profile).stats())
                    except Exception as exc:
                        return f"错误：{exc}"

                def on_idx_papers(profile: str, dpath: str, rebuild: bool, recursive: bool):
                    if not dpath or not dpath.strip():
                        return {"ok": False, "error": "论文目录路径不能为空或纯空白。"}
                    try:
                        return holder.get(profile).index_papers(dpath.strip(), rebuild=rebuild, recursive=recursive)
                    except Exception as exc:
                        return {"ok": False, "error": str(exc)}

                def on_idx_images(profile: str, dpath: str, cap_opt: str, rebuild: bool):
                    if not dpath or not dpath.strip():
                        return {"ok": False, "error": "图片目录路径不能为空或纯空白。"}
                    try:
                        cap = None if cap_opt == "自动(随配置)" else (cap_opt == "生成双语描述")
                        if profile == "lite" and cap:
                            return {"ok": False, "error": "lite 未配置描述模型。可选择仅视觉编码，或切换到 mid、pro 生成描述。"}
                        return holder.get(profile).index_images(dpath.strip(), caption=cap, rebuild=rebuild)
                    except Exception as exc:
                        return {"ok": False, "error": str(exc)}

                btn_stats.click(on_stats, inputs=[profile_dd], outputs=[stats_md], **serial)
                index_papers_event = btn_idx_p.click(on_idx_papers, inputs=[profile_dd, idx_p_dir, idx_p_rebuild, idx_p_rec], outputs=[idx_out], **serial)
                index_images_event = btn_idx_i.click(on_idx_images, inputs=[profile_dd, idx_i_dir, idx_i_cap, idx_i_rebuild], outputs=[idx_out], **serial)
                btn_save_api.click(
                    holder.update_api_config,
                    inputs=[api_url, api_key, api_llm, api_vlm, api_emb],
                    outputs=[api_msg], **serial,
                )

        def on_profile_change(p: str):
            # Profile-specific stores, model capabilities and previous answers must change together.
            return (
                _profile_info(p), on_stats(p), True,
                "", gr.update(value="", visible=False), pd.DataFrame(),
                "", pd.DataFrame(), pd.DataFrame(),
                "", [], pd.DataFrame(),
                [], pd.DataFrame(), "", None,
                gr.update(value="默认", interactive=PROFILES[p].reranker is not None),
                gr.update(choices=_classify_choices(p), value="自动(随配置)"),
                "默认", "自动(随配置)", "仅视觉编码", False, False,
            )

        profile_dd.change(
            on_profile_change, inputs=profile_dd, outputs=[
                profile_info, stats_md, dry_run_cb,
                p_cards, p_paths_box, p_df,
                org_summary, org_df, org_fail_df,
                img_mode_banner, img_gallery, img_df,
                rag_chat, rag_sources, vqa_out, idx_out,
                p_rerank, mode_dd, p_bm25, i_hybrid, idx_i_cap, idx_p_rebuild, idx_i_rebuild,
            ], **serial,
        )
        for event in (add_event, org_event, index_papers_event, index_images_event):
            event.then(on_stats, inputs=profile_dd, outputs=stats_md, **serial)

        # Populate dashboard & stats on page load
        demo.load(
            refresh_bench,
            outputs=[bench_p_img, bench_c_img, bench_i_img, bench_p_df, bench_c_df, bench_i_df, bench_note],
        )
        demo.load(on_stats, inputs=[profile_dd], outputs=[stats_md], **serial)

    return demo


if __name__ == "__main__":
    default_p = os.environ.get("EXP2_PROFILE", "pro")
    app = build_ui(default_profile=default_p)
    app.launch(server_name="127.0.0.1", server_port=7860, **get_launch_kwargs())
