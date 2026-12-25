# 本地多模态 AI 智能文献与图像管理助手（实验二）

导入 PDF 和图片后，可以按内容检索论文、定位页码、按主题归档、以文搜图，也可以对论文和图片提问。系统提供命令行和 Gradio 网页，支持 CPU、GPU 和 API 三种运行方式。

[实验报告 PDF](result/实验二_本地多模态AI智能文献与图像管理助手实验报告.pdf) · [仓库首页](../README.md) · [评测汇总](result/benchmarks/benchmark_summary.json)

## 1. 核心与扩展功能

| 任务 | 命令 | 作用 |
| --- | --- | --- |
| 建库 | `index_papers`、`index_images` | 从指定目录导入 PDF 和图像。两个命令默认递归扫描子目录。 |
| 文献检索 | `search_paper` | 返回相关文件、主题、页码和片段。`--files-only` 只列路径，配合 `--json` 输出数组。 |
| 单篇分类 | `add_paper` | 按 `--topics` 选择一个主题，移动到子目录并更新索引。 |
| 批量整理 | `organize_papers` | 默认整理目录当前层的 PDF，`--recursive` 可包含子目录。两种归档命令均可加 `--dry-run` 预览。 |
| 以文搜图 | `search_image` | 返回最相关的图片，`--save-grid` 可保存拼图。 |
| 问答 | `ask_paper`、`ask_image` | 基于论文片段回答问题，或对指定图片提问。需要带生成模型的配置。 |
| 索引与恢复 | `stats`、`recover` | 查看索引状态和未完成的归档任务，必要时按原配置尝试回滚。 |
| 网页 | `ui` | 在浏览器中建库、检索、整理、问答和查看多模型评测图表。 |

## 2. 技术选型与四档配置

| 配置 | 硬件参考 | 文本嵌入 | 词法检索与重排 | 视觉编码与融合 | 生成模型 | 分类方式 |
| --- | --- | --- | --- | --- | --- | --- |
| `lite` | CPU | `sentence-transformers/all-MiniLM-L6-v2` | 仅稠密向量 | `openai/clip-vit-base-patch32` | 无 | 向量相似度，含主题缩写说明 |
| `mid` | GPU | `BAAI/bge-m3` | BM25 + `BAAI/bge-reranker-v2-m3` | `timm/ViT-SO400M-14-SigLIP2-378` | `Qwen/Qwen3.5-4B` | 重排打分 |
| `pro`（默认） | 实测 24 GB 单卡 | `Qwen/Qwen3-Embedding-4B` | BM25 + `Qwen/Qwen3-Reranker-4B` | SigLIP2-378 + 双语描述 | `Qwen/Qwen3.5-9B` | 语言模型分类 |
| `api` | 本地视觉编码 + 远程接口 | 兼容的 Embedding API | BM25 | SigLIP2-378 + API 描述 | 兼容的文本和视觉接口 | 语言模型分类 |

- PyMuPDF 按页提取文本，保存页码。默认分块参数为 `chunk_size=1000` 和 `chunk_overlap=180`。
- ChromaDB 在本地保存向量，各配置分别维护索引。`mid`、`pro` 和 `api` 用 RRF 合并 BM25 和向量召回结果。图像或描述集合不超过 500 条且向量矩阵不超过 96 MiB 时采用 FP32 精确余弦检索。
- 程序按阶段切换模型，默认显存预算 `EXP2_VRAM_BUDGET_GB=18.0`。

## 3. 环境配置与依赖安装

使用 Python 3.12。从仓库根目录进入实验二并创建虚拟环境。

```bash
cd exp2
python -m venv .venv
```

Linux 或 macOS 使用 `source .venv/bin/activate`，Windows PowerShell 使用 `.\.venv\Scripts\Activate.ps1`。GPU 用户请先在虚拟环境中安装与本机 CUDA 兼容的 PyTorch 和 torchvision，再安装[其余依赖](requirements.txt)。以下命令均在 `exp2/` 中执行。

```bash
python -m pip install -r requirements.txt
python -m pip check
python main.py --help
```

## 4. 数据集与模型权重准备

### 4.1 数据目录与 EXP2_HOME

默认工作区是 `exp2/`。数据位于 `data/`，模型可放在 `models/`，向量库和事务日志位于 `storage/`。命令行导出的拼图和归档清单可写入 `outputs/local/`。

如需使用其他工作区，在下载数据和建库前设置 `EXP2_HOME`。Linux 或 macOS 使用 `export EXP2_HOME=/path/to/exp2_workspace`，PowerShell 使用 `$env:EXP2_HOME="D:\exp2_workspace"`。命令中的相对路径以当前目录为准，使用外部工作区时可直接传入绝对路径。

### 4.2 准备论文与图片

```bash
python scripts/download_data.py
```

脚本按[课程论文清单](scripts/papers.csv)下载 50 篇 arXiv 论文，并准备 COCO128 图像。下载结果见 `data/download_report.json`。如果已有自己的 PDF 和图片，可跳过此步，直接向索引命令传入相应目录。

| 目录 | 用途 |
| --- | --- |
| `data/papers_raw/` | 原始 PDF。保留原件，供复算与建库使用。 |
| `data/papers_workspace/` | 归档练习用的 PDF 副本。再次下载会保留已修改或已归档的副本。 |
| `data/images/` | 128 张候选图片。 |

### 4.3 模型和外部接口

**本地模式**　`lite` 首次建立相应索引时会加载 MiniLM 或 CLIP。若本地权重和缓存都不可用，程序需要联网获取模型。也可以提前将完整模型目录放到 `models/<local_key>/`，名称见 [模型注册表](src/config.py)。例如 `pro` 使用 `qwen3-embedding-4b`、`qwen3-reranker-4b`、`siglip2-so400m-14-378` 和 `qwen3.5-9b`。备好权重后，在启动程序的终端中设置 `HF_HUB_OFFLINE=1` 以离线加载。

**API 模式**　将 [.env.example](.env.example) 复制为 `.env`，按接口能力分别填写下表。密钥保存在本地 `.env` 中。

| 用途 | 配置项 | 未填写时的行为 |
| --- | --- | --- |
| 文本生成 | `LLM_API_KEY`、`LLM_BASE_URL`、`LLM_MODEL` | 调用生成接口需要有效的密钥和模型。 |
| 图像描述与视觉问答 | `VLM_API_KEY`、`VLM_BASE_URL`、`VLM_MODEL` | 每项分别回退到对应的 `LLM_*` 值，所选模型须支持图像输入。 |
| 文本向量 | `EMBED_API_KEY`、`EMBED_BASE_URL`、`EMBED_MODEL` | 只有密钥和地址回退到 `LLM_*`。模型独立配置，默认 `text-embedding-3-small`。 |

本地配置在本机处理数据。`api` 模式会将论文片段、问题和用于描述或问答的图片发送至配置的服务，图像特征由本地 SigLIP2 提取。

## 5. 详细命令行使用说明

示例使用默认工作区。导出拼图或归档清单时，请指定新文件名。

### 5.1 轻量模式（lite）

```bash
python main.py index_papers data/papers_workspace -p lite
python main.py index_images data/images -p lite
python main.py search_paper "What is the main architecture of Transformer?" -p lite --top-k 5
python main.py search_paper "Transformer architecture" -p lite --files-only --json
python main.py search_image "a bus on the street" -p lite --top-k 5 --save-grid outputs/local/bus_en.png
python main.py add_paper data/papers_workspace/1512.03385_Deep_Residual_Learning_for_Image_Recognition.pdf --topics "CV,NLP,Multimodal,Generative,RL_Embodied" -p lite --dry-run
python main.py organize_papers data/papers_workspace --topics "CV,NLP,Multimodal,Generative,RL_Embodied" -p lite --dry-run
python main.py stats -p lite
python main.py ui -p lite --host 127.0.0.1 --port 7860
```

启动后打开[本地网页](http://127.0.0.1:7860)。按 `Ctrl+C` 停止服务。

### 5.2 本地 GPU 模式（pro）

```bash
python main.py index_papers data/papers_workspace -p pro
python main.py index_images data/images -p pro --caption
python main.py search_paper "What is the main architecture of Transformer?" -p pro --top-k 3
python main.py search_paper "Transformer 的核心架构是什么？" -p pro --top-k 5 --files-only --json
python main.py search_paper "策略梯度中的近端策略优化" -p pro --top-k 5 --files-only --json
python main.py search_image "街道上的公交车" -p pro --top-k 5 --save-grid outputs/local/bus_zh.png
python main.py ask_paper "What are the two sub-layers inside each Transformer encoder layer?" -p pro --top-k 3
python main.py ask_image data/images/000000000641.jpg "Describe the main vehicle, people, and scene in this image concisely." -p pro
python main.py stats -p pro
python main.py ui -p pro --host 127.0.0.1 --port 7860
```

`--caption` 使用 Qwen3.5-9B 生成双语描述和 OCR 信息，缓存在 `storage/image_captions.json`。用 `stats` 查看描述覆盖率。

### 5.3 执行归档与异常恢复

下列命令分别预览单篇和批量归档。确认主题和路径后，移除 `--dry-run` 执行移动。加上 `--copy` 可保留原件。

```bash
python main.py add_paper data/papers_workspace/1512.03385_Deep_Residual_Learning_for_Image_Recognition.pdf --topics "CV,NLP,Multimodal,Generative,RL_Embodied" -p pro --dry-run
python main.py organize_papers data/papers_workspace --topics "CV,NLP,Multimodal,Generative,RL_Embodied" -p pro --dry-run
```

归档后，当前配置的索引会自动更新。其他配置可通过 `index_papers` 同步文件路径。

如果归档中断，使用原配置查看待恢复任务并执行恢复。以 `pro` 为例，先备份文件和索引，再运行以下命令。

```bash
python main.py stats -p pro --json
python main.py recover -p pro --json
```

若 `incomplete` 非零，按 `unrecovered` 列表核对源文件和目标文件。

## 6. 查看实验结果

[实验报告](result/实验二_本地多模态AI智能文献与图像管理助手实验报告.pdf)正文第 3–8 页包含关键命令的输出节选、分类前后目录结构、搜图示例和网页截图。

网页的“多模型对比看板”展示[评测汇总](result/benchmarks/benchmark_summary.json)和以下三组结果。

| 任务 | 评测范围 | 主要结果 |
| --- | --- | --- |
| [论文检索](result/benchmarks/paper_retrieval_comparison.png) | 30 道中英文问题，14 道有多个目标 | `pro` 首位命中 30/30，平均 Recall@1 为 0.750，Recall@5 为 1.000 |
| [论文分类](result/benchmarks/paper_classification_comparison.png) | 按课程清单顺序，每 10 篇组成一个参考组 | 默认 Qwen3.5-9B 与参考组吻合 44/50，Qwen3.5-4B 为 45/50 |
| [以文搜图](result/benchmarks/image_retrieval_comparison.png) | 128 张候选图片，40 道中英文问题 | Linux GPU 上 `lite` 综合 P@5 为 0.330，`pro` 为 0.735 |
