# 多模态机器学习课程实验

两个实验可独立运行。报告和最终结果分别保存在各自的 `result/` 目录。

| 实验 | 运行说明 | 实验报告 | 主要结果 |
| --- | --- | --- | --- |
| [实验一 · 噪声标签检测](exp1/) | [数据准备与推理](exp1/README.md) | [实验一 PDF](exp1/result/实验一_基于多模态集成模型的噪声标签检测实验报告.pdf) | [50 张图像的建议修正标签](exp1/result/noisy_labels.csv) |
| [实验二 · 本地文献与图像管理助手](exp2/) | [命令行与网页](exp2/README.md) | [实验二 PDF](exp2/result/实验二_本地多模态AI智能文献与图像管理助手实验报告.pdf) | [检索与分类指标](exp2/result/benchmarks/benchmark_summary.json) |

## 实验一 · 噪声标签检测

在 441 张图像、97 个候选类别中，综合五个视觉语言模型的预测，筛选出最可能错标的 50 张图像并给出建议类别。按[实验一说明](exp1/README.md)准备课程数据和依赖后，在 `exp1/` 下运行 `bash code/run_all.sh`。

## 实验二 · 本地文献与图像管理助手

实验二的项目根目录为 `exp2/`，统一入口为 [main.py](exp2/main.py)。命令行和 Gradio 网页均支持以下操作。

- **论文检索**　用自然语言查找论文，查看匹配页码和原文片段，或只返回文件路径。
- **主题归档**　指定主题后，对单篇论文分类或批量整理文件夹，归档后自动更新索引。
- **以文搜图**　输入场景描述，检索本地图片并查看匹配结果。

系统用 PyMuPDF 按页解析 PDF，用 ChromaDB 在本地保存向量。各配置独立建库，建库和检索时使用同一配置。

| 配置 | 适用场景 | 主要模型 |
| --- | --- | --- |
| `lite` | CPU 快速体验，适合英文检索 | all-MiniLM-L6-v2、CLIP ViT-B/32 |
| `pro`（默认） | GPU 中英文检索、论文与图像问答 | Qwen3-Embedding-4B、Qwen3-Reranker-4B、SigLIP2-378、Qwen3.5-9B |

<details>
<summary><strong>展开快速开始 · 环境安装、六项核心命令与网页演示</strong></summary>

### 1. 安装环境

使用 Python 3.12，从仓库根目录进入实验二。

```bash
cd exp2
python -m venv .venv
```

在 Windows PowerShell 中执行 `.\.venv\Scripts\Activate.ps1`，在 Linux 或 macOS 中执行 `source .venv/bin/activate`。如果使用 GPU，先安装与本机 CUDA 兼容的 PyTorch 和 torchvision。

```bash
python -m pip install -r requirements.txt
python main.py --help
```

### 2. 下载样例并建立索引

以下命令均在 `exp2/` 下运行，使用 `-p lite` 选择轻量配置。下载脚本准备 50 篇 arXiv 论文和 128 张 COCO 图片。首次建库时，程序会联网下载本地缺少的模型权重。

```bash
python scripts/download_data.py
python main.py index_papers data/papers_workspace -p lite
python main.py index_images data/images -p lite
```

### 3. 检索论文和图片

前两条命令用同一个问题检索论文，分别展示匹配片段和 JSON 格式的文件路径列表。第三条命令查找街道上的公交车。

```bash
python main.py search_paper "What is the main architecture of Transformer?" -p lite --top-k 5
python main.py search_paper "What is the main architecture of Transformer?" -p lite --files-only --json
python main.py search_image "a bus on the street" -p lite --top-k 5
```

### 4. 预览单篇分类和批量整理

`--dry-run` 只预览归档路径，`--recursive` 将子目录一并纳入整理。确认后，移除 `--dry-run` 即可将论文移入对应主题目录并更新索引。

```bash
python main.py add_paper data/papers_workspace/1512.03385_Deep_Residual_Learning_for_Image_Recognition.pdf --topics "CV,NLP,Multimodal,Generative,RL_Embodied" -p lite --dry-run
python main.py organize_papers data/papers_workspace --topics "CV,NLP,Multimodal,Generative,RL_Embodied" -p lite --recursive --dry-run
```

### 5. 打开网页

```bash
python main.py ui -p lite
```

访问 [本地网页](http://127.0.0.1:7860) 即可使用已建好的索引，或查看多模型评测图表。按 `Ctrl+C` 停止服务。

</details>

更多配置（`mid`、`api`）、中文检索和问答示例见[实验二使用说明](exp2/README.md)。
