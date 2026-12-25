# 多模态机器学习课程实验

两个实验各自包含运行说明和代码，报告与最终结果保存在各自的 `result/` 目录。

| 实验 | 运行说明 | 实验报告 | 主要结果 |
| --- | --- | --- | --- |
| [实验一 · 噪声标签检测](exp1/) | [数据准备与推理](exp1/README.md) | [实验一 PDF](exp1/result/实验一_基于多模态集成模型的噪声标签检测实验报告.pdf) | [50 张图像的建议修正标签](exp1/result/noisy_labels.csv) |
| [实验二 · 本地文献与图像管理助手](exp2/) | [命令行与网页](exp2/README.md) | [实验二 PDF](exp2/result/实验二_本地多模态AI智能文献与图像管理助手实验报告.pdf) | [检索与分类指标](exp2/result/benchmarks/benchmark_summary.json) |

实验一从 `exp1/` 运行 `bash code/run_all.sh`。实验二的项目根目录是 `exp2/`，请先执行 `cd exp2`，再通过 [main.py](exp2/main.py) 运行各项命令。

<details>
<summary>实验二快速体验（Python 3.12 · CPU）</summary>

在 `exp2/` 中激活独立的 Python 环境后运行以下命令。`lite` 使用 MiniLM、CLIP 和 ChromaDB 支持论文检索、主题归档和以文搜图，网页可直接查看评测图表。

```bash
python -m pip install -r requirements.txt
python main.py ui -p lite
```

也可在终端中下载样例、建立索引并检索。首次加载模型需要联网或预先准备权重。

```bash
python scripts/download_data.py
python main.py index_papers data/papers_workspace -p lite
python main.py search_paper "Transformer architecture" -p lite
python main.py index_images data/images -p lite
python main.py search_image "a bus on the street" -p lite
```

[完整说明](exp2/README.md)包含分类预览、批量整理、中文检索和问答的示例。

</details>
