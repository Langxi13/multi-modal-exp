# 实验一 · 多模态噪声标签检测

从课程提供的 441 张图像、97 个候选类别中，找出最可能错标的 50 张图像并给出修正类别。模型只使用图像像素和类别名称，文件名用于关联输入和输出。

## 定稿结果

[实验报告](result/实验一_基于多模态集成模型的噪声标签检测实验报告.pdf)收录了方法、消融分析和 50 张图像的结果表。完整类别名及同义词保存在下列文件中。

| 文件 | 内容 |
| --- | --- |
| [noisy_labels.json](result/noisy_labels.json) | 每张图像的文件名 `filename`、原始标注 `annotation_cls` 与模型建议的修正类别 `true_label` |
| [noisy_labels.csv](result/noisy_labels.csv) | 同一批 50 张图像的排序、异常分、类别概率与票数 |
| [noisy_labels_detailed.json](result/noisy_labels_detailed.json) | 每个模型对这 50 张图像的预测明细 |

## 方法

主方案集成 SigLIP 2 Giant、DFN5B-CLIP、SigLIP 2 SO400M、MetaCLIP 和 OpenCLIP ConvNeXt-XXL。CLIP ViT-L/14-336 用作基线。模型名称与权重来源见 [config.py](code/config.py)。

每个类别使用 80 个文本模板。图像特征取原图与水平翻转结果的平均值。模型输出经温度校准后等权融合，再结合留一视觉原型计算异常分。按异常分从高到低选取 50 张图像，再为每张图像排除原标签，选取得分最高的类别。

## 重新运行

以下命令从仓库根目录开始。建议在具备 NVIDIA GPU 的 Linux 环境中为实验一单独建环境。初次执行会从 ModelScope 下载六组模型权重。

1. 将课程提供的 `Experiment1_Image.zip` 放进 `exp1/` 目录。仓库已附[原始标注](data/experiment_1_infos.json)。
2. 在终端中执行以下命令。解压时只提取 441 张图像，跳过压缩包中的系统文件。

```bash
cd exp1
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r code/requirements.txt
unzip -n Experiment1_Image.zip 'Experiment1_Image/*.JPEG' -d data
bash code/run_all.sh
```

脚本依次下载权重、提取特征、集成检测并绘图。本次运行的结果写入 `exp1/outputs/results/`，图表写入 `exp1/outputs/figures/`。`exp1/result/` 下的定稿文件保持不变。
