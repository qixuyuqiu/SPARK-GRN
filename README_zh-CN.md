# SPARK-GRN

[English](https://github.com/qixuyuqiu/SPARK-GRN/blob/main/README.md) | 简体中文

SPARK-GRN 利用基因表达数据和不完整的调控先验网络，为每个转录因子（TF）排序候选靶基因（TG）。当有染色质可及性数据时，模型可以同时整合 RNA 和 ATAC 信息。

**[下载完整基准数据 data.zip（519.8 MiB）](https://github.com/qixuyuqiu/SPARK-GRN/releases/download/v2.0.0/data.zip)** · [查看 v2.0.0 发布页面](https://github.com/qixuyuqiu/SPARK-GRN/releases/tag/v2.0.0)

| 目的 | 入口 |
| --- | --- |
| 训练 SPARK-GRN | 下载上方的 `data.zip`，按下文说明解压。 |
| 查看 560 次单折训练的设置与结果 | [任务清单](https://github.com/qixuyuqiu/SPARK-GRN/blob/v2.0.0/manifest.json) · [逐折结果](https://github.com/qixuyuqiu/SPARK-GRN/blob/v2.0.0/reference_results/By_Fold.csv) · [基准汇总](https://github.com/qixuyuqiu/SPARK-GRN/blob/v2.0.0/reference_results/By_Suite.csv) |
| 重绘论文生物学案例图 | [图 5：A549](https://github.com/qixuyuqiu/SPARK-GRN/blob/v2.0.0/figures/Figure5_A549_NR3C1/plot_figure5.R) · [图 6：PBMC](https://github.com/qixuyuqiu/SPARK-GRN/blob/v2.0.0/figures/Figure6_PBMC_EBF1/plot_figure6.R) |

## 下载和解压基准数据

**基准数据单独存放在 GitHub Releases 的附件中。** 使用 `git clone` 或下载 GitHub 自动生成的 **Source code (zip)** 都不会获得这些数据。只查看存档结果或重绘图 5、图 6 时，无需下载 `data.zip`。

首次下载论文对应版本的代码：

```bash
git clone --branch v2.0.0 --depth 1 https://github.com/qixuyuqiu/SPARK-GRN.git
cd SPARK-GRN
```

在项目根目录（即 `run_benchmarks.py` 所在的目录）下载并解压数据：

```bash
curl -fL --retry 3 -o data.zip https://github.com/qixuyuqiu/SPARK-GRN/releases/download/v2.0.0/data.zip
unzip -n data.zip
```

也可在发布页面的 **Assets** 中点击 **data.zip**，然后解压到项目根目录。压缩包已经包含顶层 `data/` 文件夹，不要再额外创建一层。

```text
SPARK-GRN/
├── run_benchmarks.py
├── manifest.json
└── data/
    ├── partitions.csv
    ├── features/
    ├── folds/
    └── configs/
```

解压后的本地文件 `data/partitions.csv` 列出了每次训练的特征集、数据划分、配置、随机种子和样本数。如果路径为 `data/data/partitions.csv`，请将内层 `data/` 移至项目根目录。若已有旧版数据，请使用新目录，避免混用。

## 基准实验范围

| 基准名称（`--suite`） | 输入数据 | 设置数 | TG 留出折数 | TF 留出折数 |
| --- | --- | ---: | ---: | ---: |
| `BEELINE` | 仅 RNA | 44 | 220 | 220 |
| `Paired_Multiomics` | 配对 RNA 和 ATAC | 4 | 20 | 20 |
| `Unpaired_Multiomics` | 非配对 RNA 和 ATAC | 2 | 10 | 10 |
| `BEAR-GRN` | RNA 和 ATAC，以基因敲除（KO）数据为参考 | 6 | 30 | 30 |
| **合计** | | **56** | **280** | **280** |

每个实验设置分别采用靶基因留出（TG，`held_out_target`）和转录因子留出（TF，`held_out_tf`）两种方案。每种方案使用一套固定的五折划分，每折均包含训练集、验证集和测试集。两种方案分别评估，共计 56 × 2 × 5 = 560 次单折训练。

- **BEELINE**：包括 hESC、hHEP、mDC、mESC、mHSC-E、mHSC-GM 和 mHSC-L。每个数据集均使用细胞类型特异性 ChIP-seq、非特异性 ChIP-seq 和 STRING 三类参考网络，并分别设置 TFs+500 和 TFs+1000 两种候选基因集规模。mESC 另有两种基于 LOF/GOF 参考网络的设置。
- **配对 RNA–ATAC**：3T3、A549、GM12878 和 K562。
- **非配对 RNA–ATAC**：hESC 和 mESC。两种模态按基因标识符对应，无需匹配细胞。
- **BEAR-GRN KO**：`K562`、`E7.5_rep1`、`E7.5_rep2`、`E8.5_rep1`、`E8.5_rep2` 和 `Naive_mESC`。其中 `rep1` 和 `rep2` 表示不同样本，不代表重复划分。

## 运行基准实验

### 安装依赖

请在项目根目录下执行以下命令，使用 Python 3.10 或更高版本。论文实验环境为 PyTorch 2.5.1、CUDA 12.1、cuDNN 9.1.0 和 PyTorch Geometric 2.7.0。

先安装与 GPU 环境匹配的 PyTorch，再安装其他依赖。以论文使用的 CUDA 12.1 环境为例：

```bash
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
```

### 查看任务

以下命令列出 A549 靶基因留出方案的 5 个任务，只读取任务清单，不会启动训练，也不检查数据文件是否已解压。

```bash
python -B run_benchmarks.py plan --suite Paired_Multiomics --dataset A549 --holdout TG
```

### 运行全部实验

在 Linux 服务器上运行以下命令，完成全部 560 次单折训练并生成结果表：

```bash
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -B -u run_benchmarks.py train --workers 5
```

该命令在同一张 GPU 上并行训练同一实验设置、同一留出方案的五折模型。若显存不足，可调小 `--workers`，取值范围为 1 至 5。

### 运行指定实验

可组合使用 `--suite`（基准）、`--dataset`（数据集）和 `--holdout`（留出方案，取 `TG` 或 `TF`）筛选任务。以下命令可分别执行：

```bash
python -B run_benchmarks.py train --suite BEELINE --holdout TG
python -B run_benchmarks.py train --suite Paired_Multiomics --dataset A549 --holdout TF
python -B run_benchmarks.py train --suite Unpaired_Multiomics --holdout TG
python -B run_benchmarks.py train --suite BEAR-GRN --holdout TF
```

- `plan`：列出符合筛选条件的任务，不启动训练。
- `train`：执行训练。再次运行相同命令时，程序跳过已完成的折，重新训练未完成的折。
- `summarize`：汇总已完成的任务。请使用与训练时相同的筛选条件和输出目录，并确保所选任务均已完成。

默认输出目录为 `results/`。修改输入数据、运行环境或模型后，请通过 `--out` 指定新的输出目录，以免复用之前的结果。

### 训练与模型选择

每折最多训练 200 轮。若验证集上按 TF 宏平均的平均精确率（macro per-TF AUPRC，按 AP 计算）连续 20 轮未提高，则提前停止训练。测试前，程序恢复验证集该指标最高时保存的模型，再对测试集中的候选基因对打分。

RNA 消息传递图仅由训练集中的正例边构建。留出的基因仍保留其分子特征。

## 数据格式

[manifest.json](https://github.com/qixuyuqiu/SPARK-GRN/blob/v2.0.0/manifest.json) 中的路径均相对于项目根目录。输入矩阵已经过预处理，无需另行指定外部数据目录或重新划分数据集。

| 路径 | 内容 |
| --- | --- |
| `data/features/<feature>/part_*.npz` | 按基因顺序分块存储的特征，包含 `genes`、`rna`，多组学数据另含 `atac`。矩阵的行对应基因，列对应细胞。 |
| `data/folds/<id>.npz` | 包含 `train`、`validation`、`test`、`validation_nodes` 和 `test_nodes` 五个数组。 |
| `data/configs/<id>.json` | 每折的模型参数、训练参数和随机种子。 |
| `data/partitions.csv` | 各训练任务对应的输入数据、配置、划分文件及样本数。 |

训练集、验证集和测试集的每一行均为 `[TF 索引, 靶基因索引, 标签]`。前两列均以同一份有序基因列表为准，索引从 0 开始。标签 `1` 表示参考网络中的正例，`0` 表示未标注的基因对，并不意味着已通过实验证实两者不存在调控关系。

`validation_nodes` 和 `test_nodes` 分别记录验证集和测试集中留出的基因索引。数据加载器按清单中的顺序沿基因维度（轴 0）自动拼接各特征块。文件分块仅用于存储，与五折划分无关。

## 结果与评价指标

### 服务器存档与重跑结果

`reference_results/` 保存服务器上原始基准实验的三份结果表：

| 文件 | 汇总层级 | 记录数 |
| --- | --- | ---: |
| [By_Fold.csv](https://github.com/qixuyuqiu/SPARK-GRN/blob/v2.0.0/reference_results/By_Fold.csv) | 每折的评价指标 | 560 |
| [By_Condition.csv](https://github.com/qixuyuqiu/SPARK-GRN/blob/v2.0.0/reference_results/By_Condition.csv) | 每个实验设置在各留出方案下的五折均值 | 112 |
| [By_Suite.csv](https://github.com/qixuyuqiu/SPARK-GRN/blob/v2.0.0/reference_results/By_Suite.csv) | 每组基准在各留出方案下的平均结果 | 8 |

重新运行实验时，默认将新结果写入以下目录：

- `results/runs/<id>/`：保存最佳模型、训练历史、测试集预测分数及运行日志。预测分数的顺序与原测试集的行顺序一致。
- `results/tables/`：保存全部实验的汇总结果。
- `results/tables_subset/`：保存按条件筛选后的实验汇总结果。

### 指标计算

主要指标为 `macro_tf_ap`。每折仅纳入测试集中同时具有至少一个参考正例和一个未标注基因对的 TF。先为每个符合条件的 TF 分别计算平均精确率（AP），再对这些 TF 等权平均。`macro_tf_auroc` 和 `macro_tf_prevalence` 使用同一组 TF，分别计算 AUROC 和参考正例比例的宏平均值。

汇总时，先对每个实验设置的五折结果取平均，再在同一组基准、同一留出方案内对各实验设置等权平均。全局指标则将每折内所有 TF 的候选基因对合并后计算。

## 绘制图 5 和图 6

两个 R 脚本分别读取各自 `source_data/` 目录中的 6 个 CSV 文件，并将图片保存到脚本所在目录。绘图无需训练基准模型，也不会重新执行上游生物学分析。

请使用支持 Cairo 图形设备的 R 环境，确保可用 `grid` 包和 Arial 字体。安装 `ragg`、`svglite` 后，在项目根目录执行绘图命令：

```bash
Rscript -e 'install.packages(c("ragg", "svglite"), repos="https://cloud.r-project.org")'
Rscript figures/Figure5_A549_NR3C1/plot_figure5.R
Rscript figures/Figure6_PBMC_EBF1/plot_figure6.R
```

每个脚本默认导出 PNG 预览图、PDF、SVG 和 TIFF 文件。若只需 PNG 预览图，在对应绘图命令末尾添加 `--preview`。
