# FPP-Net 永磁同步电机跨域定子故障检测

[English](README.md) · [2048 点复现说明](revision_2048/README.md) · [实验结果](revision_2048/results) · [原始数据署名](NOTICE.md) · [1024 点原版](README_legacy_zh.md)

## 当前研究版本

论文 *Cross-Domain Stator Fault Detection in Permanent-Magnet Synchronous Motors Using a Lightweight Frequency-Position-Preserving Network* 的修订版代码位于 `revision_2048/`。

Chunpeng Liu、Xiaorui Dong、Yuze Guo、Shipeng Zhang、Huayu Wang、Zekai Lin

两项实验分别训练模型。KAIST-XM 用三台电机的振动信号测试跨电机检测，CEITEC-XL 用一台电机的三相电流测试跨负载检测。输出为健康或故障，任务不涉及故障类型或严重度识别。

修订版以固定频率网格上的 2048 点相对对数功率谱为输入，训练时增加一份减弱宽频谱包络的副本。推理只用原始谱，读出层保留 64 个有序频率位置。CEITEC 的转速用于筛选符合协议的窗口，分类器本身无需转速输入。

| 数据集 | 记录数 | 窗口数 | 窗口 BA（%） | 记录 BA（%） |
|---|---:|---:|---:|---:|
| KAIST-XM | 18 | 10,800 | 68.06 ± 1.34 | 69.44 ± 3.93 |
| CEITEC-XL | 56 | 6,717 | 94.38 ± 0.78 | 98.38 ± 1.39 |

BA 为平衡准确率。每个结果先对三个目标折等权平均，再对四组互不重叠的三模型集成计算均值和样本标准差。12 个随机种子为 20261014 至 20261025。KAIST-XM 每台电机只有一条健康记录。CEITEC-XL 空载窗口 BA 为 67.92 ± 4.27%。种子间波动仅反映固定记录上的训练差异。

## 复现步骤

在 Python 3.12 环境下，于仓库根目录运行以下命令。前两项核验可直接使用仓库内的权重和预测。

```bash
python -m pip install -r revision_2048/requirements.txt
python revision_2048/run.py verify
python revision_2048/audit.py
```

从 [Releases](https://github.com/dongxr2/FPP-Net/releases) 获取 `kaist-xm-grid2048.zip` 和 `ceitec-xl-grid2048.zip`，分别解压到仓库根目录，生成 `data2048/`。也可以使用[原始文件重建命令](revision_2048/README.md#make-the-feature-cache)。加载 72 份权重并重新推理使用以下命令。

```bash
python revision_2048/run.py evaluate --cache data2048
```

[验证记录](revision_2048/VALIDATION.md) · [模型对照](revision_2048/results/comparison.csv) · [逐种子和逐集成结果](revision_2048/results/runs.csv) · [逐记录结果](revision_2048/results/records.csv) · [权重清单](revision_2048/checkpoints.csv)

根目录的 `run.py`、`checkpoints/`、`results/` 和 v1 数据包保留[早期版本](README_legacy_zh.md)的 1024 点实现。两个版本共用样本清单和数据划分，特征与权重不能混用。

请引用 [KAIST 原始数据](https://doi.org/10.17632/rgn5brrgrn.5)、[CEITEC 原始数据](https://doi.org/10.5281/zenodo.13889418)和[软件](CITATION.cff)。代码按 [MIT 许可](LICENSE)发布，派生数据保留原始数据的 CC BY 4.0 许可，详见 [NOTICE.md](NOTICE.md)。
