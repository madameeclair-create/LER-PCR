# 点云配准中基于局部擦除和重新匹配的背景位姿恢复

[English](README.md)　[模型权重](CHECKPOINTS.md)　[完整复现流程](docs/reproduction.md)

论文作者顺序为 Minghu Wu, Yiming Zhang, Juan Wang, Nan Zhao, Haina Song, and Liquan Guo。引用信息见 [CITATION.cff](CITATION.cff)。

LER-PCR 采用局部擦除和重新匹配来恢复静态背景位姿。当两次扫描之间有物体移动时，配准算法可能对齐移动物体，导致固定背景错位。本项目先评估整幅点云对初始位姿的支持程度。支持较弱时，算法依次移除六个局部邻域并重新配准。只有多个试验给出相近的候选位姿，且在完整源点云与参考点云的多个区域均有改善时，才替换初始位姿。

## 核对论文中的两种评测指标

先运行 python tools/benchmark_recall.py 复算表 4 和平移条件下的基准召回率。表 1 的旋转和平移联合成功率由另一个脚本计算。解压后在项目根目录执行下列命令即可复算表格和五张统计图，无需显卡。数据表字段和各次运行的差异见 [复现说明](reproduction/README.md)。

~~~sh
python -m pip install -r reproduction/requirements.txt
python reproduction/verify.py
python reproduction/replay.py > results.json
python reproduction/figures.py
~~~

## 无显卡、无数据集也能完成的检查

进入仓库根目录。前两条命令只用 Python 标准库，分别校验文件和复算归档指标。

```sh
python tools/check_files.py
python tools/protocol.py reference
```

以下命令用 NumPy 和 SciPy 测试几何判据，并回放论文中编号 18783 的样例。

```sh
python -m pip install -r requirements.txt
python tools/check_geometry.py
python tools/replay_case.py
python -m unittest discover -s tests
```

回放使用保存的候选位姿和区域支持信息。第 4 次移除产生的候选被选中，平移误差从 0.737 米降至 0.031 米。重新计算点云支持分数需要额外下载原始扫描。上述检查均不执行神经网络推理。

## 复算结果应如何解读

在 128 对扫描上分别构造原始输入、区域删除和局部平移，共 384 个输入。成功需要同时满足旋转误差小于 5° 和平移误差小于 0.20 米。

| 方法 | 成功数 |
| --- | ---: |
| GeoTransformer | 273 / 384 |
| 原始 CAST 权重 | 285 / 384 |
| 微调权重下的初始位姿 | 291 / 384 |
| 使用同一微调权重并加入位姿恢复 | 293 / 384 |

同权重对比的净增量是 2 次。在完整局部平移实验中，按每个数据集的 8 个场景等权计算，3DMatch 和 3DLoMatch 分别提高 0.75 和 0.34 个百分点。两组统计的样本范围不同。[评测记录与计算方法](benchmarks/README.md)

## 用自己的点云预测

请先按[运行环境](docs/reproduction.md#environment)安装 Linux、CUDA 和原生扩展。另行取得微调模型，将它放在 `weights/augmented_cast.pt`。也可以设置 `POSE_WEIGHTS` 指向存放该文件的目录。

以米为单位，将源点云和参考点云保存为两个三列的 float32 数组。点数可以不同。这里的 `source` 和 `reference` 表示你已读入的 XYZ 数组。

```python
import numpy as np
np.savez_compressed("pair.npz", src_points=np.asarray(source, dtype=np.float32),
                    ref_points=np.asarray(reference, dtype=np.float32))
```

```sh
python tools/check_files.py weights/augmented_cast.pt
python predict_translation_recovery.py --package . --input pair.npz --output pose.json --seed 11
```

请使用新的输出文件名。先检查 `valid`，再读取 `source_to_reference`。该 4 × 4 矩阵将源点云变换到参考点云坐标系。行向量的计算方式为 `src @ R.T + t`。

## 训练与完整测试

- [训练](docs/reproduction.md#training)使用 60 个场景中的 240 对训练样本，训练 3 轮。
- [基准评测](docs/reproduction.md#evaluation)支持 384 个配对输入和 25,035 个完整输入。
- [结果汇总](docs/reproduction.md#scoring)检查样本是否重复、缺失或与清单不一致。
- [消融实验](docs/reproduction.md#controls)提供随机移除、预算变化、单侧评分和不同运动条件的入口。

项目原始代码沿用 [MIT 许可](LICENSE)。请保留[第三方署名](THIRD_PARTY.md)。模型权重和原始扫描单独获取。
