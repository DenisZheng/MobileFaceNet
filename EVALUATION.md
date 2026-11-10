# MobileFaceNet 标准十折复评（2026-11-10）

**已在本机 NVIDIA T600 上完成最佳和最终模型的 LFW、CFP-FP、AgeDB-30 复评。** 模型未重新训练，已发布的最佳模型未替换；测试数据、图片和逐对距离不入库。

## 1. 模型、数据和协议

- 最佳：`BEST_checkpoint.tar`，epoch index 48（第49轮），也是当前 `weights/` 推理模型的来源。
- 最终：`checkpoint.tar`，epoch index 49（第50轮）。两者的 checkpoint `acc` 都是历史最佳值，复评不读取该字段作为成绩。
- LFW 6,000 对、CFP-FP 7,000 对、AgeDB-30 6,000 对；文件来自旧 ArcFace 工作流，复制后 SHA-256 与源文件一致。配对顺序保持不变，未混用旧模型或旧成绩。
- 每个连续留出折含同等数量的同人/异人配对；总计十折，`shuffle=False`。
- 每折仅用其他九折在 `np.arange(0, 4, 0.01)` 网格上选择准确率最高的平方 L2 阈值，并列时选第一个阈值。在留出折上固定该阈值测试；`distance < threshold` 判同人。不做 PCA，不在留出折调阈值。
- RGB、112×112、`(pixel / 255 - 0.5) / 0.5`；模型 `eval()`、FP32、无 AMP/TF32，batch64，尾 batch 正常处理、不补重复图。
- 主口径为原图与水平翻转的原始特征相加，再做 L2 normalization；同时报告单图 L2 特征的部署参考成绩。模型推理 FP32，特征收集、融合和距离统计 float64，与参考实现口径一致。
- 协议参考：[InsightFace verification.py](https://github.com/deepinsight/insightface/blob/master/recognition/arcface_torch/eval/verification.py)。这里独立实现所需协议，不依赖 mxnet/scipy/sklearn，也不需要完整 MS1MV3 训练集。

## 2. 结果：翻转融合（主口径）

均为十折准确率的**均值 ± 标准差**；百分数后面的标准差单位为百分点，使用 `ddof=0`，不是置信区间。FP 为异人被判同人，FN 为同人被判异人。

| 模型 | 验证集 | 均值 ± 标准差 | FP | FN | 错误对数 |
|---|---|---|---:|---:|---:|
| 最佳 index48 | LFW | **99.3667% ± 0.4203** | 9 | 29 | 38 / 6,000 |
| 最佳 index48 | CFP-FP | **92.8000% ± 1.4863** | 207 | 297 | 504 / 7,000 |
| 最佳 index48 | AgeDB-30 | **94.2333% ± 1.1479** | 123 | 223 | 346 / 6,000 |
| 最终 index49 | LFW | 99.3500% ± 0.4561 | 9 | 30 | 39 / 6,000 |
| 最终 index49 | CFP-FP | 93.0571% ± 1.6403 | 180 | 306 | 486 / 7,000 |
| 最终 index49 | AgeDB-30 | 94.1333% ± 1.1025 | 121 | 231 | 352 / 6,000 |

最终轮在 CFP-FP 较高，而最佳轮在 LFW、AgeDB-30 较高；不能据此声称某一模型全面更好，也没有做差异显著性检验。继续保留训练期选定的最佳模型，不根据这些测试成绩反复挑选轮次或调模型。

## 3. 单图口径（没有翻转融合）

| 验证集 | 最佳 index48 | 最终 index49 |
|---|---|---|
| LFW | 99.1500% ± 0.4740 | 99.1667% ± 0.5869 |
| CFP-FP | 92.6286% ± 1.3971 | 92.5429% ± 1.3337 |
| AgeDB-30 | 93.9667% ± 1.1050 | 93.6500% ± 1.0123 |

当前 ONNX 图只包含单次 backbone，不包含翻转融合或 L2 normalization。翻转融合要做两次推理；不能把上表之外的融合成绩直接作为单图部署精度。这些表是 PyTorch 实测结果，尚非 ONNX/量化/设备实测精度。

## 4. 验证和可追溯记录

- 本机环境：Python3.11.11、torch2.7.1+cu118、NumPy2.4.6、OpenCV5.0.0，NVIDIA T600 Laptop GPU，使用既有 `hand-gesturedet` CUDA 环境；临时清除 `PYTHONPATH` 污染，没有更换训练环境或训练权重。
- 运行时间：本机时间2026-11-10 13:17:51至13:21:29，约218秒，包含两模型×三数据集、单图/翻转特征推理和统计，不是单图推理延迟基准。
- `test_evaluate_verification.py` 的10项回归通过：九折阈值隔离、连续折索引、标量参考、边界/并列规则、正样本子集拒绝、受限NumPy加载、RGB、与torchvision归一化逐位一致、尾batch和翻转融合。
- 对12种模型/数据/单图或融合组合的**120折**，另用独立标量阈值循环检查阈值、FP/FN、均值/标准差，通过；模型、数据和执行源码SHA-256均通过。
- 可入库的聚合报告：[evaluation/20261110-summary.json](evaluation/20261110-summary.json)。包含每折指标、环境、协议、模型/数据/源码SHA-256，没有图片、特征或逐对距离。
- 原始详细报告在本机 `D:\Datasets\face-verification\results\mobilefacenet-e50-20261110\`：`summary.json`、6份模型/数据报告、12份逐对CSV和 `SHA256SUMS`。这些文件不自动上传GitHub。聚合副本记录了原始summary的SHA-256。
- 本次新增脚本执行时的源码基线为 `c86ece2`，脚本本身当时尚未提交，因此同时记录了脚本SHA-256；不能把基线commit误写成已包含该脚本的commit。

## 5. 与训练期99.3833%的区别及局限

1. 训练期在同一批6,000对上选阈值并测准确率；本次每折只在其他九折选阈值，不能将两种指标混写。复评读取原始bin，训练使用展开JPEG；未对两个图片入口逐像素审计，不能把所有差异都单独归因于十折协议。
2. **LFW曾用于训练期间选择最佳checkpoint**，因此本次即便使用标准十折，也不是全新、从未参与模型选择的盲测。
3. CFP-FP、AgeDB-30未作为本次foamliu训练的选模指标，但尚未审计它们与MS1MV3的身份或图片重叠，不能声称严格身份独立。
4. 报告中的FAR/FRR是在每折“最高准确率阈值”下汇总的数值，**不是指定低FAR（如1e-4）下的TAR**。不要把每折阈值均值直接当生产阈值。
5. 自定义 `xqlfw.bin`、`holdout.bin` 全是同人正样本，不纳入本次标准评估，也不用于挑阈值或估计误接受率。
6. 尚缺未见目标摄像头人群的阈值校准/留出测试，ONNX真实数据精度复核、ESP-PPQ校准与量化精度、ESP-DL上板验收。模型仍仅限非商业研究。

## 6. 重复执行

在仓库根目录，使用安装有 `torch`、`torchvision`（测试归一化对照）、`numpy`、`opencv-python` 的环境，先下载Release中的两个可信checkpoint，自备验证bin。测试与执行命令：

```powershell
python -m unittest test_evaluate_verification -v
python evaluate_verification.py `
  --data-dir D:\Datasets\face-verification\insightface `
  --weights BEST_checkpoint.tar checkpoint.tar `
  --datasets lfw cfp_fp agedb_30 --device cuda --batch-size 64 `
  --out-dir D:\Datasets\face-verification\results\mobilefacenet-repeat1
```

`--out-dir`必须是仓库外的新目录，程序拒绝覆盖已存在结果。用CPU可改 `--device cpu`；实际耗时和数值应以新报告为准。读取bin仅允许bytes和NumPy数组所需的重建对象，不回退到任意pickle全对象加载。

旧 `lfw_eval.py` 仍服务训练期评估，`validate_artifacts.py` 仍服务转换一致性检查；两者不会因为新增复评入口而改变行为。
