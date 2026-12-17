# MobileFaceNet：MS1MV3 训练与 128 维推理

[English](README.md) | **简体中文**

本仓库维护一条修复后的 **128 维 MobileFaceNet** 训练、验证和导出链路。保留 foamliu 的 backbone 结构，但使用本项目的配置、MS1MV3 数据处理、checkpoint 格式、评估工具和自训练产物。它**不是**另一条 InsightFace `arcface_torch` / 512 维 MobileFaceNet 工作流。

已完成的正式训练使用 GTX1060 6GB、MS1MV3、FP32、batch64、50轮。本文只描述**本仓库的实测结果和当前可用入口**，不沿用上游成绩或旧版用法。

**模型仅限非商业研究用途。** 源码的 [Apache-2.0 许可](LICENSE) 不覆盖 MS1MV3 衍生模型的使用限制，使用前请阅读 [MODEL_USAGE.md](weights/MODEL_USAGE.md)。

## 当前状态

- 正式训练已完成：50轮、4,046,500次优化器更新，正常退出码0。
- 最佳 checkpoint：编号48（第49轮）；最终 checkpoint：编号49（第50轮）。当前分发的推理模型仍来自最佳 checkpoint。
- 两个 checkpoint 均已完成 LFW、CFP-FP、AgeDB-30 标准十折复评。
- ONNX checker、CPU/T600 上 PyTorch–TorchScript–ONNX 数值对照通过。ONNX Runtime 实测为 **CPUExecutionProvider**，不是 CUDA provider。
- ONNX真实数据精度、全新目标摄像头场景验收、ESP-PPQ量化与ESP-DL部署**尚未验证**。ESP部署是目标，不是已完成结论。

## 实验分支：Training V2.2

独立的 [`training-v2.2-quant-health` 分支](https://github.com/DenisZheng/MobileFaceNet/tree/training-v2.2-quant-health) 增加了训练与诊断流程，用于研究 `conv2 → gdconv` 附近的低信号通道及其对 INT8 量化的影响。

分支包含可配置的 LR / BN / Bias Weight Decay、可选 Warmup、全量数据集确定性 Probe 采样、通道与激活健康度报告，以及基于 BN 折叠权重估算的 PoT INT8 量化风险报告。

**当前状态：** 这是独立的实验诊断分支，不替代已经完成的 V1 训练及其发布权重。V2.2 手册定义了 A/B/C/D 对照实验，优化器参数仍是待验证候选方案，不能直接视为效果提升。V1 的验证成绩也不能归到 V2.2 名下；估算的量化网格不能代替 ESP-PPQ 实际量化 scale。实验范围、命令和结果解释见 [TRAINING_V2.md](https://github.com/DenisZheng/MobileFaceNet/blob/training-v2.2-quant-health/TRAINING_V2.md)。

## 本项目实测精度

标准十折准确率，数值为**均值 ± 折间标准差**，单位为百分数（`ddof=0`）。每个留出折的阈值只用另外九折选择。这是 PyTorch 实测结果，不是 ONNX 或 ESP 设备实测结果。

| Checkpoint | 特征口径 | LFW | CFP-FP | AgeDB-30 |
|---|---|---|---|---|
| 最佳，编号48 | 单图 | 99.1500 ± 0.4740 | 92.6286 ± 1.3971 | 93.9667 ± 1.1050 |
| 最佳，编号48 | 原图 + 翻转 | 99.3667 ± 0.4203 | 92.8000 ± 1.4863 | 94.2333 ± 1.1479 |
| 最终，编号49 | 单图 | 99.1667 ± 0.5869 | 92.5429 ± 1.3337 | 93.6500 ± 1.0123 |
| 最终，编号49 | 原图 + 翻转 | 99.3500 ± 0.4561 | 93.0571 ± 1.6403 | 94.1333 ± 1.1025 |

- 两个 checkpoint 的训练期 LFW 均为 **99.3833%**。训练期在同一批6,000对上选阈值并测准确率，口径不同，**不是上表的标准十折指标**。
- LFW曾参与选择最佳 checkpoint，因此十折成绩也不是全新盲测；MS1MV3与验证集的身份/图片重叠尚未审计。
- 翻转融合需要两次前向。交付的 backbone 不包含翻转融合或 L2 normalization，不能把融合成绩当作单图部署精度。
- 本项目**没有 MegaFace 实测结果**，不以论文或上游成绩替代自身产物的成绩。

完整协议、错误计数和边界见 [EVALUATION.md](EVALUATION.md)；逐折聚合指标和 SHA-256 绑定见 [evaluation/20261110-summary.json](evaluation/20261110-summary.json)。

## 模型产物与输入契约

仓库已包含以下推理产物：

| 文件 | 格式 | 来源 |
|---|---|---|
| [weights/mobilefacenet.pt](weights/mobilefacenet.pt) | 仅 backbone 的 state_dict | 最佳 checkpoint，编号48 |
| [weights/mobilefacenet_scripted.pt](weights/mobilefacenet_scripted.pt) | TorchScript | 同一 backbone |
| [weights/mobilefacenet.onnx](weights/mobilefacenet.onnx) | FP32、opset11、固定形状 | 同一 backbone |

完整最佳/最终 checkpoint、训练日志和筛选后的证据放在 [GitHub Release](https://github.com/DenisZheng/MobileFaceNet/releases/tag/mobilefacenet-ms1mv3-gtx1060-e50-20261110)，不把完整训练文件放进 Git。原有 RetinaFace 对齐检测权重未替换。

- 输入：已检测并完成五点对齐的 **112×112 RGB** 人脸，ONNX 为 FP32 NCHW `[1,3,112,112]`。
- 归一化：`NORM_PRESET='esp'`，`(pixel / 255 - 0.5) / 0.5`。本次权重不能套 ImageNet 归一化。
- 输出：原始 `[1,128]` embedding，**没有 L2 normalization**。余弦比较前自行归一化，判定阈值使用独立的目标场景校准数据确定。
- Backbone：**999,936参数**；93,431类 ArcFace 分类头只在训练时使用。

来源、校验值和验证细节见 [weights/README.md](weights/README.md)、[manifest.json](weights/manifest.json)、[SHA256SUMS](weights/SHA256SUMS)。

## 当前数据与目录约定

仓库及Release**不分发数据集或人脸图片**。

| 用途 | 数据 | 规模 / 协议 |
|---|---|---|
| 正式训练 | MS1MV3 / MS1M-RetinaFace-t1 | 5,179,510张、93,431类，标签`0..93430` |
| 训练期监控 | 预对齐LFW JPEG配对 | 6,000对，同一批样本选阈值 |
| 标准验证 | `lfw.bin` | 6,000对，连续十折 |
| 姿态验证 | `cfp_fp.bin` | 7,000对，连续十折 |
| 年龄验证 | `agedb_30.bin` | 6,000对，连续十折 |

保留原始bin配对顺序。此前机器上的自定义 `xqlfw.bin` 和 `holdout.bin` 只有同人正样本，不是完整标准测试集，未纳入上述成绩。

复评的三个bin放在**仓库外的数据目录**。训练时，当前 [config.py](config.py) 要求容器内 `/workspace/data` 满足：

```text
data/
  ms1m-retinaface-t1/train.rec
  ms1m-retinaface-t1/train.idx
  images/                         # pre_process.py生成
  faces_ms1m_112x112.pickle        # pre_process.py生成
  lfw_extracted/
    same/NNNN_1.jpg, NNNN_2.jpg    # 3,000个完整同人配对
    diff/NNNN_1.jpg, NNNN_2.jpg    # 3,000个完整异人配对
```

`pre_process.py` 在没有MXNet时使用内置RecordIO读取器，校验图片数、类别数和标签范围；它**不生成LFW JPEG配对目录**。训练前必须已经准备好该目录，放一个 `lfw.bin` 不会自动转换。本仓库目前没有从bin生成此训练布局的CLI；标准复评入口则直接读取原始bin，无需展开。

## 已验证的环境

| 阶段 | 实际记录 | 硬件 |
|---|---|---|
| 正式训练 | Python3.11.10、torch2.5.1+cu124、torchvision0.20.1+cu124；镜像`mobilefacenet:torch2.5.1-cu124` | GTX1060 6GB、驱动580.178.04 |
| 标准复评 | Python3.11.11、torch2.7.1+cu118、NumPy2.4.6、OpenCV5.0.0 | T600 Laptop GPU 4GB、驱动511.99 |
| CPU产物检查 | Python3.10.7、torch2.5.1+cpu、ONNX1.17.0、ONNX Runtime1.20.1 | CPU |

这是分别验证过的环境，不代表CUDA构建与GPU驱动可以任意互换。使用隔离环境和匹配驱动的PyTorch构建；训练Docker镜像不是本机T600的复评环境。

- 完整训练/导出依赖见 [requirements.txt](requirements.txt) 和 [Dockerfile](Dockerfile)。`export_onnx.py` 会导入对齐辅助模块，即使只导出backbone，也需要scikit-image等完整依赖。
- `validate_artifacts.py`：需要torch、numpy、onnx、onnxruntime；它不是识别准确率测试。
- `evaluate_verification.py`：需要torch、numpy、opencv-python。回归测试额外使用torchvision对照预处理。
- Dockerfile未安装ONNX Runtime，也没有锁死所有次要依赖。重新构建必须重新检查版本；实机记录中的版本/镜像ID不代表以后每次构建都逐字节一致。
- 本机的全局Python3.10 `PYTHONPATH` 可能污染Python3.11虚拟环境；运行时**临时清除、用后恢复**，不要拿训练环境覆盖复评环境。

## 使用已训练模型

以下命令在仓库根目录、安装好上述依赖的环境中运行。产物检查不需要训练数据集：

```powershell
python validate_artifacts.py --device cpu
```

下面使用用户提供的已对齐图片 `aligned_face.jpg`，在CPU提取128维特征：

```python
import cv2
import torch
from mobilefacenet import MobileFaceNet

image = cv2.imread('aligned_face.jpg')
if image is None or image.shape != (112, 112, 3):
    raise ValueError('Provide a five-point-aligned 112x112 face image')
rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
x = torch.from_numpy(rgb.transpose(2, 0, 1)).unsqueeze(0).float()
x = (x / 255 - 0.5) / 0.5
model = MobileFaceNet().cpu().eval()
model.load_state_dict(torch.load('weights/mobilefacenet.pt',
                                map_location='cpu', weights_only=True))
with torch.inference_mode():
    embedding = torch.nn.functional.normalize(model(x), dim=1)
print(tuple(embedding.shape))  # (1, 128)
```

该示例不是检测器、摄像头应用或带标定阈值的身份判定系统。上游需提供人脸对齐，下游需自行实现注册、比较与场景阈值。

## 重现标准复评

从本项目Release下载 `BEST_checkpoint.tar` 和 `checkpoint.tar` 到仓库根目录；三个原始bin按下方示例放到外部目录。命令使用PowerShell，路径按实际机器调整：

```powershell
python -m unittest test_evaluate_verification -v
python evaluate_verification.py `
  --data-dir D:\Datasets\face-verification\insightface `
  --weights BEST_checkpoint.tar checkpoint.tar `
  --datasets lfw cfp_fp agedb_30 --device cuda --batch-size 64 `
  --out-dir D:\Datasets\face-verification\results\mobilefacenet-new-run
```

输出目录必须是仓库外的新目录。只复评仓库内的最佳backbone，可改为 `--weights weights/mobilefacenet.pt`，不需要完整checkpoint或训练集。按环境选择 `--device cpu`。原始数据、embedding和逐对距离CSV不要提交Git。

## 开始一次新训练

**已发布的训练已经结束。下列命令会开始新训练，不是续训，也不是只做验证。** 应使用独立的干净checkout/产物目录，避免覆盖已有checkpoint；先准备好上面的完整数据布局并确认磁盘空间。

示例使用PowerShell控制支持GPU的Docker宿主。`$dataRoot` 是已存在的外部训练数据目录，挂到 `/workspace/data`；已完成的Linux宿主训练使用同样的容器内相对路径。宿主必须满足CUDA12.4镜像及NVIDIA Container Toolkit要求：

```powershell
$project = (Get-Location).Path
$dataRoot = 'D:\Datasets\mobilefacenet-training'
docker build -t mobilefacenet:torch2.5.1-cu124 .
docker run --rm --gpus all --shm-size=1g `
  --mount "type=bind,source=$project,target=/workspace" `
  mobilefacenet:torch2.5.1-cu124 python smoke_test.py

# 仅对新数据执行：写入images/和pickle，不会准备LFW配对。
docker run --rm --gpus all --shm-size=1g `
  --mount "type=bind,source=$project,target=/workspace" `
  --mount "type=bind,source=$dataRoot,target=/workspace/data" `
  mobilefacenet:torch2.5.1-cu124 python pre_process.py

# 使用新的容器名和新的训练工作目录。
docker run --name mobilefacenet-train-new --gpus all --shm-size=1g `
  --mount "type=bind,source=$project,target=/workspace" `
  --mount "type=bind,source=$dataRoot,target=/workspace/data" `
  mobilefacenet:torch2.5.1-cu124 python -u train.py --batch-size 64 --end-epoch 50
```

已完成的配置为FP32、4个DataLoader worker、SGD/Nesterov、初始学习率0.1、里程碑`[10,20,30,40]`。当前训练器**没有AMP开关**。必须显式传 `--batch-size 64`：解析器通用默认值是512，并不是GTX1060的已验证配置。workers目前固定在 `train.py` 中，不能通过CLI参数调整。

每轮结束自动执行训练期LFW评估，在 `runs/` 写入TensorBoard标量，保存 `checkpoint.tar`，仅在成绩严格提高时更新 `BEST_checkpoint.tar`。checkpoint的 `acc` 字段是历史最佳值。标准十折复评是独立步骤，不是训练结束时自动进行的评估。

## 导出及部署边界

`weights/` 已提供可用ONNX。如需重新导出候选模型，先安装完整导出依赖，并使用新文件名，不要直接替换已发布产物：

```powershell
python export_onnx.py --weights weights/mobilefacenet.pt --out mobilefacenet-candidate.onnx --opset 11
```

`export.py` 固定读取 `BEST_checkpoint.tar`，输出根目录的 `mobilefacenet.pt` 和 `mobilefacenet_scripted.pt`，会覆盖同名文件。`weights/convert2onnx.py`、`extract.py`、`demo.py` 和 `custom_*.py` 是保留的历史工具，**不是当前主线入口**。

后续仍需：真实数据上的PyTorch/ONNX精度一致性、独立代表性校准子集、目标摄像头阈值与留出测试、ESP-PPQ量化和ESP-DL实机验收。ONNX图能运行不代表量化精度或部署已达标。

## 记录、来源与论文

- [GTX1060 / MS1MV3完整实机记录](20261023-GTX1060-MS1MV3实机记录.md)
- [标准复评报告](EVALUATION.md)、[模型来源与用法](weights/README.md)、[工程修复清单](PATCH_NOTES.md)
- [详细训练手册](MobileFaceNet-foamliu修复版-训练流程.md)：包含历史faces_emore/RTX4080方案，当前执行以配置和实机记录为准。
- [Conda版手册](MobileFaceNet-foamliu修复版-训练流程-Conda.md)：保留的替代方案，不是本次已发布训练的环境。

Backbone实现来自 [foamliu/MobileFaceNet](https://github.com/foamliu/MobileFaceNet)，上游基线 `a6cc903`，源码遵循Apache-2.0。本项目修复和维护训练交付链路，不宣称重新设计了模型结构。原始论文：[MobileFaceNets: Efficient CNNs for Accurate Real-Time Face Verification on Mobile Devices](https://arxiv.org/abs/1804.07573)。这里只保留来源与引用，不将其研究背景或成绩写成本项目实测结果。
