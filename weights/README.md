# MobileFaceNet 自训练模型 / Trained models

本目录分发本项目在 GTX 1060 上完成的 **128 维**识别模型，来源为本次 `BEST_checkpoint.tar`（第 49 轮，日志编号 `48`）。第 50 轮与其训练期 LFW 成绩并列，按照训练代码的严格大于规则，最佳文件没有被最后一轮替换。

**仅限非商业研究用途**，见 [MODEL_USAGE.md](MODEL_USAGE.md)。这些文件不是第三方未知来源权重，也不是上游 Release v1.0 的 512 维模型。`retinaface/weights/mobilenet0.25_Final.pth` 是独立的对齐检测模型，没有替换。

## 文件与来源

| 文件 | 用途 | 大小（字节） |
|---|---|---:|
| `mobilefacenet.pt` | bare backbone state_dict，使用 `torch.load(..., weights_only=True)` | 4,181,078 |
| `mobilefacenet_scripted.pt` | TorchScript，使用 `torch.jit.load` | 4,237,115 |
| `mobilefacenet.onnx` | 固定输入、opset 11、FP32 推理图 | 3,998,054 |
| `manifest.json` | 数据规模、训练配置、最佳/最终 checkpoint、来源与 SHA-256 | — |
| `training-metrics.json` | 完整 50 轮训练期 LFW 曲线与学习率 | — |
| `validation-cpu.json` / `validation-gpu.json` | 可复现的模型数值校验记录 | — |
| `SHA256SUMS` | 推理模型和交付记录的校验值 | — |

完整 checkpoint（含分类头和优化器状态）、训练日志及筛选后的环境证据放在 [GitHub Release](https://github.com/DenisZheng/MobileFaceNet/releases/tag/mobilefacenet-ms1mv3-gtx1060-e50-20261110)，不放入 Git 主仓库。

## 输入与输出契约

- 输入：名为 `input` 的 FP32 张量，固定 `[1, 3, 112, 112]`、NCHW、**RGB**。
- 图片应先完成人脸检测、5 点对齐并缩放到 112×112；模型不包含检测或对齐。
- 归一化：`NORM_PRESET='esp'`，像素使用 `(x - 127.5) / 127.5`，即 `ToTensor()` 后 mean/std 都为 `0.5`。不能直接套 ImageNet mean/std。
- 输出：名为 `embedding` 的 `[1, 128]` 原始 backbone 特征。图内**没有 L2 normalization**；用于余弦比较前需自行归一化，并在目标场景中确定阈值。
- 训练期 LFW 使用原图与水平翻转各一次推理，特征相加后做 L2 normalization。单次推理图本身不包含翻转融合，不能把训练期准确率直接当成单图部署准确率。

## 精度与验证边界

- 训练：MS1MV3，5,179,510 张、93,431 类；batch 64、FP32、4 workers、50 轮。
- 最佳与最后一轮训练期 LFW 均为 **99.3833%**（6,000 对）。训练期在同一批样本上选择阈值并计算准确率，**不是标准 10 折交叉验证**。
- 标准十折复评已完成：最佳模型的 LFW / CFP-FP / AgeDB-30 翻转融合均值为 **99.3667% / 92.8000% / 94.2333%**，单图均值为 **99.1500% / 92.6286% / 93.9667%**；最终模型结果和标准差见 [完整报告](../EVALUATION.md)。这次未替换权重；LFW 曾参与选模，不能称全新独立盲测。
- ONNX full checker 通过；固定输入/输出、算子和模型 SHA-256 已检查。
- CPU PyTorch / ORT 最大绝对差约 `6.20e-5`；T600 GPU PyTorch / ORT 最大绝对差约 `5.66e-5`。均为八组模拟归一化输入，`rtol=1e-3, atol=1e-4`；这验证转换一致性，不验证识别精度。
- PyTorch / TorchScript 在上述 CPU、GPU 检查中输出一致。
- **ONNX Runtime 使用 CPUExecutionProvider**。标准十折使用 PyTorch，不代表 ORT/量化精度已复核。未验证 ORT CUDA provider、ONNX 真实数据精度、目标场景留出测试、ESP-PPQ 量化或 ESP-DL 上板。

## 使用与重验

在仓库根目录运行，使用安装有 `torch`、`numpy`、`onnx`、`onnxruntime` 的环境：

```powershell
python validate_artifacts.py --device cpu
python validate_artifacts.py --device cuda
# 下载 Release 的最佳 checkpoint 后，可额外校验模型来源：
python validate_artifacts.py --device cuda --checkpoint BEST_checkpoint.tar
```

使用本机 `hand-gesturedet` CUDA 环境时，先临时清除污染的 `PYTHONPATH`，不要修改系统变量；该环境的实际版本和 GPU 写在 `validation-gpu.json` 中。本次只补充验证依赖，没有替换该环境的 torch/torchvision。

PyTorch state_dict 示例：

```python
import torch
from mobilefacenet import MobileFaceNet

model = MobileFaceNet().eval()
model.load_state_dict(torch.load('weights/mobilefacenet.pt',
                                map_location='cpu', weights_only=True))
# 输入需遵守上面的对齐、RGB、归一化契约。
```

`export.py` / `export_onnx.py` 仍为根目录导出入口。本目录的 `convert2onnx.py` 是保留的历史第三方脚本（opset 18），不是本次交付入口；本次文件名为小写 `mobilefacenet.onnx`。

## English

These are this fork's own 128-d backbone inference artifacts, derived from the best checkpoint of the completed GTX 1060 / MS1MV3 run. Usage is restricted to non-commercial research; see `MODEL_USAGE.md`. The input is aligned RGB FP32 `[1,3,112,112]`, normalized by `(pixel - 127.5) / 127.5`. The `[1,128]` output is not L2-normalized. The training-time LFW result uses flip fusion and an in-sample threshold, not standard 10-fold validation. Numerical validation used CPU ONNX Runtime and both CPU/GPU PyTorch. Standard 10-fold PyTorch verification on LFW, CFP-FP and AgeDB-30 is documented in [EVALUATION.md](../EVALUATION.md); LFW was used for checkpoint selection, so it is not a fresh blind test. Deployment and fresh target-scenario acceptance remain pending.
