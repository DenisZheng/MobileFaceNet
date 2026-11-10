# MobileFaceNets（修复版）

[English](README.md) | **简体中文**

> 本仓库基于 [foamliu/MobileFaceNet](https://github.com/foamliu/MobileFaceNet)（Apache-2.0）master `a6cc903` 修复而来。上游 master 在 2020 年后被多个第三方 PR 改动，核心训练链已无法直接运行（配置来源不一致、类别数被污染、checkpoint 格式与现代 PyTorch 不兼容等）。本版在**不改变 128 维 MobileFaceNet 模型结构**的前提下修复了 21 项工程问题，使其在 PyTorch 2.x 上可训练、可评估、可导出 ONNX（面向 ESP-PPQ / ESP-DL 量化部署）。
>
> - 逐项修复说明：[PATCH_NOTES.md](PATCH_NOTES.md)
> - 当前训练流程（MS1MV3 + 预对齐 LFW，GTX 1060）：[MobileFaceNet-foamliu修复版-训练流程.md](MobileFaceNet-foamliu修复版-训练流程.md)（专用 Docker）
> - 已完成的 50 轮实机记录：[GTX 1060 / MS1MV3](20261023-GTX1060-MS1MV3实机记录.md)
> - 自训练推理模型、输入契约和校验值：[weights/README.md](weights/README.md)
> - 专用训练镜像：`Dockerfile`（`mobilefacenet:torch2.5.1-cu124`）。
> - Conda 版训练流程（独立文档，环境层为 Conda，配套 `environment.yml`）：[MobileFaceNet-foamliu修复版-训练流程-Conda.md](MobileFaceNet-foamliu修复版-训练流程-Conda.md)
> - 环境自检：`python smoke_test.py`
> - `weights/` 分发本次自训练的 128 维推理模型；完整最佳/最终 checkpoint 和日志见 [Release](https://github.com/DenisZheng/MobileFaceNet/releases/tag/mobilefacenet-ms1mv3-gtx1060-e50-20261110)。来源不明的第三方识别权重仍不分发；原有 RetinaFace 对齐权重未替换，本仓库不分发数据集。
> - **模型仅限非商业研究用途。** 源码的 Apache-2.0 不覆盖 MS1MV3 衍生模型的使用限制，见 [MODEL_USAGE.md](weights/MODEL_USAGE.md)。
> - 原始实现与引用请见上游仓库及下方论文链接。

## 已完成的训练与验证

- GTX 1060、FP32、batch 64、50 轮、4,046,500 次优化器更新，正常退出码为 0。
- 最佳与最后一轮训练期 LFW 均为 **99.3833%**。使用 6,000 对预对齐图片、原图/翻转特征融合，在同一批样本上选阈值并计算准确率；**不是标准 LFW 10 折交叉验证**，不能直接与下方上游表格比较。
- ONNX checker、CPU 与 T600 GPU 的八组输入数值对照通过。ONNX Runtime 实测的是 **CPU provider**，不是 CUDA provider。
- 标准十折复评已完成：最佳模型的 LFW / CFP-FP / AgeDB-30 翻转融合均值为 **99.3667% / 92.8000% / 94.2333%**，单图均值为 **99.1500% / 92.6286% / 93.9667%**。两模型结果、逐折标准差及协议见 [EVALUATION.md](EVALUATION.md)。
- LFW 曾参与选模，本次不是全新盲测。训练/验证身份重叠、目标摄像头验收、ONNX 真实数据精度和 ESP-PPQ/ESP-DL 验收仍待执行。

# MobileFaceNets

下方性能表属于上游实现，不是本次训练结果。

![apm](https://img.shields.io/apm/l/vim-mode.svg)

MobileFaceNets 的 PyTorch 实现：面向移动设备的高效实时人脸验证 CNN。
[论文](https://arxiv.org/abs/1804.07573)。

## 性能

|精度|LFW|MegaFace|下载|
|---|---|---|---|
|论文|99.55%|92.59%||
|本项目（上游）|99.48%|82.55%|[链接](https://github.com/foamliu/MobileFaceNet/releases/download/v1.0/mobilefacenet_scripted.pt)|

## 数据集
### 介绍

训练使用精炼版 MS-Celeb-1M 数据集，85,164 人共 3,804,846 张人脸。
测试使用 LFW 与 MegaFace 数据集。

*当前配置使用 MS1MV3 / MS1M-RetinaFace-t1：93,431 人共 5,179,510 张。旧的 faces_emore / RTX 4080 方案保留为历史参考。*

## 依赖
- Python 3.10+
- PyTorch 2.x

见 `requirements.txt`（venv / Docker 路线）或 `environment.yml`（Conda 路线）。

## 使用

### 数据预处理
展开图片：
```bash
$ python extract.py
$ python pre_process.py
```

### 训练
```bash
$ python train.py
```

可视化训练过程：
```bash
$ tensorboard --logdir=runs
```
