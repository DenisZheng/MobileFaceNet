# MobileFaceNets (fixed)

**English** | [简体中文](README.zh-CN.md)

> This repository is a repaired fork of [foamliu/MobileFaceNet](https://github.com/foamliu/MobileFaceNet) (Apache-2.0), based on upstream master `a6cc903`. After 2020, upstream master absorbed several third-party PRs and its training pipeline no longer runs as-is (inconsistent configuration sources, polluted class counts, a checkpoint format incompatible with modern PyTorch, and more). This fork fixes 21 engineering issues **without changing the 128-d MobileFaceNet model architecture**, so that it trains, evaluates, and exports ONNX on PyTorch 2.x, targeting ESP-PPQ / ESP-DL quantization.
>
> - Fix-by-fix notes: [PATCH_NOTES.md](PATCH_NOTES.md)
> - Current training guide (MS1MV3 + pre-aligned LFW, GTX 1060; dedicated Docker): [MobileFaceNet-foamliu修复版-训练流程.md](MobileFaceNet-foamliu修复版-训练流程.md)
> - Completed 50-epoch run and evidence: [GTX 1060 / MS1MV3 record](20261023-GTX1060-MS1MV3实机记录.md)
> - Trained inference models, input contract and checksums: [weights/README.md](weights/README.md)
> - Dedicated training image: `Dockerfile` (`mobilefacenet:torch2.5.1-cu124`).
> - Conda edition of the training guide (standalone document, Conda environment layer, with `environment.yml`): [MobileFaceNet-foamliu修复版-训练流程-Conda.md](MobileFaceNet-foamliu修复版-训练流程-Conda.md)
> - Environment self-check: `python smoke_test.py`
> - This fork distributes its own 128-d inference models under `weights/`; full best/final checkpoints and training logs are [Release assets](https://github.com/DenisZheng/MobileFaceNet/releases/tag/mobilefacenet-ms1mv3-gtx1060-e50-20261110). Unknown-provenance third-party recognition weights remain excluded. The existing RetinaFace alignment weights are unchanged; datasets are not distributed.
> - **Model use is restricted to non-commercial research.** The source-code Apache-2.0 license does not override MS1MV3-derived model restrictions; see [MODEL_USAGE.md](weights/MODEL_USAGE.md).
> - For the original implementation and citation, see the upstream repository and the paper link below.

## Completed training and validation

- GTX 1060, FP32, batch 64, 50 epochs, 4,046,500 optimizer steps; normal exit code 0.
- Best and final training-time LFW: **99.3833%**. This uses 6,000 pre-aligned pairs, original/flip feature fusion, and a threshold fitted on the same pairs; **not standard LFW 10-fold cross-validation** and not directly comparable to the upstream table below.
- ONNX checker and eight-input PyTorch/TorchScript/ONNX numerical checks passed on CPU and T600 GPU. ONNX Runtime was tested with its **CPU** provider, not CUDA.
- Standard 10-fold verification is complete on LFW / CFP-FP / AgeDB-30. Best-checkpoint flip-fusion means: **99.3667% / 92.8000% / 94.2333%**; single-image means: **99.1500% / 92.6286% / 93.9667%**. See [full evaluation](EVALUATION.md) for both checkpoints, fold standard deviations and protocol.
- LFW was used for checkpoint selection, so this is not a fresh blind test. Training/test identity overlap, target-camera acceptance, ONNX real-data accuracy and ESP-PPQ/ESP-DL deployment acceptance remain pending.

# MobileFaceNets

The following performance table describes the upstream implementation, not this run.

![apm](https://img.shields.io/apm/l/vim-mode.svg)

PyTorch implementation of MobileFaceNets: Efficient CNNs for Accurate Real-Time Face Verification on Mobile Devices.
[paper](https://arxiv.org/abs/1804.07573).

## Performance

|Accuracy|LFW|MegaFace|Download|
|---|---|---|---|
|paper|99.55%|92.59%||
|ours|99.48%|82.55%|[Link](https://github.com/foamliu/MobileFaceNet/releases/download/v1.0/mobilefacenet_scripted.pt)|

## Dataset
### Introduction

Refined MS-Celeb-1M dataset for training, 3,804,846 faces over 85,164 identities.
LFW and Megaface datasets for testing.

*Current configuration: MS1MV3 / MS1M-RetinaFace-t1, 5,179,510 faces over 93,431 identities. The older faces_emore / RTX 4080 plan is retained as historical reference.*

## Dependencies
- Python 3.10+
- PyTorch 2.x

See `requirements.txt` (venv / Docker route) or `environment.yml` (Conda route).

## Usage

### Data preprocess
Extract images:
```bash
$ python extract.py
$ python pre_process.py
```

### Train
```bash
$ python train.py
```

To visualize the training process:
```bash
$ tensorboard --logdir=runs
```
