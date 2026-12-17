# MobileFaceNet — MS1MV3 training and 128-d inference

**English** | [简体中文](README.zh-CN.md)

This repository maintains a repaired **128-d MobileFaceNet** training, verification and export workflow. It retains the foamliu backbone architecture, but uses this fork's configuration, MS1MV3 data pipeline, checkpoint format, evaluation tools and trained artifacts. It is **not** the separate InsightFace `arcface_torch` / 512-d MobileFaceNet workflow.

The completed run used GTX 1060 6GB, MS1MV3, FP32, batch64 and 50 epochs. This README describes **this repository's results and runnable entry points**, not upstream benchmark claims.

**Model use is restricted to non-commercial research.** The source-code [Apache-2.0 license](LICENSE) does not override MS1MV3-derived model restrictions. Read [MODEL_USAGE.md](weights/MODEL_USAGE.md) before using the weights.

## Current status

- Training completed: 50 epochs / 4,046,500 optimizer updates, normal exit code 0.
- Best checkpoint: epoch index48 (49th epoch); final checkpoint: index49 (50th epoch). The best checkpoint remains the source of the distributed inference models.
- Standard 10-fold verification completed on LFW, CFP-FP and AgeDB-30 for both checkpoints.
- ONNX checker and CPU/T600 PyTorch–TorchScript–ONNX numerical checks passed. ONNX Runtime used **CPUExecutionProvider**, not CUDA.
- Real-data ONNX accuracy, fresh target-camera acceptance, ESP-PPQ quantization and ESP-DL deployment remain **unverified**. ESP deployment is a target, not a completed result.

## Experimental Training V2.2 branch

The separate [`training-v2.2-quant-health` branch](https://github.com/DenisZheng/MobileFaceNet/tree/training-v2.2-quant-health) adds an experimental training and diagnostic path for investigating low-signal channels around `conv2 -> gdconv` and their effect on INT8 quantization.

It includes configurable LR / BN / bias weight decay, optional warmup, deterministic full-dataset probe selection, channel and activation health reports, and an estimated PoT INT8 quantization-risk report based on BN-folded weights.

**Status:** this branch is an experimental diagnostic path, not a replacement for the completed V1 training run or its released weights. The V2.2 guide defines controlled A/B/C/D experiments; its optimizer settings are candidates, not proven improvements. Do not attribute V1 verification scores to V2.2, and do not treat the estimated quantization grid as the actual ESP-PPQ scale. See [TRAINING_V2.md](https://github.com/DenisZheng/MobileFaceNet/blob/training-v2.2-quant-health/TRAINING_V2.md) for scope, commands and interpretation.

## Performance of this fork

Standard 10-fold accuracy, **mean ± fold standard deviation**, in percent (`ddof=0`). Each fold's threshold is chosen using only the other nine folds. These are PyTorch results, not measured ONNX or ESP results.

| Checkpoint | Feature mode | LFW | CFP-FP | AgeDB-30 |
|---|---|---|---|---|
| Best, index48 | Single image | 99.1500 ± 0.4740 | 92.6286 ± 1.3971 | 93.9667 ± 1.1050 |
| Best, index48 | Original + flip | 99.3667 ± 0.4203 | 92.8000 ± 1.4863 | 94.2333 ± 1.1479 |
| Final, index49 | Single image | 99.1667 ± 0.5869 | 92.5429 ± 1.3337 | 93.6500 ± 1.0123 |
| Final, index49 | Original + flip | 99.3500 ± 0.4561 | 93.0571 ± 1.6403 | 94.1333 ± 1.1025 |

- Training-time LFW was **99.3833%** for both checkpoints. That evaluator fitted and measured a threshold on the same 6,000 pairs; it is a different metric and is **not** the table above.
- LFW was used for checkpoint selection, so its 10-fold result is not a fresh blind test. MS1MV3/evaluation identity and image overlap has not been audited.
- Flip fusion requires two forward passes. The delivered backbone does not fuse flips or L2-normalize its output. Do not advertise the flip result as single-image deployment accuracy.
- This fork has **no measured MegaFace result**. Upstream/paper results are not results of these artifacts.

Full protocol, errors and limitations: [EVALUATION.md](EVALUATION.md). Machine-readable fold aggregates and SHA-256 bindings: [evaluation/20261110-summary.json](evaluation/20261110-summary.json).

## Trained models and input contract

The inference artifacts are included in this repository:

| File | Format | Source |
|---|---|---|
| [weights/mobilefacenet.pt](weights/mobilefacenet.pt) | Bare backbone state_dict | Best checkpoint, index48 |
| [weights/mobilefacenet_scripted.pt](weights/mobilefacenet_scripted.pt) | TorchScript | Same backbone |
| [weights/mobilefacenet.onnx](weights/mobilefacenet.onnx) | FP32, opset11, fixed shape | Same backbone |

Full best/final checkpoints, the complete training log and selected evidence are [Release assets](https://github.com/DenisZheng/MobileFaceNet/releases/tag/mobilefacenet-ms1mv3-gtx1060-e50-20261110), not Git-tracked training files. The existing RetinaFace alignment weights have not been replaced.

- Input: an already detected and five-point-aligned **112×112 RGB** face, FP32 NCHW `[1,3,112,112]` for ONNX.
- Normalization: `NORM_PRESET='esp'`, `(pixel / 255 - 0.5) / 0.5`. Do not use ImageNet normalization with these weights.
- Output: raw `[1,128]` embedding, **not L2-normalized**. Normalize it before cosine comparison; determine a threshold on separate target-scenario calibration data.
- Backbone: **999,936 parameters**. The 93,431-class ArcFace head is used for training only.

See [weights/README.md](weights/README.md), [manifest.json](weights/manifest.json) and [SHA256SUMS](weights/SHA256SUMS) for provenance and validation details.

## Data used by this workflow

Datasets and face images are **not distributed** with the repository or Release.

| Purpose | Data | Size / protocol |
|---|---|---|
| Training | MS1MV3 / MS1M-RetinaFace-t1 | 5,179,510 images, 93,431 classes, labels `0..93430` |
| Training-time monitoring | Pre-aligned LFW JPEG pairs | 6,000 pairs; same-pair-set threshold fitting |
| Standard verification | `lfw.bin` | 6,000 pairs, 10 consecutive folds |
| Pose verification | `cfp_fp.bin` | 7,000 pairs, 10 consecutive folds |
| Age verification | `agedb_30.bin` | 6,000 pairs, 10 consecutive folds |

Keep original bin pair order. The old custom `xqlfw.bin` and `holdout.bin` found on the training machines contain only positive pairs; they are not complete standard benchmarks and are excluded from these results.

For verification, keep the three bins in an **external data directory**. For training, the current [config.py](config.py) expects this layout under the container's `/workspace/data`:

```text
data/
  ms1m-retinaface-t1/train.rec
  ms1m-retinaface-t1/train.idx
  images/                         # generated by pre_process.py
  faces_ms1m_112x112.pickle        # generated by pre_process.py
  lfw_extracted/
    same/NNNN_1.jpg, NNNN_2.jpg    # 3,000 complete positive pairs
    diff/NNNN_1.jpg, NNNN_2.jpg    # 3,000 complete negative pairs
```

`pre_process.py` decodes RecordIO with a built-in reader when MXNet is absent and checks sample count, class count and label range. It does **not** prepare the LFW JPEG layout. That layout must already exist before training; placing `lfw.bin` there is not enough. There is currently no CLI in this fork to build that layout from a bin. The standard verifier, in contrast, reads the original bins directly.

## Verified environments

| Stage | Recorded environment | Hardware |
|---|---|---|
| Completed training | Python3.11.10, torch2.5.1+cu124, torchvision0.20.1+cu124; `mobilefacenet:torch2.5.1-cu124` | GTX 1060 6GB, driver580.178.04 |
| Standard verification | Python3.11.11, torch2.7.1+cu118, NumPy2.4.6, OpenCV5.0.0 | T600 Laptop GPU 4GB, driver511.99 |
| CPU artifact checks | Python3.10.7, torch2.5.1+cpu, ONNX1.17.0, ONNX Runtime1.20.1 | CPU |

These are separate verified environments, not interchangeable GPU compatibility claims. Use an isolated environment and a PyTorch build appropriate for your driver. The training Docker image is not the local T600 evaluation environment.

- Training/full export dependencies: [requirements.txt](requirements.txt) and [Dockerfile](Dockerfile). `export_onnx.py` imports alignment helpers and therefore also needs the full dependencies, including scikit-image, even when exporting a backbone.
- `validate_artifacts.py`: torch, numpy, onnx, onnxruntime; this does not measure face-recognition accuracy.
- `evaluate_verification.py`: torch, numpy, opencv-python. The regression tests additionally use torchvision for preprocessing equivalence.
- The Dockerfile does not install ONNX Runtime and does not pin every secondary package. A rebuild must be checked; the recorded versions/image ID are not a promise of a byte-identical rebuild.
- On this PC, a global Python3.10 `PYTHONPATH` can break the Python3.11 venv. Clear it **temporarily for that process**, then restore it; do not copy the training environment over the evaluation environment.

## Use the trained model

Run commands from the repository root in an environment with the dependencies above. No training dataset is needed for the artifact check:

```powershell
python validate_artifacts.py --device cpu
```

Example for a user-provided aligned face (`aligned_face.jpg`), using only the 128-d backbone on CPU:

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

This is not a detector, a webcam application or a calibrated identity decision. Supply alignment upstream and your own enrollment/comparison logic downstream.

## Reproduce standard verification

Download this project's `BEST_checkpoint.tar` and `checkpoint.tar` from the Release into the repository root. Supply the three original bins under the external directory below; adapt the PowerShell paths for your machine:

```powershell
python -m unittest test_evaluate_verification -v
python evaluate_verification.py `
  --data-dir D:\Datasets\face-verification\insightface `
  --weights BEST_checkpoint.tar checkpoint.tar `
  --datasets lfw cfp_fp agedb_30 --device cuda --batch-size 64 `
  --out-dir D:\Datasets\face-verification\results\mobilefacenet-new-run
```

The output directory must be new and outside the Git repository. For only the distributed best backbone, use `--weights weights/mobilefacenet.pt`; no full checkpoint or training dataset is required. Use `--device cpu` if appropriate. Raw datasets, embeddings and per-pair distance CSVs must stay out of Git.

## Train a new run

**The published run is already complete. These commands start a new run; they are not a continuation or a validation-only operation.** Use a separate clean checkout/output location so existing checkpoints are not overwritten. Prepare the full data layout above and enough disk space first.

The example uses PowerShell on a Docker GPU host. `$dataRoot` is an existing external training-data directory mounted as `/workspace/data`; the completed Linux-host run used the same container-relative layout. Run only on a host compatible with the CUDA12.4 image and NVIDIA Container Toolkit:

```powershell
$project = (Get-Location).Path
$dataRoot = 'D:\Datasets\mobilefacenet-training'
docker build -t mobilefacenet:torch2.5.1-cu124 .
docker run --rm --gpus all --shm-size=1g `
  --mount "type=bind,source=$project,target=/workspace" `
  mobilefacenet:torch2.5.1-cu124 python smoke_test.py

# New dataset only: writes images/ and the pickle; does not prepare LFW pairs.
docker run --rm --gpus all --shm-size=1g `
  --mount "type=bind,source=$project,target=/workspace" `
  --mount "type=bind,source=$dataRoot,target=/workspace/data" `
  mobilefacenet:torch2.5.1-cu124 python pre_process.py

# Use a fresh container name and a fresh training workspace.
docker run --name mobilefacenet-train-new --gpus all --shm-size=1g `
  --mount "type=bind,source=$project,target=/workspace" `
  --mount "type=bind,source=$dataRoot,target=/workspace/data" `
  mobilefacenet:torch2.5.1-cu124 python -u train.py --batch-size 64 --end-epoch 50
```

The completed configuration used FP32, four DataLoader workers, SGD/Nesterov, initial LR0.1 and milestones `[10,20,30,40]`. There is **no AMP switch** in the current trainer. Pass `--batch-size 64` explicitly: the parser's generic default is 512, not the validated GTX1060 setting. Workers are currently fixed to four in `train.py`, not controlled by a CLI flag.

Each epoch performs training-time LFW monitoring, writes TensorBoard scalars under `runs/`, saves `checkpoint.tar`, and updates `BEST_checkpoint.tar` only on a strictly higher score. The checkpoint `acc` field is the historical best. Standard 10-fold verification is a separate step, not the end-of-training automatic evaluator.

## Export and deployment boundary

The ready-to-use ONNX is already in `weights/`. To export another candidate with the full export dependencies installed, choose a new output name rather than replacing the released artifact:

```powershell
python export_onnx.py --weights weights/mobilefacenet.pt --out mobilefacenet-candidate.onnx --opset 11
```

`export.py` reads `BEST_checkpoint.tar` and writes root-level `mobilefacenet.pt` and `mobilefacenet_scripted.pt`; it has fixed filenames and can overwrite them. `weights/convert2onnx.py`, `extract.py`, `demo.py` and `custom_*.py` are retained historical utilities, **not the supported current workflow**.

Next gates are real-data PyTorch/ONNX accuracy parity, a separate representative calibration subset, target-camera threshold/holdout tests, ESP-PPQ quantization and ESP-DL board acceptance. A working ONNX graph does not prove quantized accuracy or deployment readiness.

## Records, source and citation

- [Completed GTX1060 / MS1MV3 run](20261023-GTX1060-MS1MV3实机记录.md)
- [Standard evaluation](EVALUATION.md), [model provenance and usage](weights/README.md), [engineering repairs](PATCH_NOTES.md)
- [Detailed training guide](MobileFaceNet-foamliu修复版-训练流程.md): includes historical faces_emore/RTX4080 sections; current config and the completed run record take precedence.
- [Conda guide](MobileFaceNet-foamliu修复版-训练流程-Conda.md): historical alternative, not the environment used for the published run.

Backbone implementation derived from [foamliu/MobileFaceNet](https://github.com/foamliu/MobileFaceNet), upstream base `a6cc903`, under Apache-2.0. This fork repairs the workflow without claiming a new backbone architecture. Credit and cite the original paper: [MobileFaceNets: Efficient CNNs for Accurate Real-Time Face Verification on Mobile Devices](https://arxiv.org/abs/1804.07573). Original research context is retained here as attribution, not as a claim of this fork's measured performance.
