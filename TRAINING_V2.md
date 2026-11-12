# MobileFaceNet Training V2.2

Training V2.2 is an additive diagnostic/training path. It does not change
`train.py`, the MobileFaceNet architecture, preprocessing, 128-D embedding,
ONNX export interface, or existing V1 checkpoints.

## Why V2.2

The V1 run used batch 64 with initial LR 0.1, Nesterov momentum 0.9, and
weight decay on BN affine parameters. The later weight inspection found both
near-zero channels and a separate set of low-signal/high-gain channels around
`conv2 -> gdconv`. The exact trigger for the channel degeneration is not yet
isolated. V2.2 therefore makes LR, BN decay, bias decay, and warmup independent
experiment variables and records BN-folded Conv weight ranges.

## Defaults

- Batch size: 64.
- LR: linearly scaled from `0.1` at reference batch 512, giving `0.0125` at
  batch 64. `--lr` overrides this calculation.
- Warmup: disabled by default (`--warmup-steps 0`) so the effect of warmup can
  be isolated in the D ablation. Use `--warmup-steps 3000` to test it.
- Milestones: 10/20/30/40 schedule epochs, gamma 0.1.
- Ordinary convolution weight decay: `4e-5`.
- `conv3.weight` decay: `4e-4`, retained as a separate historical group.
- BN affine decay: `0` by default, configurable with `--bn-weight-decay`.
- Non-`conv3` Conv bias decay: `0` by default, configurable with
  `--bias-weight-decay`.
- `conv3.bias` decay: `0` by default, configurable separately with
  `--conv3-bias-weight-decay`. This distinction matters because V1 put both
  `conv3.weight` and `conv3.bias` in the same `model.conv3.parameters()` group
  with decay `4e-4`.
- ArcFace classifier decay: `4e-5`.
- Health reports: every 5,000 optimizer updates; `--var-eps-ratio 10` flags
  BN running variances close to eps. This is a warning threshold, not a
  definition of a dead channel.
- Activation probe: 64 evenly spaced samples from the complete dataset by
  default; the run logs the selected indices and number of unique identities.
- Quantization-risk estimate: for each explicit Conv->BN pair, calculate the
  symmetric per-tensor PoT INT8 step from the maximum folded weight and count
  live output channels represented by fewer than eight estimated quantization
  levels. Confirm the actual ESP-PPQ scale before using this estimate as a
  deployment conclusion.

The Nesterov zero-data-gradient attenuation estimate applies only after a
parameter's data gradient is effectively zero. It is a diagnostic estimate,
not a prediction of all trained weights. The V2.2 LR/WD settings are
experimental candidates, not a proven replacement for V1.

## Controlled A/B/C/D experiment

Run all arms from the same clean checkout, same seed, the complete MS1MV3
dataset, same batch size, same worker count, and same `max-steps`. There is no
subset option: all arms must see the full identity distribution and the full
ArcFace class population.
The seeded DataLoader generator and worker initialization make the sample
order/augmentation stream comparable across fresh runs on the same software
and hardware stack. The health probe also uses deterministic, evenly spaced
indices across the full dataset and is materialized once per run. This is not
a promise of bit-for-bit reproducibility across hardware/software versions.

Recommended diagnostic horizon: **110,000 optimizer updates per arm**. The
reported V1 channel degeneration was estimated to occur within roughly the
first 16k–110k updates. Use `--health-interval 5000` to keep the JSONL report
manageable. The cap is an absolute update count; a run stopped mid-epoch writes
a partial checkpoint which is intentionally not resumable.

Run A and B first (about 6.9 hours each at the recorded 0.226 s/step). If A
reproduces the degeneration and B suppresses it, evaluate B with default-KL
PTQ before spending time on C and D. Run C only if B remains unhealthy or its
PTQ result is inadequate; run D only if the C-vs-B comparison is still needed
to isolate warmup. Four sequential arms are about 28 hours at the historical
throughput, excluding validation and export/quantization time.

| Arm | LR | Warmup | BN WD | Bias WD | conv3.bias WD |
|---|---:|---:|---:|---:|---:|
| A: V1 optimizer recipe control | 0.1 | 0 | 4e-5 | 4e-5 | 4e-4 |
| B: LR scaling only | 0.0125 | 0 | 4e-5 | 4e-5 | 4e-4 |
| C: plus BN/bias no-decay | 0.0125 | 0 | 0 | 0 | 0 |
| D: plus warmup | 0.0125 | 3000 | 0 | 0 | 0 |

Arm A reproduces the V1 optimizer parameter-group decay values and LR recipe
inside the V2.2 loop. It is a controlled recipe reproduction, not a claim of
bit-for-bit V1 replay: V2.2 uses an explicitly seeded DataLoader generator and
worker initialization to make the four arms comparable.

For the full MS1MV3 dataset, the DataLoader has 80,930 steps per epoch at
batch 64. The schedule is always tied to this full-data loader length. Each
arm runs 110,000 optimizer updates: one complete epoch plus 29,070 updates of
the next epoch. No dataset prefix/subset is used.

Example commands (run each arm with a different output directory):

```bash
# A: V1 optimizer recipe control
python train_v2.py --batch-size 64 --lr 0.1 --warmup-steps 0 \
  --bn-weight-decay 4e-5 --bias-weight-decay 4e-5 \
  --conv3-bias-weight-decay 4e-4 --max-steps 110000 \
  --health-interval 5000 --var-eps-ratio 10 --seed 7 \
  --output-dir runs/ablation_A

# B: only scale LR; keep V1 decay groups
python train_v2.py --batch-size 64 --lr 0.0125 --warmup-steps 0 \
  --bn-weight-decay 4e-5 --bias-weight-decay 4e-5 \
  --conv3-bias-weight-decay 4e-4 --max-steps 110000 \
  --health-interval 5000 --var-eps-ratio 10 --seed 7 \
  --output-dir runs/ablation_B

# C: B plus BN/bias no-decay
python train_v2.py --batch-size 64 --lr 0.0125 --warmup-steps 0 \
  --bn-weight-decay 0 --bias-weight-decay 0 \
  --conv3-bias-weight-decay 0 --max-steps 110000 \
  --health-interval 5000 --var-eps-ratio 10 --seed 7 \
  --output-dir runs/ablation_C

# D: C plus 3,000-step warmup
python train_v2.py --batch-size 64 --lr 0.0125 --warmup-steps 3000 \
  --bn-weight-decay 0 --bias-weight-decay 0 \
  --conv3-bias-weight-decay 0 --max-steps 110000 \
  --health-interval 5000 --var-eps-ratio 10 --seed 7 \
  --output-dir runs/ablation_D
```

`--end-epoch` must be large enough to reach `--max-steps`; its default 50 is
sufficient. All four arms must use the same full dataset path, batch size,
worker count, seed, and update cap.

## Diagnostics recorded

`channel_health.jsonl` and TensorBoard record:

- BN gamma/beta summaries and gradient norms;
- `running_var / eps`, including channel count below the configured ratio;
- Conv per-output-channel weight and gradient norms;
- ReLU/ReLU6 all-zero output-channel ratios; a shared ReLU module called more
  than once receives distinct `#call0`, `#call1`, ... keys;
- explicit Conv->BN folded weight scale and per-output-channel folded weight
  absolute maxima;
- estimated symmetric per-tensor PoT INT8 step and, among live output
  channels only (per-channel absmax > layer max absmax × 1e-6), the count with
  fewer than eight quantization levels. This is a diagnostic estimate, not a
  substitute for reading the actual ESP-PPQ scale. The live-channel
  max-to-median ratio is retained only as a secondary descriptive statistic.

Conv-BN pairing is based on adjacency inside the same `nn.Sequential` block
for ConvBNReLU/projection layers, plus explicit named pairs for
`dw_conv.depthwise -> dw_conv.bn1`, `dw_conv.pointwise -> dw_conv.bn2`,
`gdconv.depthwise -> gdconv.bn`, and `conv3 -> bn`. It does not guess by
registration order across the model.

The activation probe defaults to 64 samples selected by evenly spaced
indices across the complete dataset (not the first 64 records). The selected
indices and unique identity count are logged and stored in the run config. The
probe is materialized once at run start and reused for every health report.
Monitoring temporarily switches the model to eval mode and
restores every module's original training flag. The monitor does not update
parameters or BN running statistics.

## Tests

The pure-Python LR schedule tests need no PyTorch or training dependencies:

```bash
python -m unittest test_training_v2 -v
```

PyTorch-specific optimizer/health tests are separate and do not import the
full training/evaluation stack:

```bash
python -m unittest test_training_v2_torch -v
```

The full training entry point still requires the repository's normal training
dependencies and prepared MS1MV3/LFW data layout.

## Outputs and resume

Default output directory: `runs/training_v2/`.

- `checkpoint.tar`
- `BEST_checkpoint.tar`
- `training.log`
- `channel_health.jsonl`
- `tensorboard/`

Use a fresh output directory for each A/B/C/D arm. Complete-epoch V2
checkpoints can be resumed only with the same schedule/data/optimizer settings.
A checkpoint stopped mid-epoch by `--max-steps` is marked incomplete and
refused by `--resume`, because the DataLoader sampler position is not stored.
Do not resume from V1 checkpoints.

## Interpretation and next gate

Short-run health curves can show whether the early channel-degeneration
signature is reproduced or suppressed; they do not prove long-horizon
stability. After the short run, export the candidate arm's FP32 ONNX and compare on the
same AT&T calibration/tune/holdout protocol. Use default-KL PTQ first; target
roughly the upstream 0.89 FP32/INT8 embedding cosine baseline before proceeding
to more elaborate recipes. Do not launch a full MS1MV3 retrain until at least
one arm passes both FP32 verification and default-KL PTQ checks. Keep
quantization recipe, data split, and evaluator fixed across arms.
