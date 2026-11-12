# Training V2.2 test commands

Run from the repository root after copying these files there.

```bash
python -m unittest test_training_v2 -v
python -m unittest test_training_v2_torch -v
python train_v2.py --help
```

The first suite covers pure-Python scheduling and probe-index selection. The
second suite requires PyTorch but does not import `train_v2.py`, OpenCV, LFW
evaluation, or the dataset pipeline. `train_v2.py --help` validates the CLI
without requiring TensorBoard; actual training requires the full repository
training dependencies, including TensorBoard.
