"""Deterministic probe-index selection for full-dataset health checks."""
import numpy as np


def select_probe_indices(dataset_length, batch_size):
    if dataset_length <= 0:
        raise ValueError("dataset_length must be positive")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    count = min(int(batch_size), int(dataset_length))
    return np.linspace(0, int(dataset_length) - 1, num=count, dtype=np.int64).tolist()
