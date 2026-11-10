"""十折协议、受限 bin 读取、颜色/归一化和不足整 batch 的回归检查。

python -m unittest test_evaluate_verification -v
无需人脸数据或 GPU；需要 numpy、torch 和 opencv-python。
"""
import io
import pickle
import tempfile
import unittest
from pathlib import Path

import numpy as np

from evaluate_verification import (
    THRESHOLDS, VerificationUnpickler, confusion, contiguous_folds,
    decode_rgb, evaluate_distances, extract_embeddings, load_bin,
    normalize_embeddings, normalized_input, validate_labels,
)


class ProtocolTests(unittest.TestCase):
    def test_contiguous_folds_cover_once_and_never_leak(self):
        seen = []
        sizes = []
        for train, test in contiguous_folds(23, 10):
            self.assertEqual(len(set(train) & set(test)), 0)
            np.testing.assert_array_equal(np.sort(np.r_[train, test]), np.arange(23))
            seen.extend(test)
            sizes.append(len(test))
        self.assertEqual(sizes, [3, 3, 3, 2, 2, 2, 2, 2, 2, 2])
        self.assertEqual(seen, list(range(23)))

    def test_held_out_fold_never_selects_its_threshold(self):
        labels = np.array([True, False, True, False])
        distances = np.array([1.0, 0.2, 0.1, 0.9])
        scores, predicted, _, folds = evaluate_distances(
            distances, labels, np.array([0.0, 0.5, 1.5]), folds=2)
        self.assertEqual([f['threshold_squared_l2'] for f in scores['folds']], [0.5, 0.0])
        self.assertEqual([f['accuracy'] for f in scores['folds']], [0.0, 0.5])
        self.assertEqual(scores['mean_accuracy'], 0.25)
        self.assertEqual(scores['std_accuracy_ddof0'], 0.25)
        np.testing.assert_array_equal(predicted, [False, True, False, False])
        np.testing.assert_array_equal(folds, [1, 1, 2, 2])
        changed, _, _, _ = evaluate_distances(
            np.array([0.2, 0.7, 0.1, 0.9]), labels,
            np.array([0.0, 0.5, 1.5]), folds=2)
        self.assertEqual(changed['folds'][0]['threshold_squared_l2'], 0.5)
        self.assertEqual(changed['folds'][0]['accuracy'], 1.0)

    def test_vectorized_scores_match_scalar_threshold_reference(self):
        rng = np.random.default_rng(17)
        distances = rng.uniform(0, 4, 60)
        labels = np.tile([True, False], 30)
        result, predicted, _, _ = evaluate_distances(distances, labels)
        accuracies = []
        for index, (train, test) in enumerate(contiguous_folds(len(labels))):
            train_scores = [np.mean((distances[train] < threshold) == labels[train])
                            for threshold in THRESHOLDS]
            threshold = THRESHOLDS[np.argmax(train_scores)]
            reference = distances[test] < threshold
            np.testing.assert_array_equal(predicted[test], reference)
            self.assertEqual(result['folds'][index]['threshold_squared_l2'], threshold)
            accuracies.append(np.mean(reference == labels[test]))
        self.assertEqual(result['mean_accuracy'], np.mean(accuracies))
        self.assertEqual(result['std_accuracy_ddof0'], np.std(accuracies, ddof=0))

    def test_threshold_comparison_is_strict_and_grid_excludes_four(self):
        scores = confusion(np.array([0.5, 0.5]), np.array([True, False]), 0.5)
        self.assertEqual(scores, {'tp': 0, 'fp': 0, 'tn': 1, 'fn': 1, 'accuracy': 0.5})
        self.assertEqual(len(THRESHOLDS), 400)
        self.assertEqual(THRESHOLDS[0], 0)
        self.assertAlmostEqual(THRESHOLDS[-1], 3.99)

    def test_single_class_and_non_boolean_labels_are_rejected(self):
        with self.assertRaises(ValueError):
            validate_labels(np.ones(20, dtype=bool))
        with self.assertRaises(ValueError):
            validate_labels(np.tile([1, 0], 10))
        with self.assertRaises(ValueError):
            validate_labels(np.r_[np.ones(10, dtype=bool), np.zeros(10, dtype=bool)])

    def test_invalid_distances_thresholds_and_zero_embeddings_are_rejected(self):
        labels = np.tile([True, False], 10)
        for values in (np.full(20, np.nan), np.full(20, -0.1), np.full(20, 5.0)):
            with self.assertRaises(ValueError):
                evaluate_distances(values, labels)
        with self.assertRaises(ValueError):
            evaluate_distances(np.ones(20), labels, [1.0, 0.5])
        with self.assertRaises(ValueError):
            normalize_embeddings(np.zeros((1, 128)))


class InputTests(unittest.TestCase):
    @staticmethod
    def encoded_png():
        import cv2
        # 使用无损 PNG 避免 JPEG 色彩舍入掩盖 RGB/BGR 通道错误。
        bgr = np.empty((112, 112, 3), dtype=np.uint8)
        bgr[:] = [17, 63, 201]
        success, buffer = cv2.imencode('.png', bgr)
        if not success:
            raise RuntimeError('测试图片编码失败')
        return buffer

    def test_numpy_column_vector_and_bytes_decode_to_rgb(self):
        encoded = self.encoded_png()
        a = decode_rgb(encoded.reshape(-1, 1))
        b = decode_rgb(encoded.tobytes())
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(a[0, 0], [201, 63, 17])
        with self.assertRaises(ValueError):
            decode_rgb(np.zeros((112, 112, 3), dtype=np.uint8))
        with self.assertRaises(ValueError):
            decode_rgb(b'not an image')

    def test_esp_normalization_matches_torchvision(self):
        import torch
        from torchvision.transforms import functional as transforms

        rgb = decode_rgb(self.encoded_png())
        actual = normalized_input([rgb], torch.device('cpu'))[0]
        reference = transforms.normalize(transforms.to_tensor(rgb), [0.5] * 3, [0.5] * 3)
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)

    def test_restricted_loader_handles_numpy_and_blocks_arbitrary_globals(self):
        labels = [True, False] * 10
        images = [self.encoded_png().reshape(-1, 1)] * 40
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'test.bin'
            path.write_bytes(pickle.dumps((images, labels)))
            loaded, actual_labels, digest = load_bin(path, 20)
            self.assertEqual(len(loaded), 40)
            np.testing.assert_array_equal(actual_labels, labels)
            self.assertEqual(len(digest), 64)
            with self.assertRaises(ValueError):
                load_bin(path, 22)
            path.write_bytes(path.read_bytes() + b'junk')
            with self.assertRaises(ValueError):
                load_bin(path, 20)
        with self.assertRaises(pickle.UnpicklingError):
            VerificationUnpickler(io.BytesIO(pickle.dumps(eval))).load()

    def test_partial_batch_and_flip_fusion_match_direct_inference(self):
        import cv2
        import torch

        class ToyModel(torch.nn.Module):
            def forward(self, x):
                signals = x[:, 0, 0, 0:1] + 2 * x[:, 1, 0, -1:]
                return signals + torch.arange(1, 129, dtype=x.dtype, device=x.device)[None, :]

        payloads = []
        for index in range(5):
            bgr = np.full((112, 112, 3), 20 + 30 * index, dtype=np.uint8)
            bgr[0, 0] = [9, 71, 110 + index]
            ok, encoded = cv2.imencode('.png', bgr)
            self.assertTrue(ok)
            payloads.append(encoded)
        model = ToyModel().eval()
        expected = normalized_input([decode_rgb(x) for x in payloads], torch.device('cpu'))
        with torch.no_grad():
            a = model(expected).numpy().astype(np.float64)
            b = model(torch.flip(expected, dims=(3,))).numpy().astype(np.float64)
        actual = extract_embeddings(model, payloads, 4, torch.device('cpu'))
        np.testing.assert_allclose(actual['single'], normalize_embeddings(a), rtol=0, atol=0)
        np.testing.assert_allclose(actual['flip'], normalize_embeddings(a + b), rtol=0, atol=0)
        self.assertEqual(actual['flip'].shape, (5, 128))


if __name__ == '__main__':
    unittest.main()
