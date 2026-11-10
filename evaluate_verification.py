"""对预对齐验证 bin 做标准连续十折复评，不修改训练或 checkpoint。

协议对照：InsightFace recognition/arcface_torch/eval/verification.py。
九折选择平方 L2 阈值，一折测试；固定阈值网格、不做 PCA、不重排配对。
依赖 torch、numpy、opencv-python，无需 mxnet/scipy/sklearn 或完整训练集。

示例（仓库根目录）：
    python evaluate_verification.py --data-dir D:/Datasets/face-verification/insightface \
        --weights BEST_checkpoint.tar checkpoint.tar --device cuda \
        --out-dir D:/Datasets/face-verification/results/mobilefacenet-run1
"""
import argparse
import csv
import hashlib
import io
import json
import pickle
import platform
import subprocess
import time
from datetime import datetime
from pathlib import Path

import numpy as np

EXPECTED_PAIRS = {'lfw': 6000, 'cfp_fp': 7000, 'agedb_30': 6000}
THRESHOLDS = np.arange(0, 4, 0.01)
PROTOCOL_SOURCE = (
    'https://github.com/deepinsight/insightface/blob/master/'
    'recognition/arcface_torch/eval/verification.py'
)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


class VerificationUnpickler(pickle.Unpickler):
    """旧验证包仅允许 NumPy 数组重建，禁止任意全局函数/类。"""

    def find_class(self, module, name):
        if module == 'numpy' and name in ('ndarray', 'dtype'):
            return getattr(np, name)
        if module in ('numpy.core.multiarray', 'numpy._core.multiarray') and name == '_reconstruct':
            core = np._core if hasattr(np, '_core') else np.core
            return core.multiarray._reconstruct
        raise pickle.UnpicklingError('验证包含未允许的全局对象：{}.{}'.format(module, name))

    def persistent_load(self, pid):
        raise pickle.UnpicklingError('验证包不允许 persistent object')


def contiguous_folds(count, folds=10):
    """与 sklearn KFold(shuffle=False) 的索引划分一致。"""
    if folds < 2 or count < folds:
        raise ValueError('折数至少为 2，样本数不能小于折数')
    indices = np.arange(count)
    for test in np.array_split(indices, folds):
        train = np.concatenate((indices[:test[0]], indices[test[-1] + 1:]))
        yield train, test


def validate_labels(labels, folds=10):
    labels = np.asarray(labels)
    if labels.ndim != 1 or labels.dtype != np.bool_:
        raise ValueError('配对标签必须为一维 bool 数组')
    for _, test in contiguous_folds(len(labels), folds):
        if not labels[test].any() or labels[test].all():
            raise ValueError('每个留出折必须同时包含同人和异人配对，不能用正样本子集复评')
    return labels


def load_bin(path, expected_pairs):
    raw = Path(path).read_bytes()
    stream = io.BytesIO(raw)
    data = VerificationUnpickler(stream, encoding='bytes').load()
    if stream.read(1):
        raise ValueError('验证包 pickle 末尾含额外数据')
    if not isinstance(data, (tuple, list)) or len(data) != 2:
        raise ValueError('验证包必须为 (images, issame_labels)')
    images, labels = data
    if not isinstance(images, (list, tuple)) or not isinstance(labels, (list, tuple, np.ndarray)):
        raise ValueError('验证包图像或配对容器类型错误')
    labels = validate_labels(labels)
    if len(labels) != expected_pairs or len(images) != 2 * expected_pairs:
        raise ValueError('验证包配对/图像数量不符合 {} 对预期'.format(expected_pairs))
    for _, test in contiguous_folds(expected_pairs):
        if int(labels[test].sum()) * 2 != len(test):
            raise ValueError('标准包每个折应为等量同人/异人配对；不自动重排修复')
    return images, labels, hashlib.sha256(raw).hexdigest()


def decode_rgb(payload):
    import cv2

    if isinstance(payload, bytes):
        encoded = np.frombuffer(payload, dtype=np.uint8)
    elif isinstance(payload, np.ndarray):
        vector = payload.ndim == 1 or (payload.ndim == 2 and 1 in payload.shape)
        if payload.dtype != np.uint8 or not vector or not payload.size:
            raise ValueError('编码图像数组必须是 uint8 向量，允许 (N,) 和 (N,1)')
        encoded = np.ascontiguousarray(payload.reshape(-1))
    else:
        raise ValueError('不支持的编码图像类型')
    image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if image is None or image.shape != (112, 112, 3):
        raise ValueError('图像解码失败或不是 112x112 三通道，不自动缩放/重新对齐')
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def normalized_input(images, device):
    import torch

    pixels = np.ascontiguousarray(np.stack(images).transpose(0, 3, 1, 2))
    # 运算顺序与 ToTensor + Normalize([.5]*3, [.5]*3) 一致。
    tensor = torch.from_numpy(pixels).to(device=device, dtype=torch.float32)
    return tensor.div_(255).sub_(0.5).div_(0.5)


def normalize_embeddings(values):
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError('特征必须是有限值矩阵')
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    if np.any(norms <= np.finfo(np.float64).tiny):
        raise ValueError('模型输出零向量，不能做余弦/平方 L2 验证')
    return values / norms


def extract_embeddings(model, images, batch_size, device):
    import torch

    if batch_size < 1:
        raise ValueError('batch_size 必须大于 0')
    original = np.empty((len(images), 128), dtype=np.float64)
    flipped = np.empty_like(original)
    model.eval()
    with torch.inference_mode():
        for first in range(0, len(images), batch_size):
            last = min(first + batch_size, len(images))
            tensor = normalized_input([decode_rgb(x) for x in images[first:last]], device)
            a = model(tensor).cpu().numpy()
            b = model(torch.flip(tensor, dims=(3,))).cpu().numpy()
            if a.shape != (last - first, 128) or b.shape != a.shape:
                raise ValueError('模型输出不是 batch x 128')
            if not np.isfinite(a).all() or not np.isfinite(b).all():
                raise ValueError('模型输出 NaN/Inf')
            original[first:last], flipped[first:last] = a, b
            if first == 0 or last == len(images) or first // batch_size % 50 == 0:
                print('  images {}/{}'.format(last, len(images)), flush=True)
    # 与官方实现一样：推理为 FP32，收集后用 float64 融合/归一化。
    return {'single': normalize_embeddings(original),
            'flip': normalize_embeddings(original + flipped)}


def confusion(distances, labels, threshold):
    predicted = distances < threshold
    tp = int(np.count_nonzero(predicted & labels))
    fp = int(np.count_nonzero(predicted & ~labels))
    tn = int(np.count_nonzero(~predicted & ~labels))
    fn = int(np.count_nonzero(~predicted & labels))
    return {'tp': tp, 'fp': fp, 'tn': tn, 'fn': fn,
            'accuracy': (tp + tn) / len(labels)}


def evaluate_distances(distances, labels, thresholds=THRESHOLDS, folds=10):
    labels = validate_labels(labels, folds)
    distances = np.asarray(distances)
    thresholds = np.asarray(thresholds)
    if distances.shape != labels.shape or not np.isfinite(distances).all():
        raise ValueError('配对距离形状错误或出现 NaN/Inf')
    if np.any(distances < 0) or np.any(distances > 4 + 1e-6):
        raise ValueError('单位特征平方 L2 距离应位于 [0,4]')
    if (thresholds.ndim != 1 or len(thresholds) == 0
            or not np.isfinite(thresholds).all() or np.any(np.diff(thresholds) <= 0)):
        raise ValueError('阈值必须为有限值、严格递增的一维网格')
    correct = (distances[:, None] < thresholds[None, :]) == labels[:, None]
    fold_reports = []
    out_of_fold = np.zeros(len(labels), dtype=np.bool_)
    pair_thresholds = np.empty(len(labels), dtype=np.float64)
    pair_folds = np.empty(len(labels), dtype=np.int64)
    for number, (train, test) in enumerate(contiguous_folds(len(labels), folds), 1):
        # 并列最优时取网格中首个（最低）阈值，与官方 np.argmax 一致。
        best = int(np.argmax(correct[train].mean(axis=0)))
        threshold = float(thresholds[best])
        scores = confusion(distances[test], labels[test], threshold)
        fold_reports.append(dict(fold=number, train_pairs=len(train),
                                 test_pairs=len(test), test_first_pair=int(test[0]),
                                 test_last_pair=int(test[-1]),
                                 test_same_pairs=int(labels[test].sum()),
                                 threshold_squared_l2=threshold, **scores))
        out_of_fold[test] = distances[test] < threshold
        pair_thresholds[test] = threshold
        pair_folds[test] = number
    accuracy = np.array([row['accuracy'] for row in fold_reports])
    totals = {key: sum(row[key] for row in fold_reports) for key in ('tp', 'fp', 'tn', 'fn')}
    result = {
        'folds': fold_reports,
        'mean_accuracy': float(accuracy.mean()),
        'std_accuracy_ddof0': float(accuracy.std(ddof=0)),
        'mean_percent': float(100 * accuracy.mean()),
        'std_percentage_points_ddof0': float(100 * accuracy.std(ddof=0)),
        'pooled_accuracy': (totals['tp'] + totals['tn']) / len(labels),
        'pooled_false_accept_rate': totals['fp'] / int((~labels).sum()),
        'pooled_false_reject_rate': totals['fn'] / int(labels.sum()),
        'total_errors': totals['fp'] + totals['fn'],
        'totals': totals,
    }
    return result, out_of_fold, pair_thresholds, pair_folds


def write_json(path, values):
    Path(path).write_text(json.dumps(values, ensure_ascii=False, indent=2,
                                    allow_nan=False) + '\n', encoding='utf-8', newline='\n')


def load_model(path, device):
    import torch
    from mobilefacenet import MobileFaceNet

    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    is_checkpoint = isinstance(checkpoint, dict) and 'model_state' in checkpoint
    state = checkpoint['model_state'] if is_checkpoint else checkpoint
    model = MobileFaceNet().to(device).eval()
    model.load_state_dict(state, strict=True)
    return model, {'path': str(Path(path).resolve()), 'sha256': sha256(path),
                   'epoch_index': checkpoint.get('epoch') if is_checkpoint else None,
                   'historical_best_training_acc': checkpoint.get('acc') if is_checkpoint else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--weights', nargs='+', type=Path, required=True)
    parser.add_argument('--datasets', nargs='+', choices=tuple(EXPECTED_PAIRS),
                        default=list(EXPECTED_PAIRS))
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--out-dir', type=Path, required=True,
                        help='新建且不在 Git 仓库内的目录；不覆盖旧报告')
    args = parser.parse_args()
    import cv2
    import torch
    from config import NORM_PRESET

    if NORM_PRESET != 'esp':
        raise ValueError('本次模型固定 NORM_PRESET=esp；不能悄悄更换归一化')
    if args.batch_size < 1 or len({p.stem for p in args.weights}) != len(args.weights):
        raise ValueError('batch 必须大于 0，多个权重文件名不能重复')
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('请求 CUDA 复评，但当前 torch 不支持 CUDA 或 GPU 不可用')
    repo = Path(__file__).resolve().parent
    if args.out_dir.resolve().is_relative_to(repo):
        raise ValueError('配对距离属于本地验证数据，请把结果保存在 Git 仓库之外')
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    torch.manual_seed(7)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    for p in args.weights:
        if not p.is_file():
            raise FileNotFoundError(p)
    for name in args.datasets:
        if not (args.data_dir / (name + '.bin')).is_file():
            raise FileNotFoundError(args.data_dir / (name + '.bin'))
    args.out_dir.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    revision = subprocess.run(['git', '-C', str(repo), 'rev-parse', 'HEAD'],
                              capture_output=True, text=True, check=True).stdout.strip()
    summary = {
        'status': 'running', 'started_local': datetime.now().astimezone().isoformat(),
        'source_base_commit': revision,
        'source_sha256': {name: sha256(repo / name) for name in
                          ('evaluate_verification.py', 'config.py', 'mobilefacenet.py')},
        'environment': {'python': platform.python_version(), 'torch': torch.__version__,
                        'torch_cuda': torch.version.cuda, 'numpy': np.__version__,
                        'opencv': cv2.__version__, 'device': args.device,
                        'gpu': torch.cuda.get_device_name(0) if device.type == 'cuda' else None,
                        'cudnn_deterministic': True, 'tf32': False, 'amp': False},
        'protocol': {'reference': PROTOCOL_SOURCE, 'folds': 10, 'shuffle': False,
                     'distance': 'squared L2 on unit embeddings', 'pca': False,
                     'threshold_grid': {'start': 0.0, 'stop_exclusive': 4.0, 'step': 0.01},
                     'threshold_tie_break': 'first maximum (lowest threshold)',
                     'same_if': 'distance < threshold', 'threshold_fit': 'other nine folds only',
                     'std_ddof': 0, 'color': 'RGB', 'dimensions': [112, 112],
                     'normalization': '(pixel / 255 - 0.5) / 0.5',
                     'flip_fusion': 'raw original + raw flipped feature, then L2 normalize',
                     'model_precision': 'float32', 'feature_accumulation': 'float64',
                     'batch_size': args.batch_size, 'partial_batch': 'process without padding'},
        'limitations': [
            'LFW was used for training checkpoint selection; this is not a fresh unseen test set.',
            'Overlap of identities/images between MS1MV3 and evaluation datasets was not audited.',
            'No model training, quantization, ORT or deployment evaluation is performed here.',
            'FAR/FRR are pooled at fold accuracy-selected thresholds, not TAR at a fixed FAR target.',
        ],
        'results': [],
    }
    summary_path = args.out_dir / 'summary.json'
    write_json(summary_path, summary)
    try:
        for weights in args.weights:
            model, model_info = load_model(weights, device)
            for name in args.datasets:
                print('{} / {}'.format(weights.stem, name), flush=True)
                dataset_started = time.perf_counter()
                images, labels, dataset_hash = load_bin(args.data_dir / (name + '.bin'),
                                                       EXPECTED_PAIRS[name])
                features = extract_embeddings(model, images, args.batch_size, device)
                modes = {}
                for mode, embedding in features.items():
                    distances = np.square(embedding[0::2] - embedding[1::2]).sum(axis=1)
                    report, predicted, thresholds, folds = evaluate_distances(distances, labels)
                    modes[mode] = report
                    csv_path = args.out_dir / '{}.{}.{}.pairs.csv'.format(weights.stem, name, mode)
                    with csv_path.open('w', encoding='utf-8', newline='') as stream:
                        writer = csv.writer(stream, lineterminator='\n')
                        writer.writerow(('pair_index', 'fold', 'same', 'distance_squared_l2',
                                         'train_threshold', 'predicted_same', 'correct'))
                        for i in range(len(labels)):
                            writer.writerow((i, int(folds[i]), int(labels[i]), repr(float(distances[i])),
                                             repr(float(thresholds[i])), int(predicted[i]),
                                             int(predicted[i] == labels[i])))
                result = {'model': model_info, 'dataset': name,
                          'dataset_path': str((args.data_dir / (name + '.bin')).resolve()),
                          'dataset_sha256': dataset_hash, 'pairs': len(labels),
                          'same_pairs': int(labels.sum()),
                          'different_pairs': int((~labels).sum()), 'modes': modes,
                          'wall_seconds': time.perf_counter() - dataset_started}
                result_path = args.out_dir / '{}.{}.json'.format(weights.stem, name)
                write_json(result_path, result)
                summary['results'].append(result)
                write_json(summary_path, summary)
                for mode, scores in modes.items():
                    print('  {}: {:.4f}% +/- {:.4f}pp; FP={} FN={}'.format(
                        mode, scores['mean_percent'], scores['std_percentage_points_ddof0'],
                        scores['totals']['fp'], scores['totals']['fn']), flush=True)
                del images, features
            del model
        summary.update(status='completed', wall_seconds=time.perf_counter() - started,
                       finished_local=datetime.now().astimezone().isoformat())
        write_json(summary_path, summary)
        print('COMPLETED: {}'.format(summary_path), flush=True)
    except Exception as error:
        summary.update(status='failed', error_type=type(error).__name__,
                       error=str(error), wall_seconds=time.perf_counter() - started)
        write_json(summary_path, summary)
        raise


if __name__ == '__main__':
    main()
