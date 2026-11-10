"""校验交付模型；不训练、不改写 checkpoint，不需要人脸数据集。

python validate_artifacts.py --device cuda --checkpoint BEST_checkpoint.tar
依赖：torch、numpy、onnx、onnxruntime。ONNX Runtime 使用 CPUExecutionProvider。
"""
import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

from config import NORM_PRESET
from mobilefacenet import MobileFaceNet


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def validate(args):
    if NORM_PRESET != 'esp':
        raise ValueError('当前交付模型要求 NORM_PRESET=esp')
    device_name = args.device
    if device_name == 'auto':
        device_name = 'cuda' if torch.cuda.is_available() else 'cpu'
    if device_name == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('已要求 CUDA 验证，但当前 PyTorch 无可用 CUDA')
    device = torch.device(device_name)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    state = torch.load(args.weights, map_location='cpu', weights_only=True)
    model = MobileFaceNet().to(device).eval()
    model.load_state_dict(state, strict=True)
    report = {
        'python': platform.python_version(),
        'torch': torch.__version__,
        'torch_cuda': torch.version.cuda,
        'device': device_name,
        'gpu': torch.cuda.get_device_name(0) if device_name == 'cuda' else None,
        'onnx': onnx.__version__,
        'onnxruntime': ort.__version__,
        'ort_provider': 'CPUExecutionProvider',
        'parameters': sum(p.numel() for p in model.parameters()),
        'seed': 20261110,
        'input_protocol': '8 组模拟 RGB uint8 输入，经 (x / 255 - 0.5) / 0.5 归一化；不是精度评估',
        'rtol': 1e-3,
        'atol': 1e-4,
        'artifacts': {
            str(path): sha256(path)
            for path in (args.weights, args.onnx, args.scripted)
        },
    }
    if args.checkpoint:
        checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
        source = checkpoint['model_state']
        if state.keys() != source.keys() or not all(
                torch.equal(value, source[key]) for key, value in state.items()):
            raise ValueError('轻量权重与指定 checkpoint 的 backbone 不一致')
        report['checkpoint'] = {
            'sha256': sha256(args.checkpoint),
            'epoch_index': checkpoint['epoch'],
            'historical_best_acc': checkpoint['acc'],
            'backbone_equal': True,
        }

    graph = onnx.load(args.onnx)
    onnx.checker.check_model(graph, full_check=True)
    report['onnx_checker'] = 'passed'
    report['onnx_ops'] = sorted({node.op_type for node in graph.graph.node})
    report['onnx_opset'] = {op.domain: op.version for op in graph.opset_import}
    session = ort.InferenceSession(args.onnx, providers=['CPUExecutionProvider'])
    inputs, outputs = session.get_inputs(), session.get_outputs()
    if (len(inputs) != 1 or inputs[0].name != 'input'
            or inputs[0].shape != [1, 3, 112, 112]
            or inputs[0].type != 'tensor(float)'
            or len(outputs) != 1 or outputs[0].name != 'embedding'
            or outputs[0].shape != [1, 128]
            or outputs[0].type != 'tensor(float)'):
        raise ValueError('ONNX 输入/输出不符合固定形状 FP32 交付契约')
    scripted = torch.jit.load(args.scripted, map_location=device).eval()
    rng = np.random.default_rng(report['seed'])
    max_diff, max_scripted_diff = 0.0, 0.0
    cases = []
    for index in range(8):
        pixels = rng.integers(0, 256, (1, 3, 112, 112), dtype=np.uint8)
        data = (pixels.astype(np.float32) / 255.0 - 0.5) / 0.5
        tensor = torch.from_numpy(data).to(device)
        with torch.no_grad():
            reference = model(tensor).cpu().numpy()
            scripted_output = scripted(tensor).cpu().numpy()
        output = session.run(['embedding'], {'input': data})[0]
        for values in (reference, scripted_output, output):
            if values.shape != (1, 128) or not np.isfinite(values).all():
                raise ValueError('模型输出形状错误或出现 NaN/Inf')
        np.testing.assert_allclose(output, reference, rtol=1e-3, atol=1e-4)
        np.testing.assert_allclose(scripted_output, reference, rtol=0, atol=1e-6)
        difference = float(np.abs(reference - output).max())
        scripted_difference = float(np.abs(reference - scripted_output).max())
        a, b = reference.astype(np.float64).ravel(), output.astype(np.float64).ravel()
        norm = np.linalg.norm(a) * np.linalg.norm(b)
        if norm == 0:
            raise ValueError('模型输出零向量，不能用于余弦相似度验证')
        cosine = float(np.clip(np.dot(a, b) / norm, -1, 1))
        cases.append({'index': index, 'max_abs_diff': difference,
                      'cosine_similarity': cosine,
                      'scripted_max_abs_diff': scripted_difference})
        max_diff = max(max_diff, difference)
        max_scripted_diff = max(max_scripted_diff, scripted_difference)
    report.update(cases=cases, max_abs_diff=max_diff,
                  scripted_max_abs_diff=max_scripted_diff, status='passed')
    return report


def main():
    parser = argparse.ArgumentParser(description='校验 MobileFaceNet 交付产物')
    parser.add_argument('--weights', default='weights/mobilefacenet.pt')
    parser.add_argument('--onnx', default='weights/mobilefacenet.onnx')
    parser.add_argument('--scripted', default='weights/mobilefacenet_scripted.pt')
    parser.add_argument('--checkpoint', help='可选：核对最佳 checkpoint 的 backbone')
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    parser.add_argument('--out', help='可选：全部验证通过后写入 JSON 报告')
    args = parser.parse_args()
    report = json.dumps(validate(args), ensure_ascii=False, indent=2)
    if args.out:
        Path(args.out).write_text(report + '\n', encoding='utf-8', newline='\n')
    print(report)


if __name__ == '__main__':
    main()
