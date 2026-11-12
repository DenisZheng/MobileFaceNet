"""Observational MobileFaceNet channel and quantization-health diagnostics."""
import json
import math
from pathlib import Path

import torch
from torch import nn


def unwrap_model(model):
    return model.module if isinstance(model, nn.DataParallel) else model


def _finite_float(value):
    value = float(value)
    return value if math.isfinite(value) else None


def _tensor_summary(tensor):
    if tensor is None or tensor.numel() == 0:
        return None
    values = tensor.detach().float().flatten()
    return {
        "min": _finite_float(values.min().item()),
        "p10": _finite_float(torch.quantile(values, 0.10).item()),
        "median": _finite_float(values.median().item()),
        "max": _finite_float(values.max().item()),
    }


def _conv_bn_pairs(model):
    """Return explicit Conv->BN pairs.

    Sequential Conv-BN adjacency is resolved only within the same Sequential
    container. Non-sequential MobileFaceNet blocks are mapped by their actual
    attribute names; no global 'previous convolution' heuristic is used.
    """
    pairs = {}

    # ConvBNReLU blocks and inverted-residual projection tails.
    for parent_name, parent in model.named_modules():
        if not isinstance(parent, nn.Sequential):
            continue
        children = list(parent._modules.items())
        for index in range(len(children) - 1):
            conv_key, conv_module = children[index]
            bn_key, bn_module = children[index + 1]
            if isinstance(conv_module, nn.Conv2d) and isinstance(
                    bn_module, nn.modules.batchnorm._BatchNorm):
                conv_name = "{}.{}".format(parent_name, conv_key) if parent_name else conv_key
                bn_name = "{}.{}".format(parent_name, bn_key) if parent_name else bn_key
                pairs[conv_name] = (conv_module, bn_name, bn_module)

    # DepthwiseSeparableConv is not a Sequential; pair by named attributes.
    for conv_name, bn_name in (
        ("dw_conv.depthwise", "dw_conv.bn1"),
        ("dw_conv.pointwise", "dw_conv.bn2"),
        ("gdconv.depthwise", "gdconv.bn"),
        ("conv3", "bn"),
    ):
        modules = dict(model.named_modules())
        conv_module = modules.get(conv_name)
        bn_module = modules.get(bn_name)
        if isinstance(conv_module, nn.Conv2d) and isinstance(
                bn_module, nn.modules.batchnorm._BatchNorm):
            pairs[conv_name] = (conv_module, bn_name, bn_module)

    return pairs


def _folded_weight_summary(conv, bn):
    if conv.out_channels != bn.num_features:
        return {"mapping_error": "conv out_channels != BN num_features"}
    if bn.running_var is None or not bn.affine or bn.weight is None:
        return {"mapping_error": "BN must have running_var and affine gamma"}

    scale = bn.weight.detach().float() / torch.sqrt(
        bn.running_var.detach().float() + float(bn.eps)
    )
    weight = conv.weight.detach().float()
    folded = weight * scale.reshape(-1, 1, 1, 1)
    if not torch.isfinite(folded).all():
        return {"mapping_error": "non-finite BN-folded weights"}
    per_channel_absmax = folded.abs().flatten(1).max(dim=1).values
    maximum = per_channel_absmax.max()
    live_threshold = maximum * 1e-6
    live_mask = per_channel_absmax > live_threshold
    live_values = per_channel_absmax[live_mask]
    live_median = live_values.median() if live_values.numel() else torch.tensor(0.0)
    live_ratio = (maximum / live_median).item() if live_median.item() > 0 else None

    # Diagnostic estimate only: symmetric INT8, per-tensor scale, rounded up
    # to the next power-of-two step. The real ESP-PPQ scale must be inspected
    # before treating this estimate as the device's actual quantization grid.
    if maximum.item() > 0:
        estimated_pot_step = 2.0 ** math.ceil(math.log2(float(maximum.item()) / 127.0))
        live_levels = live_values / estimated_pot_step
        live_below_8 = int((live_levels < 8.0).sum().item())
        live_level_summary = _tensor_summary(live_levels)
    else:
        estimated_pot_step = 0.0
        live_below_8 = 0
        live_level_summary = None

    return {
        "bn_name": None,
        "fold_scale_abs": _tensor_summary(scale.abs()),
        "folded_channel_absmax": _tensor_summary(per_channel_absmax),
        "folded_weight_max_abs": _finite_float(maximum.item()),
        "live_channel_threshold_absmax": _finite_float(live_threshold.item()),
        "live_channels": int(live_mask.sum().item()),
        "live_channels_below_8_levels": live_below_8,
        "live_channel_quantization_levels": live_level_summary,
        "estimated_int8_per_tensor_pot_step": _finite_float(estimated_pot_step),
        # Keep the old ratio as a secondary descriptive statistic, but compute
        # it only among live channels. It is not a quantization-risk score.
        "live_folded_weight_channel_max_to_median_ratio": (
            _finite_float(live_ratio) if live_ratio is not None else None
        ),
    }


def inspect_parameters(model, gamma_threshold=0.01, var_eps_ratio=10.0,
                       weight_relative_threshold=1e-6, include_gradients=True):
    model = unwrap_model(model)
    report = {"batch_norm": {}, "convolution": {}, "conv_bn_folded": {}}

    for name, module in model.named_modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            item = {"eps": float(module.eps)}
            if module.affine and module.weight is not None:
                gamma = module.weight.detach().abs().float()
                item["gamma_abs"] = _tensor_summary(gamma)
                item["gamma_below_threshold"] = int((gamma < gamma_threshold).sum().item())
                item["gamma_channels"] = int(gamma.numel())
                if include_gradients and module.weight.grad is not None:
                    item["gamma_grad_l2"] = _finite_float(
                        module.weight.grad.detach().float().norm().item())
            if module.bias is not None:
                beta = module.bias.detach().float()
                item["beta"] = _tensor_summary(beta)
                if include_gradients and module.bias.grad is not None:
                    item["beta_grad_l2"] = _finite_float(
                        module.bias.grad.detach().float().norm().item())
            if module.running_var is not None:
                ratio = module.running_var.detach().float() / float(module.eps)
                item["running_var_over_eps"] = _tensor_summary(ratio)
                item["running_var_below_eps_ratio"] = int((ratio < var_eps_ratio).sum().item())
            if module.running_mean is not None:
                item["running_mean"] = _tensor_summary(module.running_mean)
            report["batch_norm"][name] = item

        elif isinstance(module, nn.Conv2d):
            weight = module.weight.detach().float()
            channel_norms = weight.flatten(1).norm(dim=1)
            max_norm = channel_norms.max().clamp_min(torch.finfo(channel_norms.dtype).tiny)
            threshold = max_norm * float(weight_relative_threshold)
            item = {
                "out_channels": int(module.out_channels),
                "groups": int(module.groups),
                "channel_weight_norm": _tensor_summary(channel_norms),
                "near_zero_channels": int((channel_norms < threshold).sum().item()),
                "relative_zero_threshold": float(weight_relative_threshold),
            }
            if include_gradients and module.weight.grad is not None:
                grad = module.weight.grad.detach().float()
                item["weight_grad_l2"] = _finite_float(grad.norm().item())
                item["channel_grad_norm"] = _tensor_summary(grad.flatten(1).norm(dim=1))
            report["convolution"][name] = item

    for conv_name, (conv, bn_name, bn) in _conv_bn_pairs(model).items():
        folded = _folded_weight_summary(conv, bn)
        folded["bn_name"] = bn_name
        report["conv_bn_folded"][conv_name] = folded

    return report


def inspect_activations(model, probe_batch):
    """Measure all-zero channels; shared modules get a unique call index."""
    model = unwrap_model(model)
    activations = {}
    handles = []
    call_counts = {}

    def make_hook(name):
        def hook(_module, _inputs, output):
            call_index = call_counts.get(name, 0)
            call_counts[name] = call_index + 1
            if not torch.is_tensor(output) or output.ndim < 2:
                return
            values = output.detach()
            reduce_dims = (0,) + tuple(range(2, values.ndim)) if values.ndim >= 4 else (0,)
            zero_ratio = (values == 0).float().mean(dim=reduce_dims)
            activations["{}#call{}".format(name, call_index)] = {
                "module": name,
                "call_index": call_index,
                "channels": int(zero_ratio.numel()),
                "fully_zero_channels": int((zero_ratio >= 0.999).sum().item()),
                "max_channel_zero_ratio": _finite_float(zero_ratio.max().item()),
            }
        return hook

    for name, module in model.named_modules():
        if isinstance(module, (nn.ReLU, nn.ReLU6)):
            handles.append(module.register_forward_hook(make_hook(name)))

    training_flags = [(module, module.training) for module in model.modules()]
    try:
        model.eval()
        with torch.inference_mode():
            model(probe_batch)
    finally:
        for handle in handles:
            handle.remove()
        # Restore every module's exact flag; model.train(flag) would flatten
        # intentionally mixed child training/eval states.
        for module, was_training in training_flags:
            module.training = was_training

    return activations


def collect_health_report(model, probe_batch, global_step, epoch,
                          gamma_threshold=0.01, var_eps_ratio=10.0,
                          weight_relative_threshold=1e-6):
    return {
        "global_step": int(global_step),
        "epoch": int(epoch),
        "parameters": inspect_parameters(
            model,
            gamma_threshold=gamma_threshold,
            var_eps_ratio=var_eps_ratio,
            weight_relative_threshold=weight_relative_threshold,
            include_gradients=True,
        ),
        "activations": inspect_activations(model, probe_batch),
    }


def append_jsonl(path, report):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(report, ensure_ascii=False, allow_nan=False) + "\n")
