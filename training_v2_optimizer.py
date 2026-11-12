"""Optimizer construction for MobileFaceNet Training V2.

This module imports only PyTorch and is deliberately independent of the full
training/evaluation stack so its parameter grouping can be tested separately.
"""
from torch import nn
from torch.optim import SGD


def unwrap_model(model):
    return model.module if isinstance(model, nn.DataParallel) else model


def build_optimizer(model, metric_fc, args, lr):
    """Build explicit groups while preserving the V1 conv3 special group.

    V1 grouped ``model.conv3.parameters()`` together at 4e-4, so conv3.bias
    must be independently configurable to reproduce V1 exactly. Other Conv
    biases use ``bias_weight_decay``. BN affine parameters use
    ``bn_weight_decay``. The ArcFace classifier keeps the ordinary WD.
    """
    model = unwrap_model(model)
    bn_ids = set()
    conv_weight_ids = set()
    conv3_weight_ids = set()
    conv3_bias_ids = set()
    bias_ids = set()

    for module_name, module in model.named_modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            if module.weight is not None:
                bn_ids.add(id(module.weight))
            if module.bias is not None:
                bn_ids.add(id(module.bias))
        elif isinstance(module, nn.Conv2d):
            conv_weight_ids.add(id(module.weight))
            if module.bias is not None:
                bias_ids.add(id(module.bias))
            if module_name == "conv3":
                conv3_weight_ids.add(id(module.weight))
                if module.bias is not None:
                    conv3_bias_ids.add(id(module.bias))

    groups = {
        "conv": [],
        "conv3": [],
        "bn": [],
        "bias": [],
        "conv3_bias": [],
        "arcface": [],
    }
    seen = set()
    for name, parameter in model.named_parameters():
        pid = id(parameter)
        if pid in seen:
            continue
        seen.add(pid)
        if pid in bn_ids:
            groups["bn"].append(parameter)
        elif pid in conv3_weight_ids:
            groups["conv3"].append(parameter)
        elif pid in conv3_bias_ids:
            groups["conv3_bias"].append(parameter)
        elif pid in bias_ids:
            groups["bias"].append(parameter)
        elif pid in conv_weight_ids:
            groups["conv"].append(parameter)
        else:
            raise ValueError("Unclassified backbone parameter: {}".format(name))

    groups["arcface"].extend(metric_fc.parameters())

    decay_by_group = {
        "conv": args.weight_decay,
        "conv3": args.conv3_weight_decay,
        "bn": args.bn_weight_decay,
        "bias": args.bias_weight_decay,
        "conv3_bias": args.conv3_bias_weight_decay,
        "arcface": args.weight_decay,
    }
    param_groups = []
    for name, parameters in groups.items():
        if parameters:
            param_groups.append({
                "params": parameters,
                "lr": lr,
                "initial_lr": lr,
                "weight_decay": float(decay_by_group[name]),
                "group_name": name,
            })

    return SGD(param_groups, lr=lr, momentum=args.momentum, nesterov=True,
               weight_decay=0.0)
