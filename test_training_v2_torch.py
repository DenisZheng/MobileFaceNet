"""PyTorch-only tests; do not import the full train/evaluation stack."""
import argparse
import unittest

import torch
from torch import nn

from channel_health import inspect_activations, inspect_parameters
from channel_health import _folded_weight_summary
from training_v2_optimizer import build_optimizer


class TinyBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 4, 3, padding=1, bias=False),
            nn.BatchNorm2d(4),
            nn.ReLU6(),
        )
        self.conv_mid = nn.Conv2d(4, 4, 1, bias=True)
        self.conv3 = nn.Conv2d(4, 2, 1, bias=True)
        self.bn = nn.BatchNorm2d(2)

    def forward(self, x):
        x = self.conv_mid(self.conv1(x))
        return self.bn(self.conv3(x)).mean((2, 3))


class TinyHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(5, 2))


class SharedActivationNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.shared_relu = nn.ReLU()

    def forward(self, x):
        return self.shared_relu(self.shared_relu(x))


class TinyDepthwiseSeparable(nn.Module):
    def __init__(self):
        super().__init__()
        self.depthwise = nn.Conv2d(4, 4, 3, padding=1, groups=4, bias=False)
        self.pointwise = nn.Conv2d(4, 4, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(4)
        self.bn2 = nn.BatchNorm2d(4)
        self.relu = nn.ReLU()


class TinyGDConv(nn.Module):
    def __init__(self):
        super().__init__()
        self.depthwise = nn.Conv2d(4, 4, 3, groups=4, bias=False)
        self.bn = nn.BatchNorm2d(4)


class TinyMobileFaceTail(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Sequential(nn.Conv2d(3, 4, 3, bias=False), nn.BatchNorm2d(4), nn.ReLU6())
        self.dw_conv = TinyDepthwiseSeparable()
        self.features = nn.Sequential(nn.Sequential(
            nn.Conv2d(4, 4, 1, bias=False), nn.BatchNorm2d(4), nn.ReLU6()))
        self.conv2 = nn.Sequential(nn.Conv2d(4, 4, 1, bias=False), nn.BatchNorm2d(4), nn.ReLU6())
        self.gdconv = TinyGDConv()
        self.conv3 = nn.Conv2d(4, 2, 1, bias=True)
        self.bn = nn.BatchNorm2d(2)

    def forward(self, x):
        return x


class TrainingV2TorchTests(unittest.TestCase):
    def _args(self, **overrides):
        values = dict(
            weight_decay=4e-5,
            conv3_weight_decay=4e-4,
            bn_weight_decay=0.0,
            bias_weight_decay=0.0,
            conv3_bias_weight_decay=0.0,
            momentum=0.9,
        )
        values.update(overrides)
        return argparse.Namespace(**values)

    def test_optimizer_groups_allow_exact_v1_replay(self):
        model, head = TinyBackbone(), TinyHead()
        optimizer = build_optimizer(
            model, head,
            self._args(bn_weight_decay=4e-5, bias_weight_decay=4e-5,
                       conv3_bias_weight_decay=4e-4),
            0.1,
        )
        decay = {group["group_name"]: group["weight_decay"]
                 for group in optimizer.param_groups}
        self.assertEqual(decay["conv"], 4e-5)
        self.assertEqual(decay["conv3"], 4e-4)
        self.assertEqual(decay["bn"], 4e-5)
        self.assertEqual(decay["bias"], 4e-5)
        self.assertEqual(decay["conv3_bias"], 4e-4)
        self.assertEqual(decay["arcface"], 4e-5)

    def test_v2_defaults_disable_bn_and_bias_decay(self):
        model, head = TinyBackbone(), TinyHead()
        optimizer = build_optimizer(model, head, self._args(), 0.0125)
        decay = {group["group_name"]: group["weight_decay"]
                 for group in optimizer.param_groups}
        self.assertEqual(decay["bn"], 0.0)
        self.assertEqual(decay["bias"], 0.0)
        self.assertEqual(decay["conv3_bias"], 0.0)

    def test_folded_weight_stats_have_explicit_conv_bn_pairs(self):
        model = TinyBackbone().eval()
        report = inspect_parameters(model)
        self.assertIn("conv1.0", report["conv_bn_folded"])
        self.assertEqual(report["conv_bn_folded"]["conv1.0"]["bn_name"], "conv1.1")
        self.assertIn("conv3", report["conv_bn_folded"])
        self.assertEqual(report["conv_bn_folded"]["conv3"]["bn_name"], "bn")
        self.assertIn("folded_weight_max_abs", report["conv_bn_folded"]["conv3"])

    def test_explicit_depthwise_and_gdconv_bn_pairing(self):
        report = inspect_parameters(TinyMobileFaceTail().eval())
        pairs = report["conv_bn_folded"]
        self.assertEqual(pairs["dw_conv.depthwise"]["bn_name"], "dw_conv.bn1")
        self.assertEqual(pairs["dw_conv.pointwise"]["bn_name"], "dw_conv.bn2")
        self.assertEqual(pairs["gdconv.depthwise"]["bn_name"], "gdconv.bn")
        self.assertEqual(pairs["conv3"]["bn_name"], "bn")

    def test_var_eps_ratio_ten_flags_near_eps_channels(self):
        model = TinyBackbone().eval()
        with torch.no_grad():
            model.bn.running_var.copy_(torch.tensor([2e-5, 5e-5]))
        report = inspect_parameters(model, var_eps_ratio=10.0)
        self.assertEqual(report["batch_norm"]["bn"]["running_var_below_eps_ratio"], 2)


    def test_folded_quantization_levels_exclude_dead_channels(self):
        conv = nn.Conv2d(3, 4, 1, bias=False)
        bn = nn.BatchNorm2d(4)
        with torch.no_grad():
            conv.weight[0].zero_()  # dead output channel must not enter live count
            conv.weight[1].fill_(1.0)
            conv.weight[2].fill_(0.01)
            conv.weight[3].fill_(0.05)
            bn.weight.copy_(torch.tensor([1.0, 1.0, 1.0, 1.0]))
            bn.running_var.fill_(1.0)
        result = _folded_weight_summary(conv, bn)
        self.assertEqual(result["live_channels"], 3)
        self.assertEqual(result["live_channels_below_8_levels"], 2)
        self.assertAlmostEqual(result["estimated_int8_per_tensor_pot_step"], 1.0 / 64.0, places=5)

    def test_shared_relu_calls_get_distinct_keys_and_flags_restore(self):
        model = SharedActivationNet().train()
        before_flags = [module.training for module in model.modules()]
        probe = torch.tensor([-1.0, 1.0]).reshape(1, 1, 1, 2)
        activations = inspect_activations(model, probe)
        self.assertIn("shared_relu#call0", activations)
        self.assertIn("shared_relu#call1", activations)
        self.assertEqual([module.training for module in model.modules()], before_flags)

    def test_monitor_does_not_change_state_dict(self):
        model = TinyBackbone().train()
        model.conv1[1].eval()  # mixed child mode must be preserved exactly
        before_flags = [module.training for module in model.modules()]
        before_state = {key: value.clone() for key, value in model.state_dict().items()}
        probe = torch.randn(2, 3, 8, 8)
        inspect_parameters(model)
        inspect_activations(model, probe)
        self.assertEqual([module.training for module in model.modules()], before_flags)
        for key, value in model.state_dict().items():
            self.assertTrue(torch.equal(value, before_state[key]))


if __name__ == "__main__":
    unittest.main()
