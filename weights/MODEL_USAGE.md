# 模型使用限制 / Model usage restrictions

本目录的 `mobilefacenet.pt`、`mobilefacenet_scripted.pt`、`mobilefacenet.onnx`，以及本次 Release 的最佳/最终 checkpoint，均由本项目使用 **MS1MV3 / MS1M-RetinaFace-t1** 从头训练得到，不是上游第三方预训练模型。

**这些模型仅供非商业研究使用，不按源码的 Apache-2.0 授予自由商用许可。** 商业使用、商业产品集成或其他超出数据授权范围的用途，需要另行取得相应权利方授权。公开仓库、ONNX 转换和 ESP 量化都不会消除训练数据带来的限制；复制或再分发时应保留本说明和来源信息。

InsightFace 官方 [License](https://github.com/deepinsight/insightface#license) 写明（核查日期：2026-11-10）：

> The training data containing the annotation (and the models trained with these data) are available for non-commercial research purposes only.

本说明记录适用的上游限制，不代替权利方授权，也不对数据中的人脸、标注或身份信息作额外授权。源码许可与各第三方依赖仍分别遵循其原有条款。本仓库和本次 Release 不分发训练数据或 LFW 图片。

## English

The inference models in this directory and the full best/final checkpoints in this release were trained from scratch using MS1MV3 / MS1M-RetinaFace-t1. They are **for non-commercial research only**; the repository's Apache-2.0 source-code license does not grant unrestricted commercial use of these models. Commercial use requires separate authorization from the relevant rights holders. Keep this notice and the provenance when copying or redistributing the artifacts.

See the official InsightFace license statement linked above and `manifest.json` for artifact provenance. Conversion to ONNX or quantization does not remove dataset-derived usage restrictions. No training or evaluation images are distributed here.
