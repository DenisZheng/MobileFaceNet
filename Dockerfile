FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-devel

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple

# The base image ships a malformed ninja distribution metadata entry;
# it is not needed by this training path and makes pip check fail.
RUN python -m pip uninstall -y ninja

# Keep torch/torchvision from the CUDA base image; install only MobileFaceNet dependencies.
RUN python -m pip install --no-cache-dir \
    opencv-python-headless \
    scipy \
    matplotlib \
    scikit-image \
    tensorboard \
    onnx

WORKDIR /workspace
