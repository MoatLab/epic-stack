# Build with a tar.zst archive of the LLVM/MLIR installation prefix.
FROM ubuntu:24.04
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential ca-certificates cmake git ninja-build pkg-config \
    libglib2.0-dev libjson-c-dev libxml2-dev libzstd-dev zlib1g-dev zstd \
    protobuf-compiler libprotobuf-dev python3-dev python3-venv \
    && rm -rf /var/lib/apt/lists/*
ENV PATH="/opt/venv/bin:$PATH" MLIR_INSTALL=/opt/llvm
RUN python3 -m venv /opt/venv && pip install --no-cache-dir \
    numpy==2.2.6 nanobind==2.15.0 onnx==1.17.0 libclang==18.1.1
RUN --mount=type=bind,source=llvm-23.1.7.tar.zst,target=/llvm.tar.zst \
    mkdir -p "$MLIR_INSTALL" && tar --zstd -xf /llvm.tar.zst -C "$MLIR_INSTALL"
