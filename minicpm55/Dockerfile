# syntax=docker/dockerfile:1
# MiniCPM-o 5.5 engine: llama.cpp-omni built for CUDA, plus a small supervisor.
FROM nvidia/cuda:12.8.1-devel-ubuntu24.04 AS build
RUN apt-get update && apt-get install -y --no-install-recommends \
        gcc-14 g++-14 cmake ninja-build git ca-certificates libssl-dev python3 \
    && rm -rf /var/lib/apt/lists/*
ENV CC=gcc-14 CXX=g++-14 CUDAHOSTCXX=g++-14
COPY source.pin hold.patch /tmp/
RUN . /tmp/source.pin && git init -q /src && cd /src \
    && git remote add origin "$LCO_REPO" \
    && git fetch -q --depth 1 origin "$LCO_SHA" && git checkout -q FETCH_HEAD \
    && test "$(git rev-parse HEAD)" = "$LCO_SHA" \
    && git apply --whitespace=nowarn /tmp/hold.patch
# 89 = RTX 6000 Ada (Lovelace).
ARG CUDA_ARCH=89
ARG BUILD_JOBS=
RUN cmake -S /src -B /src/build -G Ninja -DCMAKE_BUILD_TYPE=Release \
        -DGGML_NATIVE=OFF -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=${CUDA_ARCH} \
        -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_CURL=OFF \
        -DCMAKE_EXE_LINKER_FLAGS=-Wl,--allow-shlib-undefined \
    && cmake --build /src/build --target llama-omni-server -j"${BUILD_JOBS:-$(nproc)}" \
    && mkdir -p /out/bin /out/tree/tools/moe \
    && cp -a /src/build/bin/. /out/bin/ \
    && cp -a /src/gguf-py /out/tree/ \
    && cp -a /src/tools/moe/*.py /out/tree/tools/moe/

FROM nvidia/cuda:12.8.1-runtime-ubuntu24.04
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-venv libgomp1 libssl3t64 libstdc++6 ca-certificates tini \
    && rm -rf /var/lib/apt/lists/*
COPY engine.lock /tmp/engine.lock
RUN python3 -m venv /opt/venv && /opt/venv/bin/pip install --no-cache-dir -r /tmp/engine.lock
COPY --from=build /out/bin /opt/lco/bin
COPY --from=build /out/tree /opt/lco/tree
ENV LD_LIBRARY_PATH=/opt/lco/bin:/usr/local/cuda/lib64 PATH=/opt/venv/bin:/opt/lco/bin:$PATH PYTHONUNBUFFERED=1
# A missing library shows up here, at build time, rather than on the first start.
# libcuda.so.1 is the driver: the NVIDIA runtime adds it when the container starts.
RUN ! ldd /opt/lco/bin/llama-omni-server | grep "not found" | grep -v "libcuda.so.1"
COPY supervisor.py prepare.py les_unpack.py /app/
WORKDIR /app
EXPOSE 22455 22456
ENTRYPOINT ["tini", "--"]
CMD ["python", "/app/supervisor.py"]
