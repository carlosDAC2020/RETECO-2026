FROM eclipse-temurin:21-jdk-jammy AS jdk

FROM python:3.12-slim-bookworm

COPY --from=jdk /opt/java/openjdk /opt/java/openjdk
COPY --from=ghcr.io/astral-sh/uv:0.13.7 /uv /uvx /bin/

ENV JAVA_HOME=/opt/java/openjdk \
    JVM_PATH=/opt/java/openjdk/lib/server/libjvm.so \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:/opt/java/openjdk/bin:$PATH \
    UV_PYTHON_DOWNLOADS=0 \
    UV_LINK_MODE=copy \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/root/.cache/huggingface \
    RETECO_DATA_DIR=/data/reteco_v1_1

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
       build-essential ca-certificates git libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN uv venv /opt/venv --python /usr/local/bin/python

# Pyserini depends on PyTorch. Install its CPU wheel first so a local build
# does not pull CUDA runtime packages into a CPU-only image.
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install 'torch==2.15.0+cpu' --index-url https://download.pytorch.org/whl/cpu

COPY docker/requirements.lock.txt /tmp/requirements.lock.txt
ARG RETECO_UPSTREAM_COMMIT=7ee8acfa711639290bed5ff5b5a5aad9480ba539
RUN --mount=type=cache,target=/root/.cache/uv \
    git init /opt/RETECO \
    && git -C /opt/RETECO remote add origin https://github.com/DataScienceUIBK/RETECO.git \
    && git -C /opt/RETECO fetch --depth 1 origin "${RETECO_UPSTREAM_COMMIT}" \
    && git -C /opt/RETECO checkout --detach FETCH_HEAD \
    && uv pip install -r /tmp/requirements.lock.txt \
    && uv pip check

COPY docker/requirements-neural.txt /tmp/requirements-neural.txt
ARG INSTALL_NEURAL=0
RUN if [ "${INSTALL_NEURAL}" = "1" ]; then \
      uv pip install -r /tmp/requirements-neural.txt; \
    fi

WORKDIR /workspace
CMD ["bash"]
