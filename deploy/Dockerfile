# ASMIE - Assembly Inference Engine v0.4.1
# Multi-Stage Hardened Container Image (Zero External Runtime Dependencies)
#
# Build sidecar image (default, OpenAI + Ollama + K8s API on :11434):
#   docker build -f deploy/Dockerfile -t asmie-sidecar:0.4.1 .
#
# Build ultra-minimal CLI-only image:
#   docker build -f deploy/Dockerfile --target runtime-cli -t asmie-cli:0.4.1 .

# ============================================================================
# Stage 1: Native Assembly & C99 Builder
# ============================================================================
FROM debian:bookworm-slim AS builder

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        ca-certificates \
        make \
        python3 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src
COPY Makefile CMakeLists.txt ./
COPY include ./include
COPY pkg ./pkg
COPY src ./src
COPY bindings/python ./bindings/python
COPY examples/22_ollama_openai_sidecar ./examples/22_ollama_openai_sidecar
COPY tools ./tools

RUN make PROFILE=native lib shared cli \
    && strip --strip-unneeded "$(readlink -f build/native/libasmie.so)" build/native/asmie-cli

# ============================================================================
# Stage 2A: Minimal CLI-Only Runtime Image (No Python, Non-Root)
# ============================================================================
FROM debian:bookworm-slim AS runtime-cli

RUN groupadd --gid 65532 asmie \
    && useradd --uid 65532 --gid 65532 --home-dir /nonexistent --shell /usr/sbin/nologin asmie \
    && mkdir -p /models /app \
    && chown -R 65532:65532 /models /app

COPY --from=builder /src/build/native/asmie-cli /usr/local/bin/asmie-cli
COPY --from=builder /src/build/native/libasmie.so /usr/local/lib/libasmie.so
RUN ldconfig

USER 65532:65532
WORKDIR /app
ENTRYPOINT ["/usr/local/bin/asmie-cli"]
CMD ["--host-features", "--json"]

# ============================================================================
# Stage 2B: Production OpenAI + Ollama + K8s Sidecar Runtime (Default)
# ============================================================================
FROM python:3.13-slim-bookworm AS runtime-sidecar

LABEL org.opencontainers.image.title="ASMIE OpenAI + Ollama + K8s Sidecar" \
      org.opencontainers.image.description="Zero-dependency pure Assembly LLM inference sidecar" \
      org.opencontainers.image.version="0.4.1" \
      org.opencontainers.image.licenses="MIT"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    ASMIE_LIB_PATH=/usr/local/lib/libasmie.so \
    ASMIE_CLI_PATH=/usr/local/bin/asmie-cli \
    ASMIE_HOST=0.0.0.0 \
    ASMIE_PORT=11434 \
    ASMIE_KV_DTYPE=f16 \
    ASMIE_THREADS=0 \
    ASMIE_MODEL=/models/model.asmie

RUN groupadd --gid 65532 asmie \
    && useradd --uid 65532 --gid 65532 --home-dir /nonexistent --shell /usr/sbin/nologin asmie \
    && mkdir -p /models /app/bindings/python /app/examples/22_ollama_openai_sidecar \
    && chown -R 65532:65532 /models /app

COPY --from=builder /src/build/native/asmie-cli /usr/local/bin/asmie-cli
COPY --from=builder /src/build/native/libasmie.so /usr/local/lib/libasmie.so
COPY --from=builder /src/bindings/python/asmie.py /app/bindings/python/asmie.py
COPY --from=builder /src/examples/22_ollama_openai_sidecar/asmie_sidecar.py /app/examples/22_ollama_openai_sidecar/asmie_sidecar.py
RUN ldconfig \
    && chmod 0555 /usr/local/bin/asmie-cli /usr/local/lib/libasmie.so \
                  /app/examples/22_ollama_openai_sidecar/asmie_sidecar.py

USER 65532:65532
WORKDIR /app
EXPOSE 11434

HEALTHCHECK --interval=15s --timeout=3s --start-period=5s --retries=3 \
    CMD ["python3", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:11434/healthz', timeout=2).read()"]

ENTRYPOINT ["python3", "/app/examples/22_ollama_openai_sidecar/asmie_sidecar.py"]
CMD ["--zeroize"]
