#!/bin/bash
set -euo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$DIR/lib"

# Resolve nvcc portably across Arch (/opt/cuda), Ubuntu/Fedora/NVIDIA (/usr/local/cuda), $CUDA_HOME, or PATH
NVCC_BIN="${NVCC:-}"
if [ -z "$NVCC_BIN" ]; then
    for cand in "$(command -v nvcc 2>/dev/null || true)" \
                "${CUDA_HOME:+${CUDA_HOME}/bin/nvcc}" \
                "/usr/local/cuda/bin/nvcc" \
                "/opt/cuda/bin/nvcc"; do
        if [ -n "$cand" ] && [ -x "$cand" ]; then
            NVCC_BIN="$cand"
            break
        fi
    done
fi
if [ -z "$NVCC_BIN" ] || [ ! -x "$NVCC_BIN" ]; then
    echo "ERROR: nvcc not found. Install the NVIDIA CUDA toolkit and ensure nvcc is on PATH (or set NVCC=/path/to/nvcc)." >&2
    exit 1
fi

# Detect GPU compute capability (or honor CUDA_ARCH=86 or CUDA_ARCH=all)
GENCODE_FLAGS=()
if [ "${CUDA_ARCH:-}" = "all" ]; then
    echo "Building libcohere_cuda.so for multi-arch Ampere+ (sm_80, sm_86, sm_89, sm_90 + PTX)..."
    GENCODE_FLAGS=(
        -gencode "arch=compute_80,code=sm_80"
        -gencode "arch=compute_86,code=sm_86"
        -gencode "arch=compute_89,code=sm_89"
        -gencode "arch=compute_90,code=sm_90"
        -gencode "arch=compute_90,code=compute_90"
    )
else
    ARCH="${CUDA_ARCH:-}"
    if [ -z "$ARCH" ]; then
        if command -v nvidia-smi >/dev/null 2>&1; then
            RAW_CAP="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n 1 | tr -d '.\r ' || true)"
            if [[ "$RAW_CAP" =~ ^[0-9]+$ ]]; then
                ARCH="$RAW_CAP"
            fi
        fi
    fi
    if [ -z "$ARCH" ]; then
        echo "Warning: could not auto-detect NVIDIA GPU compute capability; defaulting to sm_80 + PTX (set CUDA_ARCH=XX or CUDA_ARCH=all to override)." >&2
        ARCH="80"
    fi
    if ! [[ "$ARCH" =~ ^[0-9]+$ ]]; then
        echo "ERROR: invalid CUDA_ARCH='$ARCH' (expected numeric value like 86, or 'all')." >&2
        exit 1
    fi
    if [ "$ARCH" -lt 80 ]; then
        echo "ERROR: GPU compute capability sm_${ARCH} detected, but libcohere_cuda.so requires Ampere or newer (sm_80+, e.g. RTX 30/40/50) for native BF16 WMMA Tensor Cores." >&2
        exit 1
    fi
    echo "Building libcohere_cuda.so for sm_${ARCH} (+ PTX fallback) using ${NVCC_BIN}..."
    GENCODE_FLAGS=(
        -gencode "arch=compute_${ARCH},code=sm_${ARCH}"
        -gencode "arch=compute_${ARCH},code=compute_${ARCH}"
    )
fi

"$NVCC_BIN" -O3 --shared -Xcompiler -fPIC \
    "${GENCODE_FLAGS[@]}" \
    -o "$DIR/lib/libcohere_cuda.so" \
    "$DIR/cohere_cuda.cu"

ls -lh "$DIR/lib/libcohere_cuda.so"
