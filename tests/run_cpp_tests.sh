#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${ROOT_DIR}"

VOX_LIB="$(ls -t target/release/build/voicecli-*/out/libvoxcpm2.a target/debug/build/voicecli-*/out/libvoxcpm2.a 2>/dev/null | head -n 1 || true)"
if [ -z "${VOX_LIB}" ]; then
    echo "[-] libvoxcpm2.a not found; run 'cargo build --release' first."
    exit 1
fi
OUT_DIR="$(dirname "${VOX_LIB}")"
BP="external/qwen3-tts/build-portable"

g++ -std=c++17 -O3 -Iengine/voxcpm2 -Iexternal/qwen3-tts/src -Iexternal/qwen3-tts/ggml/include \
    tests/test_voxcpm2.cpp \
    "${OUT_DIR}/libvoxcpm2.a" \
    "${BP}/base/libqwen3_tts.a" \
    "${BP}/base/libtext_tokenizer.a" \
    "${BP}/base/libtts_transformer.a" \
    "${BP}/base/libspeech_tokenizer_encoder.a" \
    "${BP}/base/libaudio_tokenizer_decoder.a" \
    "${BP}/base/libaudio_tokenizer_encoder.a" \
    "${BP}/base/ggml/src/libggml.a" \
    "${OUT_DIR}/libcpu_dispatch.a" \
    "${BP}/libs/libggml-cpu-avx512-bf16.a" \
    "${BP}/libs/libggml-cpu-avx512-vnni.a" \
    "${BP}/libs/libggml-cpu-avx512.a" \
    "${BP}/libs/libggml-cpu-avx2-vnni.a" \
    "${BP}/libs/libggml-cpu-avx2.a" \
    "${BP}/libs/libggml-cpu-sse42.a" \
    "${BP}/libs/libggml-cpu-x64.a" \
    "${BP}/base/ggml/src/libggml-base.a" \
    -lpthread -ldl -lm -o /tmp/test_voxcpm2_bin

for tier in auto x64 avx2 avx512_bf16; do
    echo "=== C++ Unit Tests (VOICECLI_SIMD=${tier}) ==="
    VOICECLI_SIMD="${tier}" /tmp/test_voxcpm2_bin
done

rm -f /tmp/test_voxcpm2_bin
