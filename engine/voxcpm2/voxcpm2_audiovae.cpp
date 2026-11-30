#include "voxcpm2_internal.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#elif defined(__ARM_NEON) && defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace voxcpm2 {
namespace {

constexpr int32_t kOfflineTileFrames = 16; // 4 patches = 0.64s @ 48kHz
constexpr int32_t kStreamTileFrames = 4;   // 1 patch = 0.16s @ 48kHz

// Exact Cody-Waite polynomial sin(x) constants matching engine/src/decoder/decoder_layers.cpp
constexpr float kInvPi  =  0.31830987334251403809f;
constexpr float kPi1    =  0x1.922000p+1f;
constexpr float kPi2    = -0x1.2aef00p-17f;
constexpr float kPi3    =  0x1.68c234p-38f;
constexpr float kSinC3  = -1.6666667163e-1f;
constexpr float kSinC5  =  8.3333337680e-3f;
constexpr float kSinC7  = -1.9841270114e-4f;
constexpr float kSinC9  =  2.7557314297e-6f;
constexpr float kSinC11 = -2.5050759689e-8f;

using snake_ct_fn_t = void (*)(
    float * dst,
    const float * src,
    const float * alpha,
    const float * inv_alpha,
    const float * sr_scale,
    const float * sr_bias,
    int32_t C,
    int32_t T,
    int32_t t0,
    int32_t t1);

using dw_conv_ct_fn_t = void (*)(
    float * dst,
    const float * src,
    const float * weights_kxC,
    const float * bias,
    float * state_LxC,
    int32_t C,
    int32_t T,
    int32_t dilation,
    int32_t c0,
    int32_t c1);

using final_conv_tanh_fn_t = void (*)(
    float * dst,
    const float * src,
    const float * state_6xC,
    const float * w_7xC,
    float bias,
    int32_t C,
    int32_t t0,
    int32_t t1);

// -----------------------------------------------------------------------------
// Scalar / SSE2 / Baseline x86_64 Kernels
// -----------------------------------------------------------------------------

void snake_ct_scalar(
    float * dst, const float * src,
    const float * alpha, const float * inv_alpha,
    const float * sr_scale, const float * sr_bias,
    int32_t C, int32_t /*T*/, int32_t t0, int32_t t1) {
    for (int32_t t = t0; t < t1; ++t) {
        const float * sx = src + static_cast<size_t>(t) * C;
        float * dx = dst + static_cast<size_t>(t) * C;
        if (sr_scale && sr_bias) {
            for (int32_t c = 0; c < C; ++c) {
                const float x = sx[c] * sr_scale[c] + sr_bias[c];
                const float s = std::sin(x * alpha[c]);
                dx[c] = x + inv_alpha[c] * (s * s);
            }
        } else {
            for (int32_t c = 0; c < C; ++c) {
                const float x = sx[c];
                const float s = std::sin(x * alpha[c]);
                dx[c] = x + inv_alpha[c] * (s * s);
            }
        }
    }
}

void dw_conv_ct_scalar(
    float * dst, const float * src,
    const float * w, const float * bias,
    float * state, int32_t C, int32_t T, int32_t dilation,
    int32_t c0, int32_t c1) {
    const int32_t L = 6 * dilation;
    const float * w0 = w + 0 * C;
    const float * w1 = w + 1 * C;
    const float * w2 = w + 2 * C;
    const float * w3 = w + 3 * C;
    const float * w4 = w + 4 * C;
    const float * w5 = w + 5 * C;
    const float * w6 = w + 6 * C;

    for (int32_t t = 0; t < T; ++t) {
        float * dy = dst + static_cast<size_t>(t) * C;
        auto get_row = [&](int32_t offset_from_t) -> const float * {
            const int32_t pos = L + t - offset_from_t;
            return (pos < L)
                ? (state + static_cast<size_t>(pos) * C)
                : (src + static_cast<size_t>(pos - L) * C);
        };
        const float * r0 = get_row(6 * dilation);
        const float * r1 = get_row(5 * dilation);
        const float * r2 = get_row(4 * dilation);
        const float * r3 = get_row(3 * dilation);
        const float * r4 = get_row(2 * dilation);
        const float * r5 = get_row(1 * dilation);
        const float * r6 = src + static_cast<size_t>(t) * C;

        for (int32_t c = c0; c < c1; ++c) {
            dy[c] = bias[c]
                  + r0[c] * w0[c] + r1[c] * w1[c] + r2[c] * w2[c]
                  + r3[c] * w3[c] + r4[c] * w4[c] + r5[c] * w5[c]
                  + r6[c] * w6[c];
        }
    }

    // Update persistent causal state for channel range [c0, c1)
    if (T >= L) {
        for (int32_t s = 0; s < L; ++s) {
            const float * sx = src + static_cast<size_t>(T - L + s) * C;
            float * ds = state + static_cast<size_t>(s) * C;
            std::memcpy(ds + c0, sx + c0, static_cast<size_t>(c1 - c0) * sizeof(float));
        }
    } else {
        for (int32_t s = 0; s < L - T; ++s) {
            const float * ss = state + static_cast<size_t>(s + T) * C;
            float * ds = state + static_cast<size_t>(s) * C;
            std::memmove(ds + c0, ss + c0, static_cast<size_t>(c1 - c0) * sizeof(float));
        }
        for (int32_t s = 0; s < T; ++s) {
            const float * sx = src + static_cast<size_t>(s) * C;
            float * ds = state + static_cast<size_t>(L - T + s) * C;
            std::memcpy(ds + c0, sx + c0, static_cast<size_t>(c1 - c0) * sizeof(float));
        }
    }
}

void final_conv_tanh_scalar(
    float * dst, const float * src, const float * state,
    const float * w, float bias, int32_t C, int32_t t0, int32_t t1) {
    for (int32_t t = t0; t < t1; ++t) {
        float acc = bias;
        for (int32_t ki = 0; ki < 7; ++ki) {
            const int32_t pos = 6 + t - (6 - ki);
            const float * row = (pos < 6)
                ? (state + static_cast<size_t>(pos) * C)
                : (src + static_cast<size_t>(pos - 6) * C);
            const float * wk = w + static_cast<size_t>(ki) * C;
            for (int32_t c = 0; c < C; ++c) {
                acc += row[c] * wk[c];
            }
        }
        dst[t] = std::tanh(acc);
    }
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))

__attribute__((target("avx2,fma")))
void snake_ct_avx2(
    float * dst, const float * src,
    const float * alpha, const float * inv_alpha,
    const float * sr_scale, const float * sr_bias,
    int32_t C, int32_t /*T*/, int32_t t0, int32_t t1) {
    const __m256 vinvpi = _mm256_set1_ps(kInvPi);
    const __m256 vnp1   = _mm256_set1_ps(-kPi1);
    const __m256 vnp2   = _mm256_set1_ps(-kPi2);
    const __m256 vnp3   = _mm256_set1_ps(-kPi3);
    const __m256 vc3    = _mm256_set1_ps(kSinC3);
    const __m256 vc5    = _mm256_set1_ps(kSinC5);
    const __m256 vc7    = _mm256_set1_ps(kSinC7);
    const __m256 vc9    = _mm256_set1_ps(kSinC9);
    const __m256 vc11   = _mm256_set1_ps(kSinC11);
    const __m256 vmax_z = _mm256_set1_ps(1048576.0f);
    const __m256 vsign  = _mm256_set1_ps(-0.0f);
    const bool has_sr = (sr_scale != nullptr && sr_bias != nullptr);

    for (int32_t t = t0; t < t1; ++t) {
        const float * sx = src + static_cast<size_t>(t) * C;
        float * dx = dst + static_cast<size_t>(t) * C;
        int32_t c = 0;
        for (; c + 7 < C; c += 8) {
            __m256 vx = _mm256_loadu_ps(sx + c);
            if (has_sr) {
                vx = _mm256_fmadd_ps(vx, _mm256_loadu_ps(sr_scale + c), _mm256_loadu_ps(sr_bias + c));
            }
            const __m256 va = _mm256_loadu_ps(alpha + c);
            const __m256 vinv = _mm256_loadu_ps(inv_alpha + c);
            const __m256 vz = _mm256_mul_ps(vx, va);
            const __m256 vabs = _mm256_andnot_ps(vsign, vz);
            if (_mm256_movemask_ps(_mm256_cmp_ps(vabs, vmax_z, _CMP_LT_OQ)) != 0xFF) {
                for (int k = 0; k < 8; ++k) {
                    const float x = has_sr ? (sx[c + k] * sr_scale[c + k] + sr_bias[c + k]) : sx[c + k];
                    const float s = std::sin(x * alpha[c + k]);
                    dx[c + k] = x + inv_alpha[c + k] * (s * s);
                }
                continue;
            }
            const __m256 vk = _mm256_round_ps(
                _mm256_mul_ps(vz, vinvpi), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            __m256 vr = _mm256_fmadd_ps(vk, vnp1, vz);
            vr = _mm256_fmadd_ps(vk, vnp2, vr);
            vr = _mm256_fmadd_ps(vk, vnp3, vr);
            const __m256 vr2 = _mm256_mul_ps(vr, vr);
            __m256 vp = _mm256_fmadd_ps(vr2, vc11, vc9);
            vp = _mm256_fmadd_ps(vr2, vp, vc7);
            vp = _mm256_fmadd_ps(vr2, vp, vc5);
            vp = _mm256_fmadd_ps(vr2, vp, vc3);
            const __m256 vs = _mm256_fmadd_ps(_mm256_mul_ps(vr, vr2), vp, vr);
            const __m256 vs2 = _mm256_mul_ps(vs, vs);
            _mm256_storeu_ps(dx + c, _mm256_fmadd_ps(vs2, vinv, vx));
        }
        for (; c < C; ++c) {
            const float x = has_sr ? (sx[c] * sr_scale[c] + sr_bias[c]) : sx[c];
            const float s = std::sin(x * alpha[c]);
            dx[c] = x + inv_alpha[c] * (s * s);
        }
    }
}

__attribute__((target("avx512f,fma")))
void snake_ct_avx512(
    float * dst, const float * src,
    const float * alpha, const float * inv_alpha,
    const float * sr_scale, const float * sr_bias,
    int32_t C, int32_t /*T*/, int32_t t0, int32_t t1) {
    const __m512 vinvpi = _mm512_set1_ps(kInvPi);
    const __m512 vnp1   = _mm512_set1_ps(-kPi1);
    const __m512 vnp2   = _mm512_set1_ps(-kPi2);
    const __m512 vnp3   = _mm512_set1_ps(-kPi3);
    const __m512 vc3    = _mm512_set1_ps(kSinC3);
    const __m512 vc5    = _mm512_set1_ps(kSinC5);
    const __m512 vc7    = _mm512_set1_ps(kSinC7);
    const __m512 vc9    = _mm512_set1_ps(kSinC9);
    const __m512 vc11   = _mm512_set1_ps(kSinC11);
    const __m512 vmax_z = _mm512_set1_ps(1048576.0f);
    const bool has_sr = (sr_scale != nullptr && sr_bias != nullptr);

    for (int32_t t = t0; t < t1; ++t) {
        const float * sx = src + static_cast<size_t>(t) * C;
        float * dx = dst + static_cast<size_t>(t) * C;
        int32_t c = 0;
        for (; c + 15 < C; c += 16) {
            __m512 vx = _mm512_loadu_ps(sx + c);
            if (has_sr) {
                vx = _mm512_fmadd_ps(vx, _mm512_loadu_ps(sr_scale + c), _mm512_loadu_ps(sr_bias + c));
            }
            const __m512 va = _mm512_loadu_ps(alpha + c);
            const __m512 vinv = _mm512_loadu_ps(inv_alpha + c);
            const __m512 vz = _mm512_mul_ps(vx, va);
            if (_mm512_cmp_ps_mask(_mm512_abs_ps(vz), vmax_z, _CMP_LT_OQ) != 0xFFFF) {
                for (int k = 0; k < 16; ++k) {
                    const float x = has_sr ? (sx[c + k] * sr_scale[c + k] + sr_bias[c + k]) : sx[c + k];
                    const float s = std::sin(x * alpha[c + k]);
                    dx[c + k] = x + inv_alpha[c + k] * (s * s);
                }
                continue;
            }
            const __m512 vk = _mm512_roundscale_ps(
                _mm512_mul_ps(vz, vinvpi), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            __m512 vr = _mm512_fmadd_ps(vk, vnp1, vz);
            vr = _mm512_fmadd_ps(vk, vnp2, vr);
            vr = _mm512_fmadd_ps(vk, vnp3, vr);
            const __m512 vr2 = _mm512_mul_ps(vr, vr);
            __m512 vp = _mm512_fmadd_ps(vr2, vc11, vc9);
            vp = _mm512_fmadd_ps(vr2, vp, vc7);
            vp = _mm512_fmadd_ps(vr2, vp, vc5);
            vp = _mm512_fmadd_ps(vr2, vp, vc3);
            const __m512 vs = _mm512_fmadd_ps(_mm512_mul_ps(vr, vr2), vp, vr);
            const __m512 vs2 = _mm512_mul_ps(vs, vs);
            _mm512_storeu_ps(dx + c, _mm512_fmadd_ps(vs2, vinv, vx));
        }
        for (; c < C; ++c) {
            const float x = has_sr ? (sx[c] * sr_scale[c] + sr_bias[c]) : sx[c];
            const float s = std::sin(x * alpha[c]);
            dx[c] = x + inv_alpha[c] * (s * s);
        }
    }
}

__attribute__((target("avx2,fma")))
void dw_conv_ct_avx2(
    float * dst, const float * src,
    const float * w, const float * bias,
    float * state, int32_t C, int32_t T, int32_t dilation,
    int32_t c0, int32_t c1) {
    const int32_t L = 6 * dilation;
    const float * w0 = w + 0 * C;
    const float * w1 = w + 1 * C;
    const float * w2 = w + 2 * C;
    const float * w3 = w + 3 * C;
    const float * w4 = w + 4 * C;
    const float * w5 = w + 5 * C;
    const float * w6 = w + 6 * C;

    for (int32_t t = 0; t < T; ++t) {
        float * dy = dst + static_cast<size_t>(t) * C;
        auto get_row = [&](int32_t offset_from_t) -> const float * {
            const int32_t pos = L + t - offset_from_t;
            return (pos < L)
                ? (state + static_cast<size_t>(pos) * C)
                : (src + static_cast<size_t>(pos - L) * C);
        };
        const float * r0 = get_row(6 * dilation);
        const float * r1 = get_row(5 * dilation);
        const float * r2 = get_row(4 * dilation);
        const float * r3 = get_row(3 * dilation);
        const float * r4 = get_row(2 * dilation);
        const float * r5 = get_row(1 * dilation);
        const float * r6 = src + static_cast<size_t>(t) * C;

        int32_t c = c0;
        for (; c + 7 < c1; c += 8) {
            __m256 acc = _mm256_loadu_ps(bias + c);
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(r0 + c), _mm256_loadu_ps(w0 + c), acc);
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(r1 + c), _mm256_loadu_ps(w1 + c), acc);
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(r2 + c), _mm256_loadu_ps(w2 + c), acc);
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(r3 + c), _mm256_loadu_ps(w3 + c), acc);
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(r4 + c), _mm256_loadu_ps(w4 + c), acc);
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(r5 + c), _mm256_loadu_ps(w5 + c), acc);
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(r6 + c), _mm256_loadu_ps(w6 + c), acc);
            _mm256_storeu_ps(dy + c, acc);
        }
        for (; c < c1; ++c) {
            dy[c] = bias[c]
                  + r0[c] * w0[c] + r1[c] * w1[c] + r2[c] * w2[c]
                  + r3[c] * w3[c] + r4[c] * w4[c] + r5[c] * w5[c]
                  + r6[c] * w6[c];
        }
    }

    if (T >= L) {
        for (int32_t s = 0; s < L; ++s) {
            const float * sx = src + static_cast<size_t>(T - L + s) * C;
            float * ds = state + static_cast<size_t>(s) * C;
            std::memcpy(ds + c0, sx + c0, static_cast<size_t>(c1 - c0) * sizeof(float));
        }
    } else {
        for (int32_t s = 0; s < L - T; ++s) {
            const float * ss = state + static_cast<size_t>(s + T) * C;
            float * ds = state + static_cast<size_t>(s) * C;
            std::memmove(ds + c0, ss + c0, static_cast<size_t>(c1 - c0) * sizeof(float));
        }
        for (int32_t s = 0; s < T; ++s) {
            const float * sx = src + static_cast<size_t>(s) * C;
            float * ds = state + static_cast<size_t>(L - T + s) * C;
            std::memcpy(ds + c0, sx + c0, static_cast<size_t>(c1 - c0) * sizeof(float));
        }
    }
}

__attribute__((target("avx512f,fma")))
void dw_conv_ct_avx512(
    float * dst, const float * src,
    const float * w, const float * bias,
    float * state, int32_t C, int32_t T, int32_t dilation,
    int32_t c0, int32_t c1) {
    const int32_t L = 6 * dilation;
    const float * w0 = w + 0 * C;
    const float * w1 = w + 1 * C;
    const float * w2 = w + 2 * C;
    const float * w3 = w + 3 * C;
    const float * w4 = w + 4 * C;
    const float * w5 = w + 5 * C;
    const float * w6 = w + 6 * C;

    for (int32_t t = 0; t < T; ++t) {
        float * dy = dst + static_cast<size_t>(t) * C;
        auto get_row = [&](int32_t offset_from_t) -> const float * {
            const int32_t pos = L + t - offset_from_t;
            return (pos < L)
                ? (state + static_cast<size_t>(pos) * C)
                : (src + static_cast<size_t>(pos - L) * C);
        };
        const float * r0 = get_row(6 * dilation);
        const float * r1 = get_row(5 * dilation);
        const float * r2 = get_row(4 * dilation);
        const float * r3 = get_row(3 * dilation);
        const float * r4 = get_row(2 * dilation);
        const float * r5 = get_row(1 * dilation);
        const float * r6 = src + static_cast<size_t>(t) * C;

        int32_t c = c0;
        for (; c + 15 < c1; c += 16) {
            __m512 acc = _mm512_loadu_ps(bias + c);
            acc = _mm512_fmadd_ps(_mm512_loadu_ps(r0 + c), _mm512_loadu_ps(w0 + c), acc);
            acc = _mm512_fmadd_ps(_mm512_loadu_ps(r1 + c), _mm512_loadu_ps(w1 + c), acc);
            acc = _mm512_fmadd_ps(_mm512_loadu_ps(r2 + c), _mm512_loadu_ps(w2 + c), acc);
            acc = _mm512_fmadd_ps(_mm512_loadu_ps(r3 + c), _mm512_loadu_ps(w3 + c), acc);
            acc = _mm512_fmadd_ps(_mm512_loadu_ps(r4 + c), _mm512_loadu_ps(w4 + c), acc);
            acc = _mm512_fmadd_ps(_mm512_loadu_ps(r5 + c), _mm512_loadu_ps(w5 + c), acc);
            acc = _mm512_fmadd_ps(_mm512_loadu_ps(r6 + c), _mm512_loadu_ps(w6 + c), acc);
            _mm512_storeu_ps(dy + c, acc);
        }
        for (; c < c1; ++c) {
            dy[c] = bias[c]
                  + r0[c] * w0[c] + r1[c] * w1[c] + r2[c] * w2[c]
                  + r3[c] * w3[c] + r4[c] * w4[c] + r5[c] * w5[c]
                  + r6[c] * w6[c];
        }
    }

    if (T >= L) {
        for (int32_t s = 0; s < L; ++s) {
            const float * sx = src + static_cast<size_t>(T - L + s) * C;
            float * ds = state + static_cast<size_t>(s) * C;
            std::memcpy(ds + c0, sx + c0, static_cast<size_t>(c1 - c0) * sizeof(float));
        }
    } else {
        for (int32_t s = 0; s < L - T; ++s) {
            const float * ss = state + static_cast<size_t>(s + T) * C;
            float * ds = state + static_cast<size_t>(s) * C;
            std::memmove(ds + c0, ss + c0, static_cast<size_t>(c1 - c0) * sizeof(float));
        }
        for (int32_t s = 0; s < T; ++s) {
            const float * sx = src + static_cast<size_t>(s) * C;
            float * ds = state + static_cast<size_t>(L - T + s) * C;
            std::memcpy(ds + c0, sx + c0, static_cast<size_t>(c1 - c0) * sizeof(float));
        }
    }
}

__attribute__((target("avx2,fma")))
void final_conv_tanh_avx2(
    float * dst, const float * src, const float * state,
    const float * w, float bias, int32_t C, int32_t t0, int32_t t1) {
    if (C != 32) {
        final_conv_tanh_scalar(dst, src, state, w, bias, C, t0, t1);
        return;
    }
    for (int32_t t = t0; t < t1; ++t) {
        __m256 a0 = _mm256_setzero_ps();
        __m256 a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps();
        __m256 a3 = _mm256_setzero_ps();
        for (int32_t ki = 0; ki < 7; ++ki) {
            const int32_t pos = t + ki; // 6 + t - (6 - ki)
            const float * r = (pos < 6) ? (state + static_cast<size_t>(pos) * 32) : (src + static_cast<size_t>(pos - 6) * 32);
            const float * wk = w + static_cast<size_t>(ki) * 32;
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(r +  0), _mm256_loadu_ps(wk +  0), a0);
            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(r +  8), _mm256_loadu_ps(wk +  8), a1);
            a2 = _mm256_fmadd_ps(_mm256_loadu_ps(r + 16), _mm256_loadu_ps(wk + 16), a2);
            a3 = _mm256_fmadd_ps(_mm256_loadu_ps(r + 24), _mm256_loadu_ps(wk + 24), a3);
        }
        a0 = _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3));
        __m128 lo = _mm256_castps256_ps128(a0);
        __m128 hi = _mm256_extractf128_ps(a0, 1);
        __m128 s4 = _mm_add_ps(lo, hi);
        __m128 sh = _mm_movehdup_ps(s4);
        __m128 s2 = _mm_add_ps(s4, sh);
        sh = _mm_movehl_ps(sh, s2);
        const float sum = bias + _mm_cvtss_f32(_mm_add_ss(s2, sh));
        dst[t] = std::tanh(sum);
    }
}

#endif

snake_ct_fn_t select_snake_fn() {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    const int tier = voicecli_get_active_simd_tier();
    if (tier >= 4) return &snake_ct_avx512;
    if (tier >= 2) return &snake_ct_avx2;
#endif
    return &snake_ct_scalar;
}

dw_conv_ct_fn_t select_dw_conv_fn() {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    const int tier = voicecli_get_active_simd_tier();
    if (tier >= 4) return &dw_conv_ct_avx512;
    if (tier >= 2) return &dw_conv_ct_avx2;
#endif
    return &dw_conv_ct_scalar;
}

final_conv_tanh_fn_t select_final_conv_fn() {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    const int tier = voicecli_get_active_simd_tier();
    if (tier >= 2) return &final_conv_tanh_avx2;
#endif
    return &final_conv_tanh_scalar;
}

// -----------------------------------------------------------------------------
// Custom GGML Op UserData & Callbacks
// -----------------------------------------------------------------------------

struct SnakeOpData {
    const float * alpha = nullptr;
    const float * inv_alpha = nullptr;
    const float * sr_scale = nullptr;
    const float * sr_bias = nullptr;
};

struct DwConvOpData {
    const float * w_kxC = nullptr;
    const float * bias = nullptr;
    float * state_LxC = nullptr;
    int32_t dilation = 1;
};

struct TransposeAddOpData {
    const float * bias = nullptr;
    float * state_stridexC = nullptr;
    int32_t stride = 1;
};

struct FinalConvOpData {
    const float * w_7xC = nullptr;
    float bias = 0.0f;
    float * state_6xC = nullptr;
    int32_t C = 32;
};

struct TileProgressOpData {
    voxcpm2_phase_progress_callback cb = nullptr;
    void * user_data = nullptr;
    int32_t base_frames = 0;
    int32_t valid_frames = 0;
    int32_t total_frames = 0;
};

void ggml_snake_ct_op(
    struct ggml_tensor * dst,
    const struct ggml_tensor * a,
    int ith,
    int nth,
    void * userdata) {
    const auto * d = static_cast<const SnakeOpData *>(userdata);
    const int32_t C = static_cast<int32_t>(a->ne[0]);
    const int32_t T = static_cast<int32_t>(a->ne[1]);
    const int32_t t0 = (ith * T) / nth;
    const int32_t t1 = ((ith + 1) * T) / nth;
    if (t0 >= t1) return;
    static const snake_ct_fn_t fn = select_snake_fn();
    fn(static_cast<float *>(dst->data),
       static_cast<const float *>(a->data),
       d->alpha, d->inv_alpha, d->sr_scale, d->sr_bias,
       C, T, t0, t1);
}

void ggml_dw_conv_ct_op(
    struct ggml_tensor * dst,
    int ith,
    int nth,
    void * userdata) {
    const auto * d = static_cast<const DwConvOpData *>(userdata);
    const struct ggml_tensor * a = dst->src[0];
    const int32_t C = static_cast<int32_t>(a->ne[0]);
    const int32_t T = static_cast<int32_t>(a->ne[1]);
    if (C <= 0 || T <= 0 || nth <= 0) return;
    const int32_t n_chunks = (C + 15) / 16;
    const int32_t c0 = std::min<int32_t>(C, ((ith * n_chunks) / nth) * 16);
    const int32_t c1 = (ith + 1 == nth) ? C : std::min<int32_t>(C, (((ith + 1) * n_chunks) / nth) * 16);
    if (c0 >= c1) return;
    static const dw_conv_ct_fn_t fn = select_dw_conv_fn();
    fn(static_cast<float *>(dst->data),
       static_cast<const float *>(a->data),
       d->w_kxC, d->bias, d->state_LxC,
       C, T, d->dilation, c0, c1);
}

void ggml_transpose_overlap_add_ct_op(
    struct ggml_tensor * dst,
    int ith,
    int nth,
    void * userdata) {
    const auto * d = static_cast<const TransposeAddOpData *>(userdata);
    const struct ggml_tensor * ycol = dst->src[0]; // [2 * stride * out_ch, T_in]
    const int32_t out_ch = static_cast<int32_t>(dst->ne[0]);
    const int32_t T_out = static_cast<int32_t>(dst->ne[1]);
    const int32_t stride = d->stride;
    if (out_ch <= 0 || T_out <= 0 || stride <= 0 || nth <= 0) return;
    const int32_t T_in = T_out / stride;
    if (T_in <= 0) return;
    const int32_t col_stride = 2 * stride * out_ch;

    const int32_t n_chunks = (out_ch + 15) / 16;
    const int32_t oc0 = std::min<int32_t>(out_ch, ((ith * n_chunks) / nth) * 16);
    const int32_t oc1 = (ith + 1 == nth) ? out_ch : std::min<int32_t>(out_ch, (((ith + 1) * n_chunks) / nth) * 16);
    if (oc0 >= oc1) return;

    const float * ydata = static_cast<const float *>(ycol->data);
    float * out = static_cast<float *>(dst->data);
    const float * bias = d->bias;
    float * state = d->state_stridexC;

    // t = 0: add causal overlap state from previous tile
    for (int32_t r = 0; r < stride; ++r) {
        const float * cur_row = ydata + static_cast<size_t>(r) * out_ch;
        const float * st_row = state + static_cast<size_t>(r) * out_ch;
        float * dst_row = out + static_cast<size_t>(r) * out_ch;
        for (int32_t oc = oc0; oc < oc1; ++oc) {
            dst_row[oc] = cur_row[oc] + st_row[oc] + bias[oc];
        }
    }

    // t = 1..T_in - 1: add previous frame's second half [stride + r]
    for (int32_t t = 1; t < T_in; ++t) {
        const float * y_cur = ydata + static_cast<size_t>(t) * col_stride;
        const float * y_prev = ydata + static_cast<size_t>(t - 1) * col_stride + static_cast<size_t>(stride) * out_ch;
        float * dst_base = out + static_cast<size_t>(t) * stride * out_ch;
        for (int32_t r = 0; r < stride; ++r) {
            const float * cr = y_cur + static_cast<size_t>(r) * out_ch;
            const float * pr = y_prev + static_cast<size_t>(r) * out_ch;
            float * dr = dst_base + static_cast<size_t>(r) * out_ch;
            for (int32_t oc = oc0; oc < oc1; ++oc) {
                dr[oc] = cr[oc] + pr[oc] + bias[oc];
            }
        }
    }

    // Save tail of last frame [T_in - 1] into persistent state
    const float * y_last_tail =
        ydata + static_cast<size_t>(T_in - 1) * col_stride + static_cast<size_t>(stride) * out_ch;
    for (int32_t r = 0; r < stride; ++r) {
        std::memcpy(
            state + static_cast<size_t>(r) * out_ch + oc0,
            y_last_tail + static_cast<size_t>(r) * out_ch + oc0,
            static_cast<size_t>(oc1 - oc0) * sizeof(float));
    }
}

void ggml_final_conv_tanh_op(
    struct ggml_tensor * dst,
    int ith,
    int nth,
    void * userdata) {
    const auto * d = static_cast<const FinalConvOpData *>(userdata);
    const struct ggml_tensor * h = dst->src[0];
    const int32_t C = static_cast<int32_t>(h->ne[0]);
    const int32_t T = static_cast<int32_t>(h->ne[1]);
    const int32_t t0 = (ith * T) / nth;
    const int32_t t1 = ((ith + 1) * T) / nth;
    if (t0 >= t1) return;
    static const final_conv_tanh_fn_t fn = select_final_conv_fn();
    fn(static_cast<float *>(dst->data),
       static_cast<const float *>(h->data),
       d->state_6xC, d->w_7xC, d->bias, C, t0, t1);
}

void ggml_final_state_update_op(
    struct ggml_tensor * dst,
    int ith,
    int nth,
    void * userdata) {
    (void) nth;
    if (ith != 0) return;
    auto * d = static_cast<FinalConvOpData *>(userdata);
    const struct ggml_tensor * audio = dst->src[0];
    const struct ggml_tensor * h = dst->src[1];
    const int32_t C = d->C;
    const int32_t T = static_cast<int32_t>(h->ne[1]);
    if (T <= 0 || C <= 0) return;
    const float * src = static_cast<const float *>(h->data);
    float * st = d->state_6xC;
    // Copy audio directly as pass-through output so graph output depends on state update
    if (dst->data != audio->data) {
        std::memcpy(dst->data, audio->data, static_cast<size_t>(T) * sizeof(float));
    }
    if (T >= 6) {
        std::memcpy(st, src + static_cast<size_t>(T - 6) * C, static_cast<size_t>(6) * C * sizeof(float));
    } else {
        std::memmove(st, st + static_cast<size_t>(T) * C, static_cast<size_t>(6 - T) * C * sizeof(float));
        std::memcpy(st + static_cast<size_t>(6 - T) * C, src, static_cast<size_t>(T) * C * sizeof(float));
    }
}

} // namespace

struct AudioVAEV2Engine::State {
    // Persistent causal state buffers across tiles / streaming patches
    std::vector<float> dec_first_dw_state;
    struct BlockState {
        std::vector<float> upsample_state;
        std::vector<float> res_dw_state[3];
    };
    std::vector<BlockState> dec_block_states;
    std::vector<float> dec_final_state;

    struct CachedDecoderGraph {
        int32_t tile_frames = 0;
        struct ggml_context * ctx = nullptr;
        struct ggml_cgraph * gf = nullptr;
        ggml_gallocr_t galloc = nullptr;
        std::vector<uint8_t> meta;

        struct ggml_tensor * inp_latents = nullptr;
        struct ggml_tensor * out_audio = nullptr;

        // Persistent op userdata owned for graph lifetime
        std::vector<SnakeOpData> snake_ops;
        std::vector<DwConvOpData> dw_ops;
        std::vector<TransposeAddOpData> tconv_ops;
        FinalConvOpData final_op;

        // Constant bias views allocated in backend ctx
        struct ggml_context * bias_ctx = nullptr;
        ggml_backend_buffer_t bias_buf = nullptr;
        struct ggml_tensor * first_pw_bias = nullptr;
        std::vector<struct ggml_tensor *> res_pw_biases;

        void free_all() {
            if (galloc) { ggml_gallocr_free(galloc); galloc = nullptr; }
            if (ctx) { ggml_free(ctx); ctx = nullptr; }
            if (bias_buf) { ggml_backend_buffer_free(bias_buf); bias_buf = nullptr; }
            if (bias_ctx) { ggml_free(bias_ctx); bias_ctx = nullptr; }
            gf = nullptr;
            inp_latents = nullptr;
            out_audio = nullptr;
            snake_ops.clear();
            dw_ops.clear();
            tconv_ops.clear();
            res_pw_biases.clear();
            tile_frames = 0;
        }
    };

    CachedDecoderGraph offline_graph;
    CachedDecoderGraph stream_graph;

    // Encoder GEMM allocator
    ggml_gallocr_t enc_galloc = nullptr;
    ggml_backend_t backend = nullptr;

    void allocate_state_buffers(const AudioVAEWeights & w) {
        dec_first_dw_state.assign(static_cast<size_t>(6) * w.dec_first_dw.in_ch, 0.0f);
        dec_block_states.resize(w.dec_blocks.size());
        const int32_t dilations[3] = {1, 3, 9};
        for (size_t bi = 0; bi < w.dec_blocks.size(); ++bi) {
            const auto & blk = w.dec_blocks[bi];
            dec_block_states[bi].upsample_state.assign(
                static_cast<size_t>(blk.stride) * blk.output_ch, 0.0f);
            for (int r = 0; r < 3; ++r) {
                const int32_t L = 6 * dilations[r];
                dec_block_states[bi].res_dw_state[r].assign(
                    static_cast<size_t>(L) * blk.output_ch, 0.0f);
            }
        }
        dec_final_state.assign(static_cast<size_t>(6) * w.dec_final_conv.in_ch, 0.0f);
    }

    void zero_state_buffers() {
        std::fill(dec_first_dw_state.begin(), dec_first_dw_state.end(), 0.0f);
        for (auto & bs : dec_block_states) {
            std::fill(bs.upsample_state.begin(), bs.upsample_state.end(), 0.0f);
            for (int r = 0; r < 3; ++r) {
                std::fill(bs.res_dw_state[r].begin(), bs.res_dw_state[r].end(), 0.0f);
            }
        }
        std::fill(dec_final_state.begin(), dec_final_state.end(), 0.0f);
    }

    bool ensure_decoder_graph(
        CachedDecoderGraph & cg,
        int32_t tile_frames,
        const AudioVAEWeights & w,
        std::string & err) {
        if (cg.gf && cg.tile_frames == tile_frames) {
            return true;
        }
        cg.free_all();
        cg.tile_frames = tile_frames;

        const size_t n_blocks = w.dec_blocks.size();
        // Pre-reserve op userdata vectors so pointers stay valid across push_back!
        cg.snake_ops.reserve(1 + n_blocks * 7 + 1);
        cg.dw_ops.reserve(1 + n_blocks * 3);
        cg.tconv_ops.reserve(n_blocks);

        // Allocate constant 1D bias tensors for pointwise Conv1d layers
        const size_t n_biases = 1 + n_blocks * 3;
        struct ggml_init_params bp = { (n_biases + 2) * ggml_tensor_overhead(), nullptr, true };
        cg.bias_ctx = ggml_init(bp);
        cg.first_pw_bias = ggml_new_tensor_1d(cg.bias_ctx, GGML_TYPE_F32, w.dec_first_pw.out_ch);
        cg.res_pw_biases.reserve(n_blocks * 3);
        for (size_t bi = 0; bi < n_blocks; ++bi) {
            for (int r = 0; r < 3; ++r) {
                cg.res_pw_biases.push_back(
                    ggml_new_tensor_1d(cg.bias_ctx, GGML_TYPE_F32, w.dec_blocks[bi].res_units[r].conv2.out_ch));
            }
        }
        cg.bias_buf = ggml_backend_alloc_ctx_tensors(cg.bias_ctx, backend);
        if (!cg.bias_buf) {
            err = "Failed to allocate AudioVAE decoder bias buffer";
            cg.free_all();
            return false;
        }
        ggml_backend_tensor_set(
            cg.first_pw_bias, w.dec_first_pw.host_bias.data(), 0,
            w.dec_first_pw.host_bias.size() * sizeof(float));
        size_t b_idx = 0;
        for (size_t bi = 0; bi < n_blocks; ++bi) {
            for (int r = 0; r < 3; ++r) {
                const auto & hb = w.dec_blocks[bi].res_units[r].conv2.host_bias;
                ggml_backend_tensor_set(
                    cg.res_pw_biases[b_idx++], hb.data(), 0, hb.size() * sizeof(float));
            }
        }

        constexpr int32_t kMaxVaeNodes = 512;
        cg.meta.resize(
            static_cast<size_t>(kMaxVaeNodes + 64) * ggml_tensor_overhead() +
            ggml_graph_overhead_custom(kMaxVaeNodes, false));
        struct ggml_init_params gp = { cg.meta.size(), cg.meta.data(), true };
        cg.ctx = ggml_init(gp);
        cg.gf = ggml_new_graph_custom(cg.ctx, kMaxVaeNodes, false);
        struct ggml_context * ctx0 = cg.ctx;
        struct ggml_cgraph * gf = cg.gf;

        cg.inp_latents = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, w.dec_first_dw.in_ch, tile_frames);
        ggml_set_name(cg.inp_latents, "vae_latents");
        ggml_set_input(cg.inp_latents);

        // 0. Depthwise CausalConv1d(64 -> 64, k=7)
        cg.dw_ops.push_back(DwConvOpData{
            w.dec_first_dw.host_dw_weight.data(),
            w.dec_first_dw.host_bias.data(),
            dec_first_dw_state.data(),
            1,
        });
        struct ggml_tensor * dw0_args[1] = { cg.inp_latents };
        struct ggml_tensor * cur = ggml_custom_4d(
            ctx0, GGML_TYPE_F32, w.dec_first_dw.out_ch, tile_frames, 1, 1,
            dw0_args, 1, ggml_dw_conv_ct_op, GGML_N_TASKS_MAX, &cg.dw_ops.back());

        // 1. Pointwise Conv1d(64 -> 2048, k=1)
        cur = ggml_mul_mat(ctx0, w.dec_first_pw.w_gemm, cur);
        cur = ggml_add(ctx0, cur, cg.first_pw_bias);

        int32_t cur_T = tile_frames;
        b_idx = 0;

        // 2..7. CausalDecoderBlocks
        for (size_t bi = 0; bi < n_blocks; ++bi) {
            const auto & blk = w.dec_blocks[bi];

            // Fused SR-cond + Snake1d
            cg.snake_ops.push_back(SnakeOpData{
                blk.snake_alpha.data(),
                blk.snake_inv_alpha.data(),
                blk.sr_scale.empty() ? nullptr : blk.sr_scale.data(),
                blk.sr_bias.empty() ? nullptr : blk.sr_bias.data(),
            });
            cur = ggml_map_custom1(
                ctx0, cur, ggml_snake_ct_op, GGML_N_TASKS_MAX, &cg.snake_ops.back());

            // CausalTransposeConv1d via GEMM + causal overlap-add
            struct ggml_tensor * y_col = ggml_mul_mat(ctx0, blk.upsample.w_gemm, cur);
            cur_T *= blk.stride;
            cg.tconv_ops.push_back(TransposeAddOpData{
                blk.upsample.host_bias.data(),
                dec_block_states[bi].upsample_state.data(),
                blk.stride,
            });
            struct ggml_tensor * tc_args[1] = { y_col };
            cur = ggml_custom_4d(
                ctx0, GGML_TYPE_F32, blk.output_ch, cur_T, 1, 1,
                tc_args, 1, ggml_transpose_overlap_add_ct_op, GGML_N_TASKS_MAX,
                &cg.tconv_ops.back());

            // 3 CausalResidualUnits (dilations 1, 3, 9)
            for (int r = 0; r < 3; ++r) {
                const auto & ru = blk.res_units[static_cast<size_t>(r)];
                struct ggml_tensor * res = cur;

                cg.snake_ops.push_back(SnakeOpData{
                    ru.alpha1.data(), ru.inv_alpha1.data(), nullptr, nullptr });
                struct ggml_tensor * h = ggml_map_custom1(
                    ctx0, res, ggml_snake_ct_op, GGML_N_TASKS_MAX, &cg.snake_ops.back());

                cg.dw_ops.push_back(DwConvOpData{
                    ru.conv1.host_dw_weight.data(),
                    ru.conv1.host_bias.data(),
                    dec_block_states[bi].res_dw_state[r].data(),
                    ru.conv1.dilation,
                });
                struct ggml_tensor * r_dw_args[1] = { h };
                h = ggml_custom_4d(
                    ctx0, GGML_TYPE_F32, blk.output_ch, cur_T, 1, 1,
                    r_dw_args, 1, ggml_dw_conv_ct_op, GGML_N_TASKS_MAX, &cg.dw_ops.back());

                cg.snake_ops.push_back(SnakeOpData{
                    ru.alpha2.data(), ru.inv_alpha2.data(), nullptr, nullptr });
                h = ggml_map_custom1(
                    ctx0, h, ggml_snake_ct_op, GGML_N_TASKS_MAX, &cg.snake_ops.back());

                h = ggml_mul_mat(ctx0, ru.conv2.w_gemm, h);
                h = ggml_add(ctx0, h, cg.res_pw_biases[b_idx++]);
                cur = ggml_add(ctx0, res, h);
            }
        }

        // 8. Final Snake1d(32)
        cg.snake_ops.push_back(SnakeOpData{
            w.dec_final_alpha.data(), w.dec_final_inv_alpha.data(), nullptr, nullptr });
        cur = ggml_map_custom1(
            ctx0, cur, ggml_snake_ct_op, GGML_N_TASKS_MAX, &cg.snake_ops.back());

        // 9. Final CausalConv1d(32 -> 1, k=7) + Tanh + 1-task causal state shift
        cg.final_op = FinalConvOpData{
            w.dec_final_conv.host_dw_weight.data(),
            w.dec_final_conv.host_bias.empty() ? 0.0f : w.dec_final_conv.host_bias[0],
            dec_final_state.data(),
            w.dec_final_conv.in_ch,
        };
        struct ggml_tensor * fin_args[1] = { cur };
        struct ggml_tensor * audio_raw = ggml_custom_4d(
            ctx0, GGML_TYPE_F32, cur_T, 1, 1, 1,
            fin_args, 1, ggml_final_conv_tanh_op, GGML_N_TASKS_MAX, &cg.final_op);

        struct ggml_tensor * st_args[2] = { audio_raw, cur };
        cg.out_audio = ggml_custom_4d(
            ctx0, GGML_TYPE_F32, cur_T, 1, 1, 1,
            st_args, 2, ggml_final_state_update_op, 1, &cg.final_op);

        ggml_set_name(cg.out_audio, "vae_audio");
        ggml_set_output(cg.out_audio);
        ggml_build_forward_expand(gf, cg.out_audio);

        cg.galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        if (!cg.galloc || !ggml_gallocr_alloc_graph(cg.galloc, gf)) {
            err = "Failed to allocate AudioVAE V2 decoder graph";
            cg.free_all();
            return false;
        }
        return true;
    }
};

AudioVAEV2Engine::AudioVAEV2Engine() = default;

AudioVAEV2Engine::~AudioVAEV2Engine() {
    reset();
}

void AudioVAEV2Engine::reset() {
    if (state_) {
        state_->offline_graph.free_all();
        state_->stream_graph.free_all();
        if (state_->enc_galloc) {
            ggml_gallocr_free(state_->enc_galloc);
            state_->enc_galloc = nullptr;
        }
        state_.reset();
    }
    free_audiovae_weights(weights_);
}

bool AudioVAEV2Engine::init_weights_and_state(
    const VoxCPM2AudioVAEConfig & cfg,
    AudioVAEWeights && weights,
    ggml_backend_t backend,
    std::string & err) {
    reset();
    cfg_ = cfg;
    weights_ = std::move(weights);
    state_ = std::make_unique<State>();
    state_->backend = backend;
    state_->enc_galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    if (!state_->enc_galloc) {
        err = "Failed to initialize AudioVAE encoder allocator";
        reset();
        return false;
    }
    if (weights_.decoder_loaded) {
        state_->allocate_state_buffers(weights_);
    }
    return true;
}

void AudioVAEV2Engine::reset_stream_state() {
    if (state_ && weights_.decoder_loaded) {
        state_->zero_state_buffers();
    }
}

bool AudioVAEV2Engine::decode_patches(
    const float * patches,
    int32_t n_patches,
    ggml_backend_t backend,
    std::vector<float> & out_pcm_48k,
    voxcpm2_phase_progress_callback progress_cb,
    void * progress_user_data,
    std::string & err) {
    if (!state_ || !weights_.decoder_loaded) {
        err = "AudioVAE decoder not loaded";
        return false;
    }
    if (!patches || n_patches <= 0) {
        out_pcm_48k.clear();
        return true;
    }

    const int32_t latent_dim = cfg_.latent_dim;      // 64
    const int32_t patch_frames = 4;                  // 4 frames/patch
    const int32_t n_frames = n_patches * patch_frames;
    const int32_t samples_per_frame = cfg_.decode_chunk_size; // 1920

    state_->backend = backend;
    if (!state_->ensure_decoder_graph(state_->offline_graph, kOfflineTileFrames, weights_, err)) {
        return false;
    }
    state_->zero_state_buffers();

    out_pcm_48k.resize(static_cast<size_t>(n_frames) * samples_per_frame);
    std::vector<float> tile_in(static_cast<size_t>(kOfflineTileFrames) * latent_dim, 0.0f);
    std::vector<float> tile_out(static_cast<size_t>(kOfflineTileFrames) * samples_per_frame, 0.0f);

    if (progress_cb) {
        progress_cb(2 /*VOCODE*/, 0, n_frames, progress_user_data);
    }

    auto & cg = state_->offline_graph;
    for (int32_t f_off = 0; f_off < n_frames; f_off += kOfflineTileFrames) {
        const int32_t valid = std::min<int32_t>(kOfflineTileFrames, n_frames - f_off);
        std::memcpy(
            tile_in.data(),
            patches + static_cast<size_t>(f_off) * latent_dim,
            static_cast<size_t>(valid) * latent_dim * sizeof(float));
        if (valid < kOfflineTileFrames) {
            std::memset(
                tile_in.data() + static_cast<size_t>(valid) * latent_dim,
                0,
                static_cast<size_t>(kOfflineTileFrames - valid) * latent_dim * sizeof(float));
        }

        ggml_backend_tensor_set(cg.inp_latents, tile_in.data(), 0, tile_in.size() * sizeof(float));
        if (ggml_backend_graph_compute(backend, cg.gf) != GGML_STATUS_SUCCESS) {
            err = "Failed to compute AudioVAE decoder tile";
            return false;
        }
        const size_t valid_samples = static_cast<size_t>(valid) * samples_per_frame;
        ggml_backend_tensor_get(
            cg.out_audio,
            out_pcm_48k.data() + static_cast<size_t>(f_off) * samples_per_frame,
            0,
            valid_samples * sizeof(float));

        if (progress_cb) {
            progress_cb(2 /*VOCODE*/, f_off + valid, n_frames, progress_user_data);
        }
    }

    return true;
}

bool AudioVAEV2Engine::decode_single_patch(
    const float * patch_4x64,
    ggml_backend_t backend,
    std::vector<float> & out_pcm_7680,
    std::string & err) {
    if (!state_ || !weights_.decoder_loaded) {
        err = "AudioVAE decoder not loaded";
        return false;
    }
    state_->backend = backend;
    if (!state_->ensure_decoder_graph(state_->stream_graph, kStreamTileFrames, weights_, err)) {
        return false;
    }

    auto & cg = state_->stream_graph;
    const size_t in_bytes = static_cast<size_t>(kStreamTileFrames) * cfg_.latent_dim * sizeof(float);
    const int32_t out_samples = kStreamTileFrames * cfg_.decode_chunk_size; // 7680
    ggml_backend_tensor_set(cg.inp_latents, patch_4x64, 0, in_bytes);
    if (ggml_backend_graph_compute(backend, cg.gf) != GGML_STATUS_SUCCESS) {
        err = "Failed to compute streaming AudioVAE patch";
        return false;
    }
    out_pcm_7680.resize(static_cast<size_t>(out_samples));
    ggml_backend_tensor_get(cg.out_audio, out_pcm_7680.data(), 0, out_pcm_7680.size() * sizeof(float));
    return true;
}

namespace {

// Helper to run general CausalConv1d(in_ch, out_ch, k, stride, pad_left) via im2col + ggml_mul_mat
bool run_encoder_conv1d_gemm(
    const VAEFoldedConv & conv,
    const float * src_ct,
    int32_t T_in,
    ggml_backend_t backend,
    ggml_gallocr_t galloc,
    std::vector<float> & dst_ct,
    int32_t & T_out,
    std::string & err) {
    const int32_t pad_left = conv.pad_left;
    const int32_t k = conv.kernel;
    const int32_t stride = conv.stride;
    const int32_t in_ch = conv.in_ch;
    const int32_t out_ch = conv.out_ch;
    T_out = (T_in + pad_left - k) / stride + 1;
    if (T_out <= 0) {
        err = "AudioVAE encoder audio too short";
        return false;
    }

    // Build X_col [k * in_ch, T_out] (skip im2col when k == 1 && stride == 1 && pad_left == 0!)
    const bool is_1x1 = (k == 1 && stride == 1 && pad_left == 0);
    std::vector<float> x_col;
    const float * mat_in = src_ct;
    if (!is_1x1) {
        x_col.assign(static_cast<size_t>(T_out) * k * in_ch, 0.0f);
        for (int32_t t = 0; t < T_out; ++t) {
            float * col = x_col.data() + static_cast<size_t>(t) * k * in_ch;
            for (int32_t ki = 0; ki < k; ++ki) {
                const int32_t in_t = t * stride - pad_left + ki;
                if (in_t >= 0 && in_t < T_in) {
                    std::memcpy(
                        col + static_cast<size_t>(ki) * in_ch,
                        src_ct + static_cast<size_t>(in_t) * in_ch,
                        static_cast<size_t>(in_ch) * sizeof(float));
                }
            }
        }
        mat_in = x_col.data();
    }

    std::vector<uint8_t> meta(32 * ggml_tensor_overhead() + ggml_graph_overhead());
    struct ggml_init_params gp = { meta.size(), meta.data(), true };
    struct ggml_context * ctx = ggml_init(gp);
    struct ggml_cgraph * gf = ggml_new_graph(ctx);

    struct ggml_tensor * inp = ggml_new_tensor_2d(
        ctx, GGML_TYPE_F32, static_cast<int64_t>(k) * in_ch, T_out);
    struct ggml_tensor * bias_t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, out_ch);
    struct ggml_tensor * y = ggml_mul_mat(ctx, conv.w_gemm, inp);
    y = ggml_add(ctx, y, bias_t);
    ggml_build_forward_expand(gf, y);

    if (!ggml_gallocr_alloc_graph(galloc, gf)) {
        ggml_free(ctx);
        err = "Failed to allocate AudioVAE encoder conv graph";
        return false;
    }
    ggml_backend_tensor_set(
        inp, mat_in, 0, static_cast<size_t>(T_out) * k * in_ch * sizeof(float));
    ggml_backend_tensor_set(
        bias_t, conv.host_bias.data(), 0, static_cast<size_t>(out_ch) * sizeof(float));
    if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
        ggml_free(ctx);
        err = "Failed to compute AudioVAE encoder conv graph";
        return false;
    }

    dst_ct.resize(static_cast<size_t>(T_out) * out_ch);
    ggml_backend_tensor_get(y, dst_ct.data(), 0, dst_ct.size() * sizeof(float));
    ggml_free(ctx);
    return true;
}

} // namespace

bool AudioVAEV2Engine::encode(
    const float * pcm_16k,
    int32_t n_samples,
    bool pad_left,
    std::vector<float> & out_patches,
    int32_t & out_n_patches,
    std::string & err) {
    if (!state_ || !weights_.encoder_loaded) {
        err = "AudioVAE encoder not loaded";
        return false;
    }
    if (!pcm_16k || n_samples <= 0) {
        err = "Empty audio passed to AudioVAE encoder";
        return false;
    }

    const int32_t patch_samples = 4 * cfg_.hop_length; // 4 * 640 = 2560 samples
    const int32_t rem = n_samples % patch_samples;
    const int32_t pad_sz = (rem == 0) ? 0 : (patch_samples - rem);
    const int32_t padded_len = n_samples + pad_sz;

    std::vector<float> cur(static_cast<size_t>(padded_len), 0.0f);
    if (pad_left) {
        std::memcpy(cur.data() + pad_sz, pcm_16k, static_cast<size_t>(n_samples) * sizeof(float));
    } else {
        std::memcpy(cur.data(), pcm_16k, static_cast<size_t>(n_samples) * sizeof(float));
    }

    const snake_ct_fn_t snake_fn = select_snake_fn();
    const dw_conv_ct_fn_t dw_fn = select_dw_conv_fn();

    int32_t T = padded_len;
    std::vector<float> next;

    // 0. encoder.block.0 (1 -> 128, k=7)
    if (!run_encoder_conv1d_gemm(
            weights_.enc_first, cur.data(), T, state_->backend, state_->enc_galloc, next, T, err)) {
        return false;
    }
    cur.swap(next);

    // 1..4. CausalEncoderBlocks
    std::vector<float> h1, h2, h3, dw_state;
    for (const auto & blk : weights_.enc_blocks) {
        const int32_t C = blk.input_ch;
        for (const auto & ru : blk.res_units) {
            h1.resize(cur.size());
            snake_fn(h1.data(), cur.data(), ru.alpha1.data(), ru.inv_alpha1.data(),
                     nullptr, nullptr, C, T, 0, T);

            const int32_t L = 6 * ru.conv1.dilation;
            dw_state.assign(static_cast<size_t>(L) * C, 0.0f);
            h2.resize(cur.size());
            dw_fn(h2.data(), h1.data(), ru.conv1.host_dw_weight.data(), ru.conv1.host_bias.data(),
                  dw_state.data(), C, T, ru.conv1.dilation, 0, C);

            h3.resize(cur.size());
            snake_fn(h3.data(), h2.data(), ru.alpha2.data(), ru.inv_alpha2.data(),
                     nullptr, nullptr, C, T, 0, T);

            int32_t t_dummy = T;
            if (!run_encoder_conv1d_gemm(
                    ru.conv2, h3.data(), T, state_->backend, state_->enc_galloc, next, t_dummy, err)) {
                return false;
            }
            for (size_t i = 0; i < cur.size(); ++i) {
                cur[i] += next[i];
            }
        }

        h1.resize(cur.size());
        snake_fn(h1.data(), cur.data(), blk.snake_alpha.data(), blk.snake_inv_alpha.data(),
                 nullptr, nullptr, C, T, 0, T);

        if (!run_encoder_conv1d_gemm(
                blk.downsample, h1.data(), T, state_->backend, state_->enc_galloc, next, T, err)) {
            return false;
        }
        cur.swap(next);
    }

    // fc_mu (2048 -> 64, k=3)
    if (!run_encoder_conv1d_gemm(
            weights_.enc_fc_mu, cur.data(), T, state_->backend, state_->enc_galloc, out_patches, T, err)) {
        return false;
    }

    // [C=64, T=n_patches*4] is identical in memory to [n_patches, 4, 64]!
    out_n_patches = T / 4;
    return true;
}

} // namespace voxcpm2
