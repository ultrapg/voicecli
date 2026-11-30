#include "voxcpm2_internal.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace voxcpm2 {
namespace {

constexpr int32_t kMaxArGraphNodes = 4096;

struct ggml_tensor * add_linear_bias(
    struct ggml_context * ctx,
    struct ggml_tensor * w,
    struct ggml_tensor * b,
    struct ggml_tensor * x) {
    struct ggml_tensor * y = ggml_mul_mat(ctx, w, x);
    if (b) {
        y = ggml_add(ctx, y, b);
    }
    return y;
}

// Build a single MiniCPM-4 layer for 2D flattened [hidden, seq * batch] input.
// Supports both causal (with F16 KV cache via ggml_set_rows) and bidirectional (batch >= 1, no KV cache).
struct ggml_tensor * build_minicpm_layer(
    struct ggml_context * ctx,
    struct ggml_cgraph * gf,
    struct ggml_tensor * inp,
    const MiniCPMLayerWeights & lw,
    const MiniCPM4Config & cfg,
    struct ggml_tensor * pos,
    struct ggml_tensor * rope_factors,
    struct ggml_tensor * k_cache,
    struct ggml_tensor * v_cache,
    struct ggml_tensor * attn_mask,
    int32_t seq_len,
    int32_t batch,
    int32_t n_kv_view,
    bool is_causal) {
    const int32_t n_heads = cfg.num_attention_heads;
    const int32_t n_kv = cfg.num_key_value_heads;
    const int32_t hd = cfg.kv_channels;
    const float eps = cfg.rms_norm_eps;
    const float kq_scale = 1.0f / std::sqrt(static_cast<float>(hd));
    const float residual_scale = cfg.use_mup
        ? (cfg.scale_depth / std::sqrt(static_cast<float>(cfg.num_hidden_layers)))
        : 1.0f;

    struct ggml_tensor * cur = ggml_rms_norm(ctx, inp, eps);
    cur = ggml_mul(ctx, cur, lw.attn_norm);

    struct ggml_tensor * q_4d = nullptr;
    struct ggml_tensor * k_4d = nullptr;
    struct ggml_tensor * v_4d = nullptr;

    if (lw.attn_qkv) {
        struct ggml_tensor * qkv = ggml_mul_mat(ctx, lw.attn_qkv, cur);
        const size_t q_bytes = static_cast<size_t>(hd) * static_cast<size_t>(n_heads) * qkv->nb[0];
        const size_t kv_bytes = static_cast<size_t>(hd) * static_cast<size_t>(n_kv) * qkv->nb[0];
        const size_t nb1 = qkv->nb[1];
        const size_t nb2 = static_cast<size_t>(seq_len) * nb1;
        q_4d = ggml_view_4d(ctx, qkv, hd, n_heads, seq_len, batch,
                            static_cast<size_t>(hd) * qkv->nb[0], nb1, nb2, 0);
        k_4d = ggml_view_4d(ctx, qkv, hd, n_kv, seq_len, batch,
                            static_cast<size_t>(hd) * qkv->nb[0], nb1, nb2, q_bytes);
        v_4d = ggml_view_4d(ctx, qkv, hd, n_kv, seq_len, batch,
                            static_cast<size_t>(hd) * qkv->nb[0], nb1, nb2, q_bytes + kv_bytes);
    } else {
        struct ggml_tensor * q2 = ggml_mul_mat(ctx, lw.attn_q, cur);
        struct ggml_tensor * k2 = ggml_mul_mat(ctx, lw.attn_k, cur);
        struct ggml_tensor * v2 = ggml_mul_mat(ctx, lw.attn_v, cur);
        q_4d = ggml_reshape_4d(ctx, q2, hd, n_heads, seq_len, batch);
        k_4d = ggml_reshape_4d(ctx, k2, hd, n_kv, seq_len, batch);
        v_4d = ggml_reshape_4d(ctx, v2, hd, n_kv, seq_len, batch);
    }

    if (!cfg.no_rope && pos != nullptr) {
        float rope_attn_factor = 1.0f;
        if (cfg.orig_max_position_embeddings > 0 &&
            cfg.max_position_embeddings > cfg.orig_max_position_embeddings) {
            const float scale = static_cast<float>(cfg.max_position_embeddings) /
                                static_cast<float>(cfg.orig_max_position_embeddings);
            rope_attn_factor = std::sqrt(
                1.0f + std::log(scale) / std::log(static_cast<float>(cfg.orig_max_position_embeddings)));
        }
        q_4d = ggml_rope_ext(
            ctx, q_4d, pos, rope_factors,
            hd, GGML_ROPE_TYPE_NEOX, cfg.orig_max_position_embeddings,
            cfg.rope_theta, 1.0f, 0.0f, rope_attn_factor, 0.0f, 0.0f);
        k_4d = ggml_rope_ext(
            ctx, k_4d, pos, rope_factors,
            hd, GGML_ROPE_TYPE_NEOX, cfg.orig_max_position_embeddings,
            cfg.rope_theta, 1.0f, 0.0f, rope_attn_factor, 0.0f, 0.0f);
    }

    struct ggml_tensor * K = nullptr;
    struct ggml_tensor * V = nullptr;

    if (k_cache && v_cache && is_causal) {
        // Store K/V into F16 KV cache at pos (batch == 1)
        const int32_t n_ctx = static_cast<int32_t>(k_cache->ne[2]);
        struct ggml_tensor * k_cache_2d = ggml_view_2d(
            ctx, k_cache, hd * n_kv, n_ctx, k_cache->nb[2], 0);
        struct ggml_tensor * v_cache_2d = ggml_view_2d(
            ctx, v_cache, hd * n_kv, n_ctx, v_cache->nb[2], 0);

        struct ggml_tensor * k_cur_2d = ggml_view_2d(
            ctx, k_4d, hd * n_kv, seq_len, k_4d->nb[2], 0);
        struct ggml_tensor * v_cur_2d = ggml_view_2d(
            ctx, v_4d, hd * n_kv, seq_len, v_4d->nb[2], 0);

        struct ggml_tensor * k_upd = ggml_set_rows(ctx, k_cache_2d, k_cur_2d, pos);
        struct ggml_tensor * v_upd = ggml_set_rows(ctx, v_cache_2d, v_cur_2d, pos);
        ggml_build_forward_expand(gf, k_upd);
        ggml_build_forward_expand(gf, v_upd);

        K = ggml_view_3d(ctx, k_cache, hd, n_kv, n_kv_view, k_cache->nb[1], k_cache->nb[2], 0);
        V = ggml_view_3d(ctx, v_cache, hd, n_kv, n_kv_view, v_cache->nb[1], v_cache->nb[2], 0);
    } else {
        K = k_4d;
        V = v_4d;
    }

    struct ggml_tensor * Q = ggml_permute(ctx, q_4d, 0, 2, 1, 3);
    K = ggml_permute(ctx, K, 0, 2, 1, 3);
    V = ggml_permute(ctx, V, 0, 2, 1, 3);

    struct ggml_tensor * kqv = ggml_flash_attn_ext(ctx, Q, K, V, attn_mask, kq_scale, 0.0f, 0.0f);
    ggml_flash_attn_ext_set_prec(kqv, GGML_PREC_F32);

    // kqv output is already contiguous [hd, n_heads, seq_len, batch]
    cur = (batch == 1)
        ? ggml_cont_2d(ctx, kqv, n_heads * hd, seq_len)
        : ggml_reshape_2d(ctx, kqv, n_heads * hd, seq_len * batch);

    cur = ggml_mul_mat(ctx, lw.attn_o, cur);
    if (residual_scale != 1.0f) {
        cur = ggml_scale(ctx, cur, residual_scale);
    }
    struct ggml_tensor * inp_ff = ggml_add(ctx, inp, cur);

    cur = ggml_rms_norm(ctx, inp_ff, eps);
    cur = ggml_mul(ctx, cur, lw.ffn_norm);

    if (lw.ffn_gate_up) {
        struct ggml_tensor * gu = ggml_mul_mat(ctx, lw.ffn_gate_up, cur);
        cur = ggml_swiglu(ctx, gu);
    } else {
        struct ggml_tensor * g = ggml_mul_mat(ctx, lw.ffn_gate, cur);
        struct ggml_tensor * u = ggml_mul_mat(ctx, lw.ffn_up, cur);
        cur = ggml_swiglu_split(ctx, g, u);
    }
    cur = ggml_mul_mat(ctx, lw.ffn_down, cur);
    if (residual_scale != 1.0f) {
        cur = ggml_scale(ctx, cur, residual_scale);
    }

    return ggml_add(ctx, inp_ff, cur);
}

struct FsqOpParams {
    float scale;
};

void fsq_tanh_round_custom_op(
    struct ggml_tensor * dst,
    const struct ggml_tensor * a,
    int ith,
    int nth,
    void * userdata) {
    const float scale = userdata ? static_cast<const FsqOpParams *>(userdata)->scale : 9.0f;
    const float inv_scale = 1.0f / scale;
    const int64_t n = ggml_nelements(a);
    const int64_t i0 = (ith * n) / nth;
    const int64_t i1 = ((ith + 1) * n) / nth;
    const float * src = static_cast<const float *>(a->data);
    float * out = static_cast<float *>(dst->data);
    for (int64_t i = i0; i < i1; ++i) {
        const float th = std::tanh(src[i]);
        out[i] = std::nearbyintf(th * scale) * inv_scale;
    }
}

struct CfgEulerStepParams {
    float dt;
    const float * cfg_value_ptr;
    bool use_cfg;
};

// args[0] = x_prev [64, 4], args[1] = pred_vel [64, 4, (1 or 2)]
void cfg_euler_step_custom_op(
    struct ggml_tensor * dst,
    int ith,
    int nth,
    void * userdata) {
    (void) nth;
    if (ith != 0) return;
    const auto * p = static_cast<const CfgEulerStepParams *>(userdata);
    const struct ggml_tensor * x_prev = dst->src[0];
    const struct ggml_tensor * pred = dst->src[1];
    const float * xp = static_cast<const float *>(x_prev->data);
    const float * pos = static_cast<const float *>(pred->data);
    float * out = static_cast<float *>(dst->data);
    const int64_t n = ggml_nelements(x_prev); // 256

    if (!p->use_cfg) {
        const float dt = p->dt;
        for (int64_t i = 0; i < n; ++i) {
            out[i] = xp[i] - dt * pos[i];
        }
        return;
    }

    const float * neg = pos + n;
    double dot = 0.0;
    double norm_sq = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        dot += static_cast<double>(pos[i]) * static_cast<double>(neg[i]);
        norm_sq += static_cast<double>(neg[i]) * static_cast<double>(neg[i]);
    }
    const float st_star = static_cast<float>(dot / (norm_sq + 1e-8));
    const float cfg = *(p->cfg_value_ptr);
    const float dt = p->dt;
    for (int64_t i = 0; i < n; ++i) {
        const float n_scaled = neg[i] * st_star;
        const float vel = n_scaled + cfg * (pos[i] - n_scaled);
        out[i] = xp[i] - dt * vel;
    }
}

// Compute SinusoidalPosEmb(dim=1024, scale=1000.0f) matching OpenBMB/VoxCPM local_dit_v2.py
void compute_sinusoidal_emb(float t_val, int32_t dim, float * out) {
    const int32_t half = dim / 2;
    const double step = std::log(10000.0) / static_cast<double>(half - 1);
    for (int32_t i = 0; i < half; ++i) {
        const double freq = std::exp(-static_cast<double>(i) * step);
        const double arg = 1000.0 * static_cast<double>(t_val) * freq;
        out[i] = static_cast<float>(std::sin(arg));
        out[half + i] = static_cast<float>(std::cos(arg));
    }
}

bool init_kv_cache_block(
    VoxCPM2KVCache & cache,
    const MiniCPM4Config & cfg,
    int32_t n_ctx,
    ggml_backend_t backend,
    std::string & err) {
    if (cache.buffer) {
        ggml_backend_buffer_free(cache.buffer);
        cache.buffer = nullptr;
    }
    if (cache.ctx) {
        ggml_free(cache.ctx);
        cache.ctx = nullptr;
    }
    cache.k_cache.clear();
    cache.v_cache.clear();

    cache.n_ctx = n_ctx;
    cache.n_used = 0;
    cache.n_layers = cfg.num_hidden_layers;
    cache.n_kv_heads = cfg.num_key_value_heads;
    cache.head_dim = cfg.kv_channels;

    const size_t n_tensors = static_cast<size_t>(cfg.num_hidden_layers) * 2;
    struct ggml_init_params params = { n_tensors * ggml_tensor_overhead(), nullptr, true };
    cache.ctx = ggml_init(params);
    if (!cache.ctx) {
        err = "Failed to allocate KV cache ggml context";
        return false;
    }

    cache.k_cache.resize(static_cast<size_t>(cfg.num_hidden_layers));
    cache.v_cache.resize(static_cast<size_t>(cfg.num_hidden_layers));
    for (int32_t il = 0; il < cfg.num_hidden_layers; ++il) {
        cache.k_cache[static_cast<size_t>(il)] = ggml_new_tensor_3d(
            cache.ctx, GGML_TYPE_F16, cfg.kv_channels, cfg.num_key_value_heads, n_ctx);
        cache.v_cache[static_cast<size_t>(il)] = ggml_new_tensor_3d(
            cache.ctx, GGML_TYPE_F16, cfg.kv_channels, cfg.num_key_value_heads, n_ctx);
    }

    cache.buffer = ggml_backend_alloc_ctx_tensors(cache.ctx, backend);
    if (!cache.buffer) {
        err = "Failed to allocate KV cache backend buffer";
        return false;
    }
    return true;
}

void free_kv_cache_block(VoxCPM2KVCache & cache) {
    if (cache.buffer) {
        ggml_backend_buffer_free(cache.buffer);
        cache.buffer = nullptr;
    }
    if (cache.ctx) {
        ggml_free(cache.ctx);
        cache.ctx = nullptr;
    }
    cache.k_cache.clear();
    cache.v_cache.clear();
    cache.n_ctx = 0;
    cache.n_used = 0;
}

} // namespace

struct VoxCPM2TransformerEngine::Impl {
    VoxCPM2Config cfg;
    VoxCPM2ModelWeights weights;
    ggml_backend_t backend = nullptr;

    VoxCPM2KVCache tslm_cache;
    VoxCPM2KVCache ralm_cache;

    FsqOpParams fsq_params{9.0f};

    // Persistent dynamic allocators & compute_meta buffers (zero per-step heap allocs)
    ggml_gallocr_t step_galloc = nullptr;
    std::vector<uint8_t> step_meta;

    ggml_gallocr_t prefill_galloc = nullptr;
    std::vector<uint8_t> prefill_meta;

    ggml_gallocr_t locenc_galloc = nullptr;
    std::vector<uint8_t> locenc_meta;

    // Cached LocDiT CFM Supergraph (built once per (n_timesteps, use_cfg))
    struct CachedCFMGraph {
        struct ggml_context * ctx = nullptr;
        struct ggml_cgraph * gf = nullptr;
        ggml_gallocr_t galloc = nullptr;
        std::vector<uint8_t> meta;

        // Precomputed timestep embeddings [1024, n_active_steps] and padded 12-token constants
        struct ggml_context * const_ctx = nullptr;
        ggml_backend_buffer_t const_buf = nullptr;
        struct ggml_tensor * t_emb_table = nullptr;
        struct ggml_tensor * pos_5_tensor = nullptr;
        struct ggml_tensor * pos_12_tensor = nullptr;
        struct ggml_tensor * pad_token_1024x1 = nullptr;
        struct ggml_tensor * attn_mask_12x12 = nullptr;

        struct ggml_tensor * inp_x_init = nullptr;
        struct ggml_tensor * inp_mu = nullptr;
        struct ggml_tensor * inp_cond = nullptr;
        struct ggml_tensor * out_patch = nullptr;

        int32_t cached_steps = 0;
        bool cached_use_cfg = false;
        float active_cfg_value = 2.0f;
        std::vector<CfgEulerStepParams> step_params;

        void free_all() {
            if (galloc) { ggml_gallocr_free(galloc); galloc = nullptr; }
            if (ctx) { ggml_free(ctx); ctx = nullptr; }
            if (const_buf) { ggml_backend_buffer_free(const_buf); const_buf = nullptr; }
            if (const_ctx) { ggml_free(const_ctx); const_ctx = nullptr; }
            gf = nullptr;
            t_emb_table = nullptr;
            pos_5_tensor = nullptr;
            pos_12_tensor = nullptr;
            pad_token_1024x1 = nullptr;
            attn_mask_12x12 = nullptr;
            inp_x_init = nullptr;
            inp_mu = nullptr;
            inp_cond = nullptr;
            out_patch = nullptr;
            cached_steps = 0;
            step_params.clear();
        }
    } cfm_cache;

    std::vector<float> dt_zero_host;
    std::vector<int32_t> pos_1_host;
    std::vector<int32_t> pos_5_host{0, 1, 2, 3, 4};

    bool ensure_cfm_supergraph(int32_t n_timesteps, float cfg_value, std::string & err) {
        const bool use_cfg = (std::fabs(cfg_value - 1.0f) >= 1e-5f);
        if (cfm_cache.gf && cfm_cache.cached_steps == n_timesteps && cfm_cache.cached_use_cfg == use_cfg) {
            cfm_cache.active_cfg_value = cfg_value;
            return true;
        }

        cfm_cache.free_all();
        cfm_cache.active_cfg_value = cfg_value;

        // Build sway sampling schedule t_span[0..N]
        const int32_t N = std::max(1, n_timesteps);
        std::vector<float> t_span(static_cast<size_t>(N + 1));
        constexpr float kPiOver2 = 1.5707963267948966f;
        for (int32_t i = 0; i <= N; ++i) {
            const float tl = 1.0f - static_cast<float>(i) / static_cast<float>(N);
            t_span[static_cast<size_t>(i)] = tl + (std::cos(kPiOver2 * tl) - 1.0f + tl);
        }

        const int32_t zero_init_steps = std::max<int32_t>(1, static_cast<int32_t>(static_cast<float>(N + 1) * 0.04f));
        std::vector<int32_t> active_indices;
        for (int32_t step = 1; step <= N; ++step) {
            if (step > zero_init_steps) {
                active_indices.push_back(step);
            }
        }
        const int32_t n_active = static_cast<int32_t>(active_indices.size());
        const int32_t dit_h = cfg.locdit.hidden_size;

        // Precompute t_emb_table[s] = time_mlp(sin_emb(t_span[step - 1])) + dt_zero_emb
        if (n_active > 0) {
            struct ggml_init_params cp = { 8 * ggml_tensor_overhead(), nullptr, true };
            cfm_cache.const_ctx = ggml_init(cp);
            cfm_cache.t_emb_table = ggml_new_tensor_2d(cfm_cache.const_ctx, GGML_TYPE_F32, dit_h, n_active);
            cfm_cache.pos_12_tensor = ggml_new_tensor_1d(cfm_cache.const_ctx, GGML_TYPE_I32, 12);
            cfm_cache.pad_token_1024x1 = ggml_new_tensor_2d(cfm_cache.const_ctx, GGML_TYPE_F32, dit_h, 1);
            cfm_cache.attn_mask_12x12 = ggml_new_tensor_2d(cfm_cache.const_ctx, GGML_TYPE_F16, 12, 12);
            cfm_cache.const_buf = ggml_backend_alloc_ctx_tensors(cfm_cache.const_ctx, backend);
            if (!cfm_cache.const_buf) {
                err = "Failed to allocate LocDiT supergraph constants";
                cfm_cache.free_all();
                return false;
            }

            // Compute time_mlp(sin_emb(t)) for all active steps in one small GGML graph
            std::vector<float> sin_batch(static_cast<size_t>(n_active) * dit_h);
            for (int32_t s = 0; s < n_active; ++s) {
                const int32_t step = active_indices[static_cast<size_t>(s)];
                const float t_val = t_span[static_cast<size_t>(step - 1)];
                compute_sinusoidal_emb(t_val, dit_h, sin_batch.data() + static_cast<size_t>(s) * dit_h);
            }

            std::vector<uint8_t> tmp_meta(64 * ggml_tensor_overhead() + ggml_graph_overhead());
            struct ggml_init_params tp = { tmp_meta.size(), tmp_meta.data(), true };
            struct ggml_context * tc = ggml_init(tp);
            struct ggml_cgraph * tg = ggml_new_graph(tc);

            struct ggml_tensor * inp_sin = ggml_new_tensor_2d(tc, GGML_TYPE_F32, dit_h, n_active);
            struct ggml_tensor * h = add_linear_bias(tc, weights.locdit_time_mlp_w1, weights.locdit_time_mlp_b1, inp_sin);
            h = ggml_silu(tc, h);
            h = add_linear_bias(tc, weights.locdit_time_mlp_w2, weights.locdit_time_mlp_b2, h);
            h = ggml_add(tc, h, weights.locdit_dt_zero_emb);
            ggml_build_forward_expand(tg, h);

            ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
            if (!ga || !ggml_gallocr_alloc_graph(ga, tg)) {
                if (ga) ggml_gallocr_free(ga);
                ggml_free(tc);
                err = "Failed to allocate time_mlp precompute graph";
                cfm_cache.free_all();
                return false;
            }
            ggml_backend_tensor_set(inp_sin, sin_batch.data(), 0, sin_batch.size() * sizeof(float));
            if (ggml_backend_graph_compute(backend, tg) != GGML_STATUS_SUCCESS) {
                ggml_gallocr_free(ga);
                ggml_free(tc);
                err = "Failed to compute time_mlp precompute graph";
                cfm_cache.free_all();
                return false;
            }
            std::vector<float> emb_out(static_cast<size_t>(n_active) * dit_h);
            ggml_backend_tensor_get(h, emb_out.data(), 0, emb_out.size() * sizeof(float));
            ggml_backend_tensor_set(cfm_cache.t_emb_table, emb_out.data(), 0, emb_out.size() * sizeof(float));
            ggml_gallocr_free(ga);
            ggml_free(tc);

            // Pad LocDiT sequence from 11 -> 12 tokens so batch=1 (M=12) and batch=2 (M=24) are multiples of 4
            // (eliminating GGML repack nr%4 GEMV tail loops while masking token 11 cleanly via -inf).
            int32_t pos_12[12] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
            ggml_backend_tensor_set(cfm_cache.pos_12_tensor, pos_12, 0, sizeof(pos_12));

            std::vector<float> pad_zeros(static_cast<size_t>(dit_h), 0.0f);
            ggml_backend_tensor_set(cfm_cache.pad_token_1024x1, pad_zeros.data(), 0, pad_zeros.size() * sizeof(float));

            const ggml_fp16_t zero16 = ggml_fp32_to_fp16(0.0f);
            const ggml_fp16_t ninf16 = ggml_fp32_to_fp16(-INFINITY);
            ggml_fp16_t mask_12x12[12 * 12];
            for (int32_t q = 0; q < 12; ++q) {
                for (int32_t k = 0; k < 12; ++k) {
                    mask_12x12[q * 12 + k] = (k < 11) ? zero16 : ninf16;
                }
            }
            ggml_backend_tensor_set(cfm_cache.attn_mask_12x12, mask_12x12, 0, sizeof(mask_12x12));
        }

        // Build unrolled LocDiT CFM supergraph
        const int32_t max_nodes = std::max<int32_t>(4096, n_active * 320 + 256);
        cfm_cache.meta.resize(
            static_cast<size_t>(max_nodes + 128) * ggml_tensor_overhead() +
            ggml_graph_overhead_custom(max_nodes, false));
        struct ggml_init_params gp = { cfm_cache.meta.size(), cfm_cache.meta.data(), true };
        cfm_cache.ctx = ggml_init(gp);
        cfm_cache.gf = ggml_new_graph_custom(cfm_cache.ctx, max_nodes, false);

        struct ggml_context * ctx0 = cfm_cache.ctx;
        struct ggml_cgraph * gf = cfm_cache.gf;

        cfm_cache.inp_x_init = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, cfg.feat_dim, cfg.patch_size);
        ggml_set_name(cfm_cache.inp_x_init, "cfm_x_init");
        ggml_set_input(cfm_cache.inp_x_init);

        cfm_cache.inp_mu = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, dit_h, 2);
        ggml_set_name(cfm_cache.inp_mu, "cfm_mu");
        ggml_set_input(cfm_cache.inp_mu);

        cfm_cache.inp_cond = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, cfg.feat_dim, cfg.patch_size);
        ggml_set_name(cfm_cache.inp_cond, "cfm_cond");
        ggml_set_input(cfm_cache.inp_cond);

        struct ggml_tensor * x = cfm_cache.inp_x_init;

        if (n_active > 0) {
            // cond_proj is invariant across all Euler steps -> compute ONCE!
            struct ggml_tensor * cond_proj = add_linear_bias(
                ctx0, weights.locdit_cond_proj_w, weights.locdit_cond_proj_b, cfm_cache.inp_cond); // [1024, 4]

            cfm_cache.step_params.resize(static_cast<size_t>(n_active));
            const int32_t batch = use_cfg ? 2 : 1;
            const int32_t seq_len = 2 + 1 + cfg.patch_size + cfg.patch_size + 1; // 12 (11 active + 1 masked pad)

            for (int32_t s = 0; s < n_active; ++s) {
                const int32_t step = active_indices[static_cast<size_t>(s)];
                const float dt = t_span[static_cast<size_t>(step - 1)] - t_span[static_cast<size_t>(step)];
                cfm_cache.step_params[static_cast<size_t>(s)] =
                    CfgEulerStepParams{dt, &cfm_cache.active_cfg_value, use_cfg};

                struct ggml_tensor * x_proj = add_linear_bias(
                    ctx0, weights.locdit_in_proj_w, weights.locdit_in_proj_b, x); // [1024, 4]

                struct ggml_tensor * t_emb = ggml_view_2d(
                    ctx0, cfm_cache.t_emb_table, dit_h, 1,
                    cfm_cache.t_emb_table->nb[1],
                    static_cast<size_t>(s) * cfm_cache.t_emb_table->nb[1]);

                // Branch 0 (conditioned): [mu, t_emb, cond_proj, x_proj, pad] -> [1024, 12]
                struct ggml_tensor * seq_pos = ggml_concat(ctx0, cfm_cache.inp_mu, t_emb, 1);
                seq_pos = ggml_concat(ctx0, seq_pos, cond_proj, 1);
                seq_pos = ggml_concat(ctx0, seq_pos, x_proj, 1);
                seq_pos = ggml_concat(ctx0, seq_pos, cfm_cache.pad_token_1024x1, 1);

                struct ggml_tensor * dit_in = seq_pos;
                if (use_cfg) {
                    // Branch 1 (unconditioned: mu = 0): [zeros, t_emb, cond_proj, x_proj, pad] -> [1024, 12]
                    struct ggml_tensor * seq_neg = ggml_concat(ctx0, weights.zeros_1024x2, t_emb, 1);
                    seq_neg = ggml_concat(ctx0, seq_neg, cond_proj, 1);
                    seq_neg = ggml_concat(ctx0, seq_neg, x_proj, 1);
                    seq_neg = ggml_concat(ctx0, seq_neg, cfm_cache.pad_token_1024x1, 1);
                    dit_in = ggml_concat(ctx0, seq_pos, seq_neg, 1); // [1024, 24]
                }

                struct ggml_tensor * h = dit_in;
                for (int32_t il = 0; il < cfg.locdit.num_hidden_layers; ++il) {
                    h = build_minicpm_layer(
                        ctx0, gf, h,
                        weights.locdit.layers[static_cast<size_t>(il)],
                        cfg.locdit,
                        cfm_cache.pos_12_tensor,
                        weights.locdit.rope_short_factors,
                        nullptr, nullptr, cfm_cache.attn_mask_12x12,
                        seq_len, batch, seq_len, false);
                }

                h = ggml_rms_norm(ctx0, h, cfg.locdit.rms_norm_eps);
                h = ggml_mul(ctx0, h, weights.locdit.norm);

                // Extract last 4 tokens [1024, 4] for each batch item
                const int32_t prefix_tokens = 2 + 1 + cfg.patch_size; // 7
                struct ggml_tensor * h_tail = nullptr;
                if (use_cfg) {
                    struct ggml_tensor * h0 = ggml_view_2d(
                        ctx0, h, dit_h, cfg.patch_size, h->nb[1],
                        static_cast<size_t>(prefix_tokens) * h->nb[1]);
                    struct ggml_tensor * h1 = ggml_view_2d(
                        ctx0, h, dit_h, cfg.patch_size, h->nb[1],
                        static_cast<size_t>(seq_len + prefix_tokens) * h->nb[1]);
                    h_tail = ggml_concat(ctx0, h0, h1, 1); // [1024, 8]
                } else {
                    h_tail = ggml_view_2d(
                        ctx0, h, dit_h, cfg.patch_size, h->nb[1],
                        static_cast<size_t>(prefix_tokens) * h->nb[1]); // [1024, 4]
                }

                struct ggml_tensor * vel = add_linear_bias(
                    ctx0, weights.locdit_out_proj_w, weights.locdit_out_proj_b, h_tail); // [64, 4*batch]

                struct ggml_tensor * step_args[2] = { x, vel };
                x = ggml_custom_4d(
                    ctx0, GGML_TYPE_F32, cfg.feat_dim, cfg.patch_size, 1, 1,
                    step_args, 2, cfg_euler_step_custom_op, 1,
                    &cfm_cache.step_params[static_cast<size_t>(s)]);
            }
        }

        ggml_set_name(x, "cfm_out_patch");
        ggml_set_output(x);
        ggml_build_forward_expand(gf, x);
        cfm_cache.out_patch = x;

        cfm_cache.galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        if (!cfm_cache.galloc || !ggml_gallocr_alloc_graph(cfm_cache.galloc, gf)) {
            err = "Failed to allocate LocDiT CFM supergraph";
            cfm_cache.free_all();
            return false;
        }

        cfm_cache.cached_steps = n_timesteps;
        cfm_cache.cached_use_cfg = use_cfg;
        return true;
    }
};

VoxCPM2TransformerEngine::VoxCPM2TransformerEngine() = default;

VoxCPM2TransformerEngine::~VoxCPM2TransformerEngine() {
    reset();
}

void VoxCPM2TransformerEngine::reset() {
    if (!impl_) return;
    impl_->cfm_cache.free_all();
    if (impl_->step_galloc) { ggml_gallocr_free(impl_->step_galloc); impl_->step_galloc = nullptr; }
    if (impl_->prefill_galloc) { ggml_gallocr_free(impl_->prefill_galloc); impl_->prefill_galloc = nullptr; }
    if (impl_->locenc_galloc) { ggml_gallocr_free(impl_->locenc_galloc); impl_->locenc_galloc = nullptr; }
    free_kv_cache_block(impl_->tslm_cache);
    free_kv_cache_block(impl_->ralm_cache);
    free_voxcpm2_model_weights(impl_->weights);
    impl_.reset();
}

bool VoxCPM2TransformerEngine::init(
    const VoxCPM2Config & cfg,
    VoxCPM2ModelWeights && weights,
    ggml_backend_t backend,
    std::string & err) {
    reset();
    impl_ = std::make_unique<Impl>();
    impl_->cfg = cfg;
    impl_->weights = std::move(weights);
    impl_->backend = backend;
    impl_->fsq_params.scale = static_cast<float>(cfg.fsq_scale);

    impl_->step_galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    impl_->prefill_galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    impl_->locenc_galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));

    if (!impl_->step_galloc || !impl_->prefill_galloc || !impl_->locenc_galloc) {
        err = "Failed to initialize GGML allocators for VoxCPM2";
        reset();
        return false;
    }

    impl_->step_meta.resize(
        static_cast<size_t>(kMaxArGraphNodes + 64) * ggml_tensor_overhead() +
        ggml_graph_overhead_custom(kMaxArGraphNodes, false));
    impl_->prefill_meta.resize(
        static_cast<size_t>(kMaxArGraphNodes + 64) * ggml_tensor_overhead() +
        ggml_graph_overhead_custom(kMaxArGraphNodes, false));
    impl_->locenc_meta.resize(
        static_cast<size_t>(1024 + 64) * ggml_tensor_overhead() +
        ggml_graph_overhead_custom(1024, false));

    return precompute_constants(err);
}

bool VoxCPM2TransformerEngine::precompute_constants(std::string & err) {
    if (!impl_) { err = "Engine not initialized"; return false; }
    const int32_t dit_h = impl_->cfg.locdit.hidden_size;
    std::vector<float> sin0(static_cast<size_t>(dit_h));
    compute_sinusoidal_emb(0.0f, dit_h, sin0.data());

    std::vector<uint8_t> meta(64 * ggml_tensor_overhead() + ggml_graph_overhead());
    struct ggml_init_params gp = { meta.size(), meta.data(), true };
    struct ggml_context * tc = ggml_init(gp);
    struct ggml_cgraph * tg = ggml_new_graph(tc);

    struct ggml_tensor * inp = ggml_new_tensor_1d(tc, GGML_TYPE_F32, dit_h);
    struct ggml_tensor * h = add_linear_bias(
        tc, impl_->weights.locdit_dt_mlp_w1, impl_->weights.locdit_dt_mlp_b1, inp);
    h = ggml_silu(tc, h);
    h = add_linear_bias(
        tc, impl_->weights.locdit_dt_mlp_w2, impl_->weights.locdit_dt_mlp_b2, h);
    ggml_build_forward_expand(tg, h);

    ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(impl_->backend));
    if (!ga || !ggml_gallocr_alloc_graph(ga, tg)) {
        if (ga) ggml_gallocr_free(ga);
        ggml_free(tc);
        err = "Failed to allocate delta_time_mlp precompute graph";
        return false;
    }
    ggml_backend_tensor_set(inp, sin0.data(), 0, sin0.size() * sizeof(float));
    if (ggml_backend_graph_compute(impl_->backend, tg) != GGML_STATUS_SUCCESS) {
        ggml_gallocr_free(ga);
        ggml_free(tc);
        err = "Failed to compute delta_time_mlp(0)";
        return false;
    }

    impl_->dt_zero_host.resize(static_cast<size_t>(dit_h));
    ggml_backend_tensor_get(h, impl_->dt_zero_host.data(), 0, impl_->dt_zero_host.size() * sizeof(float));
    ggml_backend_tensor_set(
        impl_->weights.locdit_dt_zero_emb,
        impl_->dt_zero_host.data(),
        0,
        impl_->dt_zero_host.size() * sizeof(float));

    ggml_gallocr_free(ga);
    ggml_free(tc);
    return true;
}

bool VoxCPM2TransformerEngine::ensure_kv_caches(int32_t min_ctx, std::string & err) {
    if (!impl_) { err = "Engine not initialized"; return false; }
    const int32_t clamped_ctx = std::min<int32_t>(impl_->cfg.max_length, std::max<int32_t>(min_ctx, 256));
    if (impl_->tslm_cache.n_ctx >= clamped_ctx && impl_->ralm_cache.n_ctx >= clamped_ctx) {
        impl_->tslm_cache.n_used = 0;
        impl_->ralm_cache.n_used = 0;
        return true;
    }
    if (!init_kv_cache_block(impl_->tslm_cache, impl_->cfg.lm, clamped_ctx, impl_->backend, err)) {
        return false;
    }
    if (!init_kv_cache_block(impl_->ralm_cache, impl_->cfg.ralm, clamped_ctx, impl_->backend, err)) {
        return false;
    }
    return true;
}

bool VoxCPM2TransformerEngine::run_prefill(
    const std::vector<int32_t> & text_tokens,
    const std::vector<uint8_t> & text_mask,
    const std::vector<uint8_t> & audio_mask,
    const std::vector<float> & audio_patches,
    std::vector<float> & out_dit_mu,
    int32_t & out_stop_flag,
    std::string & err) {
    if (!impl_) { err = "Engine not initialized"; return false; }
    const int32_t T_pre = static_cast<int32_t>(text_tokens.size());
    if (T_pre <= 0 ||
        static_cast<int32_t>(text_mask.size()) != T_pre ||
        static_cast<int32_t>(audio_mask.size()) != T_pre) {
        err = "Invalid prefill input dimensions";
        return false;
    }

    const auto & cfg = impl_->cfg;
    const auto & w = impl_->weights;
    const int32_t lm_h = cfg.lm.hidden_size;
    const int32_t patch_elems = cfg.patch_size * cfg.feat_dim;

    int32_t n_audio_slots = 0;
    for (uint8_t m : audio_mask) {
        if (m) ++n_audio_slots;
    }
    const bool has_audio = (n_audio_slots > 0);
    if (has_audio && static_cast<int32_t>(audio_patches.size()) != n_audio_slots * patch_elems) {
        err = "Audio patches count mismatch during prefill";
        return false;
    }

    // Step A: If reference/prompt audio patches exist, encode them via LocEnc in one batch!
    std::vector<float> prefill_audio_embeds(static_cast<size_t>(T_pre) * lm_h, 0.0f);
    if (has_audio) {
        struct ggml_init_params lp = { impl_->locenc_meta.size(), impl_->locenc_meta.data(), true };
        struct ggml_context * lc = ggml_init(lp);
        struct ggml_cgraph * lg = ggml_new_graph_custom(lc, 1024, false);

        struct ggml_tensor * inp_patches = ggml_new_tensor_3d(
            lc, GGML_TYPE_F32, cfg.feat_dim, cfg.patch_size, n_audio_slots);
        ggml_set_input(inp_patches);

        struct ggml_tensor * inp_pos5 = ggml_new_tensor_1d(lc, GGML_TYPE_I32, 1 + cfg.patch_size);
        ggml_set_input(inp_pos5);

        struct ggml_tensor * patches_2d = ggml_reshape_2d(
            lc, inp_patches, cfg.feat_dim, cfg.patch_size * n_audio_slots);
        struct ggml_tensor * p_proj = add_linear_bias(
            lc, w.locenc_in_proj_w, w.locenc_in_proj_b, patches_2d);
        p_proj = ggml_reshape_3d(lc, p_proj, cfg.locenc.hidden_size, cfg.patch_size, n_audio_slots);

        struct ggml_tensor * cls_3d = ggml_repeat_4d(
            lc,
            ggml_reshape_3d(lc, w.locenc_special_token, cfg.locenc.hidden_size, 1, 1),
            cfg.locenc.hidden_size, 1, n_audio_slots, 1);
        struct ggml_tensor * seq_3d = ggml_concat(lc, cls_3d, p_proj, 1); // [1024, 5, n_audio_slots]
        struct ggml_tensor * h = ggml_reshape_2d(
            lc, seq_3d, cfg.locenc.hidden_size, (1 + cfg.patch_size) * n_audio_slots);

        for (int32_t il = 0; il < cfg.locenc.num_hidden_layers; ++il) {
            h = build_minicpm_layer(
                lc, lg, h,
                w.locenc.layers[static_cast<size_t>(il)],
                cfg.locenc,
                inp_pos5,
                w.locenc.rope_short_factors,
                nullptr, nullptr, nullptr,
                1 + cfg.patch_size, n_audio_slots, 1 + cfg.patch_size, false);
        }
        h = ggml_rms_norm(lc, h, cfg.locenc.rms_norm_eps);
        h = ggml_mul(lc, h, w.locenc.norm);

        // Slice CLS token (token 0 of each 5-token patch): view [1024, n_audio_slots] with stride 5*nb1
        struct ggml_tensor * h_cls = ggml_view_2d(
            lc, h, cfg.locenc.hidden_size, n_audio_slots,
            static_cast<size_t>(1 + cfg.patch_size) * h->nb[1], 0);
        h_cls = ggml_cont_2d(lc, h_cls, cfg.locenc.hidden_size, n_audio_slots);
        struct ggml_tensor * lm_emb = add_linear_bias(lc, w.enc_to_lm_w, w.enc_to_lm_b, h_cls);
        ggml_set_output(lm_emb);
        ggml_build_forward_expand(lg, lm_emb);

        if (!ggml_gallocr_alloc_graph(impl_->locenc_galloc, lg)) {
            ggml_free(lc);
            err = "Failed to allocate LocEnc prefill batch graph";
            return false;
        }
        ggml_backend_tensor_set(inp_patches, audio_patches.data(), 0, audio_patches.size() * sizeof(float));
        ggml_backend_tensor_set(inp_pos5, impl_->pos_5_host.data(), 0, 5 * sizeof(int32_t));
        if (ggml_backend_graph_compute(impl_->backend, lg) != GGML_STATUS_SUCCESS) {
            ggml_free(lc);
            err = "Failed to compute LocEnc prefill batch graph";
            return false;
        }

        std::vector<float> audio_emb_flat(static_cast<size_t>(n_audio_slots) * lm_h);
        ggml_backend_tensor_get(lm_emb, audio_emb_flat.data(), 0, audio_emb_flat.size() * sizeof(float));
        ggml_free(lc);

        int32_t a_idx = 0;
        for (int32_t t = 0; t < T_pre; ++t) {
            if (audio_mask[static_cast<size_t>(t)]) {
                std::memcpy(
                    prefill_audio_embeds.data() + static_cast<size_t>(t) * lm_h,
                    audio_emb_flat.data() + static_cast<size_t>(a_idx) * lm_h,
                    static_cast<size_t>(lm_h) * sizeof(float));
                ++a_idx;
            }
        }
    }

    // Step B: Run TSLM (28L) + FSQ + Fusion + RALM (8L) + Stop/DiT projections
    struct ggml_init_params pp = { impl_->prefill_meta.size(), impl_->prefill_meta.data(), true };
    struct ggml_context * pc = ggml_init(pp);
    struct ggml_cgraph * pg = ggml_new_graph_custom(pc, kMaxArGraphNodes, false);

    struct ggml_tensor * inp_text_ids = ggml_new_tensor_1d(pc, GGML_TYPE_I32, T_pre);
    ggml_set_input(inp_text_ids);

    struct ggml_tensor * inp_pos = ggml_new_tensor_1d(pc, GGML_TYPE_I32, T_pre);
    ggml_set_input(inp_pos);

    struct ggml_tensor * inp_mask = ggml_new_tensor_2d(pc, GGML_TYPE_F16, T_pre, T_pre);
    ggml_set_input(inp_mask);

    struct ggml_tensor * inp_text_mask = nullptr;
    struct ggml_tensor * inp_audio_emb = nullptr;
    struct ggml_tensor * inp_feat_mask = nullptr;
    struct ggml_tensor * inp_zeros = nullptr;

    struct ggml_tensor * text_emb = ggml_get_rows(pc, w.tslm.embed_tokens, inp_text_ids);
    if (cfg.lm.use_mup && cfg.lm.scale_emb != 1.0f) {
        text_emb = ggml_scale(pc, text_emb, cfg.lm.scale_emb);
    }

    struct ggml_tensor * combined = nullptr;
    if (has_audio) {
        inp_text_mask = ggml_new_tensor_2d(pc, GGML_TYPE_F32, 1, T_pre);
        ggml_set_input(inp_text_mask);
        inp_audio_emb = ggml_new_tensor_2d(pc, GGML_TYPE_F32, lm_h, T_pre);
        ggml_set_input(inp_audio_emb);
        inp_feat_mask = ggml_new_tensor_2d(pc, GGML_TYPE_F32, 1, T_pre);
        ggml_set_input(inp_feat_mask);

        struct ggml_tensor * t_masked = ggml_mul(pc, text_emb, inp_text_mask);
        struct ggml_tensor * a_masked = ggml_mul(pc, inp_audio_emb, inp_feat_mask);
        combined = ggml_add(pc, t_masked, a_masked);
    } else {
        inp_zeros = ggml_new_tensor_2d(pc, GGML_TYPE_F32, lm_h, T_pre);
        ggml_set_input(inp_zeros);
        combined = text_emb;
    }

    struct ggml_tensor * h_tslm = combined;
    for (int32_t il = 0; il < cfg.lm.num_hidden_layers; ++il) {
        h_tslm = build_minicpm_layer(
            pc, pg, h_tslm,
            w.tslm.layers[static_cast<size_t>(il)],
            cfg.lm,
            inp_pos,
            w.tslm.rope_short_factors,
            impl_->tslm_cache.k_cache[static_cast<size_t>(il)],
            impl_->tslm_cache.v_cache[static_cast<size_t>(il)],
            inp_mask,
            T_pre, 1, T_pre, true);
    }
    h_tslm = ggml_rms_norm(pc, h_tslm, cfg.lm.rms_norm_eps);
    h_tslm = ggml_mul(pc, h_tslm, w.tslm.norm);

    struct ggml_tensor * enc_out = h_tslm;
    struct ggml_tensor * res_feat_part = nullptr;
    if (has_audio) {
        struct ggml_tensor * fsq_h = add_linear_bias(pc, w.fsq_in_w, w.fsq_in_b, enc_out);
        fsq_h = ggml_map_custom1(pc, fsq_h, fsq_tanh_round_custom_op, GGML_N_TASKS_MAX, &impl_->fsq_params);
        fsq_h = add_linear_bias(pc, w.fsq_out_w, w.fsq_out_b, fsq_h);

        enc_out = ggml_add(
            pc,
            ggml_mul(pc, fsq_h, inp_feat_mask),
            ggml_mul(pc, enc_out, inp_text_mask));
        res_feat_part = ggml_mul(pc, inp_audio_emb, inp_feat_mask);
    } else {
        res_feat_part = inp_zeros;
    }

    struct ggml_tensor * res_cat = ggml_concat(pc, enc_out, res_feat_part, 0); // [4096, T_pre]
    struct ggml_tensor * h_ralm = add_linear_bias(pc, w.fusion_concat_w, w.fusion_concat_b, res_cat);

    for (int32_t il = 0; il < cfg.ralm.num_hidden_layers; ++il) {
        h_ralm = build_minicpm_layer(
            pc, pg, h_ralm,
            w.ralm.layers[static_cast<size_t>(il)],
            cfg.ralm,
            inp_pos,
            nullptr,
            impl_->ralm_cache.k_cache[static_cast<size_t>(il)],
            impl_->ralm_cache.v_cache[static_cast<size_t>(il)],
            inp_mask,
            T_pre, 1, T_pre, true);
    }
    h_ralm = ggml_rms_norm(pc, h_ralm, cfg.ralm.rms_norm_eps);
    h_ralm = ggml_mul(pc, h_ralm, w.ralm.norm);

    // Slice final token (T_pre - 1)
    struct ggml_tensor * last_lm = ggml_view_2d(
        pc, enc_out, lm_h, 1, enc_out->nb[1], static_cast<size_t>(T_pre - 1) * enc_out->nb[1]);
    struct ggml_tensor * last_res = ggml_view_2d(
        pc, h_ralm, lm_h, 1, h_ralm->nb[1], static_cast<size_t>(T_pre - 1) * h_ralm->nb[1]);

    struct ggml_tensor * dit_lm = add_linear_bias(pc, w.lm_to_dit_w, w.lm_to_dit_b, last_lm);
    struct ggml_tensor * dit_res = add_linear_bias(pc, w.res_to_dit_w, w.res_to_dit_b, last_res);
    struct ggml_tensor * dit_mu = ggml_concat(pc, dit_lm, dit_res, 1); // [1024, 2]
    ggml_set_output(dit_mu);
    ggml_build_forward_expand(pg, dit_mu);

    struct ggml_tensor * stop_h = add_linear_bias(pc, w.stop_proj_w, w.stop_proj_b, last_lm);
    stop_h = ggml_silu(pc, stop_h);
    struct ggml_tensor * stop_logits = ggml_mul_mat(pc, w.stop_head_w, stop_h);
    ggml_set_output(stop_logits);
    ggml_build_forward_expand(pg, stop_logits);

    if (!ggml_gallocr_alloc_graph(impl_->prefill_galloc, pg)) {
        ggml_free(pc);
        err = "Failed to allocate prefill graph";
        return false;
    }

    // Upload inputs
    std::vector<int32_t> pos_vec(static_cast<size_t>(T_pre));
    std::vector<int32_t> safe_text_ids(static_cast<size_t>(T_pre));
    std::vector<float> tmask_f32(static_cast<size_t>(T_pre));
    std::vector<float> amask_f32(static_cast<size_t>(T_pre));
    for (int32_t t = 0; t < T_pre; ++t) {
        pos_vec[static_cast<size_t>(t)] = t;
        int32_t tid = text_mask[static_cast<size_t>(t)] ? text_tokens[static_cast<size_t>(t)] : 0;
        if (tid < 0 || tid >= cfg.lm.vocab_size) {
            tid = 0;
        }
        safe_text_ids[static_cast<size_t>(t)] = tid;
        tmask_f32[static_cast<size_t>(t)] = text_mask[static_cast<size_t>(t)] ? 1.0f : 0.0f;
        amask_f32[static_cast<size_t>(t)] = audio_mask[static_cast<size_t>(t)] ? 1.0f : 0.0f;
    }

    std::vector<ggml_fp16_t> mask_f16(static_cast<size_t>(T_pre) * T_pre);
    const ggml_fp16_t zero16 = ggml_fp32_to_fp16(0.0f);
    const ggml_fp16_t ninf16 = ggml_fp32_to_fp16(-INFINITY);
    for (int32_t q = 0; q < T_pre; ++q) {
        ggml_fp16_t * row = mask_f16.data() + static_cast<size_t>(q) * T_pre;
        for (int32_t k = 0; k < T_pre; ++k) {
            row[k] = (k <= q) ? zero16 : ninf16;
        }
    }

    ggml_backend_tensor_set(inp_text_ids, safe_text_ids.data(), 0, safe_text_ids.size() * sizeof(int32_t));
    ggml_backend_tensor_set(inp_pos, pos_vec.data(), 0, pos_vec.size() * sizeof(int32_t));
    ggml_backend_tensor_set(inp_mask, mask_f16.data(), 0, mask_f16.size() * sizeof(ggml_fp16_t));

    if (has_audio) {
        ggml_backend_tensor_set(inp_text_mask, tmask_f32.data(), 0, tmask_f32.size() * sizeof(float));
        ggml_backend_tensor_set(inp_audio_emb, prefill_audio_embeds.data(), 0,
                                prefill_audio_embeds.size() * sizeof(float));
        ggml_backend_tensor_set(inp_feat_mask, amask_f32.data(), 0, amask_f32.size() * sizeof(float));
    } else {
        std::vector<float> z(static_cast<size_t>(T_pre) * lm_h, 0.0f);
        ggml_backend_tensor_set(inp_zeros, z.data(), 0, z.size() * sizeof(float));
    }

    if (ggml_backend_graph_compute(impl_->backend, pg) != GGML_STATUS_SUCCESS) {
        ggml_free(pc);
        err = "Failed to compute VoxCPM2 prefill graph";
        return false;
    }

    out_dit_mu.resize(static_cast<size_t>(cfg.locdit.hidden_size) * 2);
    ggml_backend_tensor_get(dit_mu, out_dit_mu.data(), 0, out_dit_mu.size() * sizeof(float));

    float stop_out[2] = {0.0f, 0.0f};
    ggml_backend_tensor_get(stop_logits, stop_out, 0, sizeof(stop_out));
    out_stop_flag = (stop_out[1] > stop_out[0]) ? 1 : 0;

    impl_->tslm_cache.n_used = T_pre;
    impl_->ralm_cache.n_used = T_pre;

    ggml_free(pc);
    return true;
}

bool VoxCPM2TransformerEngine::solve_cfm(
    const float * dit_mu_2048,
    const float * cond_patch_4x64,
    const float * noise_4x64,
    int32_t n_timesteps,
    float cfg_value,
    std::vector<float> & out_patch_4x64,
    std::string & err) {
    if (!impl_) { err = "Engine not initialized"; return false; }
    if (!impl_->ensure_cfm_supergraph(n_timesteps, cfg_value, err)) {
        return false;
    }

    auto & cg = impl_->cfm_cache;
    const size_t patch_bytes = static_cast<size_t>(impl_->cfg.patch_size) * impl_->cfg.feat_dim * sizeof(float);
    const size_t mu_bytes = static_cast<size_t>(impl_->cfg.locdit.hidden_size) * 2 * sizeof(float);

    ggml_backend_tensor_set(cg.inp_x_init, noise_4x64, 0, patch_bytes);
    ggml_backend_tensor_set(cg.inp_mu, dit_mu_2048, 0, mu_bytes);
    ggml_backend_tensor_set(cg.inp_cond, cond_patch_4x64, 0, patch_bytes);

    if (ggml_backend_graph_compute(impl_->backend, cg.gf) != GGML_STATUS_SUCCESS) {
        err = "Failed to compute LocDiT CFM supergraph";
        return false;
    }

    out_patch_4x64.resize(static_cast<size_t>(impl_->cfg.patch_size) * impl_->cfg.feat_dim);
    ggml_backend_tensor_get(cg.out_patch, out_patch_4x64.data(), 0, patch_bytes);
    return true;
}

bool VoxCPM2TransformerEngine::run_ar_step(
    const float * pred_patch_4x64,
    int32_t n_past,
    std::vector<float> & out_dit_mu,
    int32_t & out_stop_flag,
    std::string & err) {
    if (!impl_) { err = "Engine not initialized"; return false; }
    const auto & cfg = impl_->cfg;
    const auto & w = impl_->weights;

    if (n_past >= impl_->tslm_cache.n_ctx || n_past >= impl_->ralm_cache.n_ctx) {
        err = "KV cache capacity exceeded";
        return false;
    }

    struct ggml_init_params sp = { impl_->step_meta.size(), impl_->step_meta.data(), true };
    struct ggml_context * sc = ggml_init(sp);
    struct ggml_cgraph * sg = ggml_new_graph_custom(sc, kMaxArGraphNodes, false);

    struct ggml_tensor * inp_patch = ggml_new_tensor_2d(sc, GGML_TYPE_F32, cfg.feat_dim, cfg.patch_size);
    ggml_set_input(inp_patch);

    struct ggml_tensor * inp_pos5 = ggml_new_tensor_1d(sc, GGML_TYPE_I32, 1 + cfg.patch_size);
    ggml_set_input(inp_pos5);

    struct ggml_tensor * inp_pos1 = ggml_new_tensor_1d(sc, GGML_TYPE_I32, 1);
    ggml_set_input(inp_pos1);

    // 1. LocEnc(1 patch -> [1024, 5] -> CLS -> [2048, 1])
    struct ggml_tensor * p_proj = add_linear_bias(sc, w.locenc_in_proj_w, w.locenc_in_proj_b, inp_patch);
    struct ggml_tensor * cls_tok = ggml_reshape_2d(sc, w.locenc_special_token, cfg.locenc.hidden_size, 1);
    struct ggml_tensor * loc_h = ggml_concat(sc, cls_tok, p_proj, 1); // [1024, 5]

    for (int32_t il = 0; il < cfg.locenc.num_hidden_layers; ++il) {
        loc_h = build_minicpm_layer(
            sc, sg, loc_h,
            w.locenc.layers[static_cast<size_t>(il)],
            cfg.locenc,
            inp_pos5,
            w.locenc.rope_short_factors,
            nullptr, nullptr, nullptr,
            1 + cfg.patch_size, 1, 1 + cfg.patch_size, false);
    }
    loc_h = ggml_rms_norm(sc, loc_h, cfg.locenc.rms_norm_eps);
    loc_h = ggml_mul(sc, loc_h, w.locenc.norm);
    struct ggml_tensor * loc_cls = ggml_view_2d(sc, loc_h, cfg.locenc.hidden_size, 1, loc_h->nb[1], 0);
    struct ggml_tensor * curr_embed = add_linear_bias(sc, w.enc_to_lm_w, w.enc_to_lm_b, loc_cls); // [2048, 1]

    // 2. TSLM(28L) 1-token step with F16 KV cache
    const int32_t n_kv_view = n_past + 1;
    struct ggml_tensor * h_tslm = curr_embed;
    for (int32_t il = 0; il < cfg.lm.num_hidden_layers; ++il) {
        h_tslm = build_minicpm_layer(
            sc, sg, h_tslm,
            w.tslm.layers[static_cast<size_t>(il)],
            cfg.lm,
            inp_pos1,
            w.tslm.rope_short_factors,
            impl_->tslm_cache.k_cache[static_cast<size_t>(il)],
            impl_->tslm_cache.v_cache[static_cast<size_t>(il)],
            nullptr,
            1, 1, n_kv_view, true);
    }
    h_tslm = ggml_rms_norm(sc, h_tslm, cfg.lm.rms_norm_eps);
    h_tslm = ggml_mul(sc, h_tslm, w.tslm.norm);

    // 3. FSQ
    struct ggml_tensor * lm_hidden = add_linear_bias(sc, w.fsq_in_w, w.fsq_in_b, h_tslm);
    lm_hidden = ggml_map_custom1(
        sc, lm_hidden, fsq_tanh_round_custom_op, GGML_N_TASKS_MAX, &impl_->fsq_params);
    lm_hidden = add_linear_bias(sc, w.fsq_out_w, w.fsq_out_b, lm_hidden);

    // 4. Residual Fusion + RALM(8L, no_rope)
    struct ggml_tensor * res_cat = ggml_concat(sc, lm_hidden, curr_embed, 0); // [4096, 1]
    struct ggml_tensor * h_ralm = add_linear_bias(sc, w.fusion_concat_w, w.fusion_concat_b, res_cat);
    for (int32_t il = 0; il < cfg.ralm.num_hidden_layers; ++il) {
        h_ralm = build_minicpm_layer(
            sc, sg, h_ralm,
            w.ralm.layers[static_cast<size_t>(il)],
            cfg.ralm,
            inp_pos1,
            nullptr,
            impl_->ralm_cache.k_cache[static_cast<size_t>(il)],
            impl_->ralm_cache.v_cache[static_cast<size_t>(il)],
            nullptr,
            1, 1, n_kv_view, true);
    }
    h_ralm = ggml_rms_norm(sc, h_ralm, cfg.ralm.rms_norm_eps);
    h_ralm = ggml_mul(sc, h_ralm, w.ralm.norm);

    // 5. Outputs: dit_mu [1024, 2] + stop_logits [2]
    struct ggml_tensor * dit_lm = add_linear_bias(sc, w.lm_to_dit_w, w.lm_to_dit_b, lm_hidden);
    struct ggml_tensor * dit_res = add_linear_bias(sc, w.res_to_dit_w, w.res_to_dit_b, h_ralm);
    struct ggml_tensor * dit_mu = ggml_concat(sc, dit_lm, dit_res, 1);
    ggml_set_output(dit_mu);
    ggml_build_forward_expand(sg, dit_mu);

    struct ggml_tensor * stop_h = add_linear_bias(sc, w.stop_proj_w, w.stop_proj_b, lm_hidden);
    stop_h = ggml_silu(sc, stop_h);
    struct ggml_tensor * stop_logits = ggml_mul_mat(sc, w.stop_head_w, stop_h);
    ggml_set_output(stop_logits);
    ggml_build_forward_expand(sg, stop_logits);

    if (!ggml_gallocr_alloc_graph(impl_->step_galloc, sg)) {
        ggml_free(sc);
        err = "Failed to allocate AR step graph";
        return false;
    }

    ggml_backend_tensor_set(
        inp_patch, pred_patch_4x64, 0,
        static_cast<size_t>(cfg.patch_size) * cfg.feat_dim * sizeof(float));
    ggml_backend_tensor_set(inp_pos5, impl_->pos_5_host.data(), 0, 5 * sizeof(int32_t));
    ggml_backend_tensor_set(inp_pos1, &n_past, 0, sizeof(int32_t));

    if (ggml_backend_graph_compute(impl_->backend, sg) != GGML_STATUS_SUCCESS) {
        ggml_free(sc);
        err = "Failed to compute AR step graph";
        return false;
    }

    out_dit_mu.resize(static_cast<size_t>(cfg.locdit.hidden_size) * 2);
    ggml_backend_tensor_get(dit_mu, out_dit_mu.data(), 0, out_dit_mu.size() * sizeof(float));

    float stop_out[2] = {0.0f, 0.0f};
    ggml_backend_tensor_get(stop_logits, stop_out, 0, sizeof(stop_out));
    out_stop_flag = (stop_out[1] > stop_out[0]) ? 1 : 0;

    impl_->tslm_cache.n_used = n_past + 1;
    impl_->ralm_cache.n_used = n_past + 1;

    ggml_free(sc);
    return true;
}

} // namespace voxcpm2
