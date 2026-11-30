#include "voxcpm2_internal.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <random>
#include <string>
#include <sys/stat.h>
#include <vector>

namespace voxcpm2 {
namespace {

bool env_flag_set(const char * name) {
    const char * e = std::getenv(name);
    return e && e[0] != '\0' && e[0] != '0';
}

void voxcpm2_ggml_log_filtered(ggml_log_level level, const char * text, void * user_data) {
    (void) user_data;
    if (level == GGML_LOG_LEVEL_DEBUG && !env_flag_set("QWEN3_TTS_GGML_DEBUG")) {
        return;
    }
    if ((level == GGML_LOG_LEVEL_INFO || level == GGML_LOG_LEVEL_CONT) &&
        !env_flag_set("VOICECLI_DEBUG") && !env_flag_set("QWEN3_TTS_GGML_DEBUG")) {
        return;
    }
    if (text) {
        std::fputs(text, stderr);
        std::fflush(stderr);
    }
}

void configure_voxcpm2_ggml_logging_once() {
    static std::once_flag once;
    std::call_once(once, []() {
        ggml_log_set(voxcpm2_ggml_log_filtered, nullptr);
    });
}

bool stat_file_meta(const char * path, int64_t & out_size, int64_t & out_mtime) {
    struct stat st;
    if (!path || stat(path, &st) != 0) {
        out_size = -1;
        out_mtime = 0;
        return false;
    }
    out_size = static_cast<int64_t>(st.st_size);
    out_mtime = static_cast<int64_t>(st.st_mtime);
    return true;
}

int64_t now_ms() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               clk::now().time_since_epoch())
        .count();
}

bool debug_enabled() {
    const char * e = std::getenv("VOICECLI_DEBUG");
    return e && e[0] != '\0' && e[0] != '0';
}

char * dup_cstr(const std::string & s) {
    char * p = static_cast<char *>(std::malloc(s.size() + 1));
    if (p) {
        std::memcpy(p, s.data(), s.size());
        p[s.size()] = '\0';
    }
    return p;
}

uint64_t resolve_seed(int64_t requested) {
    if (requested >= 0) {
        return static_cast<uint64_t>(requested);
    }
    std::random_device rd;
    const uint64_t a = static_cast<uint64_t>(rd());
    const uint64_t b = static_cast<uint64_t>(
        std::chrono::high_resolution_clock::now().time_since_epoch().count());
    return a ^ (b * 0x9E3779B97F4A7C15ULL);
}

void build_prefill_sequence(
    const VoxCPM2Config & cfg,
    const VoxCPM2Tokenizer & tok,
    const std::string & target_text,
    const std::string & prompt_text,
    const std::vector<float> & ref_patches,
    int32_t n_ref_patches,
    const std::vector<float> & prompt_patches,
    int32_t n_prompt_patches,
    std::vector<int32_t> & out_text_tokens,
    std::vector<uint8_t> & out_text_mask,
    std::vector<uint8_t> & out_audio_mask,
    std::vector<float> & out_audio_patches,
    std::vector<float> & out_prefix_cond,
    std::vector<float> & out_cont_context_patches,
    int32_t & out_target_text_len,
    int32_t streaming_prefix_len) {
    const int32_t patch_elems = cfg.patch_size * cfg.feat_dim;

    const std::vector<int32_t> target_ids = tok.encode(target_text);
    out_target_text_len = static_cast<int32_t>(target_ids.size());

    std::string combined_text;
    if (n_prompt_patches > 0 && !prompt_text.empty()) {
        combined_text = prompt_text + target_text;
    } else {
        combined_text = target_text;
    }

    std::vector<int32_t> text_tokens = tok.encode(combined_text);
    text_tokens.push_back(cfg.audio_start_token_id);

    out_text_tokens.clear();
    out_text_mask.clear();
    out_audio_mask.clear();
    out_audio_patches.clear();
    out_cont_context_patches.clear();

    // 1. Optional isolated reference prefix: <|audio_prompt_start|> + ref_patches + <|audio_prompt_end|>
    if (n_ref_patches > 0) {
        out_text_tokens.push_back(cfg.ref_audio_start_token_id);
        out_text_mask.push_back(1);
        out_audio_mask.push_back(0);

        for (int32_t i = 0; i < n_ref_patches; ++i) {
            out_text_tokens.push_back(0);
            out_text_mask.push_back(0);
            out_audio_mask.push_back(1);
        }
        out_audio_patches.insert(
            out_audio_patches.end(),
            ref_patches.begin(),
            ref_patches.begin() + static_cast<size_t>(n_ref_patches) * patch_elems);

        out_text_tokens.push_back(cfg.ref_audio_end_token_id);
        out_text_mask.push_back(1);
        out_audio_mask.push_back(0);
    }

    // 2. Text tokens + <|audio_start|>
    for (int32_t tid : text_tokens) {
        out_text_tokens.push_back(tid);
        out_text_mask.push_back(1);
        out_audio_mask.push_back(0);
    }

    // 3. Optional continuation prompt patches at end of prefill
    if (n_prompt_patches > 0) {
        for (int32_t i = 0; i < n_prompt_patches; ++i) {
            out_text_tokens.push_back(0);
            out_text_mask.push_back(0);
            out_audio_mask.push_back(1);
        }
        out_audio_patches.insert(
            out_audio_patches.end(),
            prompt_patches.begin(),
            prompt_patches.begin() + static_cast<size_t>(n_prompt_patches) * patch_elems);

        // Initial DiT cond = last continuation patch
        out_prefix_cond.assign(
            prompt_patches.begin() + static_cast<size_t>(n_prompt_patches - 1) * patch_elems,
            prompt_patches.begin() + static_cast<size_t>(n_prompt_patches) * patch_elems);

        // Trailing context patches for click-free AudioVAE continuation decoding
        const int32_t ctx_patches = std::min<int32_t>(
            std::max<int32_t>(0, streaming_prefix_len - 1), n_prompt_patches);
        if (ctx_patches > 0) {
            out_cont_context_patches.assign(
                prompt_patches.begin() + static_cast<size_t>(n_prompt_patches - ctx_patches) * patch_elems,
                prompt_patches.begin() + static_cast<size_t>(n_prompt_patches) * patch_elems);
        }
    } else {
        // Zero-shot / Voice Design / Isolated Reference: initial DiT cond is zeros!
        out_prefix_cond.assign(static_cast<size_t>(patch_elems), 0.0f);
    }
}

voxcpm2_result_t run_synthesis_internal(
    voxcpm2_context * ctx,
    const char * text,
    const char * ref_audio_path,
    const char * prompt_audio_path,
    const char * prompt_text,
    const char * profile_path,
    voxcpm2_params_t params,
    voxcpm2_audio_chunk_callback chunk_cb,
    void * chunk_user_data) {
    voxcpm2_result_t res;
    std::memset(&res, 0, sizeof(res));
    res.sample_rate = ctx->cfg.vae.out_sample_rate;

    if (!ctx || !ctx->model_loaded || ctx->encoder_only) {
        ctx->last_error = "VoxCPM2 model is not loaded";
        res.error_msg = dup_cstr(ctx->last_error);
        return res;
    }
    if (!text || text[0] == '\0') {
        ctx->last_error = "Input text is empty";
        res.error_msg = dup_cstr(ctx->last_error);
        return res;
    }

    if (params.n_threads > 0) {
        qwen3_tts::set_cpu_thread_count(params.n_threads, true);
    }

    const int64_t t_start = now_ms();
    const auto & cfg = ctx->cfg;
    const int32_t patch_elems = cfg.patch_size * cfg.feat_dim;

    const int32_t min_len = std::max<int32_t>(0, params.min_patches);
    const int32_t max_patches_cfg = params.max_patches > 0 ? params.max_patches : 2000;
    const int32_t n_timesteps = params.inference_timesteps > 0 ? params.inference_timesteps : 10;
    const float cfg_value = params.cfg_value > 0.0f ? params.cfg_value : cfg.cfm_inference_cfg_rate;
    const float temp = params.temperature > 0.0f ? params.temperature : 1.0f;
    const int32_t stream_prefix = params.streaming_prefix_len > 0 ? params.streaming_prefix_len : 4;
    const float ratio_thresh = params.retry_badcase_ratio_threshold > 0.0f ? params.retry_badcase_ratio_threshold : 6.0f;
    const bool do_retry = (params.retry_badcase != 0) && (params.streaming == 0) && (chunk_cb == nullptr);
    const int32_t max_attempts = do_retry ? std::max<int32_t>(1, params.retry_badcase_max_times) : 1;

    std::vector<float> ref_patches, prompt_patches;
    int32_t n_ref_patches = 0, n_prompt_patches = 0;
    std::string effective_prompt_text = prompt_text ? prompt_text : "";

    std::string err;
    if (profile_path && profile_path[0] != '\0') {
        VoxCPM2VoiceProfile prof;
        if (!load_voice_profile(profile_path, prof, err)) {
            ctx->last_error = err;
            res.error_msg = dup_cstr(err);
            return res;
        }
        ref_patches = std::move(prof.ref_patches);
        n_ref_patches = prof.n_ref_patches;
        prompt_patches = std::move(prof.prompt_patches);
        n_prompt_patches = prof.n_prompt_patches;
        if (!prof.prompt_text.empty() && effective_prompt_text.empty()) {
            effective_prompt_text = prof.prompt_text;
        }
    } else {
        const bool same_audio =
            (ref_audio_path && ref_audio_path[0] != '\0' &&
             prompt_audio_path && prompt_audio_path[0] != '\0' &&
             std::strcmp(ref_audio_path, prompt_audio_path) == 0);

        int64_t ref_sz = -1, ref_mt = 0;
        int64_t prm_sz = -1, prm_mt = 0;
        const bool has_ref = (ref_audio_path && ref_audio_path[0] != '\0');
        const bool has_prm = (prompt_audio_path && prompt_audio_path[0] != '\0');
        const bool ref_stat_ok = has_ref && stat_file_meta(ref_audio_path, ref_sz, ref_mt);
        const bool prm_stat_ok = has_prm && stat_file_meta(prompt_audio_path, prm_sz, prm_mt);

        const bool ref_hit =
            has_ref && ref_stat_ok &&
            ctx->ref_encode_cache.path == ref_audio_path &&
            ctx->ref_encode_cache.pad_left == false &&
            ctx->ref_encode_cache.file_size == ref_sz &&
            ctx->ref_encode_cache.mtime_sec == ref_mt &&
            ctx->ref_encode_cache.n_patches > 0;

        const bool prm_hit =
            has_prm && prm_stat_ok &&
            ctx->prompt_encode_cache.path == prompt_audio_path &&
            ctx->prompt_encode_cache.pad_left == true &&
            ctx->prompt_encode_cache.file_size == prm_sz &&
            ctx->prompt_encode_cache.mtime_sec == prm_mt &&
            ctx->prompt_encode_cache.n_patches > 0;

        std::vector<float> shared_pcm16;
        bool shared_loaded = false;

        if (has_ref) {
            if (ref_hit) {
                ref_patches = ctx->ref_encode_cache.patches;
                n_ref_patches = ctx->ref_encode_cache.n_patches;
            } else {
                if (!load_audio_resample_16k_mono(ref_audio_path, shared_pcm16, err)) {
                    ctx->last_error = err;
                    res.error_msg = dup_cstr(err);
                    return res;
                }
                shared_loaded = true;
                if (!ctx->audiovae.encode(shared_pcm16.data(), static_cast<int32_t>(shared_pcm16.size()),
                                          false /*right pad*/, ref_patches, n_ref_patches, err)) {
                    ctx->last_error = err;
                    res.error_msg = dup_cstr(err);
                    return res;
                }
                if (ref_stat_ok) {
                    ctx->ref_encode_cache.path = ref_audio_path;
                    ctx->ref_encode_cache.pad_left = false;
                    ctx->ref_encode_cache.file_size = ref_sz;
                    ctx->ref_encode_cache.mtime_sec = ref_mt;
                    ctx->ref_encode_cache.patches = ref_patches;
                    ctx->ref_encode_cache.n_patches = n_ref_patches;
                }
            }
        }
        if (has_prm) {
            if (prm_hit) {
                prompt_patches = ctx->prompt_encode_cache.patches;
                n_prompt_patches = ctx->prompt_encode_cache.n_patches;
            } else {
                const std::vector<float> * pcm_ptr = &shared_pcm16;
                std::vector<float> prm_pcm16;
                if (!same_audio || !shared_loaded) {
                    if (!load_audio_resample_16k_mono(prompt_audio_path, prm_pcm16, err)) {
                        ctx->last_error = err;
                        res.error_msg = dup_cstr(err);
                        return res;
                    }
                    pcm_ptr = &prm_pcm16;
                }
                if (!ctx->audiovae.encode(pcm_ptr->data(), static_cast<int32_t>(pcm_ptr->size()),
                                          true /*left pad*/, prompt_patches, n_prompt_patches, err)) {
                    ctx->last_error = err;
                    res.error_msg = dup_cstr(err);
                    return res;
                }
                if (prm_stat_ok) {
                    ctx->prompt_encode_cache.path = prompt_audio_path;
                    ctx->prompt_encode_cache.pad_left = true;
                    ctx->prompt_encode_cache.file_size = prm_sz;
                    ctx->prompt_encode_cache.mtime_sec = prm_mt;
                    ctx->prompt_encode_cache.patches = prompt_patches;
                    ctx->prompt_encode_cache.n_patches = n_prompt_patches;
                }
            }
        }
    }

    std::vector<int32_t> prefill_tokens;
    std::vector<uint8_t> prefill_tmask, prefill_amask;
    std::vector<float> prefill_audio_patches, init_cond_patch, cont_ctx_patches;
    int32_t target_text_len = 0;

    build_prefill_sequence(
        cfg, ctx->tokenizer, text, effective_prompt_text,
        ref_patches, n_ref_patches, prompt_patches, n_prompt_patches,
        prefill_tokens, prefill_tmask, prefill_amask, prefill_audio_patches,
        init_cond_patch, cont_ctx_patches, target_text_len, stream_prefix);

    const int32_t T_pre = static_cast<int32_t>(prefill_tokens.size());
    const int32_t ratio_cap = static_cast<int32_t>(
        static_cast<float>(std::max<int32_t>(1, target_text_len)) * ratio_thresh + 10.0f);
    const int32_t max_len = std::min<int32_t>(max_patches_cfg, ratio_cap);
    const int32_t needed_ctx = std::min<int32_t>(cfg.max_length, T_pre + max_len + 4);

    if (!ctx->transformer.ensure_kv_caches(needed_ctx, err)) {
        ctx->last_error = err;
        res.error_msg = dup_cstr(err);
        return res;
    }

    std::vector<float> generated_patches;
    int32_t n_generated = 0;
    int64_t t_prefill_ms = 0, t_dit_ms = 0, t_gen_ms = 0, t_vocode_ms = 0;
    std::vector<float> stream_pcm;

    uint64_t current_seed = resolve_seed(params.seed);

    for (int32_t attempt = 0; attempt < max_attempts; ++attempt) {
        if (ctx->progress_cb) {
            ctx->progress_cb(0 /*PREFILL*/, 0, 1, ctx->progress_user_data);
        }

        const int64_t tp0 = now_ms();
        std::vector<float> dit_mu;
        int32_t stop_flag = 0;
        if (!ctx->transformer.run_prefill(
                prefill_tokens, prefill_tmask, prefill_amask, prefill_audio_patches,
                dit_mu, stop_flag, err)) {
            ctx->last_error = err;
            res.error_msg = dup_cstr(err);
            return res;
        }
        t_prefill_ms = now_ms() - tp0;

        std::mt19937_64 rng(current_seed + static_cast<uint64_t>(attempt));
        std::normal_distribution<float> norm01(0.0f, 1.0f);

        std::vector<float> cond_patch = init_cond_patch;
        std::vector<float> noise(static_cast<size_t>(patch_elems));
        std::vector<float> pred_patch;
        generated_patches.clear();
        generated_patches.reserve(static_cast<size_t>(std::min<int32_t>(max_len, 256)) * patch_elems);

        const bool is_streaming = (params.streaming != 0 || chunk_cb != nullptr);
        if (is_streaming) {
            stream_pcm.clear();
            ctx->audiovae.reset_stream_state();
            // Warm up continuation context through streaming AudioVAE if present
            const int32_t ctx_patches = static_cast<int32_t>(cont_ctx_patches.size()) / patch_elems;
            std::vector<float> discard;
            for (int32_t ci = 0; ci < ctx_patches; ++ci) {
                if (!ctx->audiovae.decode_single_patch(
                        cont_ctx_patches.data() + static_cast<size_t>(ci) * patch_elems,
                        ctx->backend, discard, err)) {
                    ctx->last_error = err;
                    res.error_msg = dup_cstr(err);
                    return res;
                }
            }
        }

        t_dit_ms = 0;
        t_gen_ms = 0;
        n_generated = 0;
        int32_t n_past = T_pre;
        bool aborted_by_cb = false;

        for (int32_t step = 0; step < max_len; ++step) {
            for (int32_t k = 0; k < patch_elems; ++k) {
                noise[static_cast<size_t>(k)] = norm01(rng) * temp;
            }

            const int64_t td0 = now_ms();
            if (!ctx->transformer.solve_cfm(
                    dit_mu.data(), cond_patch.data(), noise.data(),
                    n_timesteps, cfg_value, pred_patch, err)) {
                ctx->last_error = err;
                res.error_msg = dup_cstr(err);
                return res;
            }
            t_dit_ms += (now_ms() - td0);

            generated_patches.insert(generated_patches.end(), pred_patch.begin(), pred_patch.end());
            cond_patch = pred_patch;
            ++n_generated;

            if (ctx->progress_cb) {
                ctx->progress_cb(
                    1 /*GENERATE*/,
                    n_generated,
                    is_streaming ? -1 : max_len,
                    ctx->progress_user_data);
            }

            if (is_streaming) {
                const int64_t tv0 = now_ms();
                std::vector<float> patch_pcm;
                if (!ctx->audiovae.decode_single_patch(pred_patch.data(), ctx->backend, patch_pcm, err)) {
                    ctx->last_error = err;
                    res.error_msg = dup_cstr(err);
                    return res;
                }
                t_vocode_ms += (now_ms() - tv0);
                stream_pcm.insert(stream_pcm.end(), patch_pcm.begin(), patch_pcm.end());
                if (chunk_cb) {
                    if (chunk_cb(patch_pcm.data(), static_cast<int32_t>(patch_pcm.size()),
                                 cfg.vae.out_sample_rate, chunk_user_data) == 0) {
                        aborted_by_cb = true;
                        break;
                    }
                }
            }

            if (step > min_len && stop_flag == 1) {
                break;
            }
            if (step + 1 >= max_len) {
                break;
            }

            const int64_t tg0 = now_ms();
            if (!ctx->transformer.run_ar_step(
                    pred_patch.data(), n_past, dit_mu, stop_flag, err)) {
                ctx->last_error = err;
                res.error_msg = dup_cstr(err);
                return res;
            }
            t_gen_ms += (now_ms() - tg0);
            ++n_past;
        }

        if (aborted_by_cb) {
            break;
        }

        const bool is_badcase =
            do_retry &&
            target_text_len > 0 &&
            (static_cast<float>(n_generated) >= static_cast<float>(target_text_len) * ratio_thresh);
        if (!is_badcase || attempt + 1 >= max_attempts) {
            break;
        }
        if (debug_enabled()) {
            std::fprintf(stderr, "  [VoxCPM2] Badcase ratio %.2f (%d patches / %d text tokens), retrying with new seed...\n",
                         static_cast<double>(n_generated) / std::max(1, target_text_len),
                         n_generated, target_text_len);
        }
    }

    const bool is_streaming = (params.streaming != 0 || chunk_cb != nullptr);
    std::vector<float> final_pcm;
    if (is_streaming) {
        final_pcm = std::move(stream_pcm);
    } else {
        const int32_t ctx_patches = static_cast<int32_t>(cont_ctx_patches.size()) / patch_elems;
        std::vector<float> decode_input;
        if (ctx_patches > 0) {
            decode_input.reserve(cont_ctx_patches.size() + generated_patches.size());
            decode_input.insert(decode_input.end(), cont_ctx_patches.begin(), cont_ctx_patches.end());
            decode_input.insert(decode_input.end(), generated_patches.begin(), generated_patches.end());
        } else {
            decode_input = std::move(generated_patches);
        }

        const int64_t tv0 = now_ms();
        std::vector<float> full_pcm;
        if (!ctx->audiovae.decode_patches(
                decode_input.data(), ctx_patches + n_generated, ctx->backend, full_pcm,
                ctx->progress_cb, ctx->progress_user_data, err)) {
            ctx->last_error = err;
            res.error_msg = dup_cstr(err);
            return res;
        }
        t_vocode_ms = now_ms() - tv0;

        const size_t skip_samples =
            static_cast<size_t>(ctx_patches) * cfg.patch_size * cfg.vae.decode_chunk_size;
        if (skip_samples > 0 && full_pcm.size() > skip_samples) {
            final_pcm.assign(full_pcm.begin() + static_cast<std::ptrdiff_t>(skip_samples), full_pcm.end());
        } else {
            final_pcm = std::move(full_pcm);
        }
    }

    if (ctx->progress_cb) {
        ctx->progress_cb(3 /*DONE*/, n_generated * 4, n_generated * 4, ctx->progress_user_data);
    }

    const int64_t t_total = now_ms() - t_start;
    if (debug_enabled()) {
        const double audio_sec = static_cast<double>(final_pcm.size()) / static_cast<double>(cfg.vae.out_sample_rate);
        std::fprintf(stderr,
                     "  [VoxCPM2 Debug] patches=%d (%.2fs @ 48kHz) | prefill=%lldms | dit=%lldms | ar_lm=%lldms | vocode=%lldms | total=%lldms (%.2fx RT)\n",
                     n_generated, audio_sec,
                     static_cast<long long>(t_prefill_ms),
                     static_cast<long long>(t_dit_ms),
                     static_cast<long long>(t_gen_ms),
                     static_cast<long long>(t_vocode_ms),
                     static_cast<long long>(t_total),
                     t_total > 0 ? (audio_sec * 1000.0 / static_cast<double>(t_total)) : 0.0);
    }

    res.audio_len = static_cast<int32_t>(final_pcm.size());
    res.audio = static_cast<float *>(std::malloc(final_pcm.size() * sizeof(float)));
    if (!res.audio && !final_pcm.empty()) {
        ctx->last_error = "Out of memory allocating output PCM";
        res.error_msg = dup_cstr(ctx->last_error);
        return res;
    }
    if (!final_pcm.empty()) {
        std::memcpy(res.audio, final_pcm.data(), final_pcm.size() * sizeof(float));
    }
    res.sample_rate = cfg.vae.out_sample_rate;
    res.success = 1;
    res.t_total_ms = t_total;
    res.t_prefill_ms = t_prefill_ms;
    res.t_gen_ms = t_gen_ms;
    res.t_dit_ms = t_dit_ms;
    res.t_vocode_ms = t_vocode_ms;
    res.patches_generated = n_generated;
    return res;
}

} // namespace
} // namespace voxcpm2

extern "C" {

voxcpm2_params_t voxcpm2_default_params(void) {
    voxcpm2_params_t p;
    std::memset(&p, 0, sizeof(p));
    p.max_patches = 2000;
    p.min_patches = 2;
    p.inference_timesteps = 10;
    p.cfg_value = 2.0f;
    p.temperature = 1.0f;
    p.seed = -1;
    p.retry_badcase = 1;
    p.retry_badcase_max_times = 3;
    p.retry_badcase_ratio_threshold = 6.0f;
    p.n_threads = 0;
    p.streaming = 0;
    p.streaming_prefix_len = 4;
    return p;
}

voxcpm2_context_t * voxcpm2_init(void) {
    voxcpm2::configure_voxcpm2_ggml_logging_once();
    auto * ctx = new voxcpm2_context();
    std::string err;
    ctx->backend = qwen3_tts::init_preferred_backend("voxcpm2", &err);
    if (!ctx->backend) {
        ctx->last_error = err.empty() ? "Failed to initialize GGML CPU backend" : err;
    }
    return ctx;
}

void voxcpm2_free(voxcpm2_context_t * ctx) {
    if (!ctx) return;
    ctx->transformer.reset();
    ctx->audiovae.reset();
    if (ctx->backend) {
        qwen3_tts::release_preferred_backend(ctx->backend);
        ctx->backend = nullptr;
    }
    delete ctx;
}

static int32_t load_internal(voxcpm2_context_t * ctx, const char * gguf_path, bool encoder_only) {
    if (!ctx || !gguf_path) return 0;
    if (!ctx->backend) {
        std::string berr;
        ctx->backend = qwen3_tts::init_preferred_backend("voxcpm2", &berr);
        if (!ctx->backend) {
            ctx->last_error = berr;
            return 0;
        }
    }

    ctx->transformer.reset();
    ctx->audiovae.reset();
    ctx->ref_encode_cache = voxcpm2_context::CachedEncodedAudio{};
    ctx->prompt_encode_cache = voxcpm2_context::CachedEncodedAudio{};
    ctx->model_loaded = false;
    ctx->encoder_only = encoder_only;

    voxcpm2::VoxCPM2ModelWeights mweights;
    voxcpm2::AudioVAEWeights vweights;
    std::string err;
    if (!voxcpm2::load_voxcpm2_gguf(
            gguf_path, encoder_only, ctx->backend,
            ctx->cfg, ctx->tokenizer, mweights, vweights, err)) {
        ctx->last_error = err;
        return 0;
    }

    if (!ctx->audiovae.init_weights_and_state(ctx->cfg.vae, std::move(vweights), ctx->backend, err)) {
        voxcpm2::free_voxcpm2_model_weights(mweights);
        ctx->last_error = err;
        return 0;
    }

    if (!encoder_only) {
        if (!ctx->transformer.init(ctx->cfg, std::move(mweights), ctx->backend, err)) {
            ctx->audiovae.reset();
            ctx->last_error = err;
            return 0;
        }
    }

    ctx->model_path = gguf_path;
    ctx->model_loaded = true;
    ctx->last_error.clear();
    return 1;
}

int32_t voxcpm2_load_model(voxcpm2_context_t * ctx, const char * gguf_path) {
    return load_internal(ctx, gguf_path, false);
}

int32_t voxcpm2_load_encoder_only(voxcpm2_context_t * ctx, const char * gguf_path) {
    return load_internal(ctx, gguf_path, true);
}

void voxcpm2_set_phase_progress_callback(
    voxcpm2_context_t * ctx,
    voxcpm2_phase_progress_callback cb,
    void * user_data) {
    if (!ctx) return;
    ctx->progress_cb = cb;
    ctx->progress_user_data = user_data;
}

voxcpm2_result_t voxcpm2_synthesize(
    voxcpm2_context_t * ctx,
    const char * text,
    voxcpm2_params_t params) {
    return voxcpm2::run_synthesis_internal(
        ctx, text, nullptr, nullptr, nullptr, nullptr, params, nullptr, nullptr);
}

voxcpm2_result_t voxcpm2_synthesize_clone(
    voxcpm2_context_t * ctx,
    const char * text,
    const char * ref_audio_path,
    const char * prompt_audio_path,
    const char * prompt_text,
    voxcpm2_params_t params) {
    return voxcpm2::run_synthesis_internal(
        ctx, text, ref_audio_path, prompt_audio_path, prompt_text, nullptr, params, nullptr, nullptr);
}

voxcpm2_result_t voxcpm2_synthesize_with_profile(
    voxcpm2_context_t * ctx,
    const char * text,
    const char * profile_path,
    voxcpm2_params_t params) {
    return voxcpm2::run_synthesis_internal(
        ctx, text, nullptr, nullptr, nullptr, profile_path, params, nullptr, nullptr);
}

voxcpm2_result_t voxcpm2_synthesize_streaming(
    voxcpm2_context_t * ctx,
    const char * text,
    const char * ref_audio_path,
    const char * prompt_audio_path,
    const char * prompt_text,
    const char * profile_path,
    voxcpm2_params_t params,
    voxcpm2_audio_chunk_callback chunk_cb,
    void * user_data) {
    params.streaming = 1;
    return voxcpm2::run_synthesis_internal(
        ctx, text, ref_audio_path, prompt_audio_path, prompt_text, profile_path, params,
        chunk_cb, user_data);
}

int32_t voxcpm2_extract_profile(
    voxcpm2_context_t * ctx,
    const char * ref_audio_path,
    const char * prompt_audio_path,
    const char * prompt_text,
    const char * output_profile_path) {
    if (!ctx || !ctx->model_loaded || !output_profile_path) return 0;

    voxcpm2::VoxCPM2VoiceProfile prof;
    prof.patch_size = ctx->cfg.patch_size;
    prof.feat_dim = ctx->cfg.feat_dim;
    std::string err;

    if (ref_audio_path && ref_audio_path[0] != '\0') {
        std::vector<float> pcm16;
        if (!voxcpm2::load_audio_resample_16k_mono(ref_audio_path, pcm16, err) ||
            !ctx->audiovae.encode(pcm16.data(), static_cast<int32_t>(pcm16.size()),
                                  false, prof.ref_patches, prof.n_ref_patches, err)) {
            ctx->last_error = err;
            return 0;
        }
    }

    if (prompt_audio_path && prompt_audio_path[0] != '\0') {
        std::vector<float> pcm16;
        if (!voxcpm2::load_audio_resample_16k_mono(prompt_audio_path, pcm16, err) ||
            !ctx->audiovae.encode(pcm16.data(), static_cast<int32_t>(pcm16.size()),
                                  true, prof.prompt_patches, prof.n_prompt_patches, err)) {
            ctx->last_error = err;
            return 0;
        }
        prof.prompt_text = prompt_text ? prompt_text : "";
    }

    if (prof.n_ref_patches > 0 && prof.n_prompt_patches > 0) {
        prof.mode = "ref_continuation";
    } else if (prof.n_prompt_patches > 0) {
        prof.mode = "continuation";
    } else if (prof.n_ref_patches > 0) {
        prof.mode = "reference";
    } else {
        ctx->last_error = "No reference or prompt audio provided for profile extraction";
        return 0;
    }

    if (!voxcpm2::save_voice_profile(output_profile_path, prof, err)) {
        ctx->last_error = err;
        return 0;
    }
    return 1;
}

void voxcpm2_free_result(voxcpm2_result_t result) {
    if (result.audio) std::free(result.audio);
    if (result.error_msg) std::free(result.error_msg);
}

const char * voxcpm2_get_last_error(const voxcpm2_context_t * ctx) {
    return (ctx && !ctx->last_error.empty()) ? ctx->last_error.c_str() : "";
}

void voxcpm2_free_string(char * str) {
    if (str) std::free(str);
}

} // extern "C"
