#ifndef VOXCPM2_C_H
#define VOXCPM2_C_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct voxcpm2_context voxcpm2_context_t;

typedef struct {
    int32_t max_patches;                // Max AR patches per generation (default: 2000)
    int32_t min_patches;                // Min AR patches before stop head can stop (default: 2)
    int32_t inference_timesteps;        // CFM Euler steps (default: 10)
    float cfg_value;                    // Classifier-free guidance scale (default: 2.0f)
    float temperature;                  // CFM initial noise scale (default: 1.0f)
    int64_t seed;                       // RNG seed (< 0 => random entropy per call)
    int32_t retry_badcase;              // Retry if patches >= text_len * ratio (default: 1)
    int32_t retry_badcase_max_times;    // Max attempts including initial attempt (default: 3)
    float retry_badcase_ratio_threshold;// Default: 6.0f
    int32_t n_threads;                  // CPU threads (<= 0 => auto / shared pool)
    int32_t streaming;                  // Enable streaming decode callbacks (default: 0)
    int32_t streaming_prefix_len;       // Trailing prompt patches for continuation streaming (default: 4)
} voxcpm2_params_t;

typedef struct {
    float * audio;
    int32_t audio_len;
    int32_t sample_rate;                // 48000 Hz
    int32_t success;
    char * error_msg;
    int64_t t_total_ms;
    int64_t t_prefill_ms;
    int64_t t_gen_ms;
    int64_t t_dit_ms;
    int64_t t_vocode_ms;
    int32_t patches_generated;
} voxcpm2_result_t;

// Matches QWEN3_TTS_PHASE_* values (0=PREFILL, 1=GENERATE, 2=VOCODE, 3=DONE)
typedef void (*voxcpm2_phase_progress_callback)(int32_t phase, int32_t current, int32_t total, void * user_data);

// Return 1 to continue streaming, 0 to stop early
typedef int32_t (*voxcpm2_audio_chunk_callback)(
    const float * samples,
    int32_t n_samples,
    int32_t sample_rate,
    void * user_data
);

voxcpm2_params_t voxcpm2_default_params(void);

voxcpm2_context_t * voxcpm2_init(void);
void voxcpm2_free(voxcpm2_context_t * ctx);

int32_t voxcpm2_load_model(voxcpm2_context_t * ctx, const char * gguf_path);
int32_t voxcpm2_load_encoder_only(voxcpm2_context_t * ctx, const char * gguf_path);

void voxcpm2_set_phase_progress_callback(
    voxcpm2_context_t * ctx,
    voxcpm2_phase_progress_callback cb,
    void * user_data
);

voxcpm2_result_t voxcpm2_synthesize(
    voxcpm2_context_t * ctx,
    const char * text,
    voxcpm2_params_t params
);

voxcpm2_result_t voxcpm2_synthesize_clone(
    voxcpm2_context_t * ctx,
    const char * text,
    const char * ref_audio_path,
    const char * prompt_audio_path,
    const char * prompt_text,
    voxcpm2_params_t params
);

voxcpm2_result_t voxcpm2_synthesize_with_profile(
    voxcpm2_context_t * ctx,
    const char * text,
    const char * profile_path,
    voxcpm2_params_t params
);

voxcpm2_result_t voxcpm2_synthesize_streaming(
    voxcpm2_context_t * ctx,
    const char * text,
    const char * ref_audio_path,
    const char * prompt_audio_path,
    const char * prompt_text,
    const char * profile_path,
    voxcpm2_params_t params,
    voxcpm2_audio_chunk_callback chunk_cb,
    void * user_data
);

int32_t voxcpm2_extract_profile(
    voxcpm2_context_t * ctx,
    const char * ref_audio_path,
    const char * prompt_audio_path,
    const char * prompt_text,
    const char * output_profile_path
);

void voxcpm2_free_result(voxcpm2_result_t result);
const char * voxcpm2_get_last_error(const voxcpm2_context_t * ctx);
void voxcpm2_free_string(char * str);

// Header-only GGUF inspection: returns 1 if VoxCPM2 GGUF, 0 otherwise
int32_t voxcpm2_peek_model_arch(const char * gguf_path);

#ifdef __cplusplus
}
#endif

#endif // VOXCPM2_C_H
