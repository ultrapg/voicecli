#pragma once

#include "voxcpm2_c.h"
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "gguf.h"
#include "gguf_loader.h"

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

extern "C" {
int voicecli_get_active_simd_tier(void);
}

namespace voxcpm2 {

struct MiniCPM4Config {
    int32_t hidden_size = 2048;
    int32_t intermediate_size = 6144;
    int32_t num_attention_heads = 16;
    int32_t num_key_value_heads = 2;
    int32_t kv_channels = 128;
    int32_t num_hidden_layers = 28;
    int32_t vocab_size = 73448;
    int32_t max_position_embeddings = 32768;
    int32_t orig_max_position_embeddings = 32768;
    float rms_norm_eps = 1e-5f;
    float rope_theta = 10000.0f;
    float scale_emb = 12.0f;
    float scale_depth = 1.4f;
    int32_t dim_model_base = 256;
    bool use_mup = false;
    bool no_rope = false;
    std::vector<float> rope_short_factor;
    std::vector<float> rope_long_factor;
};

struct VoxCPM2AudioVAEConfig {
    int32_t encoder_dim = 128;
    std::vector<int32_t> encoder_rates = {2, 5, 8, 8};
    int32_t latent_dim = 64;
    int32_t decoder_dim = 2048;
    std::vector<int32_t> decoder_rates = {8, 6, 5, 2, 2, 2};
    std::vector<int32_t> sr_bin_boundaries = {20000, 30000, 40000};
    int32_t sample_rate = 16000;
    int32_t out_sample_rate = 48000;
    int32_t hop_length = 640;         // prod(encoder_rates)
    int32_t decode_chunk_size = 1920; // prod(decoder_rates)
};

struct VoxCPM2Config {
    MiniCPM4Config lm;
    MiniCPM4Config ralm;
    MiniCPM4Config locenc;
    MiniCPM4Config locdit;
    VoxCPM2AudioVAEConfig vae;

    int32_t patch_size = 4;
    int32_t feat_dim = 64;
    int32_t fsq_latent_dim = 512;
    int32_t fsq_scale = 9;
    int32_t max_length = 8192;

    float cfm_sigma_min = 1e-6f;
    float cfm_inference_cfg_rate = 2.0f;
    bool dit_mean_mode = false;

    int32_t bos_token_id = 1;
    int32_t eos_token_id = 2;
    int32_t audio_start_token_id = 101;
    int32_t audio_end_token_id = 102;
    int32_t ref_audio_start_token_id = 103;
    int32_t ref_audio_end_token_id = 104;
};

struct MiniCPMLayerWeights {
    struct ggml_tensor * attn_norm = nullptr;
    struct ggml_tensor * ffn_norm = nullptr;
    struct ggml_tensor * attn_q = nullptr;
    struct ggml_tensor * attn_k = nullptr;
    struct ggml_tensor * attn_v = nullptr;
    struct ggml_tensor * attn_qkv = nullptr; // Fused Q+K+V when types match
    struct ggml_tensor * attn_o = nullptr;
    struct ggml_tensor * ffn_gate = nullptr;
    struct ggml_tensor * ffn_up = nullptr;
    struct ggml_tensor * ffn_gate_up = nullptr; // Fused gate+up when types match
    struct ggml_tensor * ffn_down = nullptr;
};

struct TransformerWeights {
    struct ggml_tensor * embed_tokens = nullptr; // TSLM only
    struct ggml_tensor * norm = nullptr;
    struct ggml_tensor * rope_short_factors = nullptr;
    std::vector<MiniCPMLayerWeights> layers;
};

// AudioVAE V2 pre-folded weights stored in [C, T]-friendly layout
struct VAEFoldedConv {
    int32_t in_ch = 0;
    int32_t out_ch = 0;
    int32_t kernel = 0;
    int32_t stride = 1;
    int32_t dilation = 1;
    int32_t pad_left = 0;
    bool depthwise = false;
    // For depthwise: [out_ch, kernel] F32 (contiguous across C!).
    // For general/1x1 Conv1d: [kernel * in_ch, out_ch] stored in ggml_tensor (W_gemm).
    // For ConvTranspose1d: [in_ch, kernel * out_ch] stored in ggml_tensor (W_gemm).
    std::vector<float> host_dw_weight;
    std::vector<float> host_bias;
    struct ggml_tensor * w_gemm = nullptr;
    struct ggml_tensor * bias_tensor = nullptr;
};

struct VAEResidualUnit {
    std::vector<float> alpha1;
    std::vector<float> inv_alpha1;
    VAEFoldedConv conv1;
    std::vector<float> alpha2;
    std::vector<float> inv_alpha2;
    VAEFoldedConv conv2;
};

struct VAEDecoderBlock {
    int32_t input_ch = 0;
    int32_t output_ch = 0;
    int32_t stride = 1;
    std::vector<float> sr_scale;
    std::vector<float> sr_bias;
    std::vector<float> snake_alpha;
    std::vector<float> snake_inv_alpha;
    VAEFoldedConv upsample;
    std::vector<VAEResidualUnit> res_units;
};

struct VAEEncoderBlock {
    int32_t input_ch = 0;
    int32_t output_ch = 0;
    int32_t stride = 1;
    std::vector<VAEResidualUnit> res_units;
    std::vector<float> snake_alpha;
    std::vector<float> snake_inv_alpha;
    VAEFoldedConv downsample;
};

struct AudioVAEWeights {
    struct ggml_context * ctx = nullptr;
    ggml_backend_buffer_t buffer = nullptr;

    // Encoder
    bool encoder_loaded = false;
    VAEFoldedConv enc_first; // 1 -> 128, k=7
    std::vector<VAEEncoderBlock> enc_blocks; // 4 blocks
    VAEFoldedConv enc_fc_mu; // 2048 -> 64, k=3

    // Decoder
    bool decoder_loaded = false;
    VAEFoldedConv dec_first_dw; // 64 -> 64, k=7, depthwise
    VAEFoldedConv dec_first_pw; // 64 -> 2048, k=1
    std::vector<VAEDecoderBlock> dec_blocks; // 6 blocks
    std::vector<float> dec_final_alpha;
    std::vector<float> dec_final_inv_alpha;
    VAEFoldedConv dec_final_conv; // 32 -> 1, k=7
};

struct VoxCPM2ModelWeights {
    struct ggml_context * ctx = nullptr;
    ggml_backend_buffer_t buffer = nullptr;
    ggml_backend_buffer_t repack_buffer = nullptr;
    ggml_backend_buffer_t mmap_buffer = nullptr;
    std::shared_ptr<qwen3_tts::MappedFile> mapped_file;

    TransformerWeights tslm;
    TransformerWeights ralm;
    TransformerWeights locenc;
    TransformerWeights locdit;

    // LocEnc extras
    struct ggml_tensor * locenc_special_token = nullptr; // [1024]
    struct ggml_tensor * locenc_in_proj_w = nullptr;     // [64, 1024]
    struct ggml_tensor * locenc_in_proj_b = nullptr;     // [1024]

    // LocDiT extras
    struct ggml_tensor * locdit_in_proj_w = nullptr;     // [64, 1024]
    struct ggml_tensor * locdit_in_proj_b = nullptr;     // [1024]
    struct ggml_tensor * locdit_cond_proj_w = nullptr;   // [64, 1024]
    struct ggml_tensor * locdit_cond_proj_b = nullptr;   // [1024]
    struct ggml_tensor * locdit_out_proj_w = nullptr;    // [1024, 64]
    struct ggml_tensor * locdit_out_proj_b = nullptr;    // [64]
    struct ggml_tensor * locdit_time_mlp_w1 = nullptr;   // [1024, 1024]
    struct ggml_tensor * locdit_time_mlp_b1 = nullptr;   // [1024]
    struct ggml_tensor * locdit_time_mlp_w2 = nullptr;   // [1024, 1024]
    struct ggml_tensor * locdit_time_mlp_b2 = nullptr;   // [1024]
    struct ggml_tensor * locdit_dt_mlp_w1 = nullptr;     // [1024, 1024]
    struct ggml_tensor * locdit_dt_mlp_b1 = nullptr;     // [1024]
    struct ggml_tensor * locdit_dt_mlp_w2 = nullptr;     // [1024, 1024]
    struct ggml_tensor * locdit_dt_mlp_b2 = nullptr;     // [1024]
    struct ggml_tensor * locdit_dt_zero_emb = nullptr;   // precomputed [1024]

    // Projections, FSQ, Fusion, Stop
    struct ggml_tensor * fsq_in_w = nullptr;             // [2048, 512]
    struct ggml_tensor * fsq_in_b = nullptr;             // [512]
    struct ggml_tensor * fsq_out_w = nullptr;            // [512, 2048]
    struct ggml_tensor * fsq_out_b = nullptr;            // [2048]
    struct ggml_tensor * enc_to_lm_w = nullptr;          // [1024, 2048]
    struct ggml_tensor * enc_to_lm_b = nullptr;          // [2048]
    struct ggml_tensor * lm_to_dit_w = nullptr;          // [2048, 1024]
    struct ggml_tensor * lm_to_dit_b = nullptr;          // [1024]
    struct ggml_tensor * res_to_dit_w = nullptr;         // [2048, 1024]
    struct ggml_tensor * res_to_dit_b = nullptr;         // [1024]
    struct ggml_tensor * fusion_concat_w = nullptr;      // [4096, 2048]
    struct ggml_tensor * fusion_concat_b = nullptr;      // [2048]
    struct ggml_tensor * stop_proj_w = nullptr;          // [2048, 2048]
    struct ggml_tensor * stop_proj_b = nullptr;          // [2048]
    struct ggml_tensor * stop_head_w = nullptr;          // [2048, 2]

    // Reusable zero buffer [1024, 2] for uncond CFG branch
    struct ggml_tensor * zeros_1024x2 = nullptr;
};

struct VoxCPM2KVCache {
    struct ggml_context * ctx = nullptr;
    ggml_backend_buffer_t buffer = nullptr;
    std::vector<struct ggml_tensor *> k_cache;
    std::vector<struct ggml_tensor *> v_cache;
    int32_t n_ctx = 0;
    int32_t n_used = 0;
    int32_t n_layers = 0;
    int32_t n_kv_heads = 0;
    int32_t head_dim = 0;
};

// Text tokenizer
class VoxCPM2Tokenizer {
public:
    bool load_from_json(std::string_view tokenizer_json, std::string_view tokenizer_config_json, std::string & err);
    std::vector<int32_t> encode(const std::string & text) const;
    bool is_loaded() const { return loaded_; }
    int32_t vocab_size() const { return static_cast<int32_t>(id_to_token_.size()); }

private:
    struct Impl;
    std::shared_ptr<Impl> impl_;
    bool loaded_ = false;
    std::vector<std::string> id_to_token_;
};

// AudioVAE V2 runtime (implemented in voxcpm2_audiovae.cpp)
class AudioVAEV2Engine {
public:
    AudioVAEV2Engine();
    ~AudioVAEV2Engine();

    void reset();
    bool init_weights_and_state(const VoxCPM2AudioVAEConfig & cfg,
                                AudioVAEWeights && weights,
                                ggml_backend_t backend,
                                std::string & err);
    void reset_stream_state();

    // Encode 16 kHz mono PCM to [n_patches * 4 * 64] latents (row-major [patch, p, d])
    bool encode(const float * pcm_16k,
                int32_t n_samples,
                bool pad_left,
                std::vector<float> & out_patches,
                int32_t & out_n_patches,
                std::string & err);

    // Offline tiled decode: latents_patches is [n_patches, 4, 64] row-major
    bool decode_patches(const float * patches,
                        int32_t n_patches,
                        ggml_backend_t backend,
                        std::vector<float> & out_pcm_48k,
                        voxcpm2_phase_progress_callback progress_cb,
                        void * progress_user_data,
                        std::string & err);

    // Streaming single-patch decode (4 frames -> 7680 samples @ 48 kHz)
    bool decode_single_patch(const float * patch_4x64,
                             ggml_backend_t backend,
                             std::vector<float> & out_pcm_7680,
                             std::string & err);

    const AudioVAEWeights & weights() const { return weights_; }

private:
    struct State;
    std::unique_ptr<State> state_;
    AudioVAEWeights weights_;
    VoxCPM2AudioVAEConfig cfg_;
};

// Transformer + CFM runtime (implemented in voxcpm2_transformer.cpp)
class VoxCPM2TransformerEngine {
public:
    VoxCPM2TransformerEngine();
    ~VoxCPM2TransformerEngine();

    void reset();
    bool init(const VoxCPM2Config & cfg,
              VoxCPM2ModelWeights && weights,
              ggml_backend_t backend,
              std::string & err);

    // Initialize or reuse KV caches for at least min_ctx tokens
    bool ensure_kv_caches(int32_t min_ctx, std::string & err);

    // Precompute delta_time_emb(0) & LocDiT timestep embeddings on load
    bool precompute_constants(std::string & err);

    // Run prefill over prompt tokens & optional audio patches.
    // audio_patches is [n_audio_patches, 4, 64]; audio_mask[t] == 1 indicates slot t consumes next audio patch.
    // Outputs dit_mu [2048] (concat lm_to_dit(lm_hidden), res_to_dit(residual_hidden)) and stop_flag (0 or 1).
    bool run_prefill(const std::vector<int32_t> & text_tokens,
                     const std::vector<uint8_t> & text_mask,
                     const std::vector<uint8_t> & audio_mask,
                     const std::vector<float> & audio_patches,
                     std::vector<float> & out_dit_mu,
                     int32_t & out_stop_flag,
                     std::string & err);

    // Solve CFM Euler ODE for one patch [4, 64] using cached supergraph
    bool solve_cfm(const float * dit_mu_2048,
                   const float * cond_patch_4x64,
                   const float * noise_4x64,
                   int32_t n_timesteps,
                   float cfg_value,
                   std::vector<float> & out_patch_4x64,
                   std::string & err);

    // Run one AR step (LocEnc -> TSLM -> FSQ -> Fusion -> RALM -> dit_mu + stop_flag) at kv position n_past
    bool run_ar_step(const float * pred_patch_4x64,
                     int32_t n_past,
                     std::vector<float> & out_dit_mu,
                     int32_t & out_stop_flag,
                     std::string & err);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// GGUF Loader functions (implemented in voxcpm2_gguf.cpp)
bool parse_voxcpm2_config_json(std::string_view json_text, VoxCPM2Config & cfg, std::string & err);

bool load_voxcpm2_gguf(const std::string & path,
                       bool encoder_only,
                       ggml_backend_t backend,
                       VoxCPM2Config & out_cfg,
                       VoxCPM2Tokenizer & out_tokenizer,
                       VoxCPM2ModelWeights & out_model_weights,
                       AudioVAEWeights & out_vae_weights,
                       std::string & err);

void free_voxcpm2_model_weights(VoxCPM2ModelWeights & w);
void free_audiovae_weights(AudioVAEWeights & w);

// Audio I/O & Resampling & Voice Profile I/O (implemented in voxcpm2_audio_io.cpp)
struct VoxCPM2VoiceProfile {
    std::string mode; // "reference", "continuation", "ref_continuation"
    std::string prompt_text;
    int32_t patch_size = 4;
    int32_t feat_dim = 64;
    int32_t n_ref_patches = 0;
    int32_t n_prompt_patches = 0;
    std::vector<float> ref_patches;    // [n_ref_patches * 4 * 64]
    std::vector<float> prompt_patches; // [n_prompt_patches * 4 * 64]
};

bool load_audio_resample_16k_mono(const std::string & path, std::vector<float> & out_pcm, std::string & err);
bool save_voice_profile(const std::string & path, const VoxCPM2VoiceProfile & prof, std::string & err);
bool load_voice_profile(const std::string & path, VoxCPM2VoiceProfile & prof, std::string & err);

} // namespace voxcpm2

struct voxcpm2_context {
    struct CachedEncodedAudio {
        std::string path;
        bool pad_left = false;
        int64_t file_size = -1;
        int64_t mtime_sec = 0;
        std::vector<float> patches;
        int32_t n_patches = 0;
    };

    bool model_loaded = false;
    bool encoder_only = false;
    std::string model_path;
    std::string last_error;

    ggml_backend_t backend = nullptr;
    voxcpm2::VoxCPM2Config cfg;
    voxcpm2::VoxCPM2Tokenizer tokenizer;
    voxcpm2::VoxCPM2TransformerEngine transformer;
    voxcpm2::AudioVAEV2Engine audiovae;

    CachedEncodedAudio ref_encode_cache;
    CachedEncodedAudio prompt_encode_cache;

    voxcpm2_phase_progress_callback progress_cb = nullptr;
    void * progress_user_data = nullptr;
};
