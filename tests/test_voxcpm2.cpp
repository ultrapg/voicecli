#include "voxcpm2_internal.h"
#include "voxcpm2_json.h"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK_TRUE(cond)                                                              \
    do {                                                                              \
        if (!(cond)) {                                                                \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond);   \
            ++g_failures;                                                             \
        }                                                                             \
    } while (0)

#define CHECK_EQ(a, b)                                                                \
    do {                                                                              \
        const auto _a = (a);                                                          \
        const auto _b = (b);                                                          \
        if (_a != _b) {                                                               \
            std::fprintf(stderr, "FAIL [%s:%d]: %s != %s (%lld vs %lld)\n",          \
                         __FILE__, __LINE__, #a, #b,                                  \
                         static_cast<long long>(_a), static_cast<long long>(_b));     \
            ++g_failures;                                                             \
        }                                                                             \
    } while (0)

void test_tokenizer_bpe_and_cjk() {
    // Test merges appearing BEFORE vocab, SentencePiece ▁ normalization,
    // CJK multi-char splitting, <0xXX> byte fallback, and special tokens from tokenizer_config.json.
    const std::string tok_json = R"({
      "model": {
        "merges": [
          "▁ h",
          "▁h e",
          "▁he l",
          "▁hel lo",
          "你 好"
        ],
        "vocab": {
          "<unk>": 0,
          "<s>": 1,
          "</s>": 2,
          "<0x41>": 10,
          "<0xF0>": 11,
          "<0x9F>": 12,
          "<0x98>": 13,
          "<0x80>": 14,
          "▁": 20,
          "h": 21,
          "e": 22,
          "l": 23,
          "o": 24,
          "▁h": 25,
          "▁he": 26,
          "▁hel": 27,
          "▁hello": 28,
          "你": 30,
          "好": 31,
          "你好": 32,
          "世": 33,
          "界": 34,
          "▁你好": 35
        }
      },
      "added_tokens": [
        {"id": 101, "content": "<|audio_start|>"}
      ]
    })";

    const std::string tok_cfg = R"({
      "added_tokens_decoder": {
        "103": {"content": "<|audio_prompt_start|>"},
        "104": {"content": "<|audio_prompt_end|>"}
      }
    })";

    voxcpm2::VoxCPM2Tokenizer tok;
    std::string err;
    CHECK_TRUE(tok.load_from_json(tok_json, tok_cfg, err));
    CHECK_TRUE(tok.is_loaded());

    // No <s> BOS should be prepended; "hello" -> ▁ + h + e + l + l + o -> merged ▁hello? Wait:
    // merges are ("▁"+"h"->"▁h"), ("▁h"+"e"->"▁he"), ("▁he"+"l"->"▁hel") -> "▁hel" + l + o
    auto ids1 = tok.encode("hello");
    CHECK_EQ(ids1.size(), 3u);
    CHECK_EQ(ids1[0], 27); // "▁hel"
    CHECK_EQ(ids1[1], 23); // "l"
    CHECK_EQ(ids1[2], 24); // "o"

    // Multi-char Chinese token "你好" AND "▁你好" MUST split into single character IDs [30, 31]!
    auto ids_cjk = tok.encode("你好世界");
    // Expected: "▁" (20), "你" (30), "好" (31), "世" (33), "界" (34)
    CHECK_EQ(ids_cjk.size(), 5u);
    CHECK_EQ(ids_cjk[0], 20);
    CHECK_EQ(ids_cjk[1], 30);
    CHECK_EQ(ids_cjk[2], 31);
    CHECK_EQ(ids_cjk[3], 33);
    CHECK_EQ(ids_cjk[4], 34);

    // Byte fallback for UTF-8 4-byte emoji U+1F600 (F0 9F 98 80)
    auto ids_bf = tok.encode("\xF0\x9F\x98\x80");
    CHECK_EQ(ids_bf.size(), 5u);
    CHECK_EQ(ids_bf[0], 20);
    CHECK_EQ(ids_bf[1], 11);
    CHECK_EQ(ids_bf[2], 12);
    CHECK_EQ(ids_bf[3], 13);
    CHECK_EQ(ids_bf[4], 14);

    // Special token recognized verbatim
    auto ids_sp = tok.encode("<|audio_prompt_start|>");
    CHECK_EQ(ids_sp.size(), 1u);
    CHECK_EQ(ids_sp[0], 103);

    std::printf("[PASS] test_tokenizer_bpe_and_cjk\n");
}

void write_test_wav_pcm16(const std::string & path, int32_t sr, float freq_hz, float sec) {
    const int32_t n = static_cast<int32_t>(sr * sec);
    FILE * f = std::fopen(path.c_str(), "wb");
    assert(f != nullptr);
    uint32_t data_sz = static_cast<uint32_t>(n) * 2;
    uint32_t chunk_sz = 36 + data_sz;
    uint32_t sc1 = 16;
    uint16_t fmt = 1, ch = 1, bits = 16;
    uint32_t br = static_cast<uint32_t>(sr) * 2;
    uint16_t ba = 2;
    uint32_t usr = static_cast<uint32_t>(sr);
    std::fwrite("RIFF", 1, 4, f);
    std::fwrite(&chunk_sz, 4, 1, f);
    std::fwrite("WAVEfmt ", 1, 8, f);
    std::fwrite(&sc1, 4, 1, f);
    std::fwrite(&fmt, 2, 1, f);
    std::fwrite(&ch, 2, 1, f);
    std::fwrite(&usr, 4, 1, f);
    std::fwrite(&br, 4, 1, f);
    std::fwrite(&ba, 2, 1, f);
    std::fwrite(&bits, 2, 1, f);
    std::fwrite("data", 1, 4, f);
    std::fwrite(&data_sz, 4, 1, f);
    for (int32_t i = 0; i < n; ++i) {
        double v = 0.75 * std::sin(2.0 * 3.14159265358979323846 * freq_hz * i / sr);
        int16_t s = static_cast<int16_t>(std::lrint(v * 32767.0));
        std::fwrite(&s, 2, 1, f);
    }
    std::fclose(f);
}

void test_wav_resampler_and_profiles() {
    const std::string wav_path = "/tmp/voxcpm2_unit_48k.wav";
    write_test_wav_pcm16(wav_path, 48000, 440.0f, 0.5f);

    std::vector<float> pcm16;
    std::string err;
    CHECK_TRUE(voxcpm2::load_audio_resample_16k_mono(wav_path, pcm16, err));
    CHECK_TRUE(pcm16.size() >= 7900 && pcm16.size() <= 8100);

    double sum_sq = 0.0;
    for (float x : pcm16) {
        CHECK_TRUE(std::isfinite(x));
        sum_sq += static_cast<double>(x) * x;
    }
    const double rms = std::sqrt(sum_sq / pcm16.size());
    // 0.75 * sin -> RMS ~ 0.75 / sqrt(2) = 0.5303
    CHECK_TRUE(std::abs(rms - 0.5303) < 0.03);

    voxcpm2::VoxCPM2VoiceProfile p_in;
    p_in.mode = "ref_continuation";
    p_in.prompt_text = "Testing \"quotes\" and UTF-8 中文";
    p_in.patch_size = 4;
    p_in.feat_dim = 64;
    p_in.n_ref_patches = 2;
    p_in.n_prompt_patches = 1;
    p_in.ref_patches.resize(2 * 256);
    p_in.prompt_patches.resize(256);
    for (size_t i = 0; i < p_in.ref_patches.size(); ++i) {
        p_in.ref_patches[i] = static_cast<float>(std::sin(0.1 * i));
    }
    for (size_t i = 0; i < p_in.prompt_patches.size(); ++i) {
        p_in.prompt_patches[i] = static_cast<float>(std::cos(0.07 * i));
    }

    const std::string vcp_path = "/tmp/voxcpm2_unit_prof.vcp2";
    const std::string json_path = "/tmp/voxcpm2_unit_prof.json";
    CHECK_TRUE(voxcpm2::save_voice_profile(vcp_path, p_in, err));
    CHECK_TRUE(voxcpm2::save_voice_profile(json_path, p_in, err));

    voxcpm2::VoxCPM2VoiceProfile p_bin, p_json;
    CHECK_TRUE(voxcpm2::load_voice_profile(vcp_path, p_bin, err));
    CHECK_TRUE(voxcpm2::load_voice_profile(json_path, p_json, err));

    CHECK_EQ(p_bin.mode == p_in.mode, true);
    CHECK_EQ(p_bin.prompt_text == p_in.prompt_text, true);
    CHECK_EQ(p_bin.n_ref_patches, 2);
    CHECK_EQ(p_bin.n_prompt_patches, 1);
    CHECK_EQ(p_bin.ref_patches.size(), p_in.ref_patches.size());
    for (size_t i = 0; i < p_in.ref_patches.size(); ++i) {
        CHECK_TRUE(std::abs(p_bin.ref_patches[i] - p_in.ref_patches[i]) < 1e-7f);
        CHECK_TRUE(std::abs(p_json.ref_patches[i] - p_in.ref_patches[i]) < 1e-5f);
    }
    CHECK_EQ(p_json.prompt_text == p_in.prompt_text, true);

    std::remove(wav_path.c_str());
    std::remove(vcp_path.c_str());
    std::remove(json_path.c_str());
    std::printf("[PASS] test_wav_resampler_and_profiles\n");
}

void build_synthetic_vae(
    voxcpm2::VoxCPM2AudioVAEConfig & vcfg,
    voxcpm2::AudioVAEWeights & w,
    ggml_backend_t backend) {
    vcfg.encoder_dim = 16;
    vcfg.encoder_rates = {2, 2};
    vcfg.latent_dim = 64;
    vcfg.decoder_dim = 64;
    vcfg.decoder_rates = {2}; // 1 block: 64 -> 32 (exercises final_conv_tanh_avx2 C=32 path!)
    vcfg.decode_chunk_size = 2;

    std::vector<std::tuple<struct ggml_tensor **, int64_t, int64_t, std::vector<float>>> pending;

    auto make_conv1d = [&](voxcpm2::VAEFoldedConv & c, int32_t in_c, int32_t out_c, int32_t k, float seed_val) {
        c.in_ch = in_c;
        c.out_ch = out_c;
        c.kernel = k;
        c.stride = 1;
        c.dilation = 1;
        c.pad_left = k - 1;
        c.depthwise = false;
        c.host_bias.assign(static_cast<size_t>(out_c), 0.02f);
        std::vector<float> data(static_cast<size_t>(k) * in_c * out_c);
        for (size_t i = 0; i < data.size(); ++i) {
            data[i] = 0.05f * std::sin(seed_val + 0.13f * static_cast<float>(i));
        }
        pending.emplace_back(&c.w_gemm, static_cast<int64_t>(k) * in_c, out_c, std::move(data));
    };

    auto make_dw = [&](voxcpm2::VAEFoldedConv & c, int32_t ch, int32_t k, int32_t d, float seed_val) {
        c.in_ch = ch;
        c.out_ch = ch;
        c.kernel = k;
        c.stride = 1;
        c.dilation = d;
        c.pad_left = 6 * d;
        c.depthwise = true;
        c.host_bias.assign(static_cast<size_t>(ch), 0.01f);
        c.host_dw_weight.resize(static_cast<size_t>(k) * ch);
        for (size_t i = 0; i < c.host_dw_weight.size(); ++i) {
            c.host_dw_weight[i] = 0.08f * std::cos(seed_val + 0.17f * static_cast<float>(i));
        }
    };

    auto fill_alpha = [](std::vector<float> & a, std::vector<float> & inv_a, int32_t ch, float base) {
        a.resize(static_cast<size_t>(ch));
        inv_a.resize(static_cast<size_t>(ch));
        for (int32_t c = 0; c < ch; ++c) {
            a[static_cast<size_t>(c)] = 1.0f + 0.25f * std::sin(base + 0.11f * c);
            inv_a[static_cast<size_t>(c)] = 1.0f / (a[static_cast<size_t>(c)] + 1e-9f);
        }
    };

    make_dw(w.dec_first_dw, 64, 7, 1, 0.5f);
    make_conv1d(w.dec_first_pw, 64, 64, 1, 1.1f);

    w.dec_blocks.resize(1);
    auto & blk = w.dec_blocks[0];
    blk.input_ch = 64;
    blk.output_ch = 32;
    blk.stride = 2;
    blk.sr_scale.assign(64, 1.05f);
    blk.sr_bias.assign(64, -0.02f);
    fill_alpha(blk.snake_alpha, blk.snake_inv_alpha, 64, 2.0f);

    blk.upsample.in_ch = 64;
    blk.upsample.out_ch = 32;
    blk.upsample.kernel = 4;
    blk.upsample.stride = 2;
    blk.upsample.dilation = 1;
    blk.upsample.depthwise = false;
    blk.upsample.host_bias.assign(32, -0.01f);
    {
        std::vector<float> tw(64 * 4 * 32);
        for (size_t i = 0; i < tw.size(); ++i) {
            tw[i] = 0.04f * std::sin(3.3f + 0.07f * static_cast<float>(i));
        }
        pending.emplace_back(&blk.upsample.w_gemm, 64, 4 * 32, std::move(tw));
    }

    const int32_t dils[3] = {1, 3, 9};
    blk.res_units.resize(3);
    for (int r = 0; r < 3; ++r) {
        auto & ru = blk.res_units[static_cast<size_t>(r)];
        fill_alpha(ru.alpha1, ru.inv_alpha1, 32, 4.0f + r);
        make_dw(ru.conv1, 32, 7, dils[r], 5.0f + r);
        fill_alpha(ru.alpha2, ru.inv_alpha2, 32, 6.0f + r);
        make_conv1d(ru.conv2, 32, 32, 1, 7.0f + r);
    }

    fill_alpha(w.dec_final_alpha, w.dec_final_inv_alpha, 32, 9.5f);
    w.dec_final_conv.in_ch = 32;
    w.dec_final_conv.out_ch = 1;
    w.dec_final_conv.kernel = 7;
    w.dec_final_conv.stride = 1;
    w.dec_final_conv.dilation = 1;
    w.dec_final_conv.pad_left = 6;
    w.dec_final_conv.host_bias = {0.01f};
    w.dec_final_conv.host_dw_weight.resize(7 * 32);
    for (size_t i = 0; i < w.dec_final_conv.host_dw_weight.size(); ++i) {
        w.dec_final_conv.host_dw_weight[i] = 0.06f * std::sin(11.0f + 0.21f * static_cast<float>(i));
    }
    w.decoder_loaded = true;

    struct ggml_init_params gp = { (pending.size() + 4) * ggml_tensor_overhead(), nullptr, true };
    w.ctx = ggml_init(gp);
    for (auto & item : pending) {
        *std::get<0>(item) = ggml_new_tensor_2d(w.ctx, GGML_TYPE_F32, std::get<1>(item), std::get<2>(item));
    }
    w.buffer = ggml_backend_alloc_ctx_tensors(w.ctx, backend);
    assert(w.buffer != nullptr);
    for (const auto & item : pending) {
        ggml_backend_tensor_set(
            *std::get<0>(item), std::get<3>(item).data(), 0, std::get<3>(item).size() * sizeof(float));
    }
}

void test_audiovae_tiled_vs_streaming_parity() {
    std::string err;
    ggml_backend_t backend = qwen3_tts::init_preferred_backend("voxcpm2_test", &err);
    CHECK_TRUE(backend != nullptr);

    voxcpm2::VoxCPM2AudioVAEConfig vcfg;
    voxcpm2::AudioVAEWeights w;
    build_synthetic_vae(vcfg, w, backend);

    voxcpm2::AudioVAEV2Engine vae;
    CHECK_TRUE(vae.init_weights_and_state(vcfg, std::move(w), backend, err));

    // 6 patches = 24 frames (crosses the 16-frame offline tile boundary AND runs 6 streaming 4-frame patches!)
    const int32_t n_patches = 6;
    std::vector<float> patches(static_cast<size_t>(n_patches) * 4 * 64);
    for (size_t i = 0; i < patches.size(); ++i) {
        patches[i] = 0.8f * std::sin(0.037f * static_cast<float>(i));
    }

    std::vector<float> offline_pcm;
    CHECK_TRUE(vae.decode_patches(patches.data(), n_patches, backend, offline_pcm, nullptr, nullptr, err));

    vae.reset_stream_state();
    std::vector<float> stream_pcm;
    for (int32_t p = 0; p < n_patches; ++p) {
        std::vector<float> chunk;
        CHECK_TRUE(vae.decode_single_patch(patches.data() + static_cast<size_t>(p) * 4 * 64, backend, chunk, err));
        stream_pcm.insert(stream_pcm.end(), chunk.begin(), chunk.end());
    }

    CHECK_EQ(offline_pcm.size(), stream_pcm.size());
    float max_diff = 0.0f;
    for (size_t i = 0; i < offline_pcm.size(); ++i) {
        const float d = std::abs(offline_pcm[i] - stream_pcm[i]);
        if (d > max_diff) max_diff = d;
        CHECK_TRUE(std::isfinite(offline_pcm[i]));
    }
    CHECK_TRUE(max_diff < 1e-4f);

    vae.reset();
    qwen3_tts::release_preferred_backend(backend);
    std::printf("[PASS] test_audiovae_tiled_vs_streaming_parity (max_abs_diff = %.2e)\n", max_diff);
}

} // namespace

int main() {
    test_tokenizer_bpe_and_cjk();
    test_wav_resampler_and_profiles();
    test_audiovae_tiled_vs_streaming_parity();
    if (g_failures > 0) {
        std::fprintf(stderr, "TOTAL FAILURES: %d\n", g_failures);
        return 1;
    }
    std::printf("ALL C++ UNIT TESTS PASSED!\n");
    return 0;
}
