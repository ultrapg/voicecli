#include "voxcpm2_internal.h"
#include "voxcpm2_json.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace voxcpm2 {
namespace {

constexpr double kPi = 3.14159265358979323846;

double bessel_i0(double x) {
    double sum = 1.0;
    double term = 1.0;
    const double x2 = 0.25 * x * x;
    for (int k = 1; k <= 25; ++k) {
        term *= x2 / (static_cast<double>(k) * static_cast<double>(k));
        sum += term;
        if (term < 1e-12 * sum) break;
    }
    return sum;
}

void resample_polyphase_sinc(
    const float * in,
    size_t in_len,
    int32_t src_sr,
    int32_t dst_sr,
    std::vector<float> & out) {
    if (in_len == 0 || src_sr <= 0 || dst_sr <= 0) {
        out.clear();
        return;
    }
    if (src_sr == dst_sr) {
        out.assign(in, in + in_len);
        return;
    }

    constexpr int32_t kPhases = 512;
    constexpr int32_t kHalfTaps = 16;
    constexpr int32_t kTaps = 2 * kHalfTaps;
    constexpr double kBeta = 6.5;

    const double ratio = static_cast<double>(dst_sr) / static_cast<double>(src_sr);
    const double cutoff = (ratio < 1.0) ? (0.95 * ratio) : 0.95;
    const double inv_i0_beta = 1.0 / bessel_i0(kBeta);

    std::vector<float> table(static_cast<size_t>(kPhases + 1) * kTaps);
    for (int32_t p = 0; p <= kPhases; ++p) {
        const double frac = static_cast<double>(p) / static_cast<double>(kPhases);
        double sum = 0.0;
        float * row = table.data() + static_cast<size_t>(p) * kTaps;
        for (int32_t j = 0; j < kTaps; ++j) {
            const double t = static_cast<double>(j - kHalfTaps + 1) - frac;
            const double norm_t = t / static_cast<double>(kHalfTaps);
            double w = 0.0;
            if (std::abs(norm_t) < 1.0) {
                const double win = bessel_i0(kBeta * std::sqrt(1.0 - norm_t * norm_t)) * inv_i0_beta;
                const double x = kPi * cutoff * t;
                const double sinc = (std::abs(x) < 1e-8) ? 1.0 : (std::sin(x) / x);
                w = cutoff * sinc * win;
            }
            row[j] = static_cast<float>(w);
            sum += w;
        }
        if (sum > 1e-8) {
            const float inv = static_cast<float>(1.0 / sum);
            for (int32_t j = 0; j < kTaps; ++j) {
                row[j] *= inv;
            }
        }
    }

    const size_t out_len = std::max<size_t>(1, static_cast<size_t>(std::llround(static_cast<double>(in_len) * ratio)));
    out.resize(out_len);
    const double step = static_cast<double>(src_sr) / static_cast<double>(dst_sr);

    for (size_t i = 0; i < out_len; ++i) {
        const double src_pos = static_cast<double>(i) * step;
        const int64_t idx = static_cast<int64_t>(std::floor(src_pos));
        const double frac = src_pos - static_cast<double>(idx);
        const int32_t phase = std::min<int32_t>(
            kPhases, std::max<int32_t>(0, static_cast<int32_t>(std::llround(frac * kPhases))));
        const float * row = table.data() + static_cast<size_t>(phase) * kTaps;

        float acc = 0.0f;
        for (int32_t j = 0; j < kTaps; ++j) {
            const int64_t s_idx = idx + (j - kHalfTaps + 1);
            if (s_idx >= 0 && static_cast<size_t>(s_idx) < in_len) {
                acc += in[s_idx] * row[j];
            }
        }
        out[i] = acc;
    }
}

uint16_t read_u16_le(const uint8_t * p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

uint32_t read_u32_le(const uint8_t * p) {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

int32_t read_i24_le(const uint8_t * p) {
    int32_t v = static_cast<int32_t>(p[0]) |
                (static_cast<int32_t>(p[1]) << 8) |
                (static_cast<int32_t>(p[2]) << 16);
    if (v & 0x800000) v |= ~0xFFFFFF;
    return v;
}

bool load_wav_mono_f32(
    const std::string & path,
    std::vector<float> & out_pcm,
    int32_t & out_sr,
    std::string & err) {
    FILE * f = std::fopen(path.c_str(), "rb");
    if (!f) {
        err = "Failed to open audio file: " + path;
        return false;
    }

    uint8_t riff[12];
    if (std::fread(riff, 1, 12, f) != 12 ||
        std::memcmp(riff, "RIFF", 4) != 0 ||
        std::memcmp(riff + 8, "WAVE", 4) != 0) {
        std::fclose(f);
        err = "Audio file is not a valid RIFF WAVE file: " + path;
        return false;
    }

    bool have_fmt = false;
    bool have_data = false;
    uint16_t audio_fmt = 0;
    uint16_t channels = 0;
    uint32_t sample_rate = 0;
    uint16_t bits_per_sample = 0;
    std::vector<uint8_t> raw_data;

    uint8_t chdr[8];
    while (std::fread(chdr, 1, 8, f) == 8) {
        const uint32_t csz = read_u32_le(chdr + 4);
        if (std::memcmp(chdr, "fmt ", 4) == 0) {
            if (csz < 16) {
                std::fclose(f);
                err = "Invalid WAV fmt chunk";
                return false;
            }
            std::vector<uint8_t> fmt(csz);
            if (std::fread(fmt.data(), 1, csz, f) != csz) {
                std::fclose(f);
                err = "Truncated WAV fmt chunk";
                return false;
            }
            audio_fmt = read_u16_le(fmt.data() + 0);
            channels = read_u16_le(fmt.data() + 2);
            sample_rate = read_u32_le(fmt.data() + 4);
            bits_per_sample = read_u16_le(fmt.data() + 14);
            if (audio_fmt == 0xFFFE && csz >= 40) {
                audio_fmt = read_u16_le(fmt.data() + 24);
            }
            have_fmt = true;
        } else if (std::memcmp(chdr, "data", 4) == 0) {
            raw_data.resize(csz);
            if (csz > 0 && std::fread(raw_data.data(), 1, csz, f) != csz) {
                std::fclose(f);
                err = "Truncated WAV data chunk";
                return false;
            }
            have_data = true;
            if (have_fmt) break;
        } else {
            if (std::fseek(f, static_cast<long>(csz), SEEK_CUR) != 0) break;
        }
        if (csz & 1) {
            std::fseek(f, 1, SEEK_CUR);
        }
    }
    std::fclose(f);

    if (!have_fmt || !have_data || channels == 0 || sample_rate == 0) {
        err = "WAV file missing fmt or data chunk: " + path;
        return false;
    }

    const size_t bytes_per_sample = bits_per_sample / 8;
    const size_t frame_bytes = bytes_per_sample * channels;
    if (bytes_per_sample == 0 || frame_bytes == 0) {
        err = "Invalid WAV sample width";
        return false;
    }

    const size_t n_frames = raw_data.size() / frame_bytes;
    out_pcm.resize(n_frames);
    out_sr = static_cast<int32_t>(sample_rate);
    const float inv_ch = 1.0f / static_cast<float>(channels);

    for (size_t i = 0; i < n_frames; ++i) {
        double sum = 0.0;
        const uint8_t * frame = raw_data.data() + i * frame_bytes;
        for (uint16_t ch = 0; ch < channels; ++ch) {
            const uint8_t * sp = frame + ch * bytes_per_sample;
            float val = 0.0f;
            if (audio_fmt == 1) { // PCM
                if (bits_per_sample == 8) {
                    val = (static_cast<int32_t>(sp[0]) - 128) / 128.0f;
                } else if (bits_per_sample == 16) {
                    const int16_t v = static_cast<int16_t>(read_u16_le(sp));
                    val = static_cast<float>(v) / 32768.0f;
                } else if (bits_per_sample == 24) {
                    const int32_t v = read_i24_le(sp);
                    val = static_cast<float>(v) / 8388608.0f;
                } else if (bits_per_sample == 32) {
                    const int32_t v = static_cast<int32_t>(read_u32_le(sp));
                    val = static_cast<float>(static_cast<double>(v) / 2147483648.0);
                } else {
                    err = "Unsupported PCM bit depth in WAV";
                    return false;
                }
            } else if (audio_fmt == 3) { // IEEE Float
                if (bits_per_sample == 32) {
                    uint32_t u = read_u32_le(sp);
                    std::memcpy(&val, &u, sizeof(float));
                } else if (bits_per_sample == 64) {
                    double dv = 0.0;
                    std::memcpy(&dv, sp, sizeof(double));
                    val = static_cast<float>(dv);
                } else {
                    err = "Unsupported float bit depth in WAV";
                    return false;
                }
            } else {
                err = "Unsupported WAV format code (expected PCM or IEEE float)";
                return false;
            }
            sum += static_cast<double>(val);
        }
        out_pcm[i] = static_cast<float>(sum * inv_ch);
    }
    return true;
}

bool ends_with_ci(std::string_view s, std::string_view suffix) {
    if (s.size() < suffix.size()) return false;
    const size_t off = s.size() - suffix.size();
    for (size_t i = 0; i < suffix.size(); ++i) {
        const char a = static_cast<char>(std::tolower(static_cast<unsigned char>(s[off + i])));
        const char b = static_cast<char>(std::tolower(static_cast<unsigned char>(suffix[i])));
        if (a != b) return false;
    }
    return true;
}

constexpr char kProfileMagic[8] = {'V', 'C', 'P', '2', 'P', 'R', 'O', 'F'};

} // namespace

bool load_audio_resample_16k_mono(const std::string & path, std::vector<float> & out_pcm, std::string & err) {
    std::vector<float> raw;
    int32_t src_sr = 0;
    if (!load_wav_mono_f32(path, raw, src_sr, err)) {
        return false;
    }
    if (raw.empty()) {
        err = "Reference audio contains 0 samples: " + path;
        return false;
    }
    resample_polyphase_sinc(raw.data(), raw.size(), src_sr, 16000, out_pcm);
    return !out_pcm.empty();
}

bool save_voice_profile(const std::string & path, const VoxCPM2VoiceProfile & prof, std::string & err) {
    if (ends_with_ci(path, ".json")) {
        FILE * f = std::fopen(path.c_str(), "wb");
        if (!f) {
            err = "Failed to open profile output path: " + path;
            return false;
        }
        std::fprintf(f, "{\n");
        std::fprintf(f, "  \"format\": \"voxcpm2_profile_v1\",\n");
        std::fprintf(f, "  \"mode\": %s,\n", json::escape_string(prof.mode).c_str());
        std::fprintf(f, "  \"prompt_text\": %s,\n", json::escape_string(prof.prompt_text).c_str());
        std::fprintf(f, "  \"patch_size\": %d,\n", prof.patch_size);
        std::fprintf(f, "  \"feat_dim\": %d,\n", prof.feat_dim);
        std::fprintf(f, "  \"n_ref_patches\": %d,\n", prof.n_ref_patches);
        std::fprintf(f, "  \"n_prompt_patches\": %d,\n", prof.n_prompt_patches);

        auto write_fvec = [&](const char * name, const std::vector<float> & v, bool comma) {
            std::fprintf(f, "  \"%s\": [", name);
            for (size_t i = 0; i < v.size(); ++i) {
                if (i > 0) std::fputc(',', f);
                std::fprintf(f, "%.7g", static_cast<double>(v[i]));
            }
            std::fprintf(f, "]%s\n", comma ? "," : "");
        };
        write_fvec("ref_patches", prof.ref_patches, true);
        write_fvec("prompt_patches", prof.prompt_patches, false);
        std::fprintf(f, "}\n");
        std::fclose(f);
        return true;
    }

    // Binary .vcp2 / .bin format
    FILE * f = std::fopen(path.c_str(), "wb");
    if (!f) {
        err = "Failed to open binary profile output path: " + path;
        return false;
    }
    const uint32_t ver = 1;
    const uint32_t mode_len = static_cast<uint32_t>(prof.mode.size());
    const uint32_t ptext_len = static_cast<uint32_t>(prof.prompt_text.size());

    std::fwrite(kProfileMagic, 1, 8, f);
    std::fwrite(&ver, sizeof(ver), 1, f);
    std::fwrite(&prof.patch_size, sizeof(int32_t), 1, f);
    std::fwrite(&prof.feat_dim, sizeof(int32_t), 1, f);
    std::fwrite(&prof.n_ref_patches, sizeof(int32_t), 1, f);
    std::fwrite(&prof.n_prompt_patches, sizeof(int32_t), 1, f);
    std::fwrite(&mode_len, sizeof(uint32_t), 1, f);
    std::fwrite(&ptext_len, sizeof(uint32_t), 1, f);
    if (mode_len > 0) std::fwrite(prof.mode.data(), 1, mode_len, f);
    if (ptext_len > 0) std::fwrite(prof.prompt_text.data(), 1, ptext_len, f);
    if (!prof.ref_patches.empty()) {
        std::fwrite(prof.ref_patches.data(), sizeof(float), prof.ref_patches.size(), f);
    }
    if (!prof.prompt_patches.empty()) {
        std::fwrite(prof.prompt_patches.data(), sizeof(float), prof.prompt_patches.size(), f);
    }
    const bool ok = (std::ferror(f) == 0);
    std::fclose(f);
    if (!ok) {
        err = "Failed writing binary VoxCPM2 voice profile";
    }
    return ok;
}

bool load_voice_profile(const std::string & path, VoxCPM2VoiceProfile & prof, std::string & err) {
    FILE * f = std::fopen(path.c_str(), "rb");
    if (!f) {
        err = "Failed to open voice profile: " + path;
        return false;
    }
    std::fseek(f, 0, SEEK_END);
    const long fsz = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    if (fsz <= 0) {
        std::fclose(f);
        err = "Voice profile file is empty: " + path;
        return false;
    }
    std::string data(static_cast<size_t>(fsz), '\0');
    if (std::fread(&data[0], 1, static_cast<size_t>(fsz), f) != static_cast<size_t>(fsz)) {
        std::fclose(f);
        err = "Failed reading voice profile: " + path;
        return false;
    }
    std::fclose(f);

    if (data.size() >= 36 && std::memcmp(data.data(), kProfileMagic, 8) == 0) {
        const uint8_t * p = reinterpret_cast<const uint8_t *>(data.data() + 8);
        const uint8_t * end = reinterpret_cast<const uint8_t *>(data.data() + data.size());
        auto rd32 = [&](void * dst) {
            std::memcpy(dst, p, 4);
            p += 4;
        };
        uint32_t ver = 0, mode_len = 0, ptext_len = 0;
        rd32(&ver);
        if (ver != 1) {
            err = "Unsupported binary VoxCPM2 profile version";
            return false;
        }
        rd32(&prof.patch_size);
        rd32(&prof.feat_dim);
        rd32(&prof.n_ref_patches);
        rd32(&prof.n_prompt_patches);
        rd32(&mode_len);
        rd32(&ptext_len);

        const size_t patch_elems = static_cast<size_t>(prof.patch_size) * prof.feat_dim;
        const size_t ref_elems = static_cast<size_t>(prof.n_ref_patches) * patch_elems;
        const size_t prompt_elems = static_cast<size_t>(prof.n_prompt_patches) * patch_elems;
        const size_t need = static_cast<size_t>(mode_len) + ptext_len +
                            (ref_elems + prompt_elems) * sizeof(float);
        if (static_cast<size_t>(end - p) < need) {
            err = "Truncated binary VoxCPM2 profile";
            return false;
        }
        prof.mode.assign(reinterpret_cast<const char *>(p), mode_len);
        p += mode_len;
        prof.prompt_text.assign(reinterpret_cast<const char *>(p), ptext_len);
        p += ptext_len;
        prof.ref_patches.resize(ref_elems);
        if (ref_elems > 0) {
            std::memcpy(prof.ref_patches.data(), p, ref_elems * sizeof(float));
            p += ref_elems * sizeof(float);
        }
        prof.prompt_patches.resize(prompt_elems);
        if (prompt_elems > 0) {
            std::memcpy(prof.prompt_patches.data(), p, prompt_elems * sizeof(float));
        }
        return true;
    }

    // Parse JSON profile
    json::Value root;
    if (!json::parse(data, root) || root.type != json::Value::Object) {
        err = "Failed parsing JSON voice profile (if this is a Qwen3-TTS profile, select a Qwen3-TTS model)";
        return false;
    }
    if (root.opt_str("format") != "voxcpm2_profile_v1") {
        err = "Voice profile is not a VoxCPM2 profile (format != voxcpm2_profile_v1)";
        return false;
    }
    prof.mode = root.opt_str("mode", "reference");
    prof.prompt_text = root.opt_str("prompt_text");
    prof.patch_size = static_cast<int32_t>(root.opt_i64("patch_size", 4));
    prof.feat_dim = static_cast<int32_t>(root.opt_i64("feat_dim", 64));
    prof.n_ref_patches = static_cast<int32_t>(root.opt_i64("n_ref_patches", 0));
    prof.n_prompt_patches = static_cast<int32_t>(root.opt_i64("n_prompt_patches", 0));

    auto parse_arr = [&](const char * key, std::vector<float> & out) {
        out.clear();
        const auto * v = root.find(key);
        if (v && v->type == json::Value::Array) {
            out.reserve(v->arr_val.size());
            for (const auto & item : v->arr_val) {
                out.push_back(static_cast<float>(item.as_f64()));
            }
        }
    };
    parse_arr("ref_patches", prof.ref_patches);
    parse_arr("prompt_patches", prof.prompt_patches);
    return true;
}

} // namespace voxcpm2
