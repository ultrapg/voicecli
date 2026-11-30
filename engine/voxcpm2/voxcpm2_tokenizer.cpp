#include "voxcpm2_internal.h"
#include "voxcpm2_json.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace voxcpm2 {
namespace {

uint32_t next_utf8_cp(std::string_view text, size_t & offset) {
    if (offset >= text.size()) return 0;
    const unsigned char b0 = static_cast<unsigned char>(text[offset]);
    if ((b0 & 0x80U) == 0) {
        offset += 1;
        return b0;
    }
    size_t len = 1;
    uint32_t cp = b0;
    if ((b0 & 0xE0U) == 0xC0U) {
        len = 2;
        cp = b0 & 0x1FU;
    } else if ((b0 & 0xF0U) == 0xE0U) {
        len = 3;
        cp = b0 & 0x0FU;
    } else if ((b0 & 0xF8U) == 0xF0U) {
        len = 4;
        cp = b0 & 0x07U;
    } else {
        offset += 1;
        return b0;
    }
    if (offset + len > text.size()) {
        offset += 1;
        return b0;
    }
    for (size_t i = 1; i < len; ++i) {
        const unsigned char c = static_cast<unsigned char>(text[offset + i]);
        if ((c & 0xC0U) != 0x80U) {
            offset += 1;
            return b0;
        }
        cp = (cp << 6U) | (c & 0x3FU);
    }
    offset += len;
    return cp;
}

bool is_cjk_cp(uint32_t cp) {
    return (cp >= 0x4E00 && cp <= 0x9FFF) ||
           (cp >= 0x3400 && cp <= 0x4DBF) ||
           (cp >= 0xF900 && cp <= 0xFAFF) ||
           (cp >= 0x20000 && cp <= 0x2A6DF);
}

std::string strip_sp_prefix(std::string_view tok) {
    constexpr std::string_view kSp = "\xE2\x96\x81";
    std::string out;
    out.reserve(tok.size());
    size_t i = 0;
    while (i < tok.size()) {
        if (i + kSp.size() <= tok.size() &&
            std::memcmp(tok.data() + i, kSp.data(), kSp.size()) == 0) {
            i += kSp.size();
        } else {
            out.push_back(tok[i]);
            ++i;
        }
    }
    return out;
}

std::string normalize_sentencepiece(std::string_view text) {
    constexpr std::string_view kSp = "\xE2\x96\x81";
    std::string out;
    out.reserve(text.size() + 32);
    out.append(kSp);
    for (char ch : text) {
        if (ch == ' ') {
            out.append(kSp);
        } else {
            out.push_back(ch);
        }
    }
    return out;
}

std::string byte_fallback_str(unsigned char b) {
    constexpr char kHex[] = "0123456789ABCDEF";
    std::string s = "<0x00>";
    s[3] = kHex[(b >> 4) & 0x0F];
    s[4] = kHex[b & 0x0F];
    return s;
}

inline uint64_t pack_pair(int32_t a, int32_t b) {
    return (static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32) |
           static_cast<uint64_t>(static_cast<uint32_t>(b));
}

struct MergeEntry {
    int32_t rank;
    int32_t merged_id;
};

} // namespace

struct VoxCPM2Tokenizer::Impl {
    std::unordered_map<std::string, int32_t> vocab;
    std::unordered_map<int32_t, std::string> id_to_token;
    std::vector<std::pair<std::string, int32_t>> special_tokens_sorted;
    std::unordered_map<uint64_t, MergeEntry> merge_map;
    std::unordered_map<int32_t, std::vector<int32_t>> cjk_split_map;
    int32_t unk_id = 0;

    std::vector<int32_t> bpe_ids(std::string_view norm_text) const {
        std::vector<int32_t> ids;
        ids.reserve(norm_text.size());

        for (size_t off = 0; off < norm_text.size();) {
            const size_t start = off;
            (void) next_utf8_cp(norm_text, off);
            std::string piece(norm_text.substr(start, off - start));
            auto it = vocab.find(piece);
            if (it != vocab.end()) {
                ids.push_back(it->second);
            } else {
                for (size_t i = start; i < off; ++i) {
                    const std::string bf = byte_fallback_str(static_cast<unsigned char>(norm_text[i]));
                    auto bit = vocab.find(bf);
                    ids.push_back(bit != vocab.end() ? bit->second : unk_id);
                }
            }
        }

        if (ids.size() <= 1) {
            return ids;
        }

        while (ids.size() > 1) {
            int32_t best_rank = std::numeric_limits<int32_t>::max();
            size_t best_pos = ids.size();
            int32_t best_merged = -1;

            for (size_t i = 0; i + 1 < ids.size(); ++i) {
                auto mit = merge_map.find(pack_pair(ids[i], ids[i + 1]));
                if (mit != merge_map.end() && mit->second.rank < best_rank) {
                    best_rank = mit->second.rank;
                    best_pos = i;
                    best_merged = mit->second.merged_id;
                }
            }

            if (best_pos == ids.size()) {
                break;
            }

            ids[best_pos] = best_merged;
            ids.erase(ids.begin() + static_cast<std::ptrdiff_t>(best_pos + 1));

            // Fast-forward consecutive identical merges if needed? No, standard greedy min-rank
            // matches HuggingFace BPE identically.
        }

        return ids;
    }

    void append_expanded(std::vector<int32_t> & out, int32_t tid) const {
        auto it = cjk_split_map.find(tid);
        if (it == cjk_split_map.end()) {
            out.push_back(tid);
        } else {
            out.insert(out.end(), it->second.begin(), it->second.end());
        }
    }

    // Fast streaming parser for HuggingFace tokenizer.json (avoids 180k Value DOM allocations)
    bool parse_tokenizer_json_streaming(
        std::string_view text,
        std::vector<std::pair<std::string, int32_t>> & extra_specials,
        std::string & err) {
        json::Cursor cur(text.data(), text.size());
        if (!cur.consume('{')) {
            err = "tokenizer.json does not start with '{'";
            return false;
        }

        bool saw_vocab = false;
        bool saw_merges = false;
        std::vector<std::pair<std::string, std::string>> raw_merges;
        raw_merges.reserve(120000);

        auto parse_model_obj = [&]() -> bool {
            if (!cur.consume('{')) return false;
            cur.skip_ws();
            if (cur.peek() == '}') { cur.consume('}'); return true; }
            while (!cur.eof()) {
                std::string mkey;
                if (!cur.parse_string(mkey)) return false;
                if (!cur.consume(':')) return false;

                if (mkey == "vocab") {
                    if (!cur.consume('{')) return false;
                    cur.skip_ws();
                    if (!cur.consume('}')) {
                        while (!cur.eof()) {
                            std::string tok;
                            if (!cur.parse_string(tok)) return false;
                            if (!cur.consume(':')) return false;
                            double d = 0.0;
                            int64_t id = 0;
                            bool is_int = false;
                            if (!cur.parse_number(d, id, is_int)) return false;
                            const int32_t tid = static_cast<int32_t>(id);
                            vocab[tok] = tid;
                            id_to_token[tid] = std::move(tok);
                            cur.skip_ws();
                            if (cur.consume(',')) continue;
                            if (cur.consume('}')) break;
                            return false;
                        }
                    }
                    saw_vocab = true;
                } else if (mkey == "merges") {
                    if (!cur.consume('[')) return false;
                    cur.skip_ws();
                    if (!cur.consume(']')) {
                        while (!cur.eof()) {
                            cur.skip_ws();
                            std::string left, right;
                            if (cur.peek() == '[') {
                                cur.consume('[');
                                if (!cur.parse_string(left)) return false;
                                if (!cur.consume(',')) return false;
                                if (!cur.parse_string(right)) return false;
                                if (!cur.consume(']')) return false;
                            } else {
                                std::string merge_str;
                                if (!cur.parse_string(merge_str)) return false;
                                const size_t sp = merge_str.find(' ');
                                if (sp == std::string::npos) {
                                    err = "Invalid merge entry in tokenizer.json";
                                    return false;
                                }
                                left = merge_str.substr(0, sp);
                                right = merge_str.substr(sp + 1);
                            }
                            raw_merges.emplace_back(std::move(left), std::move(right));

                            cur.skip_ws();
                            if (cur.consume(',')) continue;
                            if (cur.consume(']')) break;
                            return false;
                        }
                    }
                    saw_merges = true;
                } else {
                    if (!cur.skip_value()) return false;
                }

                cur.skip_ws();
                if (cur.consume(',')) continue;
                if (cur.consume('}')) break;
                return false;
            }
            return true;
        };

        cur.skip_ws();
        if (!cur.consume('}')) {
            while (!cur.eof()) {
                std::string key;
                if (!cur.parse_string(key)) { err = "Failed parsing tokenizer.json key"; return false; }
                if (!cur.consume(':')) { err = "Expected ':' in tokenizer.json"; return false; }

                if (key == "model") {
                    if (!parse_model_obj()) {
                        if (err.empty()) err = "Failed parsing model object in tokenizer.json";
                        return false;
                    }
                } else if (key == "added_tokens") {
                    json::Value arr;
                    if (!cur.parse_value(arr)) { err = "Failed parsing added_tokens"; return false; }
                    if (arr.type == json::Value::Array) {
                        for (const auto & item : arr.arr_val) {
                            const auto * id_v = item.find("id");
                            const auto * content_v = item.find("content");
                            if (id_v && content_v && content_v->type == json::Value::String) {
                                extra_specials.emplace_back(
                                    content_v->str_val, static_cast<int32_t>(id_v->as_i64()));
                            }
                        }
                    }
                } else {
                    if (!cur.skip_value()) { err = "Failed skipping field in tokenizer.json"; return false; }
                }

                cur.skip_ws();
                if (cur.consume(',')) continue;
                if (cur.consume('}')) break;
                err = "Malformed object in tokenizer.json";
                return false;
            }
        }

        if (!saw_vocab || !saw_merges) {
            err = "tokenizer.json missing model.vocab or model.merges";
            return false;
        }

        // Resolve merges strictly against vocab entries AFTER both vocab & merges are parsed
        int32_t rank = 0;
        for (const auto & mp : raw_merges) {
            auto lit = vocab.find(mp.first);
            auto rit = vocab.find(mp.second);
            if (lit == vocab.end() || rit == vocab.end()) {
                ++rank;
                continue;
            }
            std::string merged = mp.first;
            merged += mp.second;
            auto mit = vocab.find(merged);
            if (mit != vocab.end()) {
                merge_map.emplace(pack_pair(lit->second, rit->second), MergeEntry{rank, mit->second});
            }
            ++rank;
        }
        return true;
    }
};

bool VoxCPM2Tokenizer::load_from_json(
    std::string_view tokenizer_json,
    std::string_view tokenizer_config_json,
    std::string & err) {
    loaded_ = false;
    auto impl = std::make_shared<Impl>();
    impl->vocab.reserve(80000);
    impl->id_to_token.reserve(80000);
    impl->merge_map.reserve(120000);

    std::vector<std::pair<std::string, int32_t>> extra_specials;
    if (!impl->parse_tokenizer_json_streaming(tokenizer_json, extra_specials, err)) {
        return false;
    }

    std::unordered_map<std::string, int32_t> specials_map;
    for (const auto & sp : extra_specials) {
        if (!sp.first.empty()) {
            impl->vocab[sp.first] = sp.second;
            impl->id_to_token[sp.second] = sp.first;
            specials_map[sp.first] = sp.second;
        }
    }

    if (!tokenizer_config_json.empty()) {
        json::Value tc;
        if (!json::parse(tokenizer_config_json, tc)) {
            err = "Failed to parse tokenizer_config.json";
            return false;
        }
        const auto * added = tc.find("added_tokens_decoder");
        if (added && added->type == json::Value::Object) {
            for (const auto & kv : added->obj_val) {
                const int32_t tid = static_cast<int32_t>(std::strtoll(kv.first.c_str(), nullptr, 10));
                const std::string content = kv.second.opt_str("content");
                if (!content.empty()) {
                    impl->vocab[content] = tid;
                    impl->id_to_token[tid] = content;
                    specials_map[content] = tid;
                }
            }
        }
    }

    impl->special_tokens_sorted.reserve(specials_map.size());
    for (const auto & kv : specials_map) {
        impl->special_tokens_sorted.emplace_back(kv.first, kv.second);
    }
    std::sort(impl->special_tokens_sorted.begin(), impl->special_tokens_sorted.end(),
              [](const auto & a, const auto & b) {
                  return a.first.size() > b.first.size();
              });

    auto unk_it = impl->vocab.find("<unk>");
    impl->unk_id = (unk_it != impl->vocab.end()) ? unk_it->second : 0;

    // Build CJK multi-character splitting map (matches mask_multichar_chinese_tokens in OpenBMB/VoxCPM)
    for (const auto & kv : impl->id_to_token) {
        const int32_t tid = kv.first;
        const std::string clean = strip_sp_prefix(kv.second);
        if (clean.empty()) continue;

        std::vector<std::string> chars;
        bool all_cjk = true;
        for (size_t off = 0; off < clean.size();) {
            const size_t st = off;
            const uint32_t cp = next_utf8_cp(clean, off);
            if (!is_cjk_cp(cp)) {
                all_cjk = false;
                break;
            }
            chars.emplace_back(clean.substr(st, off - st));
        }
        if (!all_cjk || chars.size() < 2) continue;

        std::vector<int32_t> char_ids;
        char_ids.reserve(chars.size());
        bool ok = true;
        for (const auto & ch : chars) {
            auto vit = impl->vocab.find(ch);
            if (vit == impl->vocab.end()) {
                ok = false;
                break;
            }
            char_ids.push_back(vit->second);
        }
        if (ok && !char_ids.empty()) {
            impl->cjk_split_map.emplace(tid, std::move(char_ids));
        }
    }

    id_to_token_.clear();
    int32_t max_id = 0;
    for (const auto & kv : impl->id_to_token) {
        if (kv.first > max_id) max_id = kv.first;
    }
    id_to_token_.resize(static_cast<size_t>(max_id) + 1);
    for (const auto & kv : impl->id_to_token) {
        if (kv.first >= 0) {
            id_to_token_[static_cast<size_t>(kv.first)] = kv.second;
        }
    }

    impl_ = std::move(impl);
    loaded_ = true;
    return true;
}

std::vector<int32_t> VoxCPM2Tokenizer::encode(const std::string & text) const {
    std::vector<int32_t> ids;
    if (!loaded_ || !impl_ || text.empty()) return ids;

    for (size_t i = 0; i < text.size();) {
        bool matched_special = false;
        for (const auto & sp : impl_->special_tokens_sorted) {
            const std::string & tok = sp.first;
            if (i + tok.size() <= text.size() &&
                std::memcmp(text.data() + i, tok.data(), tok.size()) == 0) {
                impl_->append_expanded(ids, sp.second);
                i += tok.size();
                matched_special = true;
                break;
            }
        }
        if (matched_special) continue;

        size_t next_special = text.size();
        for (const auto & sp : impl_->special_tokens_sorted) {
            const size_t pos = text.find(sp.first, i);
            if (pos != std::string::npos && pos < next_special) {
                next_special = pos;
            }
        }

        const std::string norm = normalize_sentencepiece(
            std::string_view(text.data() + i, next_special - i));
        const std::vector<int32_t> seg_ids = impl_->bpe_ids(norm);
        for (int32_t tid : seg_ids) {
            impl_->append_expanded(ids, tid);
        }
        i = next_special;
    }

    return ids;
}

} // namespace voxcpm2
