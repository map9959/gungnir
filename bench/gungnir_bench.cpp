#include "dflash2_defaults.hpp"
#include "engine.hpp"
#include "memory_stats.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace gungnir;

struct Options {
    std::string model;
    std::string tokenizer;
    std::string mode   = "m3";  // m3 | m4
    std::string prompt = "Explain GPU megakernels in two concise sentences.";
    std::string warmup_prompt;
    bool        has_warmup_prompt = false;
    bool        chat              = true;
    bool        thinking          = false;
    int         prompt_toks       = 0;  // If >0, synthesize deterministic token sequence of this exact length
    int         max_tokens        = 128;
    int         depth             = 3;
    int         draft_vocab       = 0;
    float       mtp_min_prob      = 0.0f;
    std::string dflash2;
    int         capacity     = 8448;
    int         warmup       = 1;
    int         reps         = 3;
    int         prefill_attn = 1;  // 1=flash, 0=exact
    int         prefill_gdn  = 1;  // 1=ordered, 0=step
    bool        ignore_eos   = true;
    bool        print_text   = false;
    bool        spec_stats   = false;
    bool        memory_stats = false;
    bool        kv_q8        = false;
    std::string repack_mode  = "none";
    std::string dump_oracle;
    std::string check_oracle;
    double      max_kld = 1e-3;
};

void usage() {
    std::fprintf(stderr,
                 "Usage: gungnir-bench --model MODEL.gguf [options]\n"
                 "  --tokenizer PATH      Explicit tokenizer.json (default: synthesize from GGUF via toks)\n"
                 "  --mode m3|m4          Engine mode (default: m3)\n"
                 "  --prompt TEXT         Prompt text\n"
                 "  --prompt-file PATH    Read prompt text from a file, preserving trailing newlines\n"
                 "  --warmup-file PATH    Read separate warmup prompt text from a file\n"
                 "  --raw                 Do not wrap prompt in Qwen ChatML template\n"
                 "  --thinking            Enable thinking in ChatML template\n"
                 "  --prompt-tokens N     Build deterministic prompt of exact length N tokens\n"
                 "  --max-tokens N        Output tokens to generate (default: 128)\n"
                 "  --depth 0..7          MTP depth 0..3; DFlash2 depth 4..7\n"
                 "  --dflash2 PATH        Qwen4 drafter; defaults to M4, depth 7, draft vocab 65536\n"
                 "  --draft-vocab N       MTP draft rows (0 = full vocabulary, default); Qwen4 single-stream\n"
                 "                        Q6_K uses contextual selection at 16384, otherwise a prefix\n"
                 "  --mtp-min-prob P      MTP draft confidence early-stop floor in [0, 1] (default: 0 = off)\n"
                 "  --ctx N               Context capacity, multiple of 256 (default: 8448)\n"
                 "  --warmup N            Warmup runs before timed reps (default: 1)\n"
                 "  --reps N              Timed repetitions (default: 3)\n"
                 "  --prefill-attn 0|1    0=exact, 1=flash (default: 1)\n"
                 "  --prefill-gdn 0|1     0=step, 1=ordered (default: 1)\n"
                 "  --kv-q8               Use opt-in Q8_0 KV cache (1.88x smaller KV, faster deep decode)\n"
                 "  --repack MODE         Load-time weight repacking: none|rq8|mq4-dense|mq4 (default: none)\n"
                 "  --stop-eos            Stop on EOG token instead of fixed max-tokens\n"
                 "  --print-text          Print decoded output text to stderr\n"
                 "  --spec-stats          Report Qwen4 MTP wall times and rejections by depth per timed run\n"
                 "  --memory-stats        Report faults, storage reads and host memory stalls per generation\n"
                 "  --dump-oracle FILE    Save frozen reference oracle (prompt IDs, top-64 logits, greedy tokens)\n"
                 "  --check-oracle FILE   Verify current engine against frozen oracle (KLD + greedy token match)\n");
}

Options parse_args(int argc, char ** argv) {
    gungnir::DFlash2Defaults defaults;
    Options                  o;
    auto                     need = [&](int & i, const char * flag) -> std::string {
        if (i + 1 >= argc) {
            throw std::invalid_argument(std::string("missing value for ") + flag);
        }
        return argv[++i];
    };
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model") {
            o.model = need(i, "--model");
        } else if (a == "--tokenizer") {
            o.tokenizer = need(i, "--tokenizer");
        } else if (a == "--mode") {
            o.mode            = need(i, "--mode");
            defaults.mode_set = true;
        } else if (a == "--prompt") {
            o.prompt = need(i, "--prompt");
        } else if (a == "--prompt-file") {
            const auto    path = need(i, "--prompt-file");
            std::ifstream input(path, std::ios::binary);
            if (!std::getline(input, o.prompt, '\0') || !input.eof()) {
                throw std::invalid_argument("expected a readable, nonempty prompt file without NUL bytes: " + path);
            }
        } else if (a == "--warmup-file") {
            const auto    path = need(i, "--warmup-file");
            std::ifstream input(path, std::ios::binary);
            if (!std::getline(input, o.warmup_prompt, '\0') || !input.eof()) {
                throw std::invalid_argument("expected a readable, nonempty warmup file without NUL bytes: " + path);
            }
            o.has_warmup_prompt = true;
        } else if (a == "--raw") {
            o.chat = false;
        } else if (a == "--thinking") {
            o.thinking = true;
        } else if (a == "--prompt-tokens") {
            o.prompt_toks = std::stoi(need(i, "--prompt-tokens"));
        } else if (a == "--max-tokens") {
            o.max_tokens = std::stoi(need(i, "--max-tokens"));
        } else if (a == "--depth") {
            o.depth            = std::stoi(need(i, "--depth"));
            defaults.depth_set = true;
        } else if (a == "--dflash2") {
            o.dflash2 = need(i, "--dflash2");
            if (o.dflash2.empty()) {
                throw std::invalid_argument("--dflash2 requires a checkpoint path");
            }
        } else if (a == "--draft-vocab") {
            o.draft_vocab      = std::stoi(need(i, "--draft-vocab"));
            defaults.vocab_set = true;
        } else if (a == "--mtp-min-prob") {
            o.mtp_min_prob = std::stof(need(i, "--mtp-min-prob"));
            if (!std::isfinite(o.mtp_min_prob) || o.mtp_min_prob < 0.0f || o.mtp_min_prob > 1.0f) {
                throw std::invalid_argument("--mtp-min-prob must be in [0, 1]");
            }
        } else if (a == "--ctx") {
            o.capacity = std::stoi(need(i, "--ctx"));
        } else if (a == "--warmup") {
            o.warmup = std::stoi(need(i, "--warmup"));
        } else if (a == "--reps") {
            o.reps = std::stoi(need(i, "--reps"));
        } else if (a == "--prefill-attn") {
            o.prefill_attn = std::stoi(need(i, "--prefill-attn"));
        } else if (a == "--prefill-gdn") {
            o.prefill_gdn = std::stoi(need(i, "--prefill-gdn"));
        } else if (a == "--kv-q8") {
            o.kv_q8 = true;
        } else if (a == "--repack") {
            o.repack_mode = need(i, "--repack");
        } else if (a == "--stop-eos") {
            o.ignore_eos = false;
        } else if (a == "--print-text") {
            o.print_text = true;
        } else if (a == "--memory-stats") {
            o.memory_stats = true;
        } else if (a == "--spec-stats") {
            o.spec_stats = true;
        } else if (a == "--dump-oracle") {
            o.dump_oracle = need(i, "--dump-oracle");
        } else if (a == "--check-oracle") {
            o.check_oracle = need(i, "--check-oracle");
        } else if (a == "--max-kld") {
            o.max_kld = std::stod(need(i, "--max-kld"));
        } else if (a == "-h" || a == "--help") {
            usage();
            std::exit(0);
        } else {
            throw std::invalid_argument("unknown argument: " + a);
        }
    }
    if (!o.dflash2.empty()) {
        defaults.apply(o.mode, o.depth, o.draft_vocab);
    }
    if (o.model.empty()) {
        throw std::invalid_argument("--model is required");
    }
    if (o.reps < 1 || o.warmup < 0) {
        throw std::invalid_argument("require --reps >= 1 and --warmup >= 0");
    }
    return o;
}

double median(std::vector<double> v) {
    if (v.empty()) {
        return 0.0;
    }
    std::sort(v.begin(), v.end());
    const size_t m = v.size() / 2;
    return v.size() % 2 ? v[m] : 0.5 * (v[m - 1] + v[m]);
}

// Compact binary oracle format: magic "GNOR" + version(1) + n_prompt + prompt_ids + n_gen + gen_ids + topk(64) (id, logit)
struct Oracle {
    std::vector<int32_t>                   prompt;
    std::vector<int32_t>                   generated;
    std::vector<std::pair<int32_t, float>> topk;
};

// Logit capture and greedy generation run separate prefills. A mismatch
// between those passes makes the reference unusable, even with zero KL.
void check_oracle_seed(const Oracle & o) {
    if (o.generated.empty() || o.topk.empty()) {
        throw std::runtime_error("missing oracle prediction");
    }
    const auto best = std::max_element(o.topk.begin(), o.topk.end(),
                                       [](const auto & a, const auto & b) { return a.second < b.second; });
    for (const auto & [id, logit] : o.topk) {
        if (id == o.generated.front() && logit == best->second) {
            return;
        }
    }
    throw std::runtime_error("oracle first token " + std::to_string(o.generated.front()) +
                             " disagrees with prompt argmax " + std::to_string(best->first));
}

void save_oracle(const std::string & path, const Oracle & o) {
    check_oracle_seed(o);
    std::ofstream f(path, std::ios::binary);
    if (!f) {
        throw std::runtime_error("cannot open oracle for write: " + path);
    }
    const char     magic[4] = { 'G', 'N', 'O', 'R' };
    const uint32_t ver      = 1;
    const uint32_t np       = static_cast<uint32_t>(o.prompt.size());
    const uint32_t ng       = static_cast<uint32_t>(o.generated.size());
    const uint32_t nk       = static_cast<uint32_t>(o.topk.size());
    f.write(magic, 4);
    f.write(reinterpret_cast<const char *>(&ver), 4);
    f.write(reinterpret_cast<const char *>(&np), 4);
    f.write(reinterpret_cast<const char *>(o.prompt.data()), np * 4);
    f.write(reinterpret_cast<const char *>(&ng), 4);
    f.write(reinterpret_cast<const char *>(o.generated.data()), ng * 4);
    f.write(reinterpret_cast<const char *>(&nk), 4);
    for (const auto & kv : o.topk) {
        f.write(reinterpret_cast<const char *>(&kv.first), 4);
        f.write(reinterpret_cast<const char *>(&kv.second), 4);
    }
    f.close();
    if (!f) {
        throw std::runtime_error("cannot finish writing oracle: " + path);
    }
}

Oracle load_oracle(const std::string & path, int capacity, int vocab) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        throw std::runtime_error("cannot open oracle for read: " + path);
    }
    char     magic[4]{};
    uint32_t ver = 0, np = 0, ng = 0, nk = 0;
    f.read(magic, 4);
    f.read(reinterpret_cast<char *>(&ver), 4);
    if (std::memcmp(magic, "GNOR", 4) != 0 || ver != 1) {
        throw std::runtime_error("invalid oracle file: " + path);
    }
    Oracle o;
    f.read(reinterpret_cast<char *>(&np), 4);
    if (!f || !np || capacity <= 0 || np > uint32_t(capacity)) {
        throw std::runtime_error("invalid oracle prompt length");
    }
    o.prompt.resize(np);
    f.read(reinterpret_cast<char *>(o.prompt.data()), np * 4);
    f.read(reinterpret_cast<char *>(&ng), 4);
    if (!f || !ng || ng > uint32_t(capacity) - np + 1) {
        throw std::runtime_error("invalid oracle generation length");
    }
    o.generated.resize(ng);
    f.read(reinterpret_cast<char *>(o.generated.data()), ng * 4);
    f.read(reinterpret_cast<char *>(&nk), 4);
    const auto valid = [vocab](int32_t id) {
        return id >= 0 && id < vocab;
    };
    if (!f || !nk || nk > 64 || !std::all_of(o.prompt.begin(), o.prompt.end(), valid) ||
        !std::all_of(o.generated.begin(), o.generated.end(), valid)) {
        throw std::runtime_error("invalid oracle token data");
    }
    o.topk.resize(nk);
    for (uint32_t i = 0; i < nk; ++i) {
        f.read(reinterpret_cast<char *>(&o.topk[i].first), 4);
        f.read(reinterpret_cast<char *>(&o.topk[i].second), 4);
        if (!f || !valid(o.topk[i].first) || !std::isfinite(o.topk[i].second)) {
            throw std::runtime_error("invalid oracle logit");
        }
    }
    if (f.peek() != std::istream::traits_type::eof() || f.bad()) {
        throw std::runtime_error("unexpected trailing oracle data: " + path);
    }
    check_oracle_seed(o);
    return o;
}

void check_logits(const std::vector<float> & logits, int vocab) {
    if (logits.size() != size_t(vocab) ||
        !std::all_of(logits.begin(), logits.end(), [](float v) { return std::isfinite(v); })) {
        throw std::runtime_error("incomplete or nonfinite target logits");
    }
}

std::vector<std::pair<int32_t, float>> topk_logits(const std::vector<float> & logits, size_t k = 64) {
    std::vector<int32_t> idx(logits.size());
    std::iota(idx.begin(), idx.end(), 0);
    const size_t n = std::min(k, idx.size());
    std::partial_sort(idx.begin(), idx.begin() + n, idx.end(),
                      [&](int32_t a, int32_t b) { return logits[a] > logits[b] || (logits[a] == logits[b] && a < b); });
    std::vector<std::pair<int32_t, float>> out;
    out.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        out.emplace_back(idx[i], logits[idx[i]]);
    }
    return out;
}

double topk_kl_divergence(const std::vector<std::pair<int32_t, float>> & ref,
                          const std::vector<float> &                     cand,
                          double &                                       max_abs_diff) {
    double max_p = -1e300, max_q = -1e300;
    max_abs_diff = 0.0;
    for (const auto & kv : ref) {
        const double p = kv.second;
        const double q = cand[static_cast<size_t>(kv.first)];
        max_p          = std::max(max_p, p);
        max_q          = std::max(max_q, q);
        max_abs_diff   = std::max(max_abs_diff, std::abs(p - q));
    }
    double sum_p = 0.0, sum_q = 0.0;
    for (const auto & kv : ref) {
        sum_p += std::exp(kv.second - max_p);
        sum_q += std::exp(cand[static_cast<size_t>(kv.first)] - max_q);
    }
    double kld = 0.0;
    for (const auto & kv : ref) {
        const double lp = (kv.second - max_p) - std::log(sum_p);
        const double lq = (cand[static_cast<size_t>(kv.first)] - max_q) - std::log(sum_q);
        const double p  = std::exp(lp);
        kld += p * (lp - lq);
    }
    return kld;
}

std::vector<int32_t> encode_prompt_text(const Engine & engine, const std::string & prompt, bool chat, bool thinking) {
    const std::string text = chat ? Tokenizer::format_chat(
                                        {
                                            { "user", prompt }
    },
                                        thinking) :
                                    prompt;
    return engine.tokenizer().encode(text, true);
}

std::vector<int32_t> build_prompt_tokens(const Engine & engine, const Options & o) {
    std::vector<int32_t> ids = encode_prompt_text(engine, o.prompt, o.chat, o.thinking);
    if (o.prompt_toks > 0) {
        std::vector<int32_t> base = engine.tokenizer().encode(
            "The quick brown fox jumps over the lazy dog while computing matrix multiplications on RDNA3.5.\n", false);
        if (base.empty()) {
            base.push_back(100);
        }
        ids.clear();
        ids.reserve(static_cast<size_t>(o.prompt_toks));
        while (static_cast<int>(ids.size()) < o.prompt_toks) {
            for (int32_t t : base) {
                ids.push_back(t);
                if (static_cast<int>(ids.size()) == o.prompt_toks) {
                    break;
                }
            }
        }
    }
    return ids;
}

}  // namespace

int main(int argc, char ** argv) {
    try {
        const Options o = parse_args(argc, argv);

        EngineConfig cfg;
        cfg.model_path        = o.model;
        cfg.tokenizer_path    = o.tokenizer;
        cfg.capacity          = o.capacity;
        cfg.prefill_attn_mode = o.prefill_attn;
        cfg.prefill_gdn_mode  = o.prefill_gdn;
        cfg.enable_mtp        = (o.mode == "m4");
        cfg.draft_vocab_limit = o.draft_vocab;
        cfg.mtp_min_prob      = o.mtp_min_prob;
        cfg.kv_q8             = o.kv_q8;
        cfg.repack_mode       = o.repack_mode;
        cfg.spec_stats        = o.spec_stats;
        cfg.dflash2_path      = o.dflash2;
        if (o.depth < 0 || o.depth > (o.dflash2.empty() ? 3 : 7) ||
            (!o.dflash2.empty() && (o.mode != "m4" || o.depth < 4))) {
            throw std::invalid_argument("DFlash2 requires --mode m4 --depth 4..7; MTP supports 0..3");
        }

        Engine               engine(cfg);
        std::vector<int32_t> prompt_ids;

        if (!o.check_oracle.empty()) {
            const Oracle ref    = load_oracle(o.check_oracle, cfg.capacity, engine.vocab_size());
            const auto   logits = engine.eval_last_logits(ref.prompt);
            check_logits(logits, engine.vocab_size());
            double       max_diff     = 0.0;
            const double kld          = topk_kl_divergence(ref.topk, logits, max_diff);
            const auto   gen          = (o.mode == "m4") ?
                                            engine.generate_m4(ref.prompt, static_cast<int>(ref.generated.size()), o.depth, true) :
                                            engine.generate_m3(ref.prompt, static_cast<int>(ref.generated.size()), true);
            size_t       exact_prefix = 0;
            while (exact_prefix < ref.generated.size() && exact_prefix < gen.tokens.size() &&
                   ref.generated[exact_prefix] == gen.tokens[exact_prefix]) {
                ++exact_prefix;
            }
            const bool ok = std::isfinite(kld) && kld <= o.max_kld && exact_prefix == ref.generated.size();
            std::printf(
                "{\"oracle_check\":%s,\"topk_kld\":%.9g,\"max_abs_diff\":%.9g,"
                "\"greedy_match\":%zu,\"greedy_total\":%zu}\n",
                ok ? "true" : "false", kld, max_diff, exact_prefix, ref.generated.size());
            return ok ? 0 : 1;
        }

        prompt_ids = build_prompt_tokens(engine, o);
        const std::vector<int32_t> warmup_ids =
            o.has_warmup_prompt ? encode_prompt_text(engine, o.warmup_prompt, o.chat, o.thinking) : prompt_ids;

        if (!o.dump_oracle.empty()) {
            Oracle ora;
            ora.prompt      = prompt_ids;
            const auto logs = engine.eval_last_logits(prompt_ids);
            check_logits(logs, engine.vocab_size());
            ora.topk       = topk_logits(logs, 64);
            const auto gen = (o.mode == "m4") ? engine.generate_m4(prompt_ids, o.max_tokens, o.depth, true) :
                                                engine.generate_m3(prompt_ids, o.max_tokens, true);
            ora.generated  = gen.tokens;
            save_oracle(o.dump_oracle, ora);
            std::fprintf(stderr, "Saved oracle to %s (prompt=%zu, gen=%zu, top1=%d)\n", o.dump_oracle.c_str(),
                         ora.prompt.size(), ora.generated.size(), ora.topk.empty() ? -1 : ora.topk[0].first);
            return 0;
        }

        auto run_once = [&](const std::vector<int32_t> & ids) -> GenerationResult {
            return (o.mode == "m4") ? engine.generate_m4(ids, o.max_tokens, o.depth, o.ignore_eos) :
                                      engine.generate_m3(ids, o.max_tokens, o.ignore_eos);
        };

        std::ostringstream memory;
        auto               measured_run = [&](bool warmup, int rep) {
            const auto & ids = warmup ? warmup_ids : prompt_ids;
            if (!o.memory_stats) {
                return run_once(ids);
            }
            const auto before = bench::MemoryStats::capture();
            auto       result = run_once(ids);
            const auto after  = bench::MemoryStats::capture();
            memory << (memory.tellp() > 0 ? "," : "") << "{\"warmup\":" << (warmup ? "true" : "false")
                   << ",\"rep\":" << rep << ",\"ttft_ms\":" << result.ttft_ms << ",\"total_ms\":" << result.total_ms
                   << ",\"output_tokens\":" << result.tokens.size();
            after.write_delta(memory, before);
            memory << "}";
            return result;
        };
        for (int w = 0; w < o.warmup; ++w) {
            (void) measured_run(true, w);
        }

        std::vector<double> prefill_tps, decode_tps, ttft_ms, total_ms;
        GenerationResult    last;
        std::ostringstream  diagnostics;
        bool                first = true;
        for (int r = 0; r < o.reps; ++r) {
            last = measured_run(false, r);
            prefill_tps.push_back(last.prefill_tps);
            decode_tps.push_back(last.decode_tps);
            ttft_ms.push_back(last.ttft_ms);
            total_ms.push_back(last.total_ms);
            if (o.spec_stats) {
                for (int depth = 0; depth <= 7; ++depth) {
                    const auto & s = last.by_depth[depth];
                    if (!s.cycles) {
                        continue;
                    }
                    diagnostics << (first ? "" : ",") << "{\"rep\":" << r << ",\"depth\":" << depth
                                << ",\"cycles\":" << s.cycles << ",\"accepted\":" << s.accepted
                                << ",\"rejected_cycles\":" << s.rejected << ",\"above_prefix\":" << s.above_prefix
                                << ",\"draft_ms\":" << s.draft_ms << ",\"verify_ms\":" << s.verify_ms
                                << ",\"commit_submit_ms\":" << s.commit_ms;
                    if (s.dflash_cycles) {
                        diagnostics << ",\"dflash_cycles\":" << s.dflash_cycles << ",\"dflash_accepted_by_position\":[";
                        for (int i = 0; i < depth; ++i) {
                            diagnostics << (i ? "," : "") << s.dflash_accepted[i];
                        }
                        diagnostics << "]";
                    }
                    diagnostics << "}";
                    first = false;
                }
            }
        }

        if (o.print_text) {
            std::fprintf(stderr, "\n--- Output (%zu tokens) ---\n%s\n---\n", last.tokens.size(),
                         engine.tokenizer().decode(last.tokens, false).c_str());
        }

        const double accept_rate =
            last.spec_drafted > 0 ? static_cast<double>(last.spec_accepted) / static_cast<double>(last.spec_drafted) :
                                    0.0;
        const auto mm = [](const std::vector<double> & v) {
            auto [mn, mx] = std::minmax_element(v.begin(), v.end());
            return std::pair<double, double>{ v.empty() ? 0.0 : *mn, v.empty() ? 0.0 : *mx };
        };
        const auto [d_min, d_max] = mm(decode_tps);
        const auto [p_min, p_max] = mm(prefill_tps);

        std::printf(
            "{"
            "\"mode\":\"%s\","
            "\"toks_tier\":%u,"
            "\"prompt_tokens\":%d,"
            "\"output_tokens\":%zu,"
            "\"depth\":%d,"
            "\"draft_vocab\":%d,"
            "\"reps\":%d,"
            "\"gpu_gib\":%.3f,"
            "\"prefill_tps_median\":%.3f,\"prefill_tps_range\":[%.3f,%.3f],"
            "\"ttft_ms_median\":%.3f,"
            "\"decode_tps_median\":%.3f,\"decode_tps_range\":[%.3f,%.3f],"
            "\"total_ms_median\":%.3f,"
            "\"spec_cycles\":%d,\"spec_drafted\":%d,\"spec_accepted\":%d,\"spec_accept_rate\":%.4f"
            "%s%s}\n",
            o.mode.c_str(), engine.tokenizer().info().tier, last.prompt_tokens, last.tokens.size(),
            o.mode == "m4" ? o.depth : 0, o.draft_vocab, o.reps,
            static_cast<double>(engine.gpu_allocated_bytes()) / double(1ull << 30), median(prefill_tps), p_min, p_max,
            median(ttft_ms), median(decode_tps), d_min, d_max, median(total_ms), last.spec_cycles, last.spec_drafted,
            last.spec_accepted, accept_rate,
            o.spec_stats ? (",\"spec_by_depth\":[" + diagnostics.str() + "]").c_str() : "",
            o.memory_stats ? (",\"memory_by_run\":[" + memory.str() + "]").c_str() : "");
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "gungnir-bench error: %s\n", e.what());
        return 1;
    }
}
