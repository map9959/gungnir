#include "qwen4_depth.hpp"

#include "dflash2_defaults.hpp"
#include "qwen4_forecast.hpp"

#include <limits>
#include <stdexcept>
#include <string>

using gungnir::qwen4::DraftDepth;

static void expect(const DraftDepth & policy, int depth) {
    if (policy.depth() != depth) {
        throw std::runtime_error("unexpected Qwen4 draft depth");
    }
}

static void test_recent_draft() {
    using gungnir::qwen4::recent_draft;
    const auto recent = recent_draft({ 65535, 65536, 248043, 248044, 65536, 248319 }, 248043);
    if (recent[0] != 248043 || recent[1] != 65536 || recent[2] != -1 || recent.back() != -1) {
        throw std::runtime_error("recent draft membership");
    }
    std::vector<int32_t> history(513, 1);
    history.front() = 90000;
    if (recent_draft(history, 0)[0] != -1) {
        throw std::runtime_error("stale draft ID");
    }
    for (int i = 0; i < 70; ++i) {
        history.push_back(70000 + i);
    }
    if (recent_draft(history, 70070).back() != 70007) {
        throw std::runtime_error("recent draft capacity");
    }
}

static void test_mtp_gap() {
    using gungnir::qwen4::MtpGap;
    for (int id : { 98304, 147455, 147456, 245759 }) {
        std::vector<int32_t> output(31, id);
        output.insert(output.end(), { 98303, 245760, 248044, 248319 });
        if (MtpGap::select(output).end) {
            throw std::runtime_error("early MTP gap");
        }
        output.push_back(id);
        const int first = id < 147456 ? 147456 : 98304;
        const int last  = id < 147456 ? 245760 : 147456;
        for (int hit : { first, last - 1 }) {
            auto gap = MtpGap::select(output);
            gap.observe(first - 1);
            gap.observe(last);
            if (gap.begin != first || gap.end != last) {
                throw std::runtime_error("wrong MTP gap");
            }
            output.push_back(hit);
            gap.observe(hit);
            gap.observe(id);
            if (gap.begin || gap.end || MtpGap::select(output).end) {
                throw std::runtime_error("missed MTP restoration");
            }
            output.pop_back();
        }
    }
}

static void check_repeat() {
    using gungnir::qwen4::forecast::extend_neural;
    const std::vector<int32_t> history = { 30,  31, 300, 33, 34, 35, 36, 300, 38, 39,  40, 41, 42,
                                           300, 44, 45,  46, 47, 48, 49, 30,  31, 301, 33, 34 };
    auto check = [](const std::vector<int32_t> & input, int limit, float p, int expected, int name = 301) {
        int32_t       ids[17]  = { -1, 35, 36, name, 38, 39, 40, 41 };
        const float   scores[] = { 1, 1, 1, 1, 1, 1, p };
        const int     depth    = extend_neural(input, ids + 1, limit, scores);
        const int32_t want[]   = { -1, 35, 36, name, 38, 39, 40, 41, 42, name, 44, 45, 46, 47, 48, 49 };
        if (depth != expected || !std::equal(ids, ids + 1 + expected, want) ||
            std::any_of(ids + 1 + expected, ids + 17, [](int id) { return id != 0; })) {
            throw std::runtime_error("repeated fragment extension");
        }
    };
    check(history, 15, 0.9f, 15);
    check(history, 14, 1.f, 7);
    check(history, 15, 0.89f, 7);
    check(history, 15, std::numeric_limits<float>::quiet_NaN(), 7);
    check(history, 15, 1.f, 7, 302);
    check({}, 15, 1.f, 7);
    auto exact = history;
    exact[22]  = 300;
    check(exact, 15, 1.f, 15, 300);
    for (auto id : { 15, 24, 248044 }) {
        auto changed = history;
        changed[19]  = id;
        check(changed, 15, 1.f, 7);
        changed    = history;
        changed[2] = changed[22] = id;
        check(changed, 15, 1.f, 7);
    }
    for (auto id : { 300, 301 }) {
        auto ambiguous = history;
        ambiguous[0] = ambiguous[20] = id;
        check(ambiguous, 15, 1.f, 7);
    }
    auto stale = history;
    stale.insert(stale.begin() + 20, 768 - history.size(), 60);
    check(stale, 15, 1.f, 15);
    stale.insert(stale.begin() + 20, 60);
    check(stale, 15, 1.f, 7);
}

static void check_forecasts() {
    // Map digits, numeric punctuation and newlines to their model IDs. The remaining
    // characters stand for arbitrary single-token field separators.
    auto encode = [](const std::string & text) {
        std::vector<int32_t> ids;
        for (char c : text) {
            ids.push_back(c == '\n'            ? 198 :
                          c == ','             ? 11 :
                          c == '.'             ? 13 :
                          c >= '0' && c <= '9' ? 15 + c - '0' :
                                                 int(c));
        }
        return ids;
    };
    using namespace gungnir::qwen4::forecast;
    auto check = [&](const std::string & text, const std::string & expected, decltype(&propose) predict = propose) {
        const auto want = encode(expected);
        int32_t    got[9]{};
        const bool ok = predict(encode(text), got + 1);
        if (ok != !want.empty() || got[0] || got[8] ||
            (ok && (want.size() != 7 || !std::equal(want.begin(), want.end(), got + 1)))) {
            throw std::runtime_error("Qwen4 row forecast for " + text + " expected " + expected);
        }
    };
    const std::string grouped = "\n|994|998|\n|995|1,000|\n|996|1,002|\n|997|1,004|\n|998|1,006|\n|999|1,008|\n";
    check(grouped, "|1,000|", formatted);
    check(grouped + "|1,000", "|1,010|", formatted);
    check(grouped + "|1,000|1,010|", "\n|1,001", formatted);
    check(grouped + "|1,000|1,011|", "", formatted);
    check(grouped + "|1,001", "", formatted);
    check(grouped + "|1,00|1,010|\n", "", formatted);
    check(grouped + "|1000|1,010|\n", "", formatted);
    check(grouped + "|1,000|1,01|\n", "", formatted);
    check(grouped + "|1,000|1,010.0|\n", "", formatted);
    check(grouped + "|1,000!1,010|\n", "", formatted);
    check(grouped + "|1,000|1,010,000,000,000|\n", "", formatted);
    const std::string decimals = "\n|0|0.00|\n|1|3.22|\n|2|6.44|\n|3|9.66|\n|4|12.87|\n|5|16.09|\n";
    check(decimals, "|6|19.3", formatted);
    check(decimals + "|", "", formatted);
    check(decimals + "|6|19.31", "|\n|7|22", formatted);
    check(decimals + "|6|19.31|", "\n|7|22.", formatted);
    check(decimals + "|6|19.39|", "", formatted);
    check(decimals + "|6|19.31!", "", formatted);
    check(decimals + "|6|19.3.0|\n", "", formatted);
    check(decimals + "|6|019.31|\n", "", formatted);
    check(decimals + "|6|99.99|\n", "", formatted);
    check(decimals, "|6|19.3");
    check(grouped, "|1,000|");
    std::string squares = "\n";
    for (int i = 1; i <= 12; ++i) {
        squares += "|" + std::to_string(i) + "|" + std::to_string(i * i) + "|\n";
    }
    check(squares, "|13|169");
    const auto next = encode("|13|169|\n|14|196|\n");
    for (int limit = 0; limit <= 16; ++limit) {
        int32_t   ids[17]{};
        const int depth    = propose_block(encode(squares), ids + 1, limit);
        const int expected = limit < 7 ? 0 : limit < 11 ? 7 : limit < 15 ? 11 : 15;
        if (depth != expected || ids[0] || ids[depth + 1] || !std::equal(ids + 1, ids + depth + 1, next.begin())) {
            throw std::runtime_error("wide forecast length or content");
        }
    }
    int32_t partial[15]{};
    if (propose_block(encode(decimals), partial, 15) != 7 || propose_block(encode(squares + "|13|18"), partial, 15)) {
        throw std::runtime_error("wide forecast ignored uncertain continuation");
    }
    const auto history   = encode(squares);
    float      scores[7] = { 1, 1, 1, 1, 1, 1, 0.9f };
    for (int limit : { 7, 10, 11, 14, 15 }) {
        int32_t ids[16]{};
        std::copy_n(next.begin(), 7, ids);
        const int expected = limit < 11 ? 7 : limit < 15 ? 11 : 15;
        if (extend_neural(history, ids, limit, scores) != expected || ids[expected] ||
            !std::equal(ids, ids + expected, next.begin())) {
            throw std::runtime_error("neural extension boundary");
        }
    }
    for (int conflict : { -1, 4, 5, 6 }) {
        int32_t ids[16]{};
        std::copy_n(next.begin(), 7, ids);
        if (conflict < 0) {
            scores[0] = 0.99f;
        } else {
            scores[0] = 1.f;
            ++ids[conflict];
        }
        const std::vector<int32_t> before(ids, ids + 16);
        if (extend_neural(history, ids, 15, scores) != 7 || !std::equal(before.begin(), before.end(), ids)) {
            throw std::runtime_error("changed uncertain or conflicting neural draft");
        }
    }
    for (int capture : { 7, 11, 15 }) {
        for (int rem : { 7, 8, 11, 12, 15, 16, 512 }) {
            for (int mtp : { 7, 8, 11, 12, 15, 16, 4096 }) {
                for (int pos : { 0, 2035, 2036, 2039, 2040, 2048, 2051, 2052, 4095 }) {
                    const int limit    = proposal_limit(capture, rem, mtp, 2051 - pos);
                    int       expected = 0;
                    for (int rows : { 8, 12, 16 }) {
                        if (rows <= rem && rows <= mtp && rows <= capture + 1 && (rows == 8 || pos + rows < 2052)) {
                            expected = rows - 1;
                        }
                    }
                    if (propose_block(history, partial, limit) != expected) {
                        throw std::runtime_error("forecast crossed a cache or sparse boundary");
                    }
                }
            }
        }
    }
    check(squares + "|13|16", "9|\n|14|");
    check(squares + "|13|18", "");
    check(squares + "|13|!", "");
    check(squares + std::string(97, '|'), "");
    check("\n|1|1|\n|2|4|\n|3|9|\n|4|16|\n", "");
    check("\n|01|1|\n|02|1|\n|03|2|\n|04|3|\n|05|5|\n|06|8|\n", "|07|13|");
    check("\n|1|A|\n|2|B|\n|3|A|\n|4|B|\n|5|A|\n|6|B|\n|7|A|\n", "|8|B|\n|");
    check("\n|5|x|\n|4|x|\n|3|x|\n|2|x|\n|1|x|\n|0|x|\n", "");
    std::string large = "\n";
    for (int i = 1; i <= 20; ++i) {
        large += "|" + std::to_string(1000000000000LL + i) + "|\n";
    }
    check(large, "");
    // No wraparound when a partial row ends exactly at the field cap.
    std::string fields;
    for (int i = 0; i < 16; ++i) {
        fields += "|1";
    }
    std::string repeated = "\n";
    for (int i = 0; i < 6; ++i) {
        repeated += fields + "\n";
    }
    check(repeated + fields, "\n|1|1|1");
    check(repeated + fields + "|", "");
}

int main() {
    test_recent_draft();
    test_mtp_gap();
    check_forecasts();
    check_repeat();
    using gungnir::qwen4::prefill_chunk_rows;
    for (int n : { 1, 4095, 4096, 4097, 4224, 4225, 4336, 5436, 6144, 6145, 7935, 7936, 8192, 16384 }) {
        const int base = std::min(4096, n);
        if (prefill_chunk_rows(n, 6144, true, true) != (n >= 4225 && n <= 6144 ? n : base) ||
            prefill_chunk_rows(n, 6144, true, false) != base || prefill_chunk_rows(n, 4096, true, true) != base ||
            prefill_chunk_rows(n, 1024, true, true) != std::min(n, 1024) ||
            prefill_chunk_rows(n, 8192, false, true) != (n >= 7936 ? std::min(n, 8192) : base)) {
            throw std::runtime_error("prefill merge boundary");
        }
    }
    using gungnir::qwen4::draft_warm_start;
    for (int rows : { 1, 15, 16, 17, 2047, 2048, 2049, 2064, 3235, 4096, 5436, 8191 }) {
        for (int following : { 0, 1, 15, 16, 1340, 2047, 2048, 4096 }) {
            for (bool checkpoint : { false, true }) {
                const int start = draft_warm_start(rows, following, checkpoint);
                const int live  = std::min(rows, checkpoint ? 2048 : std::max(0, 2048 - following));
                if (start < 0 || start > rows - live || (start != rows && start % 16) || rows - start - live >= 16 ||
                    (!live && start != rows)) {
                    throw std::runtime_error("DFlash2 prefill window");
                }
            }
        }
    }
    for (int flags = 0; flags < 8; ++flags) {
        const gungnir::DFlash2Defaults cli{ bool(flags & 1), bool(flags & 2), bool(flags & 4) };
        std::string                    mode  = "m3";
        int                            depth = cli.depth_set ? 5 : 3, vocab = 0;
        cli.apply(mode, depth, vocab);
        if (mode != (cli.mode_set ? "m3" : "m4") || depth != (cli.depth_set ? 5 : 7) ||
            vocab != (cli.vocab_set || cli.depth_set ? 0 : 65536)) {
            throw std::runtime_error("DFlash2 CLI defaults");
        }
    }
    using gungnir::qwen4::BlockBudget;
    for (int depth : { 11, 15 }) {
        BlockBudget wide;
        for (int i = 0; i < 4; ++i) {
            if (wide.fallback(depth, depth, 250, false)) {
                throw std::runtime_error("wide forecast cold cost");
            }
        }
    }
    BlockBudget established;
    for (int i = 0; i < 8; ++i) {
        if (established.fallback(7, 3, 32, true)) {
            throw std::runtime_error("initial cost threshold");
        }
    }
    if (established.fallback(7, 0, 40, true) || !established.fallback(7, 0, 40, true)) {
        throw std::runtime_error("established cost threshold");
    }
    BlockBudget cost;
    if (cost.fallback(7, 3, 32, true) || cost.fallback(7, 3, 32, true) || cost.fallback(7, 3, 32, true) ||
        !cost.fallback(7, 3, 33, true)) {
        throw std::runtime_error("cost boundary");
    }
    BlockBudget cold;
    for (int i = 0; i < 9; ++i) {
        if (cold.fallback(3, 3, 200, false)) {
            throw std::runtime_error("cold graph");
        }
    }
    BlockBudget weighted;
    if (weighted.fallback(7, 7, 32, true) || weighted.fallback(1, 0, 21, true) || weighted.fallback(1, 0, 21, true)) {
        throw std::runtime_error("committed-token weighting");
    }
    BlockBudget slow;
    for (int i = 0; i < 3; ++i) {
        if (slow.fallback(7, 3, 33, true) != (i == 2)) {
            throw std::runtime_error("slow blocks");
        }
    }
    BlockBudget   covered, excluded, transient, too_slow;
    const int32_t low[]  = { 65535, 248044, 65536 };
    const int32_t high[] = { 65536, 248043 };
    BlockBudget   delayed(512, 384), short_request(511, 384), near_sparse(512, 383), legacy(512, 384);
    BlockBudget   half(512, 384), less(512, 384), short_output(511, 384);
    const int32_t split[] = { 65536, 248044 };
    for (int i = 1; i <= 48; ++i) {
        half.fallback(2, 1, 18, true, split);
        less.fallback(2, 1, 18, true, i == 1 ? low : split);
        short_output.fallback(2, 1, 18, true, split);
        if (half.prefer_full_mtp() != (i == 48) || less.prefer_full_mtp() || short_output.prefer_full_mtp()) {
            throw std::runtime_error("low coverage handoff");
        }
    }
    half.fallback(2, 1, 18, true, split);
    if (half.prefer_full_mtp()) {
        throw std::runtime_error("late full-vocabulary handoff");
    }
    for (int i = 1; i <= 49; ++i) {
        if (delayed.fallback(2, 1, 32, true, low) != (i >= 48) ||
            short_request.fallback(2, 1, 32, true, low) != (i >= 3) ||
            near_sparse.fallback(2, 1, 32, true, low) != (i >= 3) || legacy.fallback(2, 1, 32, true) != (i >= 3)) {
            throw std::runtime_error("DFlash2 trial length");
        }
    }
    for (int i = 0; i < 16; ++i) {
        if (covered.fallback(2, 1, 32, true, low) != (i >= 2) || excluded.fallback(1, 1, 32, true, high) ||
            transient.fallback(1, 1, 32, true, i == 0 ? high : low) != (i >= 11) ||
            too_slow.fallback(1, 1, 37, true, high) != (i >= 11)) {
            throw std::runtime_error("relative block budget");
        }
    }
    using gungnir::qwen4::block_prefix;
    for (int depth = 0; depth <= 7; ++depth) {
        for (int stop = 0; stop <= 7; ++stop) {
            int32_t ids[7]{};
            std::fill(ids + stop, ids + 7, 42);
            const int got = gungnir::qwen4::before_stop(ids, depth, [](int32_t id) { return id == 42; });
            if (got != (stop < 4 ? std::min(stop, depth) : depth)) {
                throw std::runtime_error("terminal proposal depth");
            }
        }
    }
    float confidence[] = { 1, 1, 1, 1, 1, 1, 1 };
    for (int limit = 0; limit <= 7; ++limit) {
        if (block_prefix(confidence, limit) != (limit == 7 ? 7 : std::min(3, limit))) {
            throw std::runtime_error("block verification cap");
        }
    }
    for (int i = 0; i < 7; ++i) {
        confidence[i] = std::numeric_limits<float>::quiet_NaN();
        if (block_prefix(confidence, 7) != std::clamp(i, 1, 3)) {
            throw std::runtime_error("invalid block confidence");
        }
        confidence[i] = 1;
    }
    confidence[3] = 0.375f;
    if (block_prefix(confidence, 7) != 7) {
        throw std::runtime_error("block tail boundary");
    }
    confidence[1] = 0.32f;
    confidence[2] = 0.99f;
    if (block_prefix(confidence, 7) != 2) {
        throw std::runtime_error("joint block confidence");
    }
    using gungnir::qwen4::draft_budget;
    using gungnir::qwen4::DraftBudget;
    if (draft_budget(nullptr, 2048) != DraftBudget::Off || draft_budget(nullptr, 4095) != DraftBudget::Off ||
        draft_budget(nullptr, 4096) != DraftBudget::Sequential || draft_budget("0", 32768) != DraftBudget::Off ||
        draft_budget("1", 23) != DraftBudget::Pair || draft_budget("1", 32768) != DraftBudget::Pair ||
        draft_budget("2", 23) != DraftBudget::Sequential || draft_budget("2", 32768) != DraftBudget::Sequential ||
        draft_budget("20", 23) != DraftBudget::Off || draft_budget("", 8192) != DraftBudget::Off ||
        draft_budget("11", 8192) != DraftBudget::Off) {
        throw std::runtime_error("draft budget selection");
    }
    using gungnir::qwen4::verification_prefix;
    float p[] = { 0.8f, 0.625f, 0.99f };
    if (verification_prefix(p, 2) != 2 || verification_prefix(p, 3) != 2) {
        throw std::runtime_error("joint survival threshold");
    }
    p[1] = 1;
    if (verification_prefix(p, 3) != 3) {
        throw std::runtime_error("unexpected third proposal trim");
    }
    p[0] = 0.4f;
    if (verification_prefix(p, 3) != 1) {
        throw std::runtime_error("unexpected second proposal");
    }
    if (verification_prefix(p, 3, 0.4f) != 2) {
        throw std::runtime_error("long-context budget boundary");
    }
    using gungnir::qwen4::launch_third;
    if (launch_third(p[0], p[1]) || !launch_third(0.9f, 1.f) || launch_third(0.94f, 0.95f) ||
        !launch_third(0.95f, 0.95f) || launch_third(1.f, std::numeric_limits<float>::quiet_NaN())) {
        throw std::runtime_error("third predictor launch threshold");
    }
    DraftDepth budget(3);
    for (int i = 0; i < 8; ++i) {
        budget.observe_width(1, 0, 20);
    }
    expect(budget, 0);
    gungnir::qwen4::DraftCoverage coverage;
    if (coverage.prefix({ 65535, 65536, 131071, 248044, 248319 }) != 65536 ||
        coverage.prefix({ 65536, 131071, 131072 }) != 131072 || coverage.prefix({ 131072, 248043 }) != 131072 ||
        coverage.prefix({ 131072, 131072, 248043 }) != 248044 || coverage.prefix({ 131072, 248043 }) != 248044 ||
        coverage.prefix({ 65536, 65537, 248043 }) != 131072) {
        throw std::runtime_error("draft coverage boundary or hysteresis");
    }
    std::vector<int32_t> mixed{ 65536, 65537, 65538 };
    mixed.resize(26, 0);
    if (coverage.prefix(mixed) != 65536 || gungnir::qwen4::DraftCoverage{}.prefix({ 65536, 65537 }) != 65536) {
        throw std::runtime_error("stale draft coverage");
    }

    using gungnir::qwen4::proposal_prefix;
    std::vector<int32_t> recent(15, 98303);
    if (proposal_prefix(recent)) {
        throw std::runtime_error("premature proposal filter");
    }
    recent.push_back(247808);
    if (proposal_prefix(recent) != 98304) {
        throw std::runtime_error("missing control partition");
    }
    for (int id : { 98304, 247807 }) {
        recent.push_back(id);
        recent.insert(recent.end(), 31, 0);
        if (proposal_prefix(recent)) {
            throw std::runtime_error("uncovered proposal window");
        }
        recent.push_back(1);
        if (proposal_prefix(recent) != 98304) {
            throw std::runtime_error("stale proposal history");
        }
    }
    recent.assign(63, 16383);
    if (proposal_prefix(recent) != 98304) {
        throw std::runtime_error("premature small proposal filter");
    }
    recent.push_back(248044);
    if (proposal_prefix(recent) != 16384) {
        throw std::runtime_error("missing small proposal filter");
    }
    recent.push_back(16384);
    if (proposal_prefix(recent) != 98304) {
        throw std::runtime_error("proposal partition boundary");
    }
    using gungnir::qwen4::prompt_draft;
    std::vector<int32_t> history;
    for (int i = 1; i <= 24; ++i) {
        history.push_back(i);
    }
    const auto prefix = history;
    history.insert(history.end(), { 90000, 7, 8 });
    history.insert(history.end(), prefix.begin(), prefix.end() - 1);
    int32_t out[3]{};
    if (!prompt_draft(history, 27, 24, 3, out) || out[0] != 90000 || out[1] != 7 || out[2] != 8 ||
        prompt_draft(history, 27, 6, 1, out) || prompt_draft(history, 27, 24, 0, out) ||
        prompt_draft(history, 26, 24, 3, out) || prompt_draft(history, 28, 24, 1, out)) {
        throw std::runtime_error("invalid prompt continuation or boundary");
    }
    history.insert(history.end(), { 24, 90000, 9, 8 });
    history.insert(history.end(), prefix.begin(), prefix.end() - 1);
    if (prompt_draft(history, 54, 24, 2, out) || !prompt_draft(history, 54, 24, 1, out) || out[0] != 90000 ||
        prompt_draft(history, 0, 24, 1, out)) {
        throw std::runtime_error("ambiguous or generated continuation");
    }

    DraftDepth policy(3);
    expect(policy, 2);
    policy.observe(2, 30);
    expect(policy, 3);
    policy.observe(0, 40);
    expect(policy, 2);
    policy.observe(2, 30);
    expect(policy, 3);

    for (int i = 0; i < 8; ++i) {
        policy.observe(0, 32);
    }
    for (int pause : { 8, 16, 32 }) {
        for (int i = 0; i < pause; ++i) {
            expect(policy, 0);
            policy.observe(0, 24);
        }
        expect(policy, 1);
        if (pause == 32) {
            // A probe that commits a draft immediately leaves fallback.
            policy.observe(1, 32);
            expect(policy, 2);
            policy.observe(2, 30);
            expect(policy, 2);  // Higher measured cost at three. Reprobe after three successes.
            policy.observe(2, 30);
            policy.observe(2, 30);
            expect(policy, 3);
            break;
        }
        policy.observe(0, 32);
    }

    DraftDepth capped(1);
    for (int i = 0; i < 8; ++i) {
        capped.observe(0, 25);
    }
    for (int i = 0; i < 8; ++i) {
        expect(capped, 0);
        capped.observe(0, 30);
    }
    capped.observe(0, 25);
    expect(capped, 1);  // AR costs more, even for the same rejection pattern.
    capped.observe(1, 25);
    expect(capped, 1);
}
