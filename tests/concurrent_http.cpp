// Exercise the client's internal callbacks with synthetic timestamps and no server.
#define GUNGNIR_CONCURRENT_TEST
#include "../bench/gungnir_concurrent.cpp"

#include <sstream>

void check(bool ok) {
    if (!ok) {
        throw std::runtime_error("HTTP benchmark test failed");
    }
}

int main(int argc, char ** argv) {
    using namespace std::chrono_literals;
    if (argc == 2) {
        std::ifstream input(argv[1]);
        auto          prompts = read_prompts(input);
        std::sort(prompts.begin(), prompts.end());
        check(prompts.size() == 50 && std::adjacent_find(prompts.begin(), prompts.end()) == prompts.end());
    }
    std::istringstream panel(" first \r\n日本語\nlast");
    check(read_prompts(panel) == std::vector<std::string>({ " first ", "日本語", "last" }));
    std::istringstream four("a\nb\nc\nd\n");
    check(read_prompts(four, 4) == std::vector<std::string>({ "a", "b", "c", "d" }));
    for (auto text : { "a\nb\nc", "a\nb\nc\nd\ne" }) {
        std::istringstream bad(text);
        try {
            read_prompts(bad, 4);
            return 1;
        } catch (const std::runtime_error &) {
        }
    }
    for (auto text : { "", "first\n\nlast" }) {
        std::istringstream bad(text);
        try {
            read_prompts(bad);
            return 1;
        } catch (const std::runtime_error &) {
        }
    }
    Options opts;
    opts.loom = "2k";
    opts.data = "missing-input-directory";
    try {
        benchmark(opts);
        return 1;
    } catch (const std::runtime_error & e) {
        check(std::string_view(e.what()).find("prompts.txt") != std::string_view::npos);
    }
    check(section("\n# A\néé\n\nrest", "# A", "12345678") == "# A\néé");
    check(section("\n# A\néé\n\nrest", "# A", "1234é") == "# A\né");
    check(long_prompt("32k", "Discuss.", "π\n") == "[seed p4 ctx32] Discuss.\n\nπ\n");
    check(long_prompt("32k-doc", "Discuss.", "π\n") == "π\n");
    check(std::size(diverse_prompts) == 6);
    for (auto text : diverse_prompts) {
        auto request = Request{ 0, 512, 0, false, std::string(text) }.body();
        check(request.find(text) != request.npos);
        check(request.find(R"("max_tokens":512)") != request.npos);
    }
    auto body = Request{ 0, 300, 0, false, "a\"\\\nπ" }.body();
    check(body.find(R"("enable_thinking":false)") != body.npos);
    check(body.find(R"(a\"\\\u000aπ)") != body.npos);
    Request lesson{ 0, 64, 1 };
    lesson.padding = 2;
    check(lesson.body().find("Use concrete observations and simple language. Clear Clear Write a detailed 500 word "
                             "science lesson for children about rain with five examples and a quiz.") != body.npos);

    Stream s;
    s.loom   = true;
    s.rc     = CURLE_OK;
    s.status = 200;
    Time t{};
    s.event(R"(data: {"delta":{"content":""}})", t);
    s.event(R"(data: {"delta":{"reasoning_content":"r"}})", t + 1s);
    s.event(R"(data: {"delta":{"reasoning_content":"x","content":"y"}})", t + 2s);
    s.event(R"(data: {"finish_reason":"stop"})", t + 2s);
    Stream missing = s;
    s.event(
        R"(data: {"usage":{"prompt_tokens":10,"completion_tokens":150,"prompt_tokens_details":{"cached_tokens":5}}})",
        t + 3s);
    s.event("data: [DONE]\r", t + 3s);
    s.end = t + 3s;
    s.finish_loom(300);
    check(s.arrivals.size() == 2 && s.decode_rate() == 74.5 && s.cached == 5 && !s.valid(300));
    missing.event("data: [DONE]", t + 3s);
    missing.finish_loom(300);
    check(missing.tokens == 2 && !missing.usage_seen);
    Stream fixed = s;
    check(!fixed.valid_fixed_decode(150));
    fixed.length  = true;
    fixed.stopped = false;
    check(!fixed.valid_fixed_decode(150));
    fixed.cached = 0;
    check(fixed.valid_fixed_decode(150) && !fixed.valid_fixed_decode(151));
    fixed.usage_seen = false;
    check(!fixed.valid_fixed_decode(150));
    fixed.usage_seen = true;
    fixed.end        = fixed.arrivals.front();
    check(!fixed.valid_fixed_decode(150));
    int  attempts = 0;
    auto rate     = decode("test", 300, 0, [&](const std::string & text, int n) {
        check(n == 300 && text == (attempts ? "[retry seed p4] test" : "test"));
        return attempts++ ? s : missing;
    });
    check(attempts == 2 && rate == 74.5);
    attempts = 0;
    check(!decode("test", 300, 0, [&](auto, int) {
        ++attempts;
        return missing;
    }) && attempts == 2);
    s.cached = 6;
    check(!decode("test", 300, 0, [&](auto, int) { return s; }));
    check(prefill_size("pf2k") == 2000 && prefill_size("pf32k") == 32000 && !prefill_size("2k"));
    try {
        s.prefill_rate();
        return 1;
    } catch (const std::runtime_error &) {
    }
    s.cached = 0;
    s.start  = t;
    check(s.prefill_rate() == 10.);
    s.status = 400;
    check(!decode("test", 128, 0, [&](auto, int) { return s; }));
    s.status  = 500;
    s.pending = R"({"error":"prefill failed"})";
    try {
        s.finish_loom(300);
        return 1;
    } catch (const std::runtime_error & e) {
        check(std::string_view(e.what()).find("prefill failed") != std::string_view::npos);
    }

    Stream split;
    split.loom = true;
    std::string chunks =
        "data: {\"delta\":{\"content\":\"a\"}}\r\n\ndata: {\"finish_reason\":\"stop\"}\n\ndata: [DONE]\n";
    for (char & c : chunks) {
        Stream::receive(&c, 1, 1, &split);
    }
    check(split.arrivals.size() == 1 && split.stopped && split.done);
    split.rc     = CURLE_OK;
    split.status = 200;
    split.event(R"(data: {"usage":{"prompt_tokens":2}})", t);
    try {
        split.finish_loom(400);
        return 1;
    } catch (const std::runtime_error &) {
    }
}
