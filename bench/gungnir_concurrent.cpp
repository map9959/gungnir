// c++ -std=c++20 -O2 -pthread bench/gungnir_concurrent.cpp $(pkg-config --cflags --libs libcurl)
#include "concurrent_window.hpp"

#include <curl/curl.h>

#include <algorithm>
#include <barrier>
#include <charconv>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <latch>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {
using concurrent::Clock;
using concurrent::Time;
using Samples = std::vector<double>;

double seconds(Time end, Time start) {
    return std::chrono::duration<double>(end - start).count();
}

struct Options {
    std::string loom, data, prompt_file;
    int         warmups = 6;
    int         clients = 0, stall_ms = 0;
    std::string url   = "http://127.0.0.1:18476/v1/chat/completions";
    std::string label = "local";
    int         reps  = 1;
    int         turns = 1, tool_tokens = 0;
    int         output_tokens = 0;
    bool        agents = false, disconnect = false, raw = false, require_overlap = false;
    bool        single = false;
    bool        prefix = false;
    bool        batch_prefix = false;
    bool        retries      = false;
};

std::string escape(std::string_view text) {
    std::string    out;
    constexpr char hex[] = "0123456789abcdef";
    for (unsigned char c : text) {
        if (c < 32) {
            out += "\\u00";
            out += hex[c >> 4];
            out += hex[c & 15];
        } else {
            if (c == '"' || c == '\\') {
                out += '\\';
            }
            out += c;
        }
    }
    return out;
}

constexpr const char * topics[] = { "rain", "snow",  "wind", "clouds", "storms", "light",  "sound", "heat",
                                    "ice",  "water", "air",  "waves",  "stars",  "plants", "trees", "rocks" };

struct Request {
    int         topic;
    int         tokens  = 64;
    int         context = 0;
    bool        cancel  = false;
    std::string text{};
    int         padding = 0;
    std::string session{};

    std::string body() const {
        if (!text.empty()) {
            return R"({"model":"qwen","temperature":0,"max_tokens":)" + std::to_string(tokens) +
                   (session.empty() ? "" : ",\"cache_session\":\"" + escape(session) + "\"") +
                   R"(,"stream":true,"stream_options":{"include_usage":true},"chat_template_kwargs":{"enable_thinking":false},"messages":[{"role":"user","content":")" +
                   escape(text) + R"("}]})";
        }
        std::string prompt;
        for (int i = 0; i < context; ++i) {
            prompt += "Use concrete observations and simple language. ";
        }
        for (int i = 0; i < padding; ++i) {
            prompt += "Clear ";
        }
        prompt += "Write a detailed 500 word science lesson for children about ";
        prompt += topics[topic];
        prompt += " with five examples and a quiz.";
        return R"({"model":"qwen","temperature":0,"max_tokens":)" + std::to_string(tokens) +
               (session.empty() ? "" : ",\"cache_session\":\"" + escape(session) + "\"") +
               R"(,"stream":true,"stream_options":{"include_usage":true},"messages":[{"role":"user","content":")" +
               prompt + R"("}]})";
    }
};

// The two servers emit one JSON object per data line. Match quoted keys only:
// escaped quotes inside generated text must never be interpreted as usage.
std::string_view value(std::string_view line, std::string_view key) {
    auto pos = line.find(key);
    if (pos == line.npos) {
        return {};
    }
    line.remove_prefix(pos + key.size());
    pos = line.find_first_not_of(" \t");
    if (pos == line.npos || line[pos] != ':') {
        return {};
    }
    pos = line.find_first_not_of(" \t", pos + 1);
    return pos == line.npos ? std::string_view{} : line.substr(pos);
}

int count(std::string_view s) {
    if (s.empty()) {
        return -1;
    }
    int n;
    auto [ptr, ec] = std::from_chars(s.data(), s.data() + s.size(), n);
    return ec == std::errc{} && ptr != s.data() + s.size() && std::string_view(",} \t").find(*ptr) != s.npos ? n : -1;
}

struct Stream : concurrent::Trace {
    std::string * deltas = nullptr;
    bool         loom = false, usage_seen = false, stopped = false;
    int          cached   = -1;
    int          stall_ms = 0;
    bool         length   = false;
    Time         start{}, end{};
    std::string  pending;
    int          prompt = -1;
    bool         done = false, invalid = false, cancel = false, aborted = false;
    long         status = 0;
    CURLcode     rc     = CURLE_FAILED_INIT;
    std::latch * joined = nullptr;

    void release_joiners() {
        if (joined) {
            joined->count_down();
            joined = nullptr;
        }
    }

    void event(std::string_view line, Time arrival) {
        if (!line.starts_with("data:")) {
            return;
        }
        line.remove_prefix(5);
        while (!line.empty() && (line.front() == ' ' || line.front() == '\t')) {
            line.remove_prefix(1);
        }
        if (line.ends_with('\r')) {
            line.remove_suffix(1);
        }
        if (done || !value(line, "\"error\"").empty()) {
            invalid = true;
        }
        if (line == "[DONE]") {
            done = true;
            return;
        }
        auto reason = value(line, "\"finish_reason\"");
        if (reason.starts_with("\"length\"")) {
            length = true;
        } else if (loom && reason.starts_with("\"stop\"")) {
            stopped = true;
        } else if (!reason.empty() && !reason.starts_with("null")) {
            invalid = true;
        }
        if (auto usage = value(line, "\"usage\""); usage.starts_with('{')) {
            usage_seen = true;
            cached     = count(value(usage, "\"cached_tokens\""));
            prompt     = count(value(usage, "\"prompt_tokens\""));
            tokens     = count(value(usage, "\"completion_tokens\""));
        }
        auto nonempty = [&](std::string_view key) {
            auto text = value(line, key);
            return text.size() >= 2 && text.front() == '"' && text[1] != '"';
        };
        if (!nonempty("\"content\"") && !(loom && nonempty("\"reasoning_content\""))) {
            return;
        }
        arrivals.push_back(arrival);
        if (deltas) {
            deltas->append(value(line, "\"content\""));
            deltas->push_back('\n');
        }
        if (arrivals.size() == 1) {
            release_joiners();
            if (stall_ms) {
                std::this_thread::sleep_for(std::chrono::milliseconds(stall_ms));
            }
        }
    }

    static size_t receive(char * p, size_t size, size_t n, void * data) {
        auto &     s       = *static_cast<Stream *>(data);
        const auto arrival = Clock::now();
        s.pending.append(p, size * n);
        size_t begin = 0;
        for (;;) {
            auto nl = s.pending.find('\n', begin);
            if (nl == std::string::npos) {
                break;
            }
            s.event(std::string_view(s.pending).substr(begin, nl - begin), arrival);
            begin = nl + 1;
        }
        s.pending.erase(0, begin);
        if (s.cancel && s.arrivals.size() >= 4 && !s.done && s.tokens < 0) {
            s.aborted = true;
            return 0;
        }
        return size * n;
    }

    bool valid(int expected) const {
        if (status != 200 || invalid || arrivals.empty()) {
            return false;
        }
        if (cancel) {
            return aborted && rc == CURLE_WRITE_ERROR;
        }
        return rc == CURLE_OK && done && length && prompt > 0 && tokens == expected;
    }

    void finish_loom(int limit) {
        if (!usage_seen) {
            tokens = static_cast<int>(arrivals.size());
        }
        if (status != 200 || rc != CURLE_OK || invalid || !done || !(length || stopped) ||
            (usage_seen && prompt <= 0) || tokens < 0 || tokens > limit ||
            (arrivals.empty() && !(stopped && tokens <= 1))) {
            auto detail = status >= 400 ?
                              " response=" + pending.substr(0, 300) :
                              " events=" + std::to_string(arrivals.size()) + " prompt=" + std::to_string(prompt) +
                                  " done=" + std::to_string(done) + " length=" + std::to_string(length) +
                                  " stop=" + std::to_string(stopped) + " invalid=" + std::to_string(invalid);
            throw std::runtime_error("invalid stream: HTTP=" + std::to_string(status) +
                                     " curl=" + curl_easy_strerror(rc) + " tokens=" + std::to_string(tokens) + detail);
        }
    }

    double decode_rate() const {
        return tokens > 1 && !arrivals.empty() && end > arrivals.front() ?
                   (tokens - 1) / seconds(end, arrivals.front()) :
                   0;
    }

    bool valid_fixed_decode(int expected) const {
        return valid(expected) && usage_seen && !stopped && cached <= 0 && decode_rate() > 0;
    }

    double prefill_rate() const {
        if (!usage_seen || prompt <= 0 || cached > 0 || arrivals.empty() || arrivals.front() <= start) {
            throw std::runtime_error("prefill requires uncached prompt usage and a positive first-text latency");
        }
        return prompt / seconds(arrivals.front(), start);
    }
};

template <class Wait> void run(const Options & opts, const Request & request, Stream & s, Wait wait) {
    auto   body    = request.body();
    auto * curl    = curl_easy_init();
    auto * headers = curl_slist_append(nullptr, "Content-Type: application/json");
    s.cancel       = request.cancel;
    s.loom         = !request.text.empty();
    if (curl && headers) {
        curl_easy_setopt(curl, CURLOPT_URL, opts.url.c_str());
        curl_easy_setopt(curl, CURLOPT_HTTPHEADER, headers);
        curl_easy_setopt(curl, CURLOPT_POSTFIELDS, body.c_str());
        curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, Stream::receive);
        curl_easy_setopt(curl, CURLOPT_WRITEDATA, &s);
        curl_easy_setopt(curl, CURLOPT_NOSIGNAL, 1L);
        // Cold long-context requests can exceed 90 s before the first text event.
        const bool long_context =
            opts.loom == "32k" || opts.loom == "32k-doc" || opts.loom == "pf32k" || opts.loom == "pf16k";
        // Allow long fixed-work bursts to finish even at ten tokens/s per client.
        const long timeout = std::max(long_context ? 240L : 90L, 30L + opts.output_tokens / 10);
        curl_easy_setopt(curl, CURLOPT_TIMEOUT, timeout);
    }
    s.start = wait();
    if (curl && headers) {
        s.rc  = curl_easy_perform(curl);
        s.end = Clock::now();
        curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &s.status);
        if (s.loom && s.status == 200 && !s.pending.empty()) {
            s.event(s.pending, s.end);
        }
    }
    s.release_joiners();  // Also unblock on failed or empty anchor responses.
    curl_slist_free_all(headers);
    curl_easy_cleanup(curl);
}

double median(Samples v) {
    std::sort(v.begin(), v.end());
    return (v[v.size() / 2] + v[(v.size() - 1) / 2]) / 2;
}

void distribution(std::ostream & out, const char * name, Samples & v) {
    if (v.empty()) {
        return;
    }
    std::sort(v.begin(), v.end());
    out << ' ' << name << "_s[p50,p95,p99,max]=" << median(v) << ',' << v[std::ceil(.95 * v.size()) - 1] << ','
        << v[std::ceil(.99 * v.size()) - 1] << ',' << v.back();
}

struct Stats {
    Samples            throughput, first, latency, gaps;
    Samples            individual, fairness;
    Samples            steady, windows, window_tokens;
    std::map<int, int> prompts;
    int                joins = 0, replacements = 0, cancellations = 0;

    void report(const Options & opts, int n) {
        auto & out = opts.raw ? std::cerr : std::cout;
        out << std::fixed << std::setprecision(6) << opts.label << " n=" << n << " count=" << first.size()
            << " tps[median,min,max]=" << median(throughput) << ','
            << *std::min_element(throughput.begin(), throughput.end()) << ','
            << *std::max_element(throughput.begin(), throughput.end());
        distribution(out, "ttft", first);
        distribution(out, "latency", latency);
        distribution(out, "gap", gaps);
        if (!individual.empty()) {
            out << " stream_tps[median,min,max]=" << median(individual) << ','
                << *std::min_element(individual.begin(), individual.end()) << ','
                << *std::max_element(individual.begin(), individual.end());
        }
        if (!fairness.empty()) {
            out << " jain_min=" << *std::min_element(fairness.begin(), fairness.end());
        }
        if (!opts.agents && opts.turns == 1) {
            out << " steady_runs=" << steady.size() << '/' << opts.reps;
            if (steady.empty()) {
                out << " steady_tps=NA";
            } else {
                auto [lo, hi] = std::minmax_element(steady.begin(), steady.end());
                out << " steady_tps[median,min,max]=" << median(steady) << ',' << *lo << ',' << *hi
                    << " window_s[median]=" << median(windows) << " window_tokens[median]=" << median(window_tokens);
            }
        }
        out << " prompt_tokens:count";
        for (auto [len, freq] : prompts) {
            out << ' ' << len << ':' << freq;
        }
        if (opts.agents) {
            out << " joined_during_anchor=" << joins << '/' << opts.reps << " replaced_during_anchor=" << replacements
                << '/' << opts.reps << " disconnected=" << cancellations;
        }
        out << std::endl;
    }
};

bool batch(const Options & opts, int rep, int n, Stats & stats) {
    const bool           agents = opts.agents && rep;
    std::vector<Request> requests;
    if (agents) {
        // Three live slots: replace the short (or disconnected) second stream.
        requests = {
            { 0, 192 },
            { 1, opts.disconnect ? 96 : 16, 2, opts.disconnect },
            { 2, 64, opts.tool_tokens ? (opts.tool_tokens - 33) / 7 : 12 },
            { 3, 48, 4 }
        };
    } else {
        for (int i = 0; i < n * (rep ? opts.turns : 1); ++i) {
            requests.push_back({ i % 16, opts.output_tokens ? opts.output_tokens : 64 });
        }
    }
    std::vector<Stream> streams(requests.size());
    std::latch          first_content(1), vacancy(1);
    if (agents) {
        streams[0].joined   = &first_content;
        streams[0].stall_ms = opts.stall_ms;
    }
    Time                      start;
    const size_t              clients = agents ? requests.size() : size_t(n);
    std::barrier              gate(clients, [&]() noexcept { start = Clock::now(); });
    std::vector<std::jthread> workers;
    for (size_t client = 0; client < clients; ++client) {
        workers.emplace_back([&, client] {
            for (size_t i = client; i < requests.size(); i += clients) {
                run(opts, requests[i], streams[i], [&] {
                    if (i >= clients) {
                        return Clock::now();
                    }
                    gate.arrive_and_wait();
                    if (!agents || i < 2) {
                        return start;
                    }
                    first_content.wait();
                    if (i == 3) {
                        vacancy.wait();
                    }
                    return Clock::now();
                });
                if (agents && i == 1) {
                    vacancy.count_down();
                }
            }
        });
    }
    workers.clear();  // Join before inspecting results.
    int  total = 0;
    double sum_rate = 0, sum_squares = 0;
    Time end   = start;
    for (size_t i = 0; i < requests.size(); ++i) {
        auto & s = streams[i];
        if (!s.valid(requests[i].tokens)) {
            std::cerr << "failed rep=" << rep << " n=" << n << " request=" << i << " HTTP=" << s.status
                      << " curl=" << curl_easy_strerror(s.rc) << " content=" << !s.arrivals.empty()
                      << " done=" << s.done << " prompt=" << s.prompt << " tokens=" << s.tokens
                      << " expected=" << requests[i].tokens << " cancel=" << s.cancel << '\n';
            return false;
        }
        if (!rep) {
            continue;
        }
        if (s.aborted) {
            ++stats.cancellations;
            continue;
        }
        total += s.tokens;
        end = std::max(end, s.end);
        ++stats.prompts[s.prompt];
        stats.first.push_back(seconds(s.arrivals.front(), s.start));
        stats.latency.push_back(seconds(s.end, s.start));
        const double rate = s.decode_rate();
        stats.individual.push_back(rate);
        sum_rate += rate;
        sum_squares += rate * rate;
        for (size_t j = 1; j < s.arrivals.size(); ++j) {
            stats.gaps.push_back(seconds(s.arrivals[j], s.arrivals[j - 1]));
        }
        if (opts.raw) {
            std::cout << opts.label << ' ' << rep << ' ' << n << ' ' << s.prompt << ' ' << s.tokens << ' '
                      << stats.first.back() << ' ' << stats.latency.back() << '\n';
        }
    }
    if (agents) {
        stats.joins += streams[2].arrivals.front() < streams[0].arrivals.back();
        stats.replacements += streams[3].arrivals.front() < streams[0].arrivals.back();
    } else if (rep && opts.turns == 1) {
        if (sum_squares > 0) {
            stats.fairness.push_back(sum_rate * sum_rate / (streams.size() * sum_squares));
        }
        if (auto window = concurrent::overlap(streams)) {
            stats.steady.push_back(window->tokens / window->seconds);
            stats.windows.push_back(window->seconds);
            stats.window_tokens.push_back(window->tokens);
        }
    }
    if (rep) {
        stats.throughput.push_back(total / seconds(end, start));
    }
    return true;
}

std::string document(const std::string & path) {
    std::ifstream in(path, std::ios::binary);
    if (!in || in.peek() == EOF) {
        throw std::runtime_error("missing or empty " + path);
    }
    return { std::istreambuf_iterator<char>(in), {} };
}

// prompt_set.py limits sections in Unicode code points, then trims a partial paragraph.
std::string section(std::string_view doc, const std::string & heading, std::string_view example) {
    auto start = doc.find("\n" + heading + "\n");
    if (start == doc.npos) {
        throw std::runtime_error("missing p4 section: " + heading);
    }
    doc.remove_prefix(start + 1);
    auto leading = [](unsigned char c) {
        return (c & 0xc0) != 0x80;
    };
    auto   left = std::count_if(example.begin(), example.end(), leading);
    size_t i    = 0;
    for (; i < doc.size(); ++i) {
        if (leading(doc[i]) && left-- == 0) {
            break;
        }
    }
    doc      = doc.substr(0, i);
    auto cut = doc.rfind("\n\n");
    return std::string(doc.substr(0, cut ? cut : doc.npos));
}

Stream fetch(const Options & opts, const std::string & text, int limit) {
    Stream s;
    run(opts, { 0, limit, 0, false, text }, s, [] { return Clock::now(); });
    if (s.status != 400 || limit != 128) {
        s.finish_loom(limit);
    }
    return s;
}

template <class Fetch> std::optional<double> decode(const std::string & text, int limit, int index, Fetch request) {
    for (int attempt = 0; attempt < 2; ++attempt) {
        auto s = request(attempt ? "[retry seed p4] " + text : text, limit);
        std::cout << "sample=" << index << " attempt=" << attempt + 1;
        if (s.status == 400) {
            std::cout << " over_context\n";
            return {};
        }
        std::cout << " prompt=" << s.prompt << " completion=" << s.tokens << " events=" << s.arrivals.size()
                  << " usage=" << s.usage_seen << " cached=" << s.cached;
        if (s.cached > s.prompt / 2) {
            std::cout << " cache_hit\n";
            return {};
        }
        if (s.tokens >= limit / 2 && s.decode_rate() > 0) {
            std::cout << " ttft_s=" << seconds(s.arrivals.front(), s.start) << " decode_tps=" << s.decode_rate()
                      << std::endl;
            return std::round(s.decode_rate() * 100) / 100;
        }
        std::cout << " short_response\n";
    }
    return {};
}

double c4_pass(const Options & opts, const std::string & essay, const std::vector<std::string> & fixed) {
    std::vector<Stream>       streams(4);
    std::vector<std::jthread> workers;
    for (int i = 0; i < 4; ++i) {
        workers.emplace_back([&, i] {
            std::string text;
            if (fixed.empty()) {
                auto now = std::chrono::system_clock::now().time_since_epoch();
                char stamp[40];
                auto result = std::to_chars(stamp, stamp + sizeof(stamp), std::chrono::duration<double>(now).count(),
                                            std::chars_format::fixed);
                text        = "[" + std::string(stamp, result.ptr) + " " + std::to_string(i) + "] " + essay;
            } else {
                text = fixed[i];
            }
            run(opts, { 0, 400, 0, false, text }, streams[i], [] { return Clock::now(); });
        });
    }
    workers.clear();
    for (auto & s : streams) {
        s.finish_loom(400);
        if (!fixed.empty() && !s.valid_fixed_decode(400)) {
            throw std::runtime_error("invalid fixed c4 stream");
        }
    }
    auto window = concurrent::overlap(streams);
    if (!window) {
        throw std::runtime_error("no four-stream decode overlap");
    }
    double rate = window->tokens / window->seconds;
    std::cout << " window_s=" << window->seconds << " window_tokens=" << window->tokens << " completion/events=";
    for (const auto & s : streams) {
        std::cout << s.tokens << '/' << s.arrivals.size() << (s.usage_seen ? " " : "* ");
    }
    std::cout << "first_ms=";
    for (const auto & s : streams) {
        std::cout << 1000 * seconds(s.arrivals.front(), s.start) << ',';
    }
    std::cout << " stream_tps=";
    for (const auto & s : streams) {
        std::cout << s.decode_rate() << ',';
    }
    std::cout << " agg_tps=" << rate << std::endl;
    return rate;
}

// Keep the document-only diagnostic separate from the standard essay panel.
std::string long_prompt(std::string_view row, const std::string & instruction, std::string doc) {
    if (row == "32k-doc") {
        return doc;
    }
    return "[seed p4 ctx32] " + instruction + "\n\n" + doc;
}

// Keep the order stable: sample IDs identify the workload across servers.
constexpr std::string_view diverse_prompts[] = {
    "Implement a bounded LRU cache in C++20. Include the full implementation, unit tests, complexity analysis and a "
    "discussion of iterator invalidation.",
    "A museum has four rooms A, B, C and D. Six tours each visit three distinct rooms in order. No two tours may "
    "share the same first two rooms in order. Give a schedule that balances visits per room, prove it is balanced, "
    "and explain how to enumerate all such schedules without counting reorderings of the tours.",
    "Write an 800-word short story about a cartographer who discovers a missing railway station. Use dialogue and "
    "include a scene set in a busy market.",
    "Décrivez en 800 mots le fonctionnement des marées, avec des exemples concrets, deux expériences simples et "
    "une discussion des limites de chaque expérience.",
    "请用一千字详细介绍古代中国的水利工程，比较都江堰和大运河的设计、施工方法、维护机制及其对当地社会的长期影响。",
    "Return only a JSON array of 24 distinct fictional library books. Include title, author, year, subject, "
    "shelf number and a two-sentence synopsis for every entry."
};

struct PromptSet {
    std::string essay, instruction[4], heading[4], concurrent_essay, greeting;

    explicit PromptSet(const std::string & dir) {
        std::ifstream input(dir + "/prompts.txt");
        auto          read = [&](std::string & line) {
            if (!std::getline(input, line) || line.empty() || line.back() == '\r') {
                throw std::runtime_error("expected ten LF-delimited lines in prompts.txt");
            }
        };
        read(essay);
        for (int i = 0; i < 4; ++i) {
            read(instruction[i]);
            if (i) {
                read(heading[i]);
            }
        }
        read(concurrent_essay);
        read(greeting);
    }

    std::vector<std::string> render(const std::string & row, const std::string & dir) const {
        if (row == "short") {
            return { essay };
        }
        if (row == "diverse") {
            return { std::begin(diverse_prompts), std::end(diverse_prompts) };
        }
        auto large = document(dir + "/doc_32000.txt");
        if (row == "32k" || row == "32k-doc") {
            return { long_prompt(row, instruction[0], std::move(large)) };
        }
        auto                     small = document(dir + "/doc_2000.txt");
        std::vector<std::string> prompts;
        for (int i = 0; i < 4; ++i) {
            prompts.push_back("[seed p4 ctx2k-" + std::to_string(i) + "] " + instruction[i] + "\n\n" +
                              (i ? section(large, heading[i], small) : small));
        }
        return prompts;
    }
};

int prefill_size(std::string_view row) {
    for (int k : { 1, 2, 8, 16, 32 }) {
        if (row == "pf" + std::to_string(k) + "k") {
            return k * 1000;
        }
    }
    return 0;
}

std::vector<std::string> read_prompts(std::istream & input, size_t expected = 0) {
    std::vector<std::string> prompts;
    for (std::string line; std::getline(input, line);) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (line.empty()) {
            throw std::runtime_error("empty line in prompt file");
        }
        prompts.push_back(std::move(line));
    }
    if (input.bad() || !input.eof() || prompts.empty()) {
        throw std::runtime_error("expected a readable, nonempty prompt file");
    }
    if (expected && prompts.size() != expected) {
        throw std::runtime_error("expected exactly " + std::to_string(expected) + " prompts");
    }
    return prompts;
}

bool loom_benchmark(const Options & opts) {
    std::cout << std::fixed << std::setprecision(6);
    if (const int n = prefill_size(opts.loom)) {
        const auto doc = document(opts.data + "/doc_" + std::to_string(n) + ".txt");
        Samples    rates;
        for (int i = 0; i <= opts.reps; ++i) {
            const auto nonce = std::chrono::system_clock::now().time_since_epoch().count();
            auto       text  = "[" + std::to_string(nonce) + " " + std::to_string(n) + " " + std::to_string(i) +
                        "] Summarize this documentation in one sentence.\n\n" + doc;
            const auto s    = fetch(opts, text, 4);
            const auto rate = s.prefill_rate();
            std::cout << "rep=" << i << " prompt=" << s.prompt << " ttft_s=" << seconds(s.arrivals.front(), s.start)
                      << " prefill_tps=" << rate << std::endl;
            if (i) {
                rates.push_back(rate);
            }
        }
        std::cout << opts.label << " row=" << opts.loom << " median_prefill_tps=" << median(rates) << '\n';
        return true;
    }
    PromptSet p(opts.data);
    std::vector<std::string> prompts;
    if (!opts.prompt_file.empty()) {
        std::ifstream file(opts.prompt_file);
        prompts = read_prompts(file, opts.loom == "c4" ? 4 : 0);
    }
    if (opts.loom == "c4") {
        fetch(opts, p.greeting, 8);
        double prev = 0;
        for (int i = 1; i <= opts.warmups; ++i) {
            std::cout << "warmup=" << i << ' ';
            double rate = c4_pass(opts, p.concurrent_essay, prompts);
            if (i >= 3 && std::abs(rate - prev) <= .10 * std::max(rate, prev)) {
                break;
            }
            prev = rate;
        }
        Samples rates;
        for (int rep = 1; rep <= opts.reps; ++rep) {
            try {
                std::cout << "rep=" << rep;
                rates.push_back(c4_pass(opts, p.concurrent_essay, prompts));
            } catch (const std::runtime_error & e) {
                if (!prompts.empty()) {
                    throw;
                }
                std::cerr << " skipped: " << e.what() << '\n';
            }
        }
        if (rates.empty()) {
            return false;
        }
        std::cout << opts.label << (prompts.empty() ? " c4_steady=" : " c4_fixed=") << median(rates)
                  << " valid=" << rates.size() << '/' << opts.reps << '\n';
        return true;
    }
    if (prompts.empty()) {
        prompts = p.render(opts.loom, opts.data);
    }
    int  limit    = opts.output_tokens     ? opts.output_tokens :
                    opts.loom == "diverse" ? 512 :
                    opts.loom == "short"   ? 300 :
                    opts.loom == "2k"      ? 256 :
                                             128;
    bool complete = true;
    for (int rep = 1; rep <= opts.reps; ++rep) {
        auto warm = fetch(opts, "[warm-up seed p4] " + p.essay, 300);
        std::cout << "rep=" << rep << " warmup_decode_tps=" << warm.decode_rate() << std::endl;
        Samples rates;
        double  decode_seconds = 0;
        for (size_t i = 0; i < prompts.size(); ++i) {
            if (opts.output_tokens) {
                // Fixed-work regression panel: never retry with a different prefix.
                const auto s = fetch(opts, prompts[i], limit);
                if (!s.valid_fixed_decode(limit)) {
                    std::cerr << "invalid fixed sample=" << i << " HTTP=" << s.status << " tokens=" << s.tokens
                              << " cached=" << s.cached << '\n';
                    return false;
                }
                decode_seconds += seconds(s.end, s.arrivals.front());
                rates.push_back(s.decode_rate());
                std::cout << "sample=" << i << " prompt=" << s.prompt << " completion=" << s.tokens
                          << " decode_tps=" << s.decode_rate()
                          << " first_ms=" << 1000 * seconds(s.arrivals.front(), s.start) << std::endl;
                continue;
            }
            if (auto rate =
                    decode(prompts[i], limit, i, [&](const auto & text, int n) { return fetch(opts, text, n); })) {
                rates.push_back(*rate);
            }
        }
        if (opts.output_tokens) {
            std::cout << "pooled_decode_tps=" << (limit - 1) * double(rates.size()) / decode_seconds << ' ';
        }
        std::cout << opts.label << " p4=" << opts.loom << " valid=" << rates.size() << '/' << prompts.size()
                  << " median_tps=" << (rates.empty() ? "NA" : std::to_string(median(rates))) << '\n';
        complete &= rates.size() == prompts.size();
    }
    return opts.loom != "diverse" || complete;
}

// Measure the template overhead on the short warmup. Context sentences
// still contribute seven tokens and each additional "Clear " contributes one.
bool single_benchmark(const Options & opts) {
    int base = 0;
    for (int target : { 0, 512, 2048, 4096 }) {
        Request request{ 0, 64, (target - base) / 7 };
        request.padding = (target - base) % 7;
        Samples first, rates, total;
        for (int rep = 0; rep <= opts.reps; ++rep) {
            Stream s;
            run(opts, request, s, [] { return Clock::now(); });
            if (!target && (s.prompt == 33 || s.prompt == 44)) {
                base = target = s.prompt;
            }
            if (!s.valid(request.tokens) || s.prompt != target || s.cached > 0 || s.decode_rate() <= 0) {
                std::cerr << "Invalid single-stream response: HTTP=" << s.status << " expected=" << target
                          << " prompt=" << s.prompt << " cached=" << s.cached << " output=" << s.tokens << '\n';
                return false;
            }
            if (rep) {
                first.push_back(1000 * seconds(s.arrivals.front(), s.start));
                rates.push_back(s.decode_rate());
                total.push_back(seconds(s.end, s.start));
            }
        }
        std::cout << opts.label << " prompt=" << target << " ttft_ms=" << median(first)
                  << " decode_tps=" << median(rates) << " total_s=" << median(total) << std::endl;
    }
    return true;
}

// Prime one checkpoint, then compare the same suffix with and without
// the session key. Capture serialized content deltas, excluding request IDs.
bool prefix_benchmark(const Options & opts) {
    std::string       records;
    const std::string key(32, 'a');  // Public synthetic fixture only.
    for (int i = 0; i < (opts.batch_prefix ? 75 : 380); ++i) {
        records += "Shelf " + std::to_string(i) + " contains " + std::to_string(i % 37) + " blue folders.\n";
    }
    for (int rep = 0; rep <= opts.reps; ++rep) {
        Request req{ 0, 32 };
        req.text = records + "Write a detailed 500 word inventory report for department " + std::to_string(rep) + ".";
        std::string reference;
        for (bool reuse : { false, true, true, false }) {
            req.session = reuse ? key : "";
            Stream      s;
            std::string deltas;
            s.deltas = &deltas;
            run(opts, req, s, [] { return Clock::now(); });
            const int expected = opts.batch_prefix ? ((s.prompt - 1) / 256) * 256 : 4096;
            if (!s.valid(req.tokens) || expected <= 0 || s.prompt <= expected ||
                (opts.batch_prefix && s.prompt >= 4096) ||
                (reuse && rep ? s.cached != expected : !reuse && s.cached > 0)) {
                throw std::runtime_error("unexpected prefix response: HTTP " + std::to_string(s.status) +
                                         " prompt=" + std::to_string(s.prompt) + " cached=" + std::to_string(s.cached));
            }
            if (reference.empty()) {
                reference = deltas;
            }
            if (reference != deltas) {
                throw std::runtime_error("prefix content changed");
            }
            std::cout << "rep=" << rep << " prompt=" << s.prompt << " cached=" << std::max(0, s.cached)
                      << " first_ms=" << 1000 * seconds(s.arrivals.front(), s.start)
                      << " total_ms=" << 1000 * seconds(s.end, s.start) << std::endl;
        }
    }
    return true;
}

bool retries(const Options & opts) {
    Stream warm;
    run(opts, Request{ 0, 32 }, warm, [] { return Clock::now(); });
    if (!warm.valid(32) || warm.prompt <= 0 || warm.prompt >= 512) {
        return false;
    }
    for (int target : { 512, 1024, 2048, 4096, 8192, 16384 }) {
        Request req{ 0, 32, (target - warm.prompt) / 7 };
        req.padding = (target - warm.prompt) % 7;
        for (int rep = 0; rep < opts.reps; ++rep) {
            std::string       reference;
            // Adjacent sizes share thousands of IDs. Keep the save leg cold
            // even when there is only one repetition per size.
            const std::string key = std::to_string(target) + "a" + std::to_string(rep);
            for (int leg : { 0, 1, 2, 3, 4 }) {
                req.session = leg == 0 || leg == 4 ? "" : std::string(32 - key.size(), '0') + key;
                Stream      s;
                std::string deltas;
                s.deltas = &deltas;
                run(opts, req, s, [] { return Clock::now(); });
                if (!leg) {
                    reference = deltas;
                }
                if (!s.valid(req.tokens) || s.prompt != target || deltas != reference ||
                    std::max(0, s.cached) != ((leg == 2 || leg == 3) ? target : 0)) {
                    std::cerr << "retry mismatch target=" << target << " prompt=" << s.prompt << " cached=" << s.cached
                              << " leg=" << leg << '\n';
                    return false;
                }
                std::cout << "prompt=" << target << " rep=" << rep << " leg=" << leg << " cached=" << s.cached
                          << " first_ms=" << 1000 * seconds(s.arrivals.front(), s.start)
                          << " total_ms=" << 1000 * seconds(s.end, s.start) << std::endl;
            }
        }
    }
    return true;
}

bool benchmark(const Options & opts) {
    if (opts.retries) {
        return retries(opts);
    }
    if (opts.prefix) {
        return prefix_benchmark(opts);
    }
    if (opts.single) {
        return single_benchmark(opts);
    }
    if (!opts.loom.empty()) {
        return loom_benchmark(opts);
    }
    std::map<int, Stats> stats;
    Stats                warmup;
    if (!batch(opts, 0, 2, warmup)) {
        return false;
    }
    for (int rep = 1; rep <= opts.reps; ++rep) {
        if (opts.agents) {
            if (!batch(opts, rep, 3, stats[3])) {
                return false;
            }
        } else {
            for (int n : { 1, 2, 4, 8, 16 }) {
                if (opts.clients && n != opts.clients) {
                    continue;
                }
                if (!batch(opts, rep, n, stats[n])) {
                    return false;
                }
            }
        }
    }
    for (auto & [n, row] : stats) {
        row.report(opts, n);
        if (opts.require_overlap && (row.joins != opts.reps || row.replacements != opts.reps)) {
            std::cerr
                << "Expected both joining and replacement streams to emit content before the anchor's last delta\n";
            return false;
        }
    }
    return true;
}
}  // namespace

#ifndef GUNGNIR_CONCURRENT_TEST
int main(int argc, char ** argv) {
    Options opts;
    auto    usage = [] {
        std::cerr
            << "Usage: gungnir-concurrent [LABEL [REPS]] [--url FULL_ENDPOINT] [--raw] [--clients 1|2|4|8|16] [--turns "
                  "N | --agents "
                  "[--disconnect] "
                  "[--require-overlap] [--tool-tokens N] [--stall-ms N]]\n"
                  "       gungnir-concurrent [LABEL [REPS]] [--url FULL_ENDPOINT] --single\n"
                  "       gungnir-concurrent [LABEL [REPS]] [--url FULL_ENDPOINT] --prefix|--batch-prefix|--retries\n"
                  "       gungnir-concurrent [LABEL [REPS]] [--url FULL_ENDPOINT] --loom "
                  "short|diverse|2k|32k|32k-doc|c4|pf{1,2,8,16,32}k "
                  "DIR [--warmups "
                  "N] [--prompt-file FILE (diverse or four lines for c4)]\n"
                  "--output-tokens N sets a fixed length (2..8192) for bursts or strict --loom diverse panels.\n"
                  "--turns repeats each client's request without a barrier. --tool-tokens approximates tool context.\n"
                  "Default: local 1, http://127.0.0.1:18476/v1/chat/completions. --raw writes legacy rows to stdout.\n"
                  "TTFT and gaps use nonempty content events. Agent TPS excludes aborted output.\n";
        return 2;
    };
    int positional = 0;
    for (int i = 1; i < argc; ++i) {
        std::string_view arg(argv[i]);
        if (arg == "--help") {
            usage();
            return 0;
        } else if (arg == "--single") {
            opts.single = true;
        } else if (arg == "--prefix" || arg == "--batch-prefix" || arg == "--retries") {
            opts.prefix = true;
            opts.batch_prefix = arg == "--batch-prefix";
            opts.retries      = arg == "--retries";
        } else if (arg == "--prompt-file" && i + 1 < argc) {
            opts.prompt_file = argv[++i];
        } else if (arg == "--output-tokens" && i + 1 < argc) {
            std::string_view v(argv[++i]);
            auto [end, ec] = std::from_chars(v.data(), v.data() + v.size(), opts.output_tokens);
            if (ec != std::errc{} || end != v.data() + v.size() || opts.output_tokens < 2 ||
                opts.output_tokens > 8192) {
                return usage();
            }
        } else if (arg == "--loom" && i + 2 < argc) {
            opts.loom = argv[++i];
            opts.data = argv[++i];
            if (!prefill_size(opts.loom) && opts.loom != "short" && opts.loom != "2k" && opts.loom != "32k" &&
                opts.loom != "32k-doc" && opts.loom != "c4" && opts.loom != "diverse") {
                return usage();
            }
        } else if (arg == "--warmups" && i + 1 < argc) {
            std::string_view v(argv[++i]);
            auto [end, ec] = std::from_chars(v.data(), v.data() + v.size(), opts.warmups);
            if (ec != std::errc{} || end != v.data() + v.size() || opts.warmups < 0) {
                return usage();
            }
        } else if (arg == "--url" && i + 1 < argc) {
            opts.url = argv[++i];
        } else if ((arg == "--clients" || arg == "--stall-ms") && i + 1 < argc) {
            const bool       stall = arg == "--stall-ms";
            int &            num   = stall ? opts.stall_ms : opts.clients;
            std::string_view v(argv[++i]);
            auto [ptr, ec] = std::from_chars(v.data(), v.data() + v.size(), num);
            if (ec != std::errc{} || ptr != v.data() + v.size() || num < 1 ||
                (stall ? num > 60000 : (num > 16 || (num & (num - 1))))) {
                return usage();
            }
            if (stall) {
                opts.agents = true;
            }
        } else if ((arg == "--turns" || arg == "--tool-tokens") && i + 1 < argc) {
            const bool       tool = arg == "--tool-tokens";
            int &            num  = tool ? opts.tool_tokens : opts.turns;
            std::string_view value(argv[++i]);
            auto [end, ec] = std::from_chars(value.data(), value.data() + value.size(), num);
            if (ec != std::errc{} || end != value.data() + value.size() || num < (tool ? 33 : 1) ||
                num > (tool ? 262144 : 1024)) {
                return usage();
            }
            if (tool) {
                opts.agents = true;
            }
        } else if (arg == "--agents") {
            opts.agents = true;
        } else if (arg == "--require-overlap") {
            opts.require_overlap = opts.agents = true;
        } else if (arg == "--disconnect") {
            opts.disconnect = opts.agents = true;
        } else if (arg == "--raw") {
            opts.raw = true;
        } else if (arg.starts_with('-') || positional >= 2) {
            return usage();
        } else if (positional++ == 0) {
            opts.label = arg;
        } else {
            auto [ptr, ec] = std::from_chars(arg.data(), arg.data() + arg.size(), opts.reps);
            if (ec != std::errc{} || ptr != arg.data() + arg.size() || opts.reps < 1) {
                return usage();
            }
        }
    }
    if ((opts.prefix && (opts.single || opts.agents || opts.raw || opts.clients || opts.turns != 1 ||
                         !opts.loom.empty() || opts.output_tokens)) ||
        (opts.output_tokens && (opts.single || opts.agents || (!opts.loom.empty() && opts.loom != "diverse"))) ||
        (!opts.prompt_file.empty() && opts.loom != "diverse" && opts.loom != "c4") ||
        (opts.single && !opts.loom.empty()) ||
        ((opts.single || !opts.loom.empty()) && (opts.agents || opts.raw || opts.clients || opts.turns != 1)) ||
        (opts.warmups != 6 && opts.loom != "c4") || (opts.agents && (opts.raw || opts.turns != 1 || opts.clients))) {
        return usage();
    }
    if (curl_global_init(CURL_GLOBAL_ALL) != CURLE_OK) {
        return 1;
    }
    bool ok = false;
    try {
        ok = benchmark(opts);
    } catch (const std::exception & e) {
        std::cerr << e.what() << '\n';
    }
    curl_global_cleanup();
    return ok ? 0 : 1;
}
#endif
