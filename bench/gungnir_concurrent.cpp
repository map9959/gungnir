// c++ -std=c++20 -O2 -pthread bench/gungnir_concurrent.cpp $(pkg-config --cflags --libs libcurl)
#include "concurrent_window.hpp"

#include <curl/curl.h>

#include <algorithm>
#include <barrier>
#include <charconv>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <latch>
#include <map>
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
    int         clients = 0, stall_ms = 0;
    std::string url   = "http://127.0.0.1:18476/v1/chat/completions";
    std::string label = "local";
    int         reps  = 1;
    int         turns = 1, tool_tokens = 0;
    bool        agents = false, disconnect = false, raw = false, require_overlap = false;
};

constexpr const char * topics[] = { "rain", "snow",  "wind", "clouds", "storms", "light",  "sound", "heat",
                                    "ice",  "water", "air",  "waves",  "stars",  "plants", "trees", "rocks" };

struct Request {
    int  topic;
    int  tokens  = 64;
    int  context = 0;
    bool cancel  = false;

    std::string body() const {
        std::string prompt;
        for (int i = 0; i < context; ++i) {
            prompt += "Use concrete observations and simple language. ";
        }
        prompt += "Write a detailed 500 word science lesson for children about ";
        prompt += topics[topic];
        prompt += " with five examples and a quiz.";
        return R"({"model":"qwen","temperature":0,"max_tokens":)" + std::to_string(tokens) +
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
        } else if (!reason.empty() && !reason.starts_with("null")) {
            invalid = true;
        }
        if (auto usage = value(line, "\"usage\""); usage.starts_with('{')) {
            prompt = count(value(usage, "\"prompt_tokens\""));
            tokens = count(value(usage, "\"completion_tokens\""));
        }
        auto content = value(line, "\"content\"");
        if (content.size() < 2 || content.front() != '"' || content[1] == '"') {
            return;
        }
        arrivals.push_back(arrival);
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
};

template <class Wait> void run(const Options & opts, Request request, Stream & s, Wait wait) {
    auto   body    = request.body();
    auto * curl    = curl_easy_init();
    auto * headers = curl_slist_append(nullptr, "Content-Type: application/json");
    s.cancel       = request.cancel;
    if (curl && headers) {
        curl_easy_setopt(curl, CURLOPT_URL, opts.url.c_str());
        curl_easy_setopt(curl, CURLOPT_HTTPHEADER, headers);
        curl_easy_setopt(curl, CURLOPT_POSTFIELDS, body.c_str());
        curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, Stream::receive);
        curl_easy_setopt(curl, CURLOPT_WRITEDATA, &s);
        curl_easy_setopt(curl, CURLOPT_NOSIGNAL, 1L);
        curl_easy_setopt(curl, CURLOPT_TIMEOUT, 90L);
    }
    s.start = wait();
    if (curl && headers) {
        s.rc  = curl_easy_perform(curl);
        s.end = Clock::now();
        curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &s.status);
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
            requests.push_back({ i % 16 });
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

bool benchmark(const Options & opts) {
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

int main(int argc, char ** argv) {
    Options opts;
    auto    usage = [] {
        std::cerr
            << "Usage: gungnir-concurrent [LABEL [REPS]] [--url FULL_ENDPOINT] [--raw] [--clients 1|2|4|8|16] [--turns "
                  "N | --agents "
                  "[--disconnect] "
                  "[--require-overlap] [--tool-tokens N] [--stall-ms N]]\n"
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
    if (opts.agents && (opts.raw || opts.turns != 1 || opts.clients)) {
        return usage();
    }
    if (curl_global_init(CURL_GLOBAL_ALL) != CURLE_OK) {
        return 1;
    }
    bool ok = benchmark(opts);
    curl_global_cleanup();
    return ok ? 0 : 1;
}
