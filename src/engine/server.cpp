#include "batch.hpp"
#include "dflash2_defaults.hpp"
#include "engine.hpp"
#include "memory_stats.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <poll.h>
#include <signal.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <future>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace gungnir;
using namespace std::chrono_literals;
using Clock = std::chrono::steady_clock;

static_assert(std::atomic<bool>::is_always_lock_free);
std::atomic<bool> g_stop{ false };
std::mutex        tokenizer_mu;

void on_signal(int) {
    g_stop.store(true);
}

bool wait_socket(int fd, short events, Clock::time_point deadline) {
    pollfd p{ fd, events, 0 };
    while (!g_stop && Clock::now() < deadline) {
        int n = ::poll(&p, 1, 100);
        if (n > 0) {
            return (p.revents & events) != 0;
        }
        if (n < 0 && errno != EINTR) {
            break;
        }
    }
    return false;
}

bool disconnected(int fd) {
    pollfd p{ fd, POLLRDHUP, 0 };
    return g_stop || ::poll(&p, 1, 0) > 0;
}

std::string json_escape(const std::string & s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char ch : s) {
        switch (ch) {
            case '"':
                out += "\\\"";
                break;
            case '\\':
                out += "\\\\";
                break;
            case '\b':
                out += "\\b";
                break;
            case '\f':
                out += "\\f";
                break;
            case '\n':
                out += "\\n";
                break;
            case '\r':
                out += "\\r";
                break;
            case '\t':
                out += "\\t";
                break;
            default:
                if (ch < 0x20) {
                    static const char hex[] = "0123456789abcdef";
                    out += "\\u00";
                    out.push_back(hex[(ch >> 4) & 0xF]);
                    out.push_back(hex[ch & 0xF]);
                } else {
                    out.push_back(static_cast<char>(ch));
                }
                break;
        }
    }
    return out;
}

bool send_all(int fd, const char * data, size_t len) {
    const auto deadline = Clock::now() + 10s;
    while (len > 0) {
        if (g_stop || Clock::now() >= deadline) {
            return false;
        }
        const ssize_t n = ::send(fd, data, len, MSG_NOSIGNAL | MSG_DONTWAIT);
        if (n < 0 && (errno == EINTR || errno == EAGAIN) && wait_socket(fd, POLLOUT, deadline)) {
            continue;
        }
        if (n <= 0) {
            return false;
        }
        data += n;
        len -= static_cast<size_t>(n);
    }
    return true;
}

bool send_all(int fd, const std::string & s) {
    return send_all(fd, s.data(), s.size());
}

void send_json(int fd, int status, const char * reason, const std::string & body) {
    std::string hdr = "HTTP/1.1 " + std::to_string(status) + " " + reason +
                      "\r\nContent-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) +
                      "\r\nConnection: close\r\n\r\n";
    (void) send_all(fd, hdr);
    (void) send_all(fd, body);
}

// Minimal JSON string extractor for OpenAI /v1/chat/completions payloads.
struct JsonCursor {
    const std::string & s;
    size_t              p = 0;

    void skip_ws() {
        while (p < s.size() && (s[p] == ' ' || s[p] == '\t' || s[p] == '\r' || s[p] == '\n')) {
            ++p;
        }
    }

    std::string parse_string() {
        skip_ws();
        if (p >= s.size() || s[p] != '"') {
            throw std::runtime_error("expected JSON string");
        }
        ++p;
        std::string out;
        while (p < s.size() && s[p] != '"') {
            if (s[p] == '\\') {
                ++p;
                if (p >= s.size()) {
                    throw std::runtime_error("unterminated escape");
                }
                switch (s[p++]) {
                    case '"':
                        out.push_back('"');
                        break;
                    case '\\':
                        out.push_back('\\');
                        break;
                    case '/':
                        out.push_back('/');
                        break;
                    case 'b':
                        out.push_back('\b');
                        break;
                    case 'f':
                        out.push_back('\f');
                        break;
                    case 'n':
                        out.push_back('\n');
                        break;
                    case 'r':
                        out.push_back('\r');
                        break;
                    case 't':
                        out.push_back('\t');
                        break;
                    case 'u':
                        {
                            if (p + 4 > s.size()) {
                                throw std::runtime_error("short \\u escape");
                            }
                            unsigned cp = static_cast<unsigned>(std::stoul(s.substr(p, 4), nullptr, 16));
                            p += 4;
                            if (cp < 0x80) {
                                out.push_back(static_cast<char>(cp));
                            } else if (cp < 0x800) {
                                out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
                                out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                            } else {
                                out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
                                out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                                out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                            }
                            break;
                        }
                    default:
                        throw std::runtime_error("bad JSON escape");
                }
            } else {
                out.push_back(s[p++]);
            }
        }
        if (p >= s.size() || s[p] != '"') {
            throw std::runtime_error("unterminated JSON string");
        }
        ++p;
        return out;
    }

    void skip_value(int depth = 0) {
        if (depth > 64) {
            throw std::runtime_error("JSON nesting too deep");
        }
        skip_ws();
        if (p >= s.size()) {
            throw std::runtime_error("unexpected EOF in JSON");
        }
        if (s[p] == '"') {
            (void) parse_string();
        } else if (s[p] == '{') {
            ++p;
            skip_ws();
            if (p < s.size() && s[p] == '}') {
                ++p;
                return;
            }
            while (true) {
                (void) parse_string();
                skip_ws();
                if (p >= s.size() || s[p++] != ':') {
                    throw std::runtime_error("expected ':'");
                }
                skip_value(depth + 1);
                skip_ws();
                if (p < s.size() && s[p] == ',') {
                    ++p;
                } else if (p < s.size() && s[p] == '}') {
                    ++p;
                    return;
                } else {
                    throw std::runtime_error("expected ',' or '}'");
                }
            }
        } else if (s[p] == '[') {
            ++p;
            skip_ws();
            if (p < s.size() && s[p] == ']') {
                ++p;
                return;
            }
            while (true) {
                skip_value(depth + 1);
                skip_ws();
                if (p < s.size() && s[p] == ',') {
                    ++p;
                } else if (p < s.size() && s[p] == ']') {
                    ++p;
                    return;
                } else {
                    throw std::runtime_error("expected ',' or ']'");
                }
            }
        } else {
            while (p < s.size() && s[p] != ',' && s[p] != '}' && s[p] != ']' && s[p] != ' ' && s[p] != '\n' &&
                   s[p] != '\r' && s[p] != '\t') {
                ++p;
            }
        }
    }

    int parse_int() {
        skip_ws();
        size_t start = p;
        if (p < s.size() && (s[p] == '-' || s[p] == '+')) {
            ++p;
        }
        while (p < s.size() && s[p] >= '0' && s[p] <= '9') {
            ++p;
        }
        return std::stoi(s.substr(start, p - start));
    }

    bool parse_bool() {
        skip_ws();
        if (s.compare(p, 4, "true") == 0) {
            p += 4;
            return true;
        }
        if (s.compare(p, 5, "false") == 0) {
            p += 5;
            return false;
        }
        throw std::runtime_error("expected JSON boolean");
    }
};

struct ChatRequest {
    std::string              cache_session;
    std::vector<ChatMessage> messages;
    int                      max_tokens = 256;
    bool                     stream     = false;
    ChatOptions              options;
};

bool parse_chat_option(JsonCursor & c, const std::string & key, ChatOptions & options) {
    if (key != "enable_thinking" && key != "reasoning_effort" && key != "preserve_thinking") {
        return false;
    }
    c.skip_ws();
    if (c.s.compare(c.p, 4, "null") == 0) {
        c.p += 4;
        return true;
    }
    auto set = [&](auto & field, auto value) {
        if (field && *field != value) {
            throw std::invalid_argument("conflicting " + key);
        }
        field = std::move(value);
    };
    if (key == "enable_thinking") {
        set(options.thinking, c.parse_bool());
    } else if (key == "reasoning_effort") {
        set(options.effort, c.parse_string());
    } else {
        set(options.preserve_thinking, c.parse_bool());
    }
    return true;
}

ChatRequest parse_chat_request(const std::string & body, bool qwen4) {
    JsonCursor  c{ body, 0 };
    ChatRequest req;
    c.skip_ws();
    if (c.p >= body.size() || body[c.p++] != '{') {
        throw std::runtime_error("body must be JSON object");
    }
    c.skip_ws();
    while (c.p < body.size() && body[c.p] != '}') {
        const std::string key = c.parse_string();
        c.skip_ws();
        if (c.p >= body.size() || body[c.p++] != ':') {
            throw std::runtime_error("expected ':'");
        }
        if (key == "max_tokens" || key == "max_completion_tokens") {
            req.max_tokens = c.parse_int();
        } else if (key == "cache_session") {
            auto id = c.parse_string();
            if (!req.cache_session.empty() || id.size() != 32 ||
                id.find_first_not_of("0123456789abcdef") != std::string::npos) {
                throw std::invalid_argument("expected one 32-character lowercase hex cache_session");
            }
            req.cache_session = std::move(id);
        } else if (key == "stream") {
            req.stream = c.parse_bool();
        } else if (qwen4 && key == "chat_template_kwargs") {
            c.skip_ws();
            if (c.p >= body.size() || body[c.p++] != '{') {
                throw std::invalid_argument("expected chat options object");
            }
            c.skip_ws();
            if (c.p < body.size() && body[c.p] != '}') {
                while (true) {
                    const auto option = c.parse_string();
                    c.skip_ws();
                    if (c.p >= body.size() || body[c.p++] != ':') {
                        throw std::invalid_argument("expected ':'");
                    }
                    if (!parse_chat_option(c, option, req.options)) {
                        c.skip_value();
                    }
                    c.skip_ws();
                    if (c.p >= body.size() || body[c.p] != ',') {
                        break;
                    }
                    ++c.p;
                }
            }
            if (c.p >= body.size() || body[c.p++] != '}') {
                throw std::invalid_argument("unterminated chat options");
            }
        } else if (key == "messages") {
            c.skip_ws();
            if (c.p >= body.size() || body[c.p++] != '[') {
                throw std::runtime_error("messages must be array");
            }
            c.skip_ws();
            while (c.p < body.size() && body[c.p] != ']') {
                c.skip_ws();
                if (body[c.p++] != '{') {
                    throw std::runtime_error("message must be object");
                }
                ChatMessage msg;
                bool        has_reasoning_content = false;
                c.skip_ws();
                while (c.p < body.size() && body[c.p] != '}') {
                    const std::string mk = c.parse_string();
                    c.skip_ws();
                    if (c.p >= body.size() || body[c.p++] != ':') {
                        throw std::runtime_error("expected ':'");
                    }
                    if (mk == "role") {
                        msg.role = c.parse_string();
                    } else if (mk == "content") {
                        msg.content = c.parse_string();
                    } else if (qwen4 && (mk == "reasoning_content" || mk == "reasoning")) {
                        c.skip_ws();
                        std::string reasoning;
                        if (body.compare(c.p, 4, "null") == 0) {
                            c.p += 4;
                        } else {
                            reasoning = c.parse_string();
                        }
                        if (mk == "reasoning_content" || !has_reasoning_content) {
                            msg.reasoning = std::move(reasoning);
                        }
                        if (mk == "reasoning_content") {
                            has_reasoning_content = true;
                        }
                    } else {
                        c.skip_value();
                    }
                    c.skip_ws();
                    if (c.p < body.size() && body[c.p] == ',') {
                        ++c.p;
                    }
                }
                if (c.p >= body.size() || body[c.p++] != '}') {
                    throw std::runtime_error("unterminated message object");
                }
                req.messages.push_back(std::move(msg));
                c.skip_ws();
                if (c.p < body.size() && body[c.p] == ',') {
                    ++c.p;
                    c.skip_ws();
                }
            }
            if (c.p >= body.size() || body[c.p++] != ']') {
                throw std::runtime_error("unterminated messages array");
            }
        } else if ((!qwen4 && key != "enable_thinking") || !parse_chat_option(c, key, req.options)) {
            c.skip_value();
        }
        c.skip_ws();
        if (c.p < body.size() && body[c.p] == ',') {
            ++c.p;
        }
    }
    if (req.messages.empty()) {
        throw std::runtime_error("messages cannot be empty");
    }
    return req;
}

bool read_http_request(int fd, std::string & method, std::string & path, std::string & body) {
    std::string      raw;
    char             buf[4096];
    size_t           header_end     = std::string::npos;
    size_t           content_length = 0;
    constexpr size_t max_body       = 4u << 20;
    const auto       deadline       = Clock::now() + 15s;
    while (true) {
        if (!wait_socket(fd, POLLIN, deadline)) {
            return false;
        }
        const ssize_t n = ::recv(fd, buf, sizeof(buf), MSG_DONTWAIT);
        if (n < 0 && (errno == EINTR || errno == EAGAIN)) {
            continue;
        }
        if (n <= 0) {
            return false;
        }
        raw.append(buf, static_cast<size_t>(n));
        if (header_end == std::string::npos) {
            header_end = raw.find("\r\n\r\n");
            if (raw.size() > 65536 && header_end == std::string::npos) {
                throw std::runtime_error("headers too large");
            }
            if (header_end != std::string::npos) {
                std::string headers = raw.substr(0, header_end);
                size_t      cl      = headers.find("Content-Length:");
                if (cl == std::string::npos) {
                    cl = headers.find("content-length:");
                }
                if (cl != std::string::npos) {
                    content_length = static_cast<size_t>(std::stoul(headers.substr(cl + 15)));
                    if (content_length > max_body) {
                        throw std::runtime_error("body too large");
                    }
                }
            }
        }
        if (header_end != std::string::npos && raw.size() >= header_end + 4 + content_length) {
            break;
        }
    }
    const size_t sp1 = raw.find(' ');
    const size_t sp2 = raw.find(' ', sp1 + 1);
    if (sp1 == std::string::npos || sp2 == std::string::npos || sp2 > header_end) {
        return false;
    }
    method = raw.substr(0, sp1);
    path   = raw.substr(sp1 + 1, sp2 - sp1 - 1);
    body   = raw.substr(header_end + 4, content_length);
    return true;
}

constexpr char busy_response[] =
    "HTTP/1.1 429 Too Many Requests\r\nConnection: close\r\nContent-Type: application/json\r\n"
    "Retry-After: 1\r\nContent-Length: 30\r\n\r\n{\"error\":\"request queue full\"}";

std::string usage(const GenerationResult & result) {
    return "\"usage\":{\"prompt_tokens\":" + std::to_string(result.prompt_tokens) +
           (result.cached_tokens ?
                ",\"prompt_tokens_details\":{\"cached_tokens\":" + std::to_string(result.cached_tokens) + "}" :
                "") +
           ",\"completion_tokens\":" + std::to_string(result.tokens.size()) +
           ",\"total_tokens\":" + std::to_string(result.prompt_tokens + result.tokens.size()) + "}";
}

class Generator {
    Engine &                        engine;
    int                             depth;
    std::timed_mutex                single;
    std::unique_ptr<BatchScheduler> batch;

  public:
    Generator(Engine & e, int d) : engine(e), depth(d) {
        if (e.config().parallel > 1) {
            batch = std::make_unique<BatchScheduler>(e, d);
        }
    }

    bool healthy() const { return !batch || batch->healthy(); }

    GenerationResult generate(const std::vector<int32_t> &  prompt,
                              int                           limit,
                              const TokenCallback &         callback,
                              const std::function<bool()> & cancelled,
                              const std::string &           session) {
        if (batch) {
            return batch->generate(prompt, limit, callback, cancelled, session);
        }
        // The HTTP worker limit bounds the waiters for the legacy single slot.
        std::unique_lock lock(single, std::defer_lock);
        while (!cancelled()) {
            if (lock.try_lock_for(50ms)) {
                if (cancelled()) {
                    break;
                }
                const bool                        stats = engine.config().spec_stats;
                std::optional<bench::MemoryStats> first;
                const auto                        before = stats ? bench::MemoryStats::capture() : bench::MemoryStats{};
                auto                              publish = [&](int32_t token) {
                    if (stats && !first) {
                        first = bench::MemoryStats::capture();
                    }
                    return !cancelled() && (!callback || callback(token));
                };
                auto result = engine.config().enable_mtp ?
                                  engine.generate_m4(prompt, limit, depth, false, publish, session) :
                                  engine.generate_m3(prompt, limit, false, publish);
                if (stats) {
                    const auto after    = bench::MemoryStats::capture();
                    double     draft_ms = 0, verify_ms = 0;
                    for (const auto & row : result.by_depth) {
                        draft_ms += row.draft_ms;
                        verify_ms += row.verify_ms;
                    }
                    std::ostringstream line;
                    line << "{\"prompt_tokens\":" << prompt.size() << ",\"output_tokens\":" << result.tokens.size()
                         << ",\"prefill_ms\":" << result.prefill_ms << ",\"total_ms\":" << result.total_ms
                         << ",\"cycles\":" << result.spec_cycles << ",\"drafted\":" << result.spec_drafted
                         << ",\"accepted\":" << result.spec_accepted << ",\"draft_ms\":" << draft_ms
                         << ",\"verify_ms\":" << verify_ms << ",\"memory\":";
                    after.write_phases(line, before, first);
                    std::fprintf(stderr, "request_stats %s}\n", line.str().c_str());
                }
                return result;
            }
        }
        return GenerationResult{};
    }
};

// BatchScheduler delivers tokens on the HTTP worker and bounds its backlog.
class TokenStream {
    int                      fd;
    Tokenizer::StreamDecoder decoder;
    std::optional<Tokenizer::StreamDecoder> reasoning;
    int32_t                                 close_id;
    bool                     started = false;
    std::string              prefix;

    bool start() {
        if (started) {
            return true;
        }
        started = true;
        return send_all(fd,
                        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n"
                        "Connection: close\r\n\r\n");
    }

    bool delta(const std::string & text, bool thinking) {
        return text.empty() ||
               (start() && send_all(fd, prefix + (thinking ? "{\"reasoning_content\":\"" : "{\"content\":\"") +
                                            json_escape(text) + "\"},\"finish_reason\":null}]}\n\n"));
    }

    bool write_token(int32_t token) {
        std::unique_lock lock(tokenizer_mu);
        const bool       thinking = reasoning.has_value();
        std::string      text;
        if (thinking && token == close_id) {
            text = reasoning->flush();
            reasoning.reset();
        } else {
            text = (thinking ? *reasoning : decoder).push(token);
        }
        lock.unlock();
        return delta(text, thinking);
    }

  public:
    TokenStream(int client, const Tokenizer & tok, const std::string & id, const char * model, int32_t close) :
        fd(client),
        decoder(tok, true),
        close_id(close),
        prefix("data: {\"id\":\"" + id +
               "\",\"object\":\"chat.completion.chunk\","
               "\"model\":\"" +
               model + "\",\"choices\":[{\"index\":0,\"delta\":") {
        if (close_id >= 0) {
            reasoning.emplace(tok, true);
        }
    }

    void run(Generator & scheduler, const std::vector<int32_t> & prompt, int limit, const std::string & session) {
        bool writable = true;
        try {
            auto result = scheduler.generate(
                prompt, limit,
                [&](int32_t token) {
                    writable = write_token(token);
                    return writable;
                },
                [&] { return disconnected(fd); }, session);
            if (!writable || disconnected(fd)) {
                return;
            }
            std::unique_lock lock(tokenizer_mu);
            const auto       tail = (reasoning ? *reasoning : decoder).flush();
            lock.unlock();
            // Delay the HTTP status until admission, including zero-delta completions.
            if (delta(tail, reasoning.has_value()) && start()) {
                send_all(fd, prefix + "{},\"finish_reason\":\"" + (result.stopped_eog ? "stop" : "length") + "\"}]," +
                                 usage(result) + "}\n\ndata: [DONE]\n\n");
            }
        } catch (...) {
            if (!started) {
                throw;
            }
            // Truncate a failed stream; a second HTTP status or [DONE] would be misleading.
        }
    }
};

void serve(int fd, Generator & scheduler, const Tokenizer & tokenizer, const EngineConfig & cfg, const char * model) {
    std::string method, path, body;
    if (!read_http_request(fd, method, path, body)) {
        return;
    }
    if (method == "GET" && path == "/health") {
        if (!scheduler.healthy()) {
            send_json(fd, 503, "Service Unavailable", "{\"status\":\"error\",\"error\":\"batch scheduler stopped\"}");
            return;
        }
        send_json(fd, 200, "OK",
                  std::string("{\"status\":\"ok\",\"mode\":\"") + (cfg.enable_mtp ? "m4" : "m3") + "\",\"capacity\":" +
                      std::to_string(cfg.capacity) + ",\"parallel\":" + std::to_string(cfg.parallel) + "}");
        return;
    }
    if (method == "GET" && path == "/v1/models") {
        send_json(fd, 200, "OK",
                  std::string("{\"object\":\"list\",\"data\":[{\"id\":\"") + model + "\",\"object\":\"model\"}]}");
        return;
    }
    if (method != "POST" || path != "/v1/chat/completions") {
        send_json(fd, 404, "Not Found", "{\"error\":\"not found\"}");
        return;
    }
    const auto req = parse_chat_request(body, tokenizer.uses_qwen4_chat());
    if (!req.cache_session.empty() && !cfg.prefix_cache) {
        throw std::invalid_argument("cache_session requires --prefix-cache");
    }
    if (req.max_tokens < 0 || req.max_tokens >= cfg.capacity) {
        throw std::invalid_argument("max_tokens must be nonnegative and smaller than capacity");
    }
    std::vector<int32_t> prompt;
    int32_t              close_id = -1;
    {
        std::lock_guard lock(tokenizer_mu);
        if (disconnected(fd)) {
            return;
        }
        prompt = tokenizer.encode_chat(req.messages, req.options);
        // Split at the control ID before skipping special tokens. Literal
        // delimiter text encoded as ordinary pieces must stay in its field.
        if (tokenizer.uses_qwen4_chat() && req.options.thinking.value_or(req.options.effort.value_or("off") != "off")) {
            const auto ids = tokenizer.encode("</think>");
            if (ids.size() != 1) {
                throw std::invalid_argument("missing Qwen4 thinking delimiter");
            }
            close_id = ids.front();
        }
    }
    if (prompt.size() > static_cast<size_t>(cfg.capacity - req.max_tokens)) {
        throw std::invalid_argument("prompt + max_tokens exceeds capacity");
    }
    static std::atomic<uint64_t> next_id{ 1 };
    const auto                   id = "chatcmpl-gungnir-" + std::to_string(next_id++);
    try {
        if (req.stream) {
            std::unique_lock lock(tokenizer_mu);
            TokenStream      stream(fd, tokenizer, id, model, close_id);
            lock.unlock();
            stream.run(scheduler, prompt, req.max_tokens, req.cache_session);
            return;
        }
        const auto result =
            scheduler.generate(prompt, req.max_tokens, {}, [&] { return disconnected(fd); }, req.cache_session);
        if (disconnected(fd)) {
            return;
        }
        std::unique_lock lock(tokenizer_mu);
        std::string      text, extra;
        if (close_id >= 0) {
            const auto & ids       = result.tokens;
            const auto   end       = std::find(ids.begin(), ids.end(), close_id);
            auto         reasoning = end == ids.begin() ? std::string{} : tokenizer.decode({ ids.begin(), end }, true);
            extra                  = "\"reasoning_content\":\"" + json_escape(reasoning) + "\",";
            if (end != ids.end() && end + 1 != ids.end()) {
                text = tokenizer.decode({ end + 1, ids.end() }, true);
            }
        } else {
            text = tokenizer.decode(result.tokens, true);
        }
        lock.unlock();
        send_json(fd, 200, "OK",
                  "{\"id\":\"" + id +
                      "\",\"object\":\"chat.completion\","
                      "\"model\":\"" +
                      model +
                      "\",\"choices\":[{\"index\":0,"
                      "\"message\":{\"role\":\"assistant\"," +
                      extra + "\"content\":\"" + json_escape(text) + "\"},\"finish_reason\":\"" +
                      (result.stopped_eog ? "stop" : "length") + "\"}]," + usage(result) + "}");
    } catch (const BatchQueueFull &) {
        send_all(fd, busy_response);
    } catch (const std::exception & e) {
        send_json(fd, 500, "Internal Server Error", "{\"error\":\"" + json_escape(e.what()) + "\"}");
    }
}

}  // namespace

int main(int argc, char ** argv) {
    try {
        EngineConfig             cfg;
        gungnir::DFlash2Defaults defaults;
        std::string              host           = "127.0.0.1";
        int                      port           = 8005;
        std::string              mode           = "m3";
        int                      depth          = 3;
        bool                     spec_slots_set = false;

        auto need = [&](int & i, const char * flag) -> std::string {
            if (i + 1 >= argc) {
                throw std::invalid_argument(std::string("missing value for ") + flag);
            }
            return argv[++i];
        };
        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--model") {
                cfg.model_path = need(i, "--model");
            } else if (a == "--tokenizer") {
                cfg.tokenizer_path = need(i, "--tokenizer");
            } else if (a == "--host") {
                host = need(i, "--host");
            } else if (a == "--port") {
                port = std::stoi(need(i, "--port"));
            } else if (a == "--ctx") {
                cfg.capacity = std::stoi(need(i, "--ctx"));
            } else if (a == "--parallel") {
                cfg.parallel = std::stoi(need(i, "--parallel"));
            } else if (a == "--speculative-slots") {
                cfg.speculative_slots = std::stoi(need(i, "--speculative-slots"));
                spec_slots_set        = true;
            } else if (a == "--max-batch-rows") {
                cfg.max_batch_rows = std::stoi(need(i, "--max-batch-rows"));
            } else if (a == "--prefix-cache") {
                cfg.prefix_cache = true;
            } else if (a == "--prefill-chunk") {
                cfg.prefill_chunk = std::stoi(need(i, "--prefill-chunk"));
            } else if (a == "--batch-cooperative") {
                cfg.batch_cooperative = true;
            } else if (a == "--batch-stats") {
                cfg.batch_stats = true;
            } else if (a == "--request-stats") {
                cfg.spec_stats = true;
            } else if (a == "--mode") {
                mode              = need(i, "--mode");
                defaults.mode_set = true;
            } else if (a == "--depth") {
                depth              = std::stoi(need(i, "--depth"));
                defaults.depth_set = true;
            } else if (a == "--dflash2") {
                cfg.dflash2_path = need(i, "--dflash2");
                if (cfg.dflash2_path.empty()) {
                    throw std::invalid_argument("--dflash2 requires a checkpoint path");
                }
            } else if (a == "--draft-vocab") {
                cfg.draft_vocab_limit = std::stoi(need(i, "--draft-vocab"));
                defaults.vocab_set    = true;
            } else if (a == "--mtp-min-prob") {
                cfg.mtp_min_prob = std::stof(need(i, "--mtp-min-prob"));
                if (!std::isfinite(cfg.mtp_min_prob) || cfg.mtp_min_prob < 0.0f || cfg.mtp_min_prob > 1.0f) {
                    throw std::invalid_argument("--mtp-min-prob must be in [0, 1]");
                }
            } else if (a == "--kv-q8") {
                cfg.kv_q8 = true;
            } else if (a == "--repack") {
                cfg.repack_mode = need(i, "--repack");
            } else {
                throw std::invalid_argument("unknown argument: " + a);
            }
        }
        if (cfg.model_path.empty()) {
            std::fprintf(stderr,
                         "Usage: gungnir-serve --model MODEL.gguf [--host 127.0.0.1] [--port 8005] "
                         "[--ctx 8448] [--mode m3|m4] [--depth 3] [--dflash2 DRAFT.gguf] [--draft-vocab 0] "
                         "[--mtp-min-prob 0] [--kv-q8] "
                         "[--repack none|rq8|mq4-dense|mq4] [--parallel 1] [--max-batch-rows 16] "
                         "[--prefill-chunk 256] [--speculative-slots 1] [--batch-cooperative] [--batch-stats] "
                         "[--request-stats] [--prefix-cache]\n"
                         "With --dflash2: defaults to --mode m4 --depth 7 --draft-vocab 65536.\n");
            return 2;
        }
        if (!cfg.dflash2_path.empty()) {
            defaults.apply(mode, depth, cfg.draft_vocab_limit);
        }
        if (mode != "m3" && mode != "m4") {
            throw std::invalid_argument("--mode must be m3 or m4");
        }
        if (cfg.parallel < 1 || cfg.parallel > 16 || cfg.max_batch_rows < 1 || cfg.max_batch_rows > 16 ||
            cfg.prefill_chunk < 1 || cfg.capacity < 1) {
            throw std::invalid_argument(
                "--parallel and --max-batch-rows must be 1..16; --prefill-chunk and --ctx must be positive");
        }
        cfg.enable_mtp = (mode == "m4");
        if (cfg.prefix_cache &&
            (!cfg.enable_mtp || depth < 1 || cfg.kv_q8 ||
             (cfg.parallel == 1 ? cfg.capacity <= 4096 : cfg.prefill_chunk != 256 || cfg.capacity <= 256))) {
            throw std::invalid_argument(
                "--prefix-cache requires M4, positive depth, FP16 KV and either solo context >4096 or batch chunks of "
                "256 with context >256");
        }
        if (cfg.spec_stats && cfg.parallel != 1) {
            throw std::invalid_argument("--request-stats requires --parallel 1; use --batch-stats for multiple slots");
        }
        if (!cfg.dflash2_path.empty()) {
            if (!cfg.enable_mtp || cfg.parallel != 1 || depth < 4 || depth > 7) {
                throw std::invalid_argument("--dflash2 requires --mode m4 --parallel 1 --depth 4..7");
            }
        } else if (cfg.enable_mtp && (depth < 0 || depth > 3)) {
            throw std::invalid_argument("MTP requires --depth 0..3 without --dflash2");
        }
        if (!spec_slots_set && cfg.enable_mtp && cfg.parallel > 1 && depth >= 1) {
            cfg.speculative_slots = std::min(4, cfg.parallel);
        }
        if (cfg.speculative_slots < 1 || cfg.speculative_slots > cfg.parallel ||
            (cfg.speculative_slots > 1 && (!cfg.enable_mtp || depth < 1))) {
            throw std::invalid_argument(
                "--speculative-slots must be 1..parallel; multiple predictors require M4 and positive depth");
        }

        std::fprintf(stderr, "Loading model %s (mode=%s, ctx=%d)...\n", cfg.model_path.c_str(), mode.c_str(),
                     cfg.capacity);
        Engine engine(cfg);
        if (cfg.prefix_cache && (!engine.tokenizer().uses_qwen4_chat() || !engine.has_mtp())) {
            throw std::invalid_argument("--prefix-cache requires Qwen4 with MTP");
        }
        if (cfg.parallel > 1) {
            const auto       m   = engine.batch_memory();
            constexpr double mib = 1 << 20;
            std::fprintf(stderr,
                         "Batch memory at startup (MiB): weights=%.1f histories=%.1f (%.1f/slot) other=%.1f "
                         "deferred=%.1f reserve=%.1f snapshot_rows=%d\n",
                         m.weights / mib, m.histories / mib, m.histories / mib / cfg.parallel,
                         (m.resident - m.weights - m.histories) / mib, m.deferred / mib, cfg.memory_reserve_bytes / mib,
                         m.snapshot_rows);
        }
        Generator    scheduler(engine, cfg.enable_mtp ? depth : 0);
        const auto & tokenizer = engine.tokenizer();

        signal(SIGINT, on_signal);
        signal(SIGTERM, on_signal);

        const int listen_fd = ::socket(AF_INET, SOCK_STREAM | SOCK_NONBLOCK, 0);
        int       opt       = 1;
        ::setsockopt(listen_fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port   = htons(static_cast<uint16_t>(port));
        if (::inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) {
            throw std::runtime_error("invalid bind host: " + host);
        }
        if (::bind(listen_fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) != 0 ||
            ::listen(listen_fd, 128) != 0) {
            throw std::runtime_error("failed to bind/listen on " + host + ":" + std::to_string(port));
        }

        std::fprintf(stderr,
                     "Ready (%.2f GiB GPU allocated, toks tier=%u, parallel=%d, rows=%d, chunk=%d, predictors=%d). "
                     "Listening on http://%s:%d\n",
                     double(engine.gpu_allocated_bytes()) / double(1ull << 30), tokenizer.info().tier, cfg.parallel,
                     cfg.max_batch_rows, cfg.prefill_chunk, cfg.enable_mtp ? cfg.speculative_slots : 0, host.c_str(),
                     port);

        // Bound even clients that haven't sent headers. Each worker owns its fd
        // until generation and response delivery have both finished.
        std::array<std::future<void>, 32> workers;
        while (wait_socket(listen_fd, POLLIN, Clock::time_point::max())) {
            const int client = ::accept(listen_fd, nullptr, nullptr);
            if (client < 0) {
                if (errno == EINTR || errno == EAGAIN || errno == ECONNABORTED) {
                    continue;
                }
                g_stop = true;
                throw std::runtime_error("accept failed");
            }
            auto slot = std::find_if(workers.begin(), workers.end(), [](auto & worker) {
                return !worker.valid() || worker.wait_for(0s) == std::future_status::ready;
            });
            if (slot == workers.end()) {
                ::send(client, busy_response, sizeof(busy_response) - 1, MSG_NOSIGNAL | MSG_DONTWAIT);
                ::shutdown(client, SHUT_WR);
                ::close(client);
                continue;
            }
            *slot = std::async(std::launch::async, [&, client] {
                try {
                    serve(client, scheduler, tokenizer, cfg, engine.model_id());
                } catch (const std::exception & e) {
                    send_json(client, 400, "Bad Request", "{\"error\":\"" + json_escape(e.what()) + "\"}");
                }
                ::close(client);
            });
        }
        g_stop = true;
        ::close(listen_fd);
        // Destruction of async futures joins workers before scheduler teardown.
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "gungnir-serve error: %s\n", e.what());
        return 1;
    }
}
