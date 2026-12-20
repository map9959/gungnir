#include "engine.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <signal.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace gungnir;

std::atomic<bool> g_stop{ false };
int               g_listen_fd = -1;

void on_signal(int) {
    g_stop.store(true);
    if (g_listen_fd >= 0) {
        ::shutdown(g_listen_fd, SHUT_RDWR);
    }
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
    while (len > 0) {
        const ssize_t n = ::send(fd, data, len, MSG_NOSIGNAL);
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

    void skip_value() {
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
                skip_value();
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
                skip_value();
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
    std::vector<ChatMessage> messages;
    int                      max_tokens = 256;
    bool                     stream     = false;
    bool                     thinking   = false;
};

ChatRequest parse_chat_request(const std::string & body) {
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
        } else if (key == "stream") {
            req.stream = c.parse_bool();
        } else if (key == "enable_thinking") {
            req.thinking = c.parse_bool();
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
                c.skip_ws();
                while (c.p < body.size() && body[c.p] != '}') {
                    const std::string mk = c.parse_string();
                    c.skip_ws();
                    if (body[c.p++] != ':') {
                        throw std::runtime_error("expected ':'");
                    }
                    if (mk == "role") {
                        msg.role = c.parse_string();
                    } else if (mk == "content") {
                        msg.content = c.parse_string();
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
                }
            }
            if (c.p >= body.size() || body[c.p++] != ']') {
                throw std::runtime_error("unterminated messages array");
            }
        } else {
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
    std::string raw;
    char        buf[4096];
    size_t      header_end     = std::string::npos;
    size_t      content_length = 0;
    while (raw.size() < (4u << 20)) {
        const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) {
            return false;
        }
        raw.append(buf, static_cast<size_t>(n));
        if (header_end == std::string::npos) {
            header_end = raw.find("\r\n\r\n");
            if (header_end != std::string::npos) {
                std::string headers = raw.substr(0, header_end);
                size_t      cl      = headers.find("Content-Length:");
                if (cl == std::string::npos) {
                    cl = headers.find("content-length:");
                }
                if (cl != std::string::npos) {
                    content_length = static_cast<size_t>(std::stoul(headers.substr(cl + 15)));
                }
            }
        }
        if (header_end != std::string::npos && raw.size() >= header_end + 4 + content_length) {
            break;
        }
    }
    if (header_end == std::string::npos) {
        return false;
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

}  // namespace

int main(int argc, char ** argv) {
    try {
        EngineConfig cfg;
        std::string  host  = "127.0.0.1";
        int          port  = 8005;
        std::string  mode  = "m3";
        int          depth = 3;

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
            } else if (a == "--mode") {
                mode = need(i, "--mode");
            } else if (a == "--depth") {
                depth = std::stoi(need(i, "--depth"));
            } else if (a == "--draft-vocab") {
                cfg.draft_vocab_limit = std::stoi(need(i, "--draft-vocab"));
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
                         "[--ctx 8448] [--mode m3|m4] [--depth 3] [--draft-vocab 0] [--kv-q8] "
                         "[--repack none|rq8|mq4-dense|mq4]\n");
            return 2;
        }
        cfg.enable_mtp = (mode == "m4");

        std::fprintf(stderr, "Loading model %s (mode=%s, ctx=%d)...\n", cfg.model_path.c_str(), mode.c_str(),
                     cfg.capacity);
        Engine engine(cfg);
        std::fprintf(stderr, "Ready (%.2f GiB GPU allocated, toks tier=%u). Listening on http://%s:%d\n",
                     double(engine.gpu_allocated_bytes()) / double(1ull << 30), engine.tokenizer().info().tier,
                     host.c_str(), port);

        signal(SIGINT, on_signal);
        signal(SIGTERM, on_signal);

        g_listen_fd = ::socket(AF_INET, SOCK_STREAM, 0);
        int opt     = 1;
        ::setsockopt(g_listen_fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port   = htons(static_cast<uint16_t>(port));
        if (::inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) {
            throw std::runtime_error("invalid bind host: " + host);
        }
        if (::bind(g_listen_fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) != 0 ||
            ::listen(g_listen_fd, 16) != 0) {
            throw std::runtime_error("failed to bind/listen on " + host + ":" + std::to_string(port));
        }

        std::mutex gpu_mu;
        while (!g_stop.load()) {
            const int client = ::accept(g_listen_fd, nullptr, nullptr);
            if (client < 0) {
                continue;
            }
            try {
                std::string method, path, body;
                if (!read_http_request(client, method, path, body)) {
                    ::close(client);
                    continue;
                }
                if (method == "GET" && path == "/health") {
                    send_json(client, 200, "OK",
                              "{\"status\":\"ok\",\"mode\":\"" + mode +
                                  "\",\"capacity\":" + std::to_string(engine.capacity()) + "}");
                } else if (method == "GET" && path == "/v1/models") {
                    send_json(client, 200, "OK",
                              "{\"object\":\"list\",\"data\":[{\"id\":\"gungnir-qwen3.6\",\"object\":\"model\"}]}");
                } else if (method == "POST" && path == "/v1/chat/completions") {
                    const ChatRequest req      = parse_chat_request(body);
                    const std::string rendered = Tokenizer::format_chat(req.messages, req.thinking);
                    const auto        prompt   = engine.tokenizer().encode(rendered, true);
                    if (static_cast<int>(prompt.size()) + req.max_tokens > engine.capacity()) {
                        send_json(client, 400, "Bad Request", "{\"error\":\"prompt + max_tokens exceeds capacity\"}");
                        ::close(client);
                        continue;
                    }

                    std::lock_guard<std::mutex> lock(gpu_mu);
                    if (req.stream) {
                        const std::string hdr =
                            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n"
                            "Connection: close\r\n\r\n";
                        if (!send_all(client, hdr)) {
                            ::close(client);
                            continue;
                        }
                        Tokenizer::StreamDecoder decoder(engine.tokenizer(), true);
                        auto                     on_tok = [&](int32_t tok_id) -> bool {
                            const std::string delta = decoder.push(tok_id);
                            if (delta.empty()) {
                                return true;
                            }
                            const std::string chunk =
                                "data: {\"id\":\"chatcmpl-gungnir\",\"object\":\"chat.completion.chunk\","
                                                    "\"model\":\"gungnir-qwen3.6\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"" +
                                json_escape(delta) + "\"},\"finish_reason\":null}]}\n\n";
                            return send_all(client, chunk);
                        };
                        const GenerationResult res =
                            (mode == "m4") ? engine.generate_m4(prompt, req.max_tokens, depth, false, on_tok) :
                                             engine.generate_m3(prompt, req.max_tokens, false, on_tok);
                        const std::string tail = decoder.flush();
                        if (!tail.empty()) {
                            (void) send_all(
                                client,
                                "data: {\"id\":\"chatcmpl-gungnir\",\"object\":\"chat.completion.chunk\","
                                "\"model\":\"gungnir-qwen3.6\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"" +
                                    json_escape(tail) + "\"},\"finish_reason\":null}]}\n\n");
                        }
                        const char * reason = res.stopped_eog ? "stop" : "length";
                        (void) send_all(
                            client,
                            std::string("data: {\"id\":\"chatcmpl-gungnir\",\"object\":\"chat.completion.chunk\","
                                        "\"model\":\"gungnir-qwen3.6\",\"choices\":[{\"index\":0,\"delta\":{},"
                                        "\"finish_reason\":\"") +
                                reason + "\"}],\"usage\":{\"prompt_tokens\":" + std::to_string(res.prompt_tokens) +
                                ",\"completion_tokens\":" + std::to_string(res.tokens.size()) + ",\"total_tokens\":" +
                                std::to_string(res.prompt_tokens + res.tokens.size()) + "}}\n\ndata: [DONE]\n\n");
                    } else {
                        const GenerationResult res    = (mode == "m4") ?
                                                            engine.generate_m4(prompt, req.max_tokens, depth, false) :
                                                            engine.generate_m3(prompt, req.max_tokens, false);
                        const std::string      text   = engine.tokenizer().decode(res.tokens, true);
                        const char *           reason = res.stopped_eog ? "stop" : "length";
                        const std::string      resp =
                            "{\"id\":\"chatcmpl-gungnir\",\"object\":\"chat.completion\","
                            "\"model\":\"gungnir-qwen3.6\",\"choices\":[{\"index\":0,"
                            "\"message\":{\"role\":\"assistant\",\"content\":\"" +
                            json_escape(text) + "\"},\"finish_reason\":\"" + reason +
                            "\"}],\"usage\":{\"prompt_tokens\":" + std::to_string(res.prompt_tokens) +
                            ",\"completion_tokens\":" + std::to_string(res.tokens.size()) +
                            ",\"total_tokens\":" + std::to_string(res.prompt_tokens + res.tokens.size()) + "}}";
                        send_json(client, 200, "OK", resp);
                    }
                } else {
                    send_json(client, 404, "Not Found", "{\"error\":\"not found\"}");
                }
            } catch (const std::exception & e) {
                send_json(client, 400, "Bad Request", "{\"error\":\"" + json_escape(e.what()) + "\"}");
            }
            ::close(client);
        }
        if (g_listen_fd >= 0) {
            ::close(g_listen_fd);
        }
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "gungnir-serve error: %s\n", e.what());
        return 1;
    }
}
