#include "../qwen4_reference.hpp"

#include "../qwen4_operands.hpp"

#include <limits>
#include <sstream>

using namespace qwen4_reference;

static void require(bool ok) {
    if (!ok) {
        throw std::logic_error("reference test failed");
    }
}

template <class F> void rejects(F run) {
    try {
        run();
    } catch (const std::runtime_error &) {
        return;
    }
    throw std::logic_error("invalid input accepted");
}

int main() {
    uint8_t row[420] = {};
    rejects([&] { weight(row, 0, 0); });
    row[35] = 0x3c;  // second Q8_0 block, scale 1
    row[67] = 0x80;
    require(weight(row, 8, 63) == -128);
    row[1]   = 0x3c;
    row[3]   = 0x38;  // minimum multiplier 0.5
    row[7]   = 0x82;
    row[11]  = 0x41;
    row[15]  = 0x32;
    row[143] = row[175] = 0xa0;
    row[47]             = 0x80;
    require(weight(row, 12, 255) == 34 * 10 - 19 * 0.5);
    require(weight(row, 13, 255) == 34 * 26 - 19 * 0.5);
    row[210 + 127] = 0x50;
    row[210 + 191] = 0x40;
    row[210 + 207] = 0xfe;
    row[210 + 209] = 0x3c;
    require(weight(row, 14, 511) == -2 * (5 + 16 - 32));
    Summary summary;
    rejects([&] { summary.p95(); });
    for (int i = 20; i >= 1; --i) {
        summary.add({ i, i * 0.001, double(i) }, 1, 0.001);
    }
    require(summary.matches == 1 && summary.over_limit == 19 && summary.worst_step == 0);
    require(summary.p95() == 19 * 0.001 && summary.max_abs == 20);
    summary.add({ 1, 1, 0 }, 1, 0.001);
    require(summary.matched_over_limit == 1);
    require(summary.p95() == 20 * 0.001 && summary.worst_step == 20);
    for (auto text : { "0 1 0", "1 1 -1 0", "1 1 248320 0", "1 1 7", "1 1 7 8 extra", "8448 1" }) {
        rejects([&] {
            std::istringstream in(text);
            read_ids(in);
        });
    }
    std::istringstream in("2 2\n7 9\n0 1\n");
    const auto         t = read_ids(in);
    Row                a(vocab, -1000), b;
    a[0] = a[1] = 1000;
    b           = a;
    b[1] += 1;
    const auto score = compare(a, b);
    require(score.reference_margin == 0 && compare(b, a).reference_margin == 1);
    require(score.token == 1 && score.max_abs == 1 && std::abs(score.kld - std::log(std::cosh(0.5))) < 1e-12);
    Row shifted = a;
    for (auto & x : shifted) {
        x += 1;
    }
    require(compare(a, shifted).kld == 0);
    shifted[2] = std::numeric_limits<float>::infinity();
    rejects([&] { compare(a, shifted); });
    shifted[2] = std::numeric_limits<float>::quiet_NaN();
    rejects([&] { compare(shifted, b); });

    std::ostringstream bytes;
    std::stringstream  ids;
    capture({ 7, 9 }, 2, ids, bytes, [&](const Tokens & prefix) {
        if (prefix == Tokens({ 7, 9 })) {
            return a;
        }
        require(prefix == Tokens({ 7, 9, 0 }));
        return b;
    });
    auto captured = read_ids(ids);
    require(captured.prompt == t.prompt && captured.greedy == t.greedy);
    std::istringstream data(bytes.str());
    std::stringstream  oracle;
    replay(t, data, [&](size_t i, const Tokens & p, const Row & row) {
        if (i == 0) {
            require(p == Tokens({ 7, 9 }));
        } else {
            require(p == Tokens({ 7, 9, 0 }));
            export_oracle(oracle, t, i, p, row);
        }
    });
    require(oracle.str().substr(0, 4) == "GNOR");
    oracle.seekg(4);
    for (int expected : { 1, 3, 7, 9, 0, 1, 1, 64 }) {
        int32_t value;
        require(bool(oracle.read(reinterpret_cast<char *>(&value), 4)) && value == expected);
    }
    for (int i = 0; i < 64; ++i) {
        int32_t id;
        float   logit;
        require(bool(oracle.read(reinterpret_cast<char *>(&id), 4).read(reinterpret_cast<char *>(&logit), 4)));
        require(id == (i < 2 ? 1 - i : i) && logit == b[id]);
    }
    require(oracle.peek() == std::istream::traits_type::eof());
    auto replay_bytes = [&](std::string s) {
        std::istringstream stream(s);
        replay(t, stream, [](size_t, const Tokens &, const Row &) {});
    };
    rejects([&] { replay_bytes(bytes.str() + "x"); });
    rejects([&] { replay_bytes(bytes.str().substr(0, 2 * vocab * 4 - 1)); });
    rejects([&] { replay_bytes(bytes.str().substr(vocab * 4)); });
}
