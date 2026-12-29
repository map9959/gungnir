// Deterministic, model-blind short-answer panel. See docs/history/34-43-serving/phase39.md.
#include <cmath>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
struct Case {
    std::string prompt, expected;
};

std::vector<Case> panel() {
    std::vector<Case> cases;
    for (auto expression : { "x + y", "x - y", "x * y + 3", "(x + 2) * y", "(x - y) * (x + y)", "x * x + y * y",
                             "3 * x - 2 * y", "x * (y - 4) + y" }) {
        cases.push_back(
            { std::string("Convert this infix expression to executable postfix notation. Use only x, y, single digits, "
                          "+, - and *. Separate every token with a space. Output only the postfix expression: ") +
                  expression,
              {} });
    }
    for (int i = 1; i <= 8; ++i) {
        std::string answer = "n,value";
        for (int n = i; n < i + 5; ++n) {
            answer += "\n" + std::to_string(n) + "," + std::to_string((i + 1) * n + 3);
        }
        cases.push_back(
            { "Return only plain CSV, no spaces or code fences. Header n,value then one row per integer n from " +
                  std::to_string(i) + " through " + std::to_string(i + 4) +
                  " in increasing order. value = " + std::to_string(i + 1) + " * n + 3.",
              answer });
    }
    cases.insert(
        cases.end(),
        {
            { "Capital of Peru? Output only the city name in English.",                                                                               "Lima"         },
            { "What is the chemical symbol for tungsten? Output only the symbol.",                                                                    "W"            },
            { "How many faces does an icosahedron have? Output digits only.",                                                                         "20"           },
            { "Who wrote Middlemarch? Give only the two-word pen name.",                                                                              "George Eliot" },
            { "Largest moon of Saturn? Output only its English name.",                                                                                "Titan"        },
            { "Which ocean contains the Mariana Trench? Give only the one-word name, omitting Ocean.",                                                "Pacific"      },
            { "What year was the Berlin Wall opened? Output four digits only.",                                                                       "1989"         },
            { "What is the SI unit of electric current? Output only its full lowercase English name.",                                                "ampere"       },
            { "Calcula 17 más 26. Responde solo con cifras.",                                                                                        "43"           },
            { "Réponds uniquement par le pluriel du mot « cheval », en minuscules.",                                                               "chevaux"      },
            { "Schreibe nur die Mehrzahl von Haus mit großem Anfangsbuchstaben.",                                                                    "Häuser"      },
            { "只输出十二乘以七的结果，用阿拉伯数字。",                                                                            "84"           },
            { "「京都」「東京」「大阪」のうち日本の首都だけを漢字で答えてください。",                               "東京"       },
            { "सत्रह और नौ का योग केवल अंग्रेज़ी अंकों में लिखें।", "26"           },
            { "اكتب ناتج ضرب ٩ في ٦ باستخدام الأرقام 0-9 فقط.",                                                      "54"           },
            { "Escreva apenas o plural de pão em letras minúsculas.",                                                                               "pães"        }
    });
    return cases;
}

bool execute(int index, const std::string & answer) {
    for (int x = -5; x <= 5; ++x) {
        for (int y = -5; y <= 5; ++y) {
            const int expected[] = { x + y,         x - y,         x * y + 3,      (x + 2) * y, (x - y) * (x + y),
                                     x * x + y * y, 3 * x - 2 * y, x * (y - 4) + y };
            std::istringstream     in(answer);
            std::vector<long long> stack;
            for (std::string s; in >> s;) {
                if (s == "x" || s == "y") {
                    stack.push_back(s == "x" ? x : y);
                } else if (s.size() == 1 && s[0] >= '0' && s[0] <= '9') {
                    stack.push_back(s[0] - '0');
                } else {
                    if (stack.size() < 2 || (s != "+" && s != "-" && s != "*")) {
                        return false;
                    }
                    const auto b = stack.back();
                    stack.pop_back();
                    auto & a = stack.back();
                    a        = s == "+" ? a + b : s == "-" ? a - b : a * b;
                    if (std::abs(a) > 1000000) {
                        return false;
                    }
                }
            }
            if (stack.size() != 1 || stack[0] != expected[index]) {
                return false;
            }
        }
    }
    return true;
}
}  // namespace

int main(int argc, char ** argv) try {
    const auto cases = panel();
    if (argc == 1) {
        for (auto & c : cases) {
            std::cout << c.prompt << '\n';
        }
        return 0;
    }
    if (argc != 2 || std::string(argv[1]) != "--score") {
        throw std::runtime_error("usage: quality [--score]");
    }
    for (size_t i = 0; i < cases.size(); ++i) {
        std::string reason, text;
        if (!std::getline(std::cin, reason, '\0') || !std::getline(std::cin, text, '\0') || std::cin.eof() ||
            (reason != "stop" && reason != "length")) {
            throw std::runtime_error("invalid response " + std::to_string(i));
        }
        for (size_t j = 0; (j = text.find("\r\n", j)) != std::string::npos;) {
            text.erase(j, 1);
        }
        text.erase(0, text.find_first_not_of(" \r\n\t"));
        text.erase(text.find_last_not_of(" \r\n\t") + 1);
        const bool pass = reason == "stop" && (i < 8 ? execute(int(i), text) : text == cases[i].expected);
        std::cout << i + 1 << ' ' << reason << ' ' << pass << '\n';
    }
    if (std::cin.peek() != EOF) {
        throw std::runtime_error("extra responses");
    }
    return 0;
} catch (const std::exception & e) {
    std::cerr << e.what() << '\n';
    return 1;
}
