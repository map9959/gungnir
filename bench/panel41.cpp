// Frozen paired HTTP panel. See docs/history/34-43-serving/phase41.md for the scoring protocol.
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <map>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace std;

struct Item {
    string domain, prompt, answer, history = {}, solution = {};
};

const string signature = "int solve(vector<int> a)";
const string headers =
    "#include <algorithm>\n#include <vector>\n#include <set>\n#include <map>\n"
    "#include <numeric>\n#include <iostream>\nusing namespace std;\n";

vector<vector<int>> inputs() {
    vector<vector<int>> v{
        { 0 },
        { -9 },
        { 10 },
        { 0, 0 },
        { 1, -1 },
        { 3, 3, 3 },
        { -2, -1, -2 },
        { 1, 2, 3, 4 },
        { 4, 3, 2, 1 },
        { -5, 2, 0, 2, -4, 7 },
        { -10, 10, 0, 0, 1, 0, 0, 0 },
        { 2, 1, 2, 1, 2 }
    };
    mt19937 rng(41001);
    for (int i = 1; i <= 20; i++) {
        vector<int> a(i);
        for (int & x : a) {
            x = int(rng() % 21) - 10;
        }
        v.push_back(a);
    }
    return v;
}

vector<Item> panel() {
    vector<Item> p;
    auto         add = [&](string domain, string question, string expected) {
        p.push_back({ domain, question, expected });
    };
    auto code = [&](string goal, string bug, string body, auto f) {
        string text = bug.empty() ? "Implement " : "Repair ";
        text += signature + " in C++17. Return " + goal +
                ". Input length 1 to 20, values -10 to 10. "
                "Assume vector, set, map, numeric, algorithm and iostream included, using namespace std. "
                "Output just the complete function definition, no main or explanation.";
        if (!bug.empty()) {
            text += " Buggy version: " + signature + " { " + bug + " }";
        }
        string answer;
        for (auto a : inputs()) {
            answer += to_string(f(a)) + "\n";
        }
        p.push_back({ bug.empty() ? "code" : "repair", text, answer, {}, signature + " " + body });
    };
#define TASK(goal, bug, ...) code(goal, bug, #__VA_ARGS__, [](vector<int> a) -> int __VA_ARGS__)
    TASK("the largest sum of a nonempty contiguous subarray", "", {
        int b = a[0], s = 0;
        for (int x : a) {
            s = max(x, s + x);
            b = max(b, s);
        }
        return b;
    });
    TASK("the number of distinct integers", "", { return set<int>(a.begin(), a.end()).size(); });
    TASK("the length of the longest strictly increasing contiguous run", "", {
        int b = 1, n = 1;
        for (size_t i = 1; i < a.size(); i++) {
            n = a[i] > a[i - 1] ? n + 1 : 1;
            b = max(b, n);
        }
        return b;
    });
    TASK("the smallest missing positive integer", "", {
        int i = 1;
        while (count(a.begin(), a.end(), i)) {
            ++i;
        }
        return i;
    });
    TASK("the number of pairs i<j with a[i]+a[j]==0", "", {
        int n = 0;
        for (size_t i = 0; i < a.size(); i++) {
            n += count(a.begin() + i + 1, a.end(), -a[i]);
        }
        return n;
    });
    TASK("the lower median", "", {
        sort(a.begin(), a.end());
        return a[(a.size() - 1) / 2];
    });
    TASK("the mode, breaking ties in favor of the smallest value", "", {
        int           b = 0, n = 0;
        map<int, int> m;
        for (int x : a) {
            ++m[x];
        }
        for (auto [x, c] : m) {
            if (c > n) {
                n = c;
                b = x;
            }
        }
        return b;
    });
    TASK("the number of inversions (pairs i<j with a[i]>a[j])", "", {
        int n = 0;
        for (size_t i = 0; i < a.size(); i++) {
            for (size_t j = 0; j < i; j++) {
                n += a[j] > a[i];
            }
        }
        return n;
    });
    TASK("the largest absolute difference between adjacent entries, or zero for a singleton", "", {
        int n = 0;
        for (size_t i = 1; i < a.size(); i++) {
            n = max(n, abs(a[i] - a[i - 1]));
        }
        return n;
    });
    TASK("the sum of all values that occur exactly once", "", {
        int n = 0;
        for (int x : a) {
            if (count(a.begin(), a.end(), x) == 1) {
                n += x;
            }
        }
        return n;
    });
    TASK("the first zero-based equilibrium index (equal sums strictly left and right), or -1", "", {
        int l = 0, r = accumulate(a.begin(), a.end(), 0);
        for (size_t i = 0; i < a.size(); i++) {
            r -= a[i];
            if (l == r) {
                return i;
            }
            l += a[i];
        }
        return -1;
    });
    TASK("the number of nonempty contiguous subarrays summing to zero", "", {
        int           n = 0, s = 0;
        map<int, int> m{
            { 0, 1 }
        };
        for (int x : a) {
            s += x;
            n += m[s]++;
        }
        return n;
    });
    TASK("the greatest common divisor of absolute values, zero if all zero", "",
         { return accumulate(a.begin(), a.end(), 0, [](int x, int y) { return gcd(x, y); }); });
    TASK("the length of the longest strictly increasing subsequence, not necessarily contiguous", "", {
        vector<int> v;
        for (int x : a) {
            auto it = lower_bound(v.begin(), v.end(), x);
            if (it == v.end()) {
                v.push_back(x);
            } else {
                *it = x;
            }
        }
        return v.size();
    });
    TASK("the length of the longest contiguous sequence with all elements distinct", "", {
        int b = 0;
        for (size_t i = 0; i < a.size(); i++) {
            set<int> s;
            for (size_t j = i; j < a.size() && s.insert(a[j]).second; j++) {
                b = max(b, int(s.size()));
            }
        }
        return b;
    });
    TASK("the second largest distinct value, or -99 if absent", "", {
        set<int> s(a.begin(), a.end());
        return s.size() < 2 ? -99 : *next(s.rbegin());
    });
    TASK("the number of strict local maxima, excluding endpoints", "", {
        int n = 0;
        for (size_t i = 1; i + 1 < a.size(); i++) {
            n += a[i] > a[i - 1] && a[i] > a[i + 1];
        }
        return n;
    });
    TASK("the maximum profit from buying then selling one unit later, allowing no trade", "", {
        int b = 0, m = a[0];
        for (int x : a) {
            m = min(m, x);
            b = max(b, x - m);
        }
        return b;
    });
    TASK("the minimum sum of absolute distances to a single integer", "", {
        sort(a.begin(), a.end());
        int n = 0;
        for (int x : a) {
            n += abs(x - a[a.size() / 2]);
        }
        return n;
    });
    TASK("the smallest nonnegative rotation count to the left yielding nondecreasing order, or -1", "", {
        for (size_t i = 0; i < a.size(); i++) {
            if (is_sorted(a.begin(), a.end())) {
                return i;
            }
            rotate(a.begin(), a.begin() + 1, a.end());
        }
        return -1;
    });
    TASK("the largest sum obtainable by selecting nonadjacent elements; empty selection allowed", "", {
        int x = 0, y = 0;
        for (int v : a) {
            int z = max(y, x + v);
            x     = y;
            y     = z;
        }
        return y;
    });
    TASK("the number of distinct values occurring at least twice", "", {
        set<int> s;
        for (int x : a) {
            if (count(a.begin(), a.end(), x) >= 2) {
                s.insert(x);
            }
        }
        return s.size();
    });
    TASK("the longest run of equal consecutive values, in elements", "", {
        int n = 1, b = 1;
        for (size_t i = 1; i < a.size(); i++) {
            n = a[i] == a[i - 1] ? n + 1 : 1;
            b = max(b, n);
        }
        return b;
    });
    TASK("the smallest absolute sum of a pair of different indices, or -1 if none", "", {
        int b = 21;
        for (size_t i = 1; i < a.size(); i++) {
            for (size_t j = 0; j < i; j++) {
                b = min(b, abs(a[i] + a[j]));
            }
        }
        return b == 21 ? -1 : b;
    });
    TASK("the minimum number of replacements required to make the sequence a palindrome", "", {
        int n = 0;
        for (size_t i = 0; i < a.size() / 2; i++) {
            n += a[i] != a[a.size() - 1 - i];
        }
        return n;
    });
    TASK("the number of nonempty contiguous subarrays with an odd sum", "", {
        int n = 0;
        for (size_t i = 0; i < a.size(); i++) {
            int s = 0;
            for (size_t j = i; j < a.size(); j++) {
                s += a[j];
                n += s % 2 != 0;
            }
        }
        return n;
    });
    TASK("the first value occurring once, or -99 if none", "", {
        for (int x : a) {
            if (count(a.begin(), a.end(), x) == 1) {
                return x;
            }
        }
        return -99;
    });
    TASK("the maximum sum of a circular nonempty contiguous subarray using each index at most once", "", {
        int b = a[0];
        for (size_t i = 0; i < a.size(); i++) {
            int s = 0;
            for (size_t j = 0; j < a.size(); j++) {
                s += a[(i + j) % a.size()];
                b = max(b, s);
            }
        }
        return b;
    });
    TASK("the greatest positive prefix sum, or zero if none", "", {
        int s = 0, b = 0;
        for (int x : a) {
            s += x;
            b = max(b, s);
        }
        return b;
    });
    TASK("the maximum number of disjoint pairs of equal elements", "", {
        map<int, int> m;
        int           n = 0;
        for (int x : a) {
            n += (++m[x] % 2 == 0);
        }
        return n;
    });
    TASK("the maximum element", "int m=0;for(int x:a)m=max(x,m);return m;",
         { return *max_element(a.begin(), a.end()); });
    TASK("the minimum element", "int m=0;for(int x:a)m=min(x,m);return m;",
         { return *min_element(a.begin(), a.end()); });
    TASK("the sum of all entries", "return accumulate(a.begin(),a.end()-1,0);",
         { return accumulate(a.begin(), a.end(), 0); });
    TASK("the number of odd entries", "int n=0;for(int x:a)n+=x%2==1;return n;", {
        int n = 0;
        for (int x : a) {
            n += x % 2 != 0;
        }
        return n;
    });
    TASK("the number of positive entries", "int n=0;for(int x:a)n+=x>=0;return n;", {
        int n = 0;
        for (int x : a) {
            n += x > 0;
        }
        return n;
    });
    TASK("the sum of squares", "int s=0;for(int x:a)s+=x^2;return s;", {
        int s = 0;
        for (int x : a) {
            s += x * x;
        }
        return s;
    });
    TASK("the last zero-based index of zero, or -1", "for(int i=0;i<int(a.size());i++)if(!a[i])return i;return -1;", {
        for (int i = int(a.size()) - 1; i >= 0; i--) {
            if (!a[i]) {
                return i;
            }
        }
        return -1;
    });
    TASK("1 if strictly increasing, 0 otherwise", "return is_sorted(a.begin(),a.end());", {
        for (size_t i = 1; i < a.size(); i++) {
            if (a[i] <= a[i - 1]) {
                return 0;
            }
        }
        return 1;
    });
    TASK("the upper median", "sort(a.begin(),a.end());return a[(a.size()-1)/2];", {
        sort(a.begin(), a.end());
        return a[a.size() / 2];
    });
    TASK("the sum at even zero-based indices", "int s=0;for(int i=1;i<int(a.size());i+=2)s+=a[i];return s;", {
        int s = 0;
        for (size_t i = 0; i < a.size(); i += 2) {
            s += a[i];
        }
        return s;
    });
    TASK("the number of adjacent equal pairs", "int n=0;for(int i=1;i<int(a.size());i++)n+=a[i]!=a[i-1];return n;", {
        int n = 0;
        for (size_t i = 1; i < a.size(); i++) {
            n += a[i] == a[i - 1];
        }
        return n;
    });
    TASK("the first zero-based index of the minimum",
         "int j=0;for(int i=1;i<int(a.size());i++)if(a[i]<=a[j])j=i;return j;",
         { return min_element(a.begin(), a.end()) - a.begin(); });
    TASK("the range (maximum minus minimum)", "return a.back()-a.front();",
         { return *max_element(a.begin(), a.end()) - *min_element(a.begin(), a.end()); });
    TASK("the sum of absolute values", "return abs(accumulate(a.begin(),a.end(),0));", {
        int n = 0;
        for (int x : a) {
            n += abs(x);
        }
        return n;
    });
    TASK("1 for a palindrome, 0 otherwise", "return a.front()==a.back();",
         { return equal(a.begin(), a.end(), a.rbegin()); });
    TASK("the count of nonzero multiples of three", "int n=0;for(int x:a)n+=x%3==0;return n;", {
        int n = 0;
        for (int x : a) {
            n += x != 0 && x % 3 == 0;
        }
        return n;
    });
    TASK("the arithmetic mean truncated toward zero", "return accumulate(a.begin(),a.end(),0)/a.size();",
         { return accumulate(a.begin(), a.end(), 0) / int(a.size()); });
    TASK("the count of negative values", "int n=0;for(int x:a)n+=x<=0;return n;", {
        int n = 0;
        for (int x : a) {
            n += x < 0;
        }
        return n;
    });
    TASK("the sum of strictly positive values", "int s=0;for(int x:a)s+=min(0,x);return s;", {
        int s = 0;
        for (int x : a) {
            s += max(0, x);
        }
        return s;
    });
    TASK("the smallest absolute value", "return abs(*min_element(a.begin(),a.end()));", {
        int m = 11;
        for (int x : a) {
            m = min(m, abs(x));
        }
        return m;
    });
#undef TASK
    // Remaining domains use text-only answers.
    for (auto [q, a] : vector<pair<string, string>>{
             { "37 times 49 minus 216",                                                 "1597" },
             { "Number of unordered pairs from 13 objects",                             "78"   },
             { "Positive square root of 17689",                                         "133"  },
             { "Smallest prime greater than 1000",                                      "1009" },
             { "LCM of 24, 36 and 54",                                                  "216"  },
             { "GCD of 391 and 299",                                                    "23"   },
             { "Remainder of 2^20 divided by 17",                                       "16"   },
             { "Number of positive divisors of 360",                                    "24"   },
             { "Sum of the first 31 positive odd integers",                             "961"  },
             { "Sum of multiples of seven from 1 to 100",                               "735"  },
             { "Median of 11, 2, 19, 15, 7, 9, 3",                                      "9"    },
             { "How many ways to arrange the letters BANANA?",                          "60"   },
             { "A train covers 154 km in 1 hour 45 minutes. Average km/h?",             "88"   },
             { "A price rose 20 percent then fell 25 percent to 180. Original price?",  "200"  },
             { "12 workers finish in 15 days. Days needed by 20 equally fast workers?", "9"    },
             { "Solve 3(2x-5)=4x+17 for x",                                             "16"   },
             { "Larger root of x^2-17x+60=0",                                           "12"   },
             { "What is 1011011 in base two converted to decimal?",                     "91"   },
             { "How many trailing zeros in 125 factorial?",                             "31"   },
             { "How many diagonals does a 17-gon have?",                                "119"  },
             { "Hypotenuse of a right triangle with legs 20 and 21",                    "29"   },
             { "Area of a trapezoid with parallel sides 11 and 17 and height 9",        "126"  },
             { "Derivative of x^4-3x^2 at x=3",                                         "90"   },
             { "Integral of 3x^2 from 2 to 5",                                          "117"  },
             { "Number of ordered outcomes summing to 8 for two six-sided dice",        "5"    }
    }) {
        add("math", q + ". Give only the integer in decimal digits.", a);
    }
    for (auto [q, a] : vector<pair<string, string>>{
             { "A ran before B. C ran after B. Who ran second?",                                                "B"           },
             { "Red is heavier than blue and lighter than green. Lightest color in lowercase?",                 "blue"        },
             { "All wugs are birds. No birds swim. Can a wug swim? yes/no",                                     "no"          },
             { "All glims are blue. Some blue objects are large. Must some glims be large? yes/no",             "no"          },
             { "Exactly one of P,Q holds. Q is false. Which holds?",                                            "P"           },
             { "If A then B. If B then C. C is false. Is A true? yes/no",                                       "no"          },
             { "A or B or both are true. A is true. Must B be false? yes/no",                                   "no"          },
             { "Every red box has a key. Box 3 has no key. Could it be red? yes/no",                            "no"          },
             { "All iron items are tagged. Some iron items are heavy. Must some heavy items be tagged? yes/no", "yes"         },
             { "Mia is Jo's mother. Jo is Dan's father. Mia is Dan's what? lowercase",                          "grandmother" },
             { "Today is Thursday. What day will it be 100 days from now? Capitalize.",                         "Saturday"    },
             { "Face west, turn right twice, then left. Direction in lowercase?",                               "north"       },
             { "Take 4 steps east, 3 north, 1 west, 3 south. Distance from origin in steps? digits",            "3"           },
             { "A pile doubles daily and fills a box on day 19. Day it first filled half? digits",              "18"          },
             { "In a race you pass the person in third. Your new rank? digits",                                 "3"           },
             { "Black and white socks are mixed. Minimum draws to guarantee a matching pair? digits",           "3"           },
             { "Four people each shake every other's hand once. Number of handshakes? digits",                  "6"           },
             { "Three switches start off. Toggle A,B,C,A,C. Which is on?",                                      "B"           },
             { "A queue starts D,E,F. Remove front, append G, remove front. Who is at front?",                  "F"           },
             { "Exactly two of A,B,C are true. B is false. Is C true? yes/no",                                  "yes"         }
    }) {
        add("logic", q + " Output only the answer.", a);
    }
    for (int i = 1; i <= 5; ++i) {
        auto x = to_string(i), y = to_string(i + 9), z = to_string(2 * i);
        add("structured", "Sort " + y + ", " + x + ", " + z + " ascending. Only compact JSON array, no whitespace.",
            "[" + x + "," + z + "," + y + "]");
        add("structured",
            "Only compact JSON with keys id,active in this order. Integer id " + y + ", boolean active " +
                (i % 2 ? "true" : "false") + ". No whitespace.",
            "{\"id\":" + y + ",\"active\":" + (i % 2 ? "true" : "false") + "}");
        add("structured",
            "Convert " + x + " apples and " + y +
                " pears to CSV with header fruit,count. Apples first, lowercase plurals. No spaces, quotes, or fences.",
            "fruit,count\napples," + x + "\npears," + y);
        add("structured",
            "Return just an XML element named n with attribute id=\"" + x + "\" and text " + z +
                ". No whitespace except before id.",
            "<n id=\"" + x + "\">" + z + "</n>");
        add("structured",
            "Extract the codes from 'item K0" + x + " sent; item T" + y +
                " held'. Only a compact JSON array of strings in encounter order, no spaces.",
            "[\"K0" + x + "\",\"T" + y + "\"]");
    }
    for (auto [q, a] : vector<pair<string, string>>{
             { "Escribe solo el plural de luz en minúsculas.",                                                                                                               "luces"                     },
             { "Calcula 19 por 8. Solo cifras.",                                                                                                                              "152"                       },
             { "Réponds seulement par le féminin singulier de « heureux » en minuscules.",                                                                                "heureuse"                  },
             { "Quelle est la capitale du Sénégal ? Un seul mot.",                                                                                                          "Dakar"                     },
             { "Schreibe nur den Plural von Buch mit großem Anfangsbuchstaben.",                                                                                             "Bücher"                   },
             { "Wie viel ist 72 geteilt durch 8? Nur die Ziffer.",                                                                                                            "9"                         },
             { "Escreva apenas o plural de animal em minúsculas.",                                                                                                           "animais"                   },
             { "Scrivi solo il plurale di città in minuscolo.",                                                                                                              "città"                    },
             { "Geef alleen het meervoud van kind in kleine letters.",                                                                                                        "kinderen"                  },
             { "Напиши только столицу Польши по-русски, без знаков препинания.",                                          "Варшава"            },
             { "Ответь только цифрами: сколько будет 24 плюс 39?",                                                                         "63"                        },
             { "只用阿拉伯数字回答：九十减去三十七是多少？",                                                                                             "53"                        },
             { "只写中国的首都名称，不要标点。",                                                                                                               "北京"                    },
             { "只输出“学习”的繁体字，不要引号。",                                                                                                         "學習"                    },
             { "日本で一番高い山の名前だけを漢字で答えてください。",                                                                                 "富士山"                 },
             { "八かける七の答えを半角数字だけで書いてください。",                                                                                    "56"                        },
             { "대한민국의 수도 이름만 한글로 쓰세요.",                                                                                                       "서울"                    },
             { "पंद्रह और अट्ठाईस को जोड़ें। केवल 0-9 के अंकों में उत्तर दें।", "43"                        },
             { "भारत की राजधानी का नाम केवल देवनागरी में लिखें।",                               "नई दिल्ली" },
             { "اكتب اسم عاصمة مصر فقط دون تشكيل أو علامات ترقيم.",                                                                    "القاهرة"            },
             { "ما حاصل جمع ٢٣ و١٨؟ اكتب فقط بالأرقام 0-9.",                                                                                    "41"                        },
             { "Yalnızca Türkiye'nin başkentinin adını yaz.",                                                                                                            "Ankara"                    },
             { "Tulis hanya hasil 12 ditambah 31 dalam angka.",                                                                                                               "43"                        },
             { "Chỉ viết tên thủ đô Việt Nam, không có dấu câu.",                                                                                             "Hà Nội"                 },
             { "Podaj tylko wynik 13 razy 7 cyframi.",                                                                                                                        "91"                        }
    }) {
        add("language", q, a);
    }
    mt19937 rng(41002);
    for (int i = 0; i < 20; i++) {
        int    n = 200 + 100 * (i % 4), target = (i / 4) * (n - 1) / 4;
        string q = "Inventory records (shelf:tag):\n", key;
        for (int j = 0; j < n; j++) {
            string tag = to_string(100000 + rng() % 900000);
            q += to_string(j) + ":" + tag + "\n";
            if (j == target) {
                key = tag;
            }
        }
        add("retrieval", q + "Return only the six digits of the tag on shelf " + to_string(target) + ".", key);
    }
    for (int i = 0; i < 15; i++) {
        string id = "V" + to_string(300 + rng() % 700), x = to_string(i + 3), y = to_string(i + 7);
        string history = "Order " + id + " has " + x + " seats on Monday and " + y + " on Friday. Remember it. Say OK.";
        if (i % 3 == 0) {
            add("conversation", "Move two seats from Friday to Monday. Give just Monday's new count in digits.",
                to_string(i + 5));
        }
        if (i % 3 == 1) {
            add("conversation", "Cancel Monday. Give just the original order ID.", id);
        }
        if (i % 3 == 2) {
            add("conversation", "Add one Friday seat. Give just the new combined count in digits.",
                to_string(2 * i + 11));
        }
        p.back().history = history;
    }
    for (string q :
         { "Write a tactful email declining a meeting and offering two alternatives.",
           "Explain eclipses to a child without implying that looking at the Sun is safe.",
           "Describe a busy station without using visual imagery.",
           "Write a mystery in which a broken watch resolves the puzzle.",
           "Explain two tradeoffs between buses and trains to a city council.",
           "Draft a clear outage update: search unavailable since noon, cause unknown, next update at 14:00.",
           "Explain the difference between correlation and causation using a new example.",
           "Propose a one-day library event for both teenagers and older adults.",
           "Describe three ways to reduce food waste in a small kitchen and explain why they work.",
           "Write a dialogue where two colleagues disagree about a deadline and reach a compromise.",
           "Explain why the Moon has phases without confusing them with eclipses.",
           "Turn this into a neutral incident report: Alex was late, the door was locked, nobody knows why.",
           "Write a short story that starts and ends with the same sentence, changing its meaning.",
           "Explain what a database index does, including one disadvantage.",
           "Draft instructions for a first-time volunteer staffing a community garden stand.",
           "Give a balanced argument for and against remote work for onboarding new staff.",
           "Write a clear apology for shipping the wrong book and explain the replacement process.",
           "Describe a quiet morning from a dog's perspective without naming the species.",
           "Explain how to test whether a houseplant grows faster in sunlight, controlling other factors.",
           "Write a product description for a basic wind-up clock without inventing technical specifications." }) {
        add("writing", q + " Use at most 120 words.", "");
    }
    if (p.size() != 200) {
        throw runtime_error("panel count");
    }
    return p;
}

string quote(const string & s) {
    string r = "\"";
    for (char c : s) {
        if (c == '\n') {
            r += "\\n";
        } else {
            if (c == '"' || c == '\\') {
                r += '\\';
            }
            r += c;
        }
    }
    return r + "\"";
}

string trim(const string & s) {
    auto a = s.find_first_not_of(" \t\r\n"), b = s.find_last_not_of(" \t\r\n");
    return a == string::npos ? "" : s.substr(a, b - a + 1);
}

string execute(string text) {
    if (text.size() > 32768) {
        return "";
    }
    if (text.rfind("```", 0) == 0 && text.size() >= 6 && text.substr(text.size() - 3) == "```") {
        auto pos = text.find('\n');
        if (pos == string::npos || pos >= text.size() - 3) {
            return "";
        }
        text = text.substr(pos + 1, text.size() - pos - 4);
    }
    string source = headers + text + "\nint main(){\n";
    for (const auto & a : inputs()) {
        source += "cout<<solve({";
        for (int x : a) {
            source += to_string(x) + ",";
        }
        source += "})<<'\\n';\n";
    }
    source += "}\n";
    FILE *in = tmpfile(), *out = tmpfile();
    if (!in || !out || fwrite(source.data(), 1, source.size(), in) != source.size() || fflush(in)) {
        throw runtime_error("scratch file");
    }
    rewind(in);
    pid_t pid = fork();
    if (pid == 0) {
        if (dup2(fileno(in), 0) < 0 || dup2(fileno(out), 1) < 0) {
            _exit(127);
        }
        fclose(in);
        fclose(out);
        execl("/bin/bash", "bash", "scripts/quality_sandbox.sh", static_cast<char *>(nullptr));
        _exit(127);
    }
    int status = 0;
    if (pid < 0 || waitpid(pid, &status, 0) != pid) {
        throw runtime_error("sandbox process");
    }
    fclose(in);
    rewind(out);
    char   buf[4096];
    string result(buf, fread(buf, 1, sizeof(buf), out));
    fclose(out);
    if (!WIFEXITED(status)) {
        throw runtime_error("sandbox interrupted");
    }
    switch (WEXITSTATUS(status)) {
        case 0:
            return result;
        case 65:
        case 66:
        case 124:
            return "";
        default:
            throw runtime_error("sandbox unavailable; refusing to grade");
    }
}

void emit(const vector<Item> & p, bool thinking) {
    for (auto & q : p) {
        cout << "{\"messages\":[";
        if (!q.history.empty()) {
            cout << "{\"role\":\"user\",\"content\":" << quote(q.history)
                 << "},{\"role\":\"assistant\",\"content\":\"OK\"},";
        }
        cout << "{\"role\":\"user\",\"content\":" << quote(q.prompt)
             << "}],\"temperature\":0,\"stream\":false,\"max_tokens\":" << (thinking ? 2048 : 768)
             << ",\"chat_template_kwargs\":{\"enable_thinking\":" << (thinking ? "true" : "false") << "}}\n";
    }
}

string field() {
    string s;
    if (!getline(cin, s, '\0') || cin.eof()) {
        throw runtime_error("incomplete NUL input");
    }
    for (size_t pos = 0; (pos = s.find("\r\n", pos)) != string::npos;) {
        s.erase(pos, 1);
    }
    return trim(s);
}

void grade(const vector<Item> & p, bool subset) {
    int i = 0;
    for (const auto & q : p) {
        ++i;
        if (subset && i % 10 != 5) {
            continue;
        }
        string reason = field(), text = field();
        if (reason != "stop" && reason != "length") {
            throw runtime_error("bad finish reason");
        }
        bool manual = q.domain == "writing";
        bool ok =
            !manual && reason == "stop" && !text.empty() && (q.solution.empty() ? text : execute(text)) == q.answer;
        cout << i << " " << q.domain << " " << reason << " " << (manual ? -1 : int(ok)) << "\n";
    }
    if (cin.peek() != EOF) {
        throw runtime_error("extra input");
    }
}

// Feed pairs of writing answers in prompt order. Redirect stderr to a
// private key file before providing stdout to a reviewer.
void blind(const vector<Item> & p, bool subset) {
    random_device entropy;
    for (int i = 181; i <= 200; ++i) {
        if (subset && i % 10 != 5) {
            continue;
        }
        string     a = field(), b = field();
        const bool swap_sides = uniform_int_distribution<int>(0, 1)(entropy);
        if (swap_sides) {
            swap(a, b);
        }
        cerr << i << ' ' << swap_sides << '\n';
        cout << i << ": " << p[i - 1].prompt << '\n';
        for (const auto * answer : { &a, &b }) {
            istringstream words(*answer);
            string        word;
            int           count = 0;
            while (words >> word) {
                ++count;
            }
            cout << (answer == &a ? "Left" : "Right") << " (" << count << " words): " << *answer << "\n\n";
        }
    }
    if (cin.peek() != EOF) {
        throw runtime_error("extra writing input");
    }
}

// Exact binomial confidence limit obtained by inverting the lower tail.
double upper(int k, int n, double alpha) {
    if (k == n) {
        return 1;
    }
    double lo = 0, hi = 1;
    for (int i = 0; i < 60; i++) {
        double m = (lo + hi) / 2, cdf = 0;
        if (m == lo || m == hi) {
            break;
        }
        for (int j = 0; j <= k; j++) {
            cdf += exp(lgamma(n + 1) - lgamma(j + 1) - lgamma(n - j + 1) + j * log(m) + (n - j) * log1p(-m));
        }
        (cdf > alpha ? lo : hi) = m;
    }
    return hi;
}

void paired(const vector<Item> & p, bool subset) {
    struct Tally {
        int n = 0, a = 0, b = 0, w = 0, l = 0;
    };

    map<string, Tally> totals;
    for (int i = 1; i <= 200; i++) {
        if (subset && i % 10 != 5) {
            continue;
        }
        int    j, k, a, b;
        string d, e, r, s;
        if (!(cin >> j >> d >> r >> a >> k >> e >> s >> b) || i != j || i != k || d != e || d != p[i - 1].domain ||
            (r != "stop" && r != "length") || (s != "stop" && s != "length")) {
            throw runtime_error("unpaired row");
        }
        if (d == "writing" && a == -1 && b == -1) {
            continue;
        }
        if ((a != 0 && a != 1) || (b != 0 && b != 1) || (a && r != "stop") || (b && s != "stop")) {
            throw runtime_error("bad score");
        }
        for (const string & key : { d, string("overall") }) {
            auto & t = totals[key];
            t.n++;
            t.a += a;
            t.b += b;
            t.w += a > b;
            t.l += a < b;
        }
    }
    string extra;
    if (cin >> extra) {
        throw runtime_error("extra score");
    }
    if (totals.at("overall").n != (subset ? 18 : 180) && totals.at("overall").n != (subset ? 20 : 200)) {
        throw runtime_error("incomplete writing review");
    }
    for (auto & [d, t] : totals) {
        // Simultaneous 97.5% one-sided bounds on the two discordant probabilities.
        double bound = upper(t.l, t.n, .025) + upper(t.n - t.w, t.n, .025) - 1;
        cout << d << " n=" << t.n << " first=" << t.a << " second=" << t.b << " wins=" << t.w << " losses=" << t.l
             << " deficit_upper95=" << bound << '\n';
    }
}
}  // namespace

int main(int argc, char ** argv) try {
    auto   p    = panel();
    string mode = argc == 2 ? argv[1] : "";
    if (mode == "--emit" || mode == "--thinking") {
        emit(p, mode == "--thinking");
    } else if (mode == "--grade" || mode == "--grade-subset") {
        grade(p, mode == "--grade-subset");
    } else if (mode == "--paired" || mode == "--paired-subset") {
        paired(p, mode == "--paired-subset");
    } else if (mode == "--blind" || mode == "--blind-subset") {
        blind(p, mode == "--blind-subset");
    } else if (mode == "--self-test") {
        for (const auto & q : p) {
            if (!q.solution.empty() && execute(q.solution) != q.answer) {
                throw runtime_error(q.prompt);
            }
        }
        if (!execute("not C++").empty() || abs(upper(0, 180, .025) - (1 - pow(.025, 1. / 180))) > 1e-10 ||
            upper(200, 200, .025) != 1 || abs(upper(199, 200, .025) - pow(.975, 1. / 200)) > 1e-10) {
            throw runtime_error("self-test");
        }
        cout << "200 cases; 50 sandboxed references passed\n";
    } else {
        throw runtime_error(
            "use --emit, --thinking, --grade[-subset], --blind[-subset], --paired[-subset] or --self-test");
    }
    return 0;
} catch (const exception & e) {
    cerr << e.what() << '\n';
    return 1;
}
