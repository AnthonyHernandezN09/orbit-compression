#include <algorithm>
#include <memory>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <numeric>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

using namespace std;
using B = uint8_t;
using H = uint16_t;
using U = uint32_t;
using F = float;

// ============================================================
// Utilities & Arithmetic Coder
// ============================================================
static inline bool is_lower(B c) { return c >= 'a' && c <= 'z'; }
static inline bool is_upper(B c) { return c >= 'A' && c <= 'Z'; }
static inline bool is_alpha(B c) { return is_lower(c) || is_upper(c); }
static inline bool is_digit_c(char c) { return c >= '0' && c <= '9'; }

static inline bool is_all_digits(string_view s) {
    if (s.empty()) return false;
    for (char c : s) if (!is_digit_c(c)) return false;
    return true;
}

static inline U mix32(U x) {
    x ^= x >> 16;
    x *= 0x67af21bfU;
    x ^= x >> 15;
    x *= 0xa5b35705U;
    return x ^ (x >> 16);
}
static inline U scramble(U x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    return x ^ (x >> 16);
}
static inline U atom(string_view s) {
    U h = 0;
    for (unsigned char a : s) h = h * 271U + (a | 32);
    return h;
}
static inline U logb(U v) { return 31u - __builtin_clz(v | 1u); }

static void check(bool yes, const char *msg = "bad input or parameters") {
    if (!yes) {
        fprintf(stderr, "ERROR: %s\n", msg);
        exit(1);
    }
}
static B readbyte(FILE *f) {
    int i = fgetc(f);
    check(i != EOF, "unexpected EOF");
    return B(i);
}

static inline void put_u32(string &s, uint32_t v) {
    for (int i = 0; i < 4; ++i) s.push_back((char)((v >> (8 * i)) & 0xFF));
}
static inline uint32_t get_u32(string_view &s) {
    check(s.size() >= 4, "trunc u32");
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i) v |= uint32_t((uint8_t)s[i]) << (8 * i);
    s.remove_prefix(4);
    return v;
}
static inline void put_varint(string &s, uint32_t v) {
    while (v >= 0x80) {
        s.push_back((char)((v & 0x7F) | 0x80));
        v >>= 7;
    }
    s.push_back((char)v);
}
static inline uint32_t get_varint(string_view &s) {
    uint32_t v = 0;
    int shift = 0;
    while (!s.empty()) {
        uint8_t b = (uint8_t)s[0];
        s.remove_prefix(1);
        v |= uint32_t(b & 0x7F) << shift;
        if (!(b & 0x80)) return v;
        shift += 7;
    }
    check(false, "trunc varint");
    return 0;
}
static bool parse_2d(const char *p, int &out) {
    if (!is_digit_c(p[0]) || !is_digit_c(p[1])) return false;
    out = (p[0] - '0') * 10 + (p[1] - '0');
    return true;
}

struct Code {
    FILE *file;
    U lo = 0, hi = ~0u, val = 0;
    bool decode;
    uint64_t bytes_io = 0;

    Code(FILE *f, bool rd) : file(f), decode(rd) {
        if (rd) {
            for (int i = 0; i < 4; i++) {
                val = val * 256 + readbyte(file);
                bytes_io++;
            }
        }
    }
    inline int bit(int y, U prob) {
        U mid = lo + U((uint64_t(hi - lo) * prob) >> 16);
        if (decode) y = val <= mid;
        if (y)
            hi = mid;
        else
            lo = mid + 1;
        while ((lo ^ hi) < (1u << 24)) {
            if (decode)
                val = val * 256 + readbyte(file);
            else
                fputc(lo >> 24, file);
            bytes_io++;
            lo <<= 8;
            hi = (hi << 8) | 255;
        }
        return y;
    }
    void finish() {
        if (!decode) {
            for (int i = 0; i < 4; i++) {
                fputc(lo >> 24, file);
                bytes_io++;
                lo <<= 8;
            }
        }
    }
};

// ============================================================
// Adaptive Integer / Uniform / Discrete / BIC Coders on Code
// ============================================================
struct AdaptBit {
    uint16_t p = 32768;
    uint16_t n = 0;
    inline int code(Code &c, int y, uint16_t max_n = 256, double *bits_acc = nullptr) {
        U pr = clamp(U(p), 1u, 65535u);
        y = c.bit(y, pr);
        if (bits_acc) {
            double prob = y ? (double(pr) / 65536.0) : (double(65536u - pr) / 65536.0);
            *bits_acc += -log2(max(prob, 1e-9));
        }
        if (n < max_n) ++n;
        int d = int(n) + 2;
        int err = (y ? 65536 : 0) - int(p);
        int step = (err >= 0) ? ((err + d / 2) / d) : ((err - d / 2) / d);
        p = uint16_t(clamp(int(p) + step, 64, 65472));
        return y;
    }
};

static inline void code_uniform(Code &c, U &val, U range, double *bits_acc = nullptr) {
    if (range <= 1u) {
        if (c.decode) val = 0;
        return;
    }
    if (bits_acc) *bits_acc += log2(double(range));
    U lo = 0, hi = range;
    while (hi - lo > 1u) {
        U mid = lo + ((hi - lo) >> 1);
        U prob1 = U((uint64_t(hi - mid) << 16) / (hi - lo));
        int y = c.decode ? 0 : (val >= mid ? 1 : 0);
        y = c.bit(y, clamp(prob1, 1u, 65535u));
        if (y)
            lo = mid;
        else
            hi = mid;
    }
    if (c.decode) val = lo;
}

static inline void code_raw_u32(Code &c, U &val, int nbits) {
    if (c.decode) val = 0;
    for (int i = nbits - 1; i >= 0; --i) {
        int b = c.decode ? 0 : int((val >> i) & 1u);
        b = c.bit(b, 32768u);
        if (c.decode) val = (val << 1) | U(b);
    }
}

struct AdaptUint {
    AdaptBit unary[26];
    U code_bounded(Code &c, U val, U max_v, double *bits_acc = nullptr) {
        if (max_v == 0u) return 0u;
        int max_b = int(1u + logb(max_v));
        int b = 0;
        if (!c.decode) b = (val == 0u) ? 0 : int(1u + logb(val));
        int cur = 0;
        while (cur < max_b) {
            int gt = c.decode ? 0 : (b > cur ? 1 : 0);
            gt = unary[min(cur, 25)].code(c, gt, 256, bits_acc);
            if (!gt) break;
            ++cur;
        }
        b = cur;
        if (b == 0) return 0u;
        if (b == 1) return 1u;
        U lo = 1u << (b - 1);
        U hi = min(max_v, (1u << b) - 1u);
        U rem = c.decode ? 0u : (val - lo);
        code_uniform(c, rem, hi - lo + 1u, bits_acc);
        return lo + rem;
    }
};

static void bic_code(Code &c, vector<U> &v, int lo_i, int hi_i, U lo_v, U hi_v, double *bits_acc = nullptr) {
    if (lo_i > hi_i) return;
    int mid = (lo_i + hi_i) >> 1;
    U min_val = lo_v + U(mid - lo_i);
    U max_val = hi_v - U(hi_i - mid);
    U range = max_val - min_val + 1u;
    U offset = c.decode ? 0u : (v[mid] - min_val);
    if (range > 1u) code_uniform(c, offset, range, bits_acc);
    U val = min_val + offset;
    if (c.decode) v[mid] = val;
    if (lo_i <= mid - 1) bic_code(c, v, lo_i, mid - 1, lo_v, val - 1u, bits_acc);
    if (mid + 1 <= hi_i) bic_code(c, v, mid + 1, hi_i, val + 1u, hi_v, bits_acc);
}

static int code_discrete(Code &c, int choice, const vector<U> &w, double *bits_acc = nullptr) {
    int n = (int)w.size();
    if (n <= 1) return 0;
    static vector<uint64_t> pref;
    pref.resize(n + 1);
    pref[0] = 0;
    for (int i = 0; i < n; ++i) pref[i + 1] = pref[i] + w[i];
    int lo = 0, hi = n;
    while (hi - lo > 1) {
        int mid = (lo + hi) >> 1;
        uint64_t left = pref[mid] - pref[lo];
        uint64_t right = pref[hi] - pref[mid];
        uint64_t tot = left + right;
        U prob1 = clamp(U((right << 16) / tot), 1u, 65535u);
        int y = c.decode ? 0 : (choice >= mid ? 1 : 0);
        y = c.bit(y, prob1);
        if (bits_acc) {
            double pr = y ? (double(prob1) / 65536.0) : (double(65536u - prob1) / 65536.0);
            *bits_acc += -log2(max(pr, 1e-9));
        }
        if (y) lo = mid;
        else   hi = mid;
    }
    return lo;
}

struct BIT {
    int n;
    vector<int> t;
    explicit BIT(int sz) : n(sz), t(sz + 1, 0) {}
    void add(int i, int d) {
        for (++i; i <= n; i += i & -i) t[i] += d;
    }
    int sum(int i) const {
        int s = 0;
        for (++i; i > 0; i -= i & -i) s += t[i];
        return s;
    }
    int kth(int rank) const {
        int idx = 0, bit = 1;
        while ((bit << 1) <= n) bit <<= 1;
        for (; bit > 0; bit >>= 1) {
            int nxt = idx + bit;
            if (nxt <= n && t[nxt] <= rank) { rank -= t[nxt]; idx = nxt; }
        }
        return idx;
    }
};

static void code_permutation(Code &c, vector<int> &ids, int N) {
    if (c.decode) ids.resize(N);
    if (N <= 1) {
        if (c.decode && N == 1) ids[0] = 0;
        return;
    }
    BIT bit(N);
    vector<B> used(N, 0);
    for (int i = 0; i < N; ++i) bit.add(i, 1);

    AdaptBit bm_next, bm_prev;
    int prev_id = -1;
    for (int u = 0; u < N; ++u) {
        int rem = N - u;
        if (rem == 1) {
            int id = bit.kth(0);
            if (c.decode) ids[u] = id;
            used[id] = 1; bit.add(id, -1); prev_id = id;
            continue;
        }
        int id = c.decode ? -1 : ids[u];
        if (prev_id >= 0 && prev_id + 1 < N && !used[prev_id + 1]) {
            int is_nxt = c.decode ? 0 : (id == prev_id + 1 ? 1 : 0);
            is_nxt = bm_next.code(c, is_nxt, 128);
            if (is_nxt) {
                id = prev_id + 1;
                if (c.decode) ids[u] = id;
                used[id] = 1; bit.add(id, -1); prev_id = id;
                continue;
            }
        }
        if (prev_id > 0 && !used[prev_id - 1]) {
            int is_prv = c.decode ? 0 : (id == prev_id - 1 ? 1 : 0);
            is_prv = bm_prev.code(c, is_prv, 128);
            if (is_prv) {
                id = prev_id - 1;
                if (c.decode) ids[u] = id;
                used[id] = 1; bit.add(id, -1); prev_id = id;
                continue;
            }
        }
        U rank = c.decode ? 0u : U(bit.sum(id) - 1);
        code_uniform(c, rank, U(rem));
        if (c.decode) { id = bit.kth(int(rank)); ids[u] = id; }
        used[id] = 1; bit.add(id, -1); prev_id = id;
    }
}

// ============================================================
// Stage 1: Document Splitting, Link Parsing & Community Routing
// ============================================================
struct Rule {
    uint8_t code;
    string_view text;
};

static constexpr uint8_t H_PID = 0x15;
static constexpr uint8_t H_TS  = 0x16;
static constexpr uint8_t H_ESC = 0xFF;

static constexpr uint8_t B_GCAT    = 0x02;
static constexpr uint8_t B_CAP     = 0x1B;
static constexpr uint8_t B_ALLCAPS = 0x1C;
static constexpr uint8_t B_GLINK   = 0x1D;
static constexpr uint8_t B_GPIPED  = 0x1E;
static constexpr uint8_t B_NOSPACE = 0x1F;
static constexpr uint8_t B_ESC     = 0xFF;
static constexpr int MAX_1B        = 96; // 0x80..0xDF

struct ParsedLink {
    string_view target;
    size_t end_pos; // index right after "]]" (plain) or "|" (piped)
    bool is_piped;
    bool is_cat;
};

static inline bool parse_wiki_link(string_view s, size_t i, ParsedLink &out) {
    size_t n = s.size();
    if (i + 4 > n || s[i] != '[' || s[i + 1] != '[') return false;
    size_t p = i + 2;
    size_t lim = min(n, p + 120);
    size_t k = p;
    while (k < lim) {
        char c = s[k];
        if (c == '\n' || c == '[' || c == '#' || c == '\0') return false;
        if (c == '|') {
            if (k == p) return false;
            string_view tgt = s.substr(p, k - p);
            bool cat = (tgt.size() > 9 && memcmp(tgt.data(), "Category:", 9) == 0);
            out = {cat ? tgt.substr(9) : tgt, k + 1, true, cat};
            return true;
        }
        if (c == ']') {
            if (k == p || k + 1 >= n || s[k + 1] != ']') return false;
            string_view tgt = s.substr(p, k - p);
            bool cat = (tgt.size() > 9 && memcmp(tgt.data(), "Category:", 9) == 0);
            out = {cat ? tgt.substr(9) : tgt, k + 2, false, cat};
            return true;
        }
        ++k;
    }
    return false;
}

struct Doc {
    string_view header;
    string_view title;
    bool has_clean_title = false;
    string_view body;
    vector<pair<U, F>> sig;
    double norm = 1.0;

    void profile(bool graph_weights) {
        vector<pair<U, F>> v;
        v.reserve(384);

        vector<U> wv;
        wv.reserve(256);
        size_t i = 0, n = body.size();
        while (i < n) {
            if (!is_alpha((B)body[i])) { ++i; continue; }
            size_t j = i + 1;
            while (j < n && is_alpha((B)body[j])) ++j;
            if (j - i >= 4) wv.push_back(mix32(atom(body.substr(i, j - i))));
            i = j;
        }
        sort(wv.begin(), wv.end());
        wv.erase(unique(wv.begin(), wv.end()), wv.end());
        if (wv.size() > 256) wv.resize(256);
        for (U h : wv) v.push_back({h, 1.0f});

        vector<U> lv, cv;
        i = 0;
        while ((i = body.find("[[", i)) != string_view::npos) {
            ParsedLink pl;
            if (parse_wiki_link(body, i, pl)) {
                if (pl.is_cat) {
                    cv.push_back(mix32(0x91e3a7U + atom(pl.target)));
                    if (!graph_weights) lv.push_back(mix32(0x51a121U + atom(body.substr(i + 2, pl.target.size() + 9))));
                } else {
                    lv.push_back(mix32(0x51a121U + atom(pl.target)));
                }
                i = pl.end_pos;
            } else {
                i += 2;
            }
        }
        if (!title.empty()) lv.push_back(mix32(0x51a121U + atom(title)));
        sort(lv.begin(), lv.end());
        lv.erase(unique(lv.begin(), lv.end()), lv.end());
        if (lv.size() > 160) lv.resize(160);
        sort(cv.begin(), cv.end());
        cv.erase(unique(cv.begin(), cv.end()), cv.end());

        F lw = graph_weights ? 2.0f : 1.0f;
        F cw = graph_weights ? 3.0f : 1.0f;
        for (U h : lv) v.push_back({h, lw});
        for (U h : cv) v.push_back({h, cw});
        sig.swap(v);
    }
};

static vector<int> route_docs(vector<Doc> &docs, double decay, bool graph_weights) {
    int n = (int)docs.size();
    vector<int> result;
    result.reserve(n);
    if (n <= 1) {
        result.resize(n);
        iota(result.begin(), result.end(), 0);
        return result;
    }
    const int bins = 1 << 20;
    const int max_freq = 120;
    vector<int> head(bins, -1), freq(bins, 0), indices, nxt;
    vector<F> post_w;
    indices.reserve(n * 80);
    nxt.reserve(n * 80);
    post_w.reserve(n * 80);
    for (int j = 0; j < n; ++j) {
        docs[j].profile(graph_weights);
        for (auto &fw : docs[j].sig) {
            fw.first = mix32(fw.first) & (bins - 1);
            U f = fw.first;
            if (++freq[f] > max_freq) continue;
            nxt.push_back(head[f]);
            head[f] = (int)indices.size();
            indices.push_back(j);
            post_w.push_back(fw.second);
        }
    }
    vector<double> weights(bins, 0.0);
    for (int f = 0; f < bins; ++f) {
        if (freq[f] > 1 && freq[f] <= max_freq) weights[f] = log1p(double(n) / freq[f]);
    }
    for (auto &d : docs) {
        double norm = 0;
        for (auto &fw : d.sig) norm += weights[fw.first] * double(fw.second);
        d.norm = 1.0 / sqrt(6.0 + norm);
    }
    vector<char> visited(n, 0);
    vector<double> cur(n, 0.0), score(n, 0.0);
    vector<int> seen(n, -1), touched, active;
    int j = 0, first = 0;
    for (int t = 0; t < n; ++t) {
        visited[j] = 1;
        result.push_back(j);
        auto &d = docs[j];
        touched.clear();
        for (auto &fw : d.sig) {
            U f = fw.first;
            if (weights[f] == 0.0) continue;
            double wbase = weights[f] * double(fw.second);
            for (int p = head[f]; p >= 0; p = nxt[p]) {
                int cand = indices[p];
                if (visited[cand]) continue;
                if (seen[cand] != t) {
                    touched.push_back(cand);
                    seen[cand] = t;
                    cur[cand] = 0.0;
                }
                cur[cand] += wbase * double(post_w[p]);
            }
        }
        for (int c : touched) {
            if (score[c] == 0.0) active.push_back(c);
            score[c] += cur[c] * d.norm * docs[c].norm;
        }
        int choice = -1;
        double best = 0.01;
        size_t len = 0;
        for (int c : active) {
            if (visited[c]) continue;
            if (score[c] > best) { choice = c; best = score[c]; }
            score[c] *= decay;
            if (score[c] > 0.003) active[len++] = c;
            else score[c] = 0.0;
        }
        active.resize(len);
        while (first < n && visited[first]) ++first;
        j = (choice < 0) ? first : choice;
    }
    return result;
}

static vector<int> route_docs_exact_best_prep(vector<Doc> &docs, double decay) {
    int n = (int)docs.size();
    vector<int> result;
    result.reserve(n);
    if (n <= 1) {
        result.resize(n);
        iota(result.begin(), result.end(), 0);
        return result;
    }
    const int bins = 1 << 20;
    const int max_freq = 120;
    vector<int> head(bins, -1), freq(bins, 0), indices, nxt;
    indices.reserve(n * 64);
    nxt.reserve(n * 64);
    vector<vector<U>> sigs(n);
    for (int j = 0; j < n; ++j) {
        vector<U> v;
        v.reserve(256);
        string_view body = docs[j].body;
        size_t i = 0, bn = body.size();
        while (i < bn) {
            if (!is_alpha((B)body[i])) { ++i; continue; }
            size_t k = i + 1;
            while (k < bn && is_alpha((B)body[k])) ++k;
            if (k - i >= 4) v.push_back(mix32(atom(body.substr(i, k - i))));
            i = k;
        }
        i = 0;
        while ((i = body.find("[[", i)) != string_view::npos) {
            i += 2;
            size_t k = body.find_first_of("|]\n", i);
            if (k != string_view::npos && k > i + 2 && k < i + 100) {
                string_view lk = body.substr(i, k - i);
                v.push_back(mix32(0x51a121U + atom(lk)));
                if (lk.size() > 9 && memcmp(lk.data(), "Category:", 9) == 0)
                    v.push_back(mix32(0x91e3a7U + atom(lk.substr(9))));
            }
        }
        if (!docs[j].title.empty()) v.push_back(mix32(0x51a121U + atom(docs[j].title)));
        sort(v.begin(), v.end());
        v.erase(unique(v.begin(), v.end()), v.end());
        if (v.size() > 256) v.resize(256);
        sigs[j].swap(v);
        for (auto &f : sigs[j]) {
            f = mix32(f) & (bins - 1);
            if (++freq[f] > max_freq) continue;
            nxt.push_back(head[f]);
            head[f] = (int)indices.size();
            indices.push_back(j);
        }
    }
    vector<double> weights(bins, 0.0);
    for (int f = 0; f < bins; ++f) {
        if (freq[f] > 1 && freq[f] <= max_freq) weights[f] = log1p(double(n) / freq[f]);
    }
    for (int j = 0; j < n; ++j) {
        double norm = 0;
        for (U f : sigs[j]) norm += weights[f];
        docs[j].norm = 1.0 / sqrt(6.0 + norm);
    }
    vector<char> visited(n, 0);
    vector<double> cur(n, 0.0), score(n, 0.0);
    vector<int> seen(n, -1), touched, active;
    int j = 0, first = 0;
    for (int t = 0; t < n; ++t) {
        visited[j] = 1;
        result.push_back(j);
        touched.clear();
        for (U f : sigs[j]) {
            if (weights[f] == 0.0) continue;
            for (int p = head[f]; p >= 0; p = nxt[p]) {
                int cand = indices[p];
                if (visited[cand]) continue;
                if (seen[cand] != t) { touched.push_back(cand); seen[cand] = t; cur[cand] = 0.0; }
                cur[cand] += weights[f];
            }
        }
        for (int c : touched) {
            if (score[c] == 0.0) active.push_back(c);
            score[c] += cur[c] * docs[j].norm * docs[c].norm;
        }
        int choice = -1; double best = 0.01; size_t len = 0;
        for (int c : active) {
            if (visited[c]) continue;
            if (score[c] > best) { choice = c; best = score[c]; }
            score[c] *= decay;
            if (score[c] > 0.003) active[len++] = c;
            else score[c] = 0.0;
        }
        active.resize(len);
        while (first < n && visited[first]) ++first;
        j = (choice < 0) ? first : choice;
    }
    return result;
}

// ============================================================
// Stage 2: Header XML Folding (identical to best_prep)
// ============================================================
static vector<Rule> get_header_rules() {
    static const uint8_t codes[] = {
        0x01,0x02,0x03,0x04,0x05,0x06,0x07,0x08,
        0x0B,0x0C,0x0E,0x0F,0x10,0x11,0x12,0x13,
        0x14,0x17,0x18,0x19,0x1A,0x1B,0x1C,0x1D,0x1E,0x1F
    };
    static const string_view strs[] = {
        "</id>\n    <revision>\n      <id>",
        "</id>\n      <contributor>\n        <username>",
        "</id>\n      <contributor>\n        <ip>",
        "</username>\n        <id>",
        "</id>\n      </contributor>\n      <minor />\n      <comment>",
        "</id>\n      </contributor>\n      <comment>",
        "</id>\n      </contributor>\n      <minor />\n      <text xml:space=\"preserve\">",
        "</id>\n      </contributor>\n      <text xml:space=\"preserve\">",
        "</ip>\n      </contributor>\n      <comment>",
        "</ip>\n      </contributor>\n      <text xml:space=\"preserve\">",
        "</comment>\n      <text xml:space=\"preserve\">",
        "  <page>\n    <title>",
        "<text xml:space=\"preserve\">",
        "\n      <contributor>\n        <username>",
        "\n      <contributor>\n        <ip>",
        "</contributor>",
        "<contributor>",
        "<revision>",
        "<username>",
        "</username>",
        "<comment>",
        "</comment>",
        "<minor />",
        "&quot;",
        "&amp;",
        "</id>"
    };
    vector<Rule> r;
    for (size_t i = 0; i < sizeof(strs) / sizeof(strs[0]); ++i) r.push_back({codes[i], strs[i]});
    return r;
}

static string encode_headers(string_view in) {
    auto rules = get_header_rules();
    vector<size_t> by_first[256];
    for (size_t i = 0; i < rules.size(); ++i) by_first[(B)rules[i].text[0]].push_back(i);

    string out;
    out.reserve(in.size() / 2);
    int64_t prev_pid = 0;
    const string_view kPidPre = "</title>\n    <id>";
    const string_view kPidPost = "</id>";
    const string_view kTsPre = "<timestamp>";
    const string_view kTsPost = "</timestamp>";

    size_t i = 0, n = in.size();
    while (i < n) {
        B c = (B)in[i];
        if (c == '<') {
            if (i + kPidPre.size() < n && memcmp(in.data() + i, kPidPre.data(), kPidPre.size()) == 0) {
                size_t ns = i + kPidPre.size(), j = ns;
                while (j < n && is_digit_c(in[j])) ++j;
                if (j > ns && j - ns <= 12 && (in[ns] != '0' || j - ns == 1) &&
                    j + kPidPost.size() <= n && memcmp(in.data() + j, kPidPost.data(), kPidPost.size()) == 0) {
                    int64_t pid = 0;
                    for (size_t k = ns; k < j; ++k) pid = pid * 10 + (in[k] - '0');
                    int64_t delta = pid - prev_pid;
                    prev_pid = pid;
                    out.push_back((char)H_PID);
                    out.append(to_string(delta));
                    out.push_back((char)H_PID);
                    i = j + kPidPost.size();
                    continue;
                }
            }
            if (i + kTsPre.size() + 20 + kTsPost.size() <= n &&
                memcmp(in.data() + i, kTsPre.data(), kTsPre.size()) == 0 &&
                memcmp(in.data() + i + kTsPre.size() + 20, kTsPost.data(), kTsPost.size()) == 0) {
                const char *t = in.data() + i + kTsPre.size();
                if (t[4] == '-' && t[7] == '-' && t[10] == 'T' && t[13] == ':' && t[16] == ':' && t[19] == 'Z') {
                    int y1, y2, mo, dy, hr, mn, sc;
                    if (parse_2d(t, y1) && parse_2d(t + 2, y2) && parse_2d(t + 5, mo) &&
                        parse_2d(t + 8, dy) && parse_2d(t + 11, hr) && parse_2d(t + 14, mn) &&
                        parse_2d(t + 17, sc)) {
                        int year = y1 * 100 + y2;
                        if (year >= 1990 && year <= 2200) {
                            out.push_back((char)H_TS);
                            out.push_back((char)(year - 1990));
                            out.push_back((char)mo);
                            out.push_back((char)dy);
                            out.push_back((char)hr);
                            out.push_back((char)mn);
                            out.push_back((char)sc);
                            i += kTsPre.size() + 20 + kTsPost.size();
                            continue;
                        }
                    }
                }
            }
        }
        bool matched = false;
        for (size_t idx : by_first[c]) {
            const auto &sv = rules[idx].text;
            if (i + sv.size() <= n && memcmp(in.data() + i, sv.data(), sv.size()) == 0) {
                out.push_back((char)rules[idx].code);
                i += sv.size(); matched = true; break;
            }
        }
        if (matched) continue;
        if (c == H_ESC || c >= 0x80 || (c < 0x20 && c != '\t' && c != '\n' && c != '\r' && c != '\0')) {
            out.push_back((char)H_ESC); out.push_back((char)c);
        } else {
            out.push_back((char)c);
        }
        ++i;
    }
    return out;
}

static string decode_headers(string_view in) {
    auto rules = get_header_rules();
    string_view map_code[256];
    for (const auto &r : rules) map_code[r.code] = r.text;

    string out;
    out.reserve(in.size() * 2);
    int64_t prev_pid = 0;
    const string_view kPidPre = "</title>\n    <id>";
    const string_view kPidPost = "</id>";
    const string_view kTsPre = "<timestamp>";
    const string_view kTsPost = "</timestamp>";

    size_t i = 0, n = in.size();
    while (i < n) {
        B c = (B)in[i++];
        if (c == H_ESC) { check(i < n, "trunc h esc"); out.push_back(in[i++]); }
        else if (c == H_PID) {
            size_t end = in.find((char)H_PID, i); check(end != string_view::npos, "bad pid");
            prev_pid += stoll(string(in.substr(i, end - i)));
            out.append(kPidPre); out.append(to_string(prev_pid)); out.append(kPidPost);
            i = end + 1;
        } else if (c == H_TS) {
            check(i + 6 <= n, "trunc ts");
            char buf[32];
            snprintf(buf, sizeof(buf), "%04d-%02d-%02dT%02d:%02d:%02dZ",
                     1990 + (B)in[i], (B)in[i + 1], (B)in[i + 2],
                     (B)in[i + 3], (B)in[i + 4], (B)in[i + 5]);
            i += 6;
            out.append(kTsPre); out.append(buf, 20); out.append(kTsPost);
        } else if (!map_code[c].empty()) out.append(map_code[c]);
        else out.push_back((char)c);
    }
    return out;
}

static vector<Rule> get_body_markup(bool graph_links) {
    return {
        {0x01, "</text>\n    </revision>\n  </page>\n"},
        {0x03, graph_links ? "#REDIRECT " : "#REDIRECT [["},
        {0x18, "[[Category:"},
        {0x19, "[[Image:"},
        {0x1A, "http://www."},
        {0x04, "&quot;"},
        {0x05, "&amp;"},
        {0x06, "&lt;"},
        {0x07, "&gt;"},
        {0x08, "[["},
        {0x0B, "]]"},
        {0x0C, "{{"},
        {0x0E, "}}"},
        {0x0F, "'''"},
        {0x10, "''"},
        {0x11, "==="},
        {0x12, "=="},
        {0x13, "http://"},
        {0x14, "www."},
        {0x15, "Category:"},
        {0x16, "Image:"},
        {0x17, "</text>"},
    };
}

// ============================================================
// Shell 0 Graph Structure + WebGraph Codec
// ============================================================
struct LinkEvent {
    B kind;        // B_GLINK, B_GPIPED, B_GCAT
    int local_idx; // index in L_out[u] or C_out[u]
    B flag;        // case_flip (for link) or is_piped (for cat)
};

static U explicit_title_pattern(string_view t) {
    if (t.empty()) return 0u;
    // 4-digit year (e.g. 1945)
    if (t.size() == 4 && is_all_digits(t)) return 0x30000001u;
    // Month + Day (e.g. "April 4", "December 31")
    static const string_view months[12] = {
        "January ", "February ", "March ", "April ", "May ", "June ",
        "July ", "August ", "September ", "October ", "November ", "December "
    };
    for (int m = 0; m < 12; ++m) {
        if (t.size() > months[m].size() && t.size() <= months[m].size() + 2 &&
            memcmp(t.data(), months[m].data(), months[m].size()) == 0 &&
            is_digit_c(t[months[m].size()])) {
            return 0x30000002u;
        }
    }
    // "List of ..."
    if (t.size() > 8 && memcmp(t.data(), "List of ", 8) == 0) return 0x30000003u;
    // "... century"
    if (t.size() > 8 && memcmp(t.data() + t.size() - 8, " century", 8) == 0) return 0x30000004u;
    // Disambiguation parenthetical "Foo (film)", "Bar (album)"
    size_t lp = t.rfind(" (");
    if (lp != string_view::npos && t.back() == ')' && lp + 3 < t.size()) {
        string_view tag = t.substr(lp + 2, t.size() - lp - 3);
        return 0x32000000u | (atom(tag) & 0x00FFFFFFu);
    }
    // Location suffix "City, State"
    size_t cm = t.rfind(", ");
    if (cm != string_view::npos && cm + 2 < t.size() && t.size() - (cm + 2) <= 24) {
        string_view suf = t.substr(cm + 2);
        return 0x31000000u | (atom(suf) & 0x00FFFFFFu);
    }
    return 0u;
}

struct Shell0Graph {
    int N = 0;
    int M_link = 0;
    int M_cat = 0;
    vector<int> ids;
    vector<string> titles;
    vector<string> ext_links;
    vector<string> cats;
    vector<vector<U>> L_out;
    vector<vector<U>> C_out;
    vector<int> L_ref;
    vector<int> C_ref;

    // Deterministic inverted/derived structures (0 bits!)
    vector<vector<U>> E_in;
    vector<vector<U>> cat_members;
    vector<U> link_deg;
    vector<U> cat_deg;
    vector<U> top_cat;
    vector<U> graph_sig;
    vector<B> node_class;

    inline const string &node_str(U v) const {
        return (v < U(N)) ? titles[v] : ext_links[v - U(N)];
    }

    static B classify_str(const string &s) {
        if (s.empty()) return 1;
        B c = (B)s[0];
        if (c >= '0' && c <= '9') return 0;
        if (is_lower(c)) return 1;
        return (s.find(' ') == string::npos) ? 2 : 3;
    }

    void build_derived() {
        U V = U(N + M_link);
        E_in.assign(N, {});
        cat_members.assign(M_cat, {});
        link_deg.assign(V, 0);
        cat_deg.assign(M_cat, 0);
        for (int u = 0; u < N; ++u) {
            for (U v : L_out[u]) {
                link_deg[v]++;
                if (v < U(N) && int(v) != u) E_in[v].push_back(U(u));
            }
            for (U c : C_out[u]) {
                cat_deg[c]++;
                cat_members[c].push_back(U(u));
            }
        }
        node_class.resize(V);
        for (U v = 0; v < V; ++v) node_class[v] = classify_str(node_str(v));

        top_cat.assign(N, 0);
        graph_sig.assign(N, 0);
        for (int u = 0; u < N; ++u) {
            U best_c = 0, best_df = ~0u;
            U second_c = 0, second_df = ~0u;
            // 1. Rarest recurring category in C+(u)
            for (U c : C_out[u]) {
                U df = cat_deg[c];
                if (df >= 2 && df < best_df) {
                    second_c = best_c; second_df = best_df;
                    best_c = 0x10000000u | c; best_df = df;
                } else if (df >= 2 && df < second_df) {
                    second_c = 0x10000000u | c; second_df = df;
                }
            }
            // 2. Explicit structural title pattern (Year / Date / List / (disambig) / ", State")
            U exp_pat = explicit_title_pattern(titles[u]);
            if (best_c == 0 && exp_pat != 0) best_c = exp_pat;
            // 3. Fallback: rarest recurring link in L+(u)
            if (best_c == 0) {
                for (U v : L_out[u]) {
                    U df = link_deg[v];
                    if (df >= 2 && df < best_df) {
                        second_c = best_c; second_df = best_df;
                        best_c = 0x20000000u | v; best_df = df;
                    } else if (df >= 2 && df < second_df) {
                        second_c = 0x20000000u | v; second_df = df;
                    }
                }
            }
            // 4. Fallback: first inbound backlink in E-(u)
            if (best_c == 0 && !E_in[u].empty()) {
                best_c = 0x28000000u | E_in[u][0];
            }
            // 5. Fallback: community-tour neighborhood cluster (4 consecutive routed articles)
            U tour_pat = 0x33000000u | U(u >> 2);
            if (best_c == 0) best_c = tour_pat;
            if (second_c == 0) second_c = exp_pat ? exp_pat : tour_pat;

            top_cat[u] = best_c;
            U db = min(7u, logb(U(L_out[u].size()) + 1u));
            U ib = min(7u, logb(U(E_in[u].size()) + 1u));
            graph_sig[u] = scramble(best_c * 1315423911u ^ second_c * 2654435761u ^ ((db << 3) | ib));
        }
    }

    string encode_strings_buf() const {
        string out;
        out.reserve(N * 24 + M_link * 16 + M_cat * 16);
        for (int u = 0; u < N; ++u) {
            out.append(titles[u]);
            out.push_back('\n');
        }
        auto emit_front = [&](const vector<string> &arr) {
            string_view prev;
            for (const auto &s : arr) {
                size_t lcp = 0;
                size_t lim = min({prev.size(), s.size(), size_t(120)});
                while (lcp < lim && prev[lcp] == s[lcp]) ++lcp;
                out.push_back((char)B(lcp));
                out.append(s.data() + lcp, s.size() - lcp);
                out.push_back('\n');
                prev = s;
            }
        };
        emit_front(ext_links);
        emit_front(cats);
        return out;
    }

    void decode_strings_buf(string_view sv) {
        titles.resize(N);
        for (int u = 0; u < N; ++u) {
            size_t nl = sv.find('\n');
            check(nl != string_view::npos, "trunc shell0 title");
            titles[u].assign(sv.data(), nl);
            sv.remove_prefix(nl + 1);
        }
        auto read_front = [&](vector<string> &arr, int cnt) {
            arr.resize(cnt);
            string prev;
            for (int i = 0; i < cnt; ++i) {
                check(!sv.empty(), "trunc shell0 front");
                size_t lcp = (B)sv[0];
                sv.remove_prefix(1);
                size_t nl = sv.find('\n');
                check(nl != string_view::npos && lcp <= prev.size(), "bad shell0 front");
                string cur;
                cur.reserve(lcp + nl);
                cur.append(prev.data(), lcp);
                cur.append(sv.data(), nl);
                sv.remove_prefix(nl + 1);
                arr[i] = std::move(cur);
                prev = arr[i];
            }
        };
        read_front(ext_links, M_link);
        read_front(cats, M_cat);
    }
};

// WebGraph Reference Copy (W=16) + Reciprocal Backlink + LRU (L=64) + Split BIC Coder
static void code_webgraph(Code &c, vector<vector<U>> &adj, vector<int> &ref_out,
                          int N, U V, U split_int_N, bool use_recip, double *bits_acc = nullptr) {
    if (c.decode) adj.assign(N, {});
    ref_out.assign(N, -1);
    if (V == 0 || N == 0) return;

    static constexpr int W = 16;
    static constexpr int LRU_CAP = 64;

    AdaptBit bm_empty[8];
    AdaptBit bm_has_ref[8];
    AdaptBit bm_exact[8];
    AdaptBit bm_all_copy[8];
    AdaptBit bm_copy[64];
    AdaptBit bm_recip[16];
    AdaptUint au_lru_cnt, au_lru_gap[4];
    AdaptUint au_bic_int, au_bic_ext;
    AdaptBit bm_ref_bits[4][16];

    vector<U> lru;
    lru.reserve(LRU_CAP + 4);
    vector<U> mark(V, 0);
    U stamp = 1;
    vector<vector<U>> past_in;
    if (use_recip && split_int_N > 0) past_in.resize(N);

    auto touch_lru = [&](U v) {
        auto it = find(lru.begin(), lru.end(), v);
        if (it != lru.end()) lru.erase(it);
        else if ((int)lru.size() >= LRU_CAP) lru.pop_back();
        lru.insert(lru.begin(), v);
    };

    int prev_empty_ctx = 0;
    for (int u = 0; u < N; ++u) {
        int emp_ctx = min(prev_empty_ctx, 7);
        int is_empty = c.decode ? 0 : (adj[u].empty() ? 1 : 0);
        is_empty = bm_empty[emp_ctx].code(c, is_empty, 128, bits_acc);
        prev_empty_ctx = ((prev_empty_ctx << 1) | is_empty) & 7;
        if (is_empty) {
            if (c.decode) adj[u].clear();
            continue;
        }

        int cands[W];
        int nc = 0;
        for (int d = 1; d <= W && u - d >= 0; ++d) {
            if (!adj[u - d].empty()) cands[nc++] = u - d;
        }

        vector<U> cur_list;
        if (!c.decode) cur_list = adj[u];
        U cur_stamp = ++stamp;
        if (!c.decode) for (U v : cur_list) mark[v] = cur_stamp;

        int best_ci = -1;
        if (!c.decode && nc > 0) {
            double best_save = 1.5;
            for (int ci = 0; ci < nc; ++ci) {
                const auto &rv = adj[cands[ci]];
                int ov = 0, flips = 0, prevb = 1;
                for (U v : rv) {
                    int b = (mark[v] == cur_stamp) ? 1 : 0;
                    ov += b;
                    if (b != prevb) { flips++; prevb = b; }
                }
                if (ov == 0) continue;
                double mask_bits = (ov == (int)rv.size()) ? 1.5 : (1.5 + 0.35 * double(rv.size()) + 1.4 * double(flips));
                double edge_bits = double(ov) * (split_int_N > 0 ? 7.5 : 5.5);
                double save = edge_bits - mask_bits - 4.0 - 0.1 * double(ci);
                if (ov == (int)rv.size() && ov == (int)cur_list.size()) save += 4.0;
                if (save > best_save) { best_save = save; best_ci = ci; }
            }
        }

        vector<U> result;
        U copied_stamp = ++stamp;
        int has_ref = 0;
        if (nc > 0) {
            has_ref = c.decode ? 0 : (best_ci >= 0 ? 1 : 0);
            has_ref = bm_has_ref[min(nc, 7)].code(c, has_ref, 128, bits_acc);
        }
        if (has_ref) {
            int ci = c.decode ? 0 : best_ci;
            if (nc > 1) {
                int lo = 0, hi = nc, node = 1;
                while (hi - lo > 1) {
                    int mid = (lo + hi) >> 1;
                    int b = c.decode ? 0 : (ci >= mid ? 1 : 0);
                    int lvl = min(3, int(logb(U(node))));
                    b = bm_ref_bits[lvl][node & 15].code(c, b, 128, bits_acc);
                    if (b) { lo = mid; node = node * 2 + 1; }
                    else   { hi = mid; node = node * 2; }
                }
                if (c.decode) ci = lo;
            }
            int ref_u = cands[ci];
            ref_out[u] = ref_u;
            const auto &rv = adj[ref_u];

            int ec_ctx = min(7, int(logb(U(rv.size()) + 1u)));
            int is_exact = c.decode ? 0 : (rv == cur_list ? 1 : 0);
            is_exact = bm_exact[ec_ctx].code(c, is_exact, 128, bits_acc);
            if (is_exact) {
                result = rv;
                if (c.decode) adj[u] = result;
                for (U v : result) {
                    touch_lru(v);
                    if (use_recip && v < split_int_N && int(v) > u) past_in[v].push_back(U(u));
                }
                continue;
            }
            int all_cp = 1;
            if (!c.decode) for (U v : rv) if (mark[v] != cur_stamp) { all_cp = 0; break; }
            all_cp = bm_all_copy[ec_ctx].code(c, all_cp, 128, bits_acc);
            if (all_cp) {
                for (U v : rv) { result.push_back(v); mark[v] = copied_stamp; }
            } else {
                int prev_b = 1, run = 0;
                int deg_b = min(3, int(logb(U(rv.size()) + 1u)) >> 1);
                for (U v : rv) {
                    int ctx = (prev_b << 5) | (min(run, 7) << 2) | deg_b;
                    int b = c.decode ? 0 : (mark[v] == cur_stamp ? 1 : 0);
                    b = bm_copy[ctx].code(c, b, 256, bits_acc);
                    if (b) { result.push_back(v); mark[v] = copied_stamp; }
                    if (b == prev_b) run = min(run + 1, 7);
                    else { prev_b = b; run = 1; }
                }
            }
        }

        if (use_recip && split_int_N > 0 && !past_in[u].empty()) {
            int pcnt = 0;
            for (U v : past_in[u]) if (mark[v] != copied_stamp) pcnt++;
            int rctx = min(15, int(logb(U(pcnt) + 1u)) * 4 + (has_ref ? 2 : 0));
            for (U v : past_in[u]) {
                if (mark[v] == copied_stamp) continue;
                int hit = c.decode ? 0 : (mark[v] == cur_stamp ? 1 : 0);
                hit = bm_recip[rctx].code(c, hit, 256, bits_acc);
                if (hit) { result.push_back(v); mark[v] = copied_stamp; }
            }
        }

        vector<U> avail_lru;
        avail_lru.reserve(lru.size());
        for (U v : lru) if (mark[v] != copied_stamp) avail_lru.push_back(v);
        if (!avail_lru.empty()) {
            vector<U> lru_pos;
            if (!c.decode) {
                for (U i = 0; i < avail_lru.size(); ++i)
                    if (mark[avail_lru[i]] == cur_stamp) lru_pos.push_back(i);
            }
            U n_lru = au_lru_cnt.code_bounded(c, U(lru_pos.size()), U(avail_lru.size()), bits_acc);
            if (n_lru > 0) {
                U prev_pos = 0;
                for (U k = 0; k < n_lru; ++k) {
                    U rem_items = n_lru - k - 1u;
                    U max_gap = U(avail_lru.size()) - 1u - rem_items - prev_pos;
                    U gap = c.decode ? 0u : (lru_pos[k] - prev_pos);
                    int gctx = min(3, int(prev_pos >> 4));
                    gap = au_lru_gap[gctx].code_bounded(c, gap, max_gap, bits_acc);
                    U pos = prev_pos + gap;
                    U v = avail_lru[pos];
                    result.push_back(v);
                    mark[v] = copied_stamp;
                    prev_pos = pos + 1u;
                }
            }
        }

        if (split_int_N > 0) {
            vector<U> rem_int, rem_ext;
            if (!c.decode) {
                for (U v : cur_list) {
                    if (mark[v] != copied_stamp) {
                        if (v < split_int_N) rem_int.push_back(v);
                        else rem_ext.push_back(v - split_int_N);
                    }
                }
            }
            U ni = au_bic_int.code_bounded(c, U(rem_int.size()), split_int_N, bits_acc);
            if (ni > 0) {
                if (c.decode) rem_int.resize(ni);
                bic_code(c, rem_int, 0, int(ni) - 1, 0u, split_int_N - 1u, bits_acc);
                for (U v : rem_int) result.push_back(v);
            }
            U ext_V = V - split_int_N;
            if (ext_V > 0) {
                U ne = au_bic_ext.code_bounded(c, U(rem_ext.size()), ext_V, bits_acc);
                if (ne > 0) {
                    if (c.decode) rem_ext.resize(ne);
                    bic_code(c, rem_ext, 0, int(ne) - 1, 0u, ext_V - 1u, bits_acc);
                    for (U v : rem_ext) result.push_back(v + split_int_N);
                }
            }
        } else {
            vector<U> rem_all;
            if (!c.decode) for (U v : cur_list) if (mark[v] != copied_stamp) rem_all.push_back(v);
            U ne = au_bic_ext.code_bounded(c, U(rem_all.size()), V, bits_acc);
            if (ne > 0) {
                if (c.decode) rem_all.resize(ne);
                bic_code(c, rem_all, 0, int(ne) - 1, 0u, V - 1u, bits_acc);
                for (U v : rem_all) result.push_back(v);
            }
        }

        sort(result.begin(), result.end());
        if (c.decode) adj[u] = result;
        for (int i = int(result.size()) - 1; i >= 0; --i) {
            U v = result[i];
            if (int(result.size()) <= LRU_CAP || i < LRU_CAP) touch_lru(v);
            if (use_recip && v < split_int_N && int(v) > u) past_in[v].push_back(U(u));
        }
    }
}

// ============================================================
// Per-Article Graph Entity & Backlink Prefix-Trie Expert
// ============================================================
struct ArtTrieSlot {
    U gen = 0;
    U tag = 0;
    B sym[4] = {};
    B wt[4] = {};
};

struct ArtTrie {
    static constexpr U SIZE = 1u << 16;
    static constexpr U MASK = SIZE - 1u;
    vector<ArtTrieSlot> tab;
    U gen = 1;

    ArtTrie() : tab(SIZE) {}

    inline void clear() {
        gen++;
        if (gen == 0) {
            for (auto &s : tab) s.gen = 0;
            gen = 1;
        }
    }

    inline void add_entry(U key, B next_b, B weight) {
        U h = scramble(key);
        ArtTrieSlot &s = tab[h & MASK];
        if (s.gen != gen) {
            s.gen = gen; s.tag = h; s.sym[0] = next_b; s.wt[0] = weight;
            s.wt[1] = s.wt[2] = s.wt[3] = 0;
            return;
        }
        if (s.tag != h) {
            if (weight > s.wt[0]) {
                s.tag = h; s.sym[0] = next_b; s.wt[0] = weight;
                s.wt[1] = s.wt[2] = s.wt[3] = 0;
            }
            return;
        }
        for (int i = 0; i < 4; ++i) {
            if (s.wt[i] == 0) { s.sym[i] = next_b; s.wt[i] = weight; return; }
            if (s.sym[i] == next_b) { s.wt[i] = B(min(250, int(s.wt[i]) + int(weight))); return; }
        }
        int mi = 0;
        for (int i = 1; i < 4; ++i) if (s.wt[i] < s.wt[mi]) mi = i;
        if (weight > s.wt[mi]) { s.sym[mi] = next_b; s.wt[mi] = weight; }
    }

    void insert_entity(const string &str, U src, B weight) {
        size_t n = str.size();
        if (n < 2) return;
        for (size_t p = 0; p + 1 < n; ++p) {
            bool word_start = (p == 0 || str[p - 1] == ' ' || str[p - 1] == '-' || str[p - 1] == '(');
            if (word_start) add_entry((src << 28) | (1u << 24) | U((B)str[p]), (B)str[p + 1], weight);
            if (p + 2 < n) {
                U h2 = (U((B)str[p]) << 8) | U((B)str[p + 1]);
                add_entry((src << 28) | (2u << 24) | h2, (B)str[p + 2], weight);
            }
            if (p + 3 < n) {
                U h3 = (U((B)str[p]) << 16) | (U((B)str[p + 1]) << 8) | U((B)str[p + 2]);
                add_entry((src << 28) | (3u << 24) | h3, (B)str[p + 3], weight);
            }
            if (p + 4 < n) {
                U h4 = (U((B)str[p]) * 16777619u ^ U((B)str[p + 1]) * 313u ^
                        (U((B)str[p + 2]) << 8) ^ U((B)str[p + 3]));
                add_entry((src << 28) ^ (4u << 24) ^ h4, (B)str[p + 4], weight);
            }
        }
    }

    const ArtTrieSlot *query(U src, B p4, B p3, B p2, B p1, bool at_word_start, int &matched_len) const {
        {
            U h4 = (U(p4) * 16777619u ^ U(p3) * 313u ^ (U(p2) << 8) ^ U(p1));
            U h = scramble((src << 28) ^ (4u << 24) ^ h4);
            const auto &s = tab[h & MASK];
            if (s.gen == gen && s.tag == h && s.wt[0]) { matched_len = 4; return &s; }
        }
        {
            U h3 = (U(p3) << 16) | (U(p2) << 8) | U(p1);
            U h = scramble((src << 28) | (3u << 24) | h3);
            const auto &s = tab[h & MASK];
            if (s.gen == gen && s.tag == h && s.wt[0]) { matched_len = 3; return &s; }
        }
        {
            U h2 = (U(p2) << 8) | U(p1);
            U h = scramble((src << 28) | (2u << 24) | h2);
            const auto &s = tab[h & MASK];
            if (s.gen == gen && s.tag == h && s.wt[0]) { matched_len = 2; return &s; }
        }
        if (at_word_start) {
            U h = scramble((src << 28) | (1u << 24) | U(p1));
            const auto &s = tab[h & MASK];
            if (s.gen == gen && s.tag == h && s.wt[0]) { matched_len = 1; return &s; }
        }
        matched_len = 0;
        return nullptr;
    }

    static inline F slot_bit_logit(const ArtTrieSlot *s, int q, U prefix, const F *stretch_tab) {
        if (!s) return 0.f;
        U mask_hi = prefix & ((1u << (7 - q)) - 1u);
        U w0 = 0, w1 = 0;
        for (int i = 0; i < 4; ++i) {
            if (!s->wt[i]) break;
            if (U(s->sym[i] >> (q + 1)) == mask_hi) {
                if ((s->sym[i] >> q) & 1) w1 += s->wt[i];
                else w0 += s->wt[i];
            }
        }
        if ((w0 | w1) == 0) return 0.f;
        F p = (F(w1) + 0.5f) / (F(w0 + w1) + 1.0f);
        return stretch_tab[clamp(int(p * 4096.f + 0.5f), 1, 4095)];
    }
};

// ============================================================
// Exact Outbound-Edge Consumption Coder (v2: Calibrated Probabilities)
// ============================================================
struct BigramSlot {
    U key = ~0u;
    U total = 0;
    U dst[4] = {};
    H cnt[4] = {};
    void add(U k, U d) {
        if (key != k) {
            key = k; total = 1;
            dst[0] = d; cnt[0] = 1;
            cnt[1] = cnt[2] = cnt[3] = 0;
            return;
        }
        if (total < 60000) total++;
        for (int i = 0; i < 4; ++i) {
            if (cnt[i] == 0) { dst[i] = d; cnt[i] = 1; return; }
            if (dst[i] == d) {
                if (cnt[i] < 30000) cnt[i]++;
                if (i > 0 && cnt[i] > cnt[i - 1]) { swap(dst[i], dst[i - 1]); swap(cnt[i], cnt[i - 1]); }
                return;
            }
        }
        dst[3] = d; cnt[3] = 1;
    }
    pair<U, U> query(U k, U d) const {
        if (key != k) return {0, 0};
        for (int i = 0; i < 4; ++i) {
            if (cnt[i] == 0) break;
            if (dst[i] == d) return {cnt[i], total};
        }
        return {0, total};
    }
};

struct EdgeConsumer {
    const Shell0Graph *G = nullptr;
    AdaptBit bm_link_unused[64];
    AdaptBit bm_cat_unused[32];
    AdaptBit bm_case_flip[64];
    AdaptBit bm_cat_piped[16];

    static constexpr U BMASK = (1u << 16) - 1u;
    vector<BigramSlot> link_bigram;
    vector<BigramSlot> word_to_node;
    vector<float> avg_pos;
    vector<uint16_t> pos_cnt;
    vector<B> last_flip;
    vector<vector<U>> art_order;

    int cur_u = -1;
    vector<U> l_used, c_used;
    vector<U> l_last_step, c_last_step;
    vector<vector<U>> l_word_hashes;
    int l_unused_rem = 0, l_used_total = 0, l_step = 0;
    int c_unused_rem = 0, c_used_total = 0, c_step = 0;
    U prev_link_node = ~0u;
    int prev_cat_local = -1;
    unordered_map<U, int> ref_pos_map;
    int prev_ref_pos = -1;

    double bits_l_unused_flag = 0, bits_l_unused_id = 0, bits_l_rep_id = 0, bits_l_flip = 0;
    double bits_c_total = 0;
    uint64_t cnt_l_unused = 0, cnt_l_rep = 0, cnt_c = 0;

    void init(const Shell0Graph *g) {
        G = g;
        U V = U(G->N + G->M_link);
        link_bigram.assign(BMASK + 1, BigramSlot{});
        word_to_node.assign(BMASK + 1, BigramSlot{});
        avg_pos.assign(V, 0.5f);
        pos_cnt.assign(V, 0);
        last_flip.assign(V, 0);
        art_order.assign(G->N, {});
    }

    static vector<U> extract_words(const string &s) {
        vector<U> res;
        size_t i = 0, n = s.size();
        while (i < n) {
            if (!is_alpha((B)s[i])) { ++i; continue; }
            size_t j = i + 1;
            while (j < n && is_alpha((B)s[j])) ++j;
            if (j - i >= 3) {
                U h = 0;
                for (size_t k = i; k < j; ++k) h = h * 317u + ((B)s[k] | 32u);
                res.push_back(h);
            }
            i = j;
        }
        return res;
    }

    void enter_article(int u) {
        cur_u = u;
        const auto &L = G->L_out[u];
        const auto &C = G->C_out[u];
        l_used.assign(L.size(), 0);
        l_last_step.assign(L.size(), 0);
        l_unused_rem = int(L.size());
        l_used_total = 0; l_step = 0;
        prev_link_node = ~0u;

        l_word_hashes.resize(L.size());
        for (size_t k = 0; k < L.size(); ++k) l_word_hashes[k] = extract_words(G->node_str(L[k]));

        c_used.assign(C.size(), 0);
        c_last_step.assign(C.size(), 0);
        c_unused_rem = int(C.size());
        c_used_total = 0; c_step = 0;
        prev_cat_local = -1;

        ref_pos_map.clear();
        prev_ref_pos = -1;
        int ref_u = (G->L_ref[u] >= 0) ? G->L_ref[u] : (u > 0 ? u - 1 : -1);
        if (ref_u >= 0 && !art_order[ref_u].empty()) {
            const auto &ord = art_order[ref_u];
            ref_pos_map.reserve(ord.size() * 2 + 1);
            for (int p = 0; p < (int)ord.size(); ++p) ref_pos_map[ord[p]] = p;
        }
    }

    LinkEvent code_event(Code &c, B kind, const LinkEvent *enc_ev,
                         U w1, U w2, B prev_byte, B prev2_byte) {
        LinkEvent ev{};
        ev.kind = kind;
        if (kind == B_GCAT) {
            cnt_c++;
            const auto &C = G->C_out[cur_u];
            int D = int(C.size());
            check(D > 0, "B_GCAT in article with empty C_out");
            c_step++;
            int is_unused = 0;
            if (c_used_total == 0) is_unused = 1;
            else if (c_unused_rem == 0) is_unused = 0;
            else {
                int ctx = (min(c_unused_rem, 3) << 3) | min(c_used_total, 7);
                is_unused = c.decode ? 0 : (c_used[enc_ev->local_idx] == 0 ? 1 : 0);
                is_unused = bm_cat_unused[ctx].code(c, is_unused, 128, &bits_c_total);
            }
            int k = 0;
            if (is_unused) {
                if (c_unused_rem == 1) {
                    for (int i = 0; i < D; ++i) if (c_used[i] == 0) { k = i; break; }
                } else {
                    vector<int> cand; vector<U> w; int choice = -1;
                    for (int i = 0; i < D; ++i) {
                        if (c_used[i] != 0) continue;
                        if (!c.decode && i == enc_ev->local_idx) choice = int(cand.size());
                        cand.push_back(i);
                        U wt = 16;
                        if (prev_cat_local >= 0 && i == prev_cat_local + 1) wt += 96;
                        else if (prev_cat_local >= 0 && i > prev_cat_local) wt += 20;
                        w.push_back(wt);
                    }
                    k = cand[code_discrete(c, choice, w, &bits_c_total)];
                }
                c_unused_rem--;
            } else {
                vector<int> cand; vector<U> w; int choice = -1;
                for (int i = 0; i < D; ++i) {
                    if (c_used[i] == 0) continue;
                    if (!c.decode && i == enc_ev->local_idx) choice = int(cand.size());
                    cand.push_back(i);
                    w.push_back(16u + c_used[i] * 8u);
                }
                k = cand[code_discrete(c, choice, w, &bits_c_total)];
            }
            c_used[k]++; c_last_step[k] = c_step; c_used_total++; prev_cat_local = k;
            int pctx = min(15, int(C[k] & 15u));
            int is_piped = c.decode ? 0 : int(enc_ev->flag);
            is_piped = bm_cat_piped[pctx].code(c, is_piped, 256, &bits_c_total);
            ev.local_idx = k; ev.flag = B(is_piped);
            return ev;
        }

        const auto &L = G->L_out[cur_u];
        int D = int(L.size());
        check(D > 0, "B_GLINK/GPIPED in article with empty L_out");
        l_step++;

        int is_unused = 0;
        if (l_used_total == 0) is_unused = 1;
        else if (l_unused_rem == 0) is_unused = 0;
        else {
            int frac = clamp((l_unused_rem * 8) / D, 0, 7);
            int ctx = ((kind == B_GPIPED ? 1 : 0) << 5) | (frac << 2) | min(3, int(logb(U(l_used_total) + 1u)));
            is_unused = c.decode ? 0 : (l_used[enc_ev->local_idx] == 0 ? 1 : 0);
            is_unused = bm_link_unused[ctx].code(c, is_unused, 256, &bits_l_unused_flag);
        }

        int k = 0;
        U h_prev_l = scramble(prev_link_node) & BMASK;
        U h_w1 = scramble(w1) & BMASK;
        bool after_digit_cue = (prev_byte == ' ' && (prev2_byte == 'n' || prev2_byte == ',' || prev2_byte == '(')) ||
                               prev_byte == '(' || prev_byte == '-';
        const string *prev_str = (prev_link_node != ~0u) ? &G->node_str(prev_link_node) : nullptr;

        if (is_unused) {
            cnt_l_unused++;
            if (l_unused_rem == 1) {
                for (int i = 0; i < D; ++i) if (l_used[i] == 0) { k = i; break; }
            } else {
                // Find smallest unused string lexicographically > prev_str
                int lex_next_idx = -1;
                if (prev_str) {
                    for (int i = 0; i < D; ++i) {
                        if (l_used[i] != 0) continue;
                        const string &s = G->node_str(L[i]);
                        if (s > *prev_str) {
                            if (lex_next_idx < 0 || s < G->node_str(L[lex_next_idx])) lex_next_idx = i;
                        }
                    }
                }
                vector<int> cand;
                vector<U> w;
                cand.reserve(l_unused_rem);
                w.reserve(l_unused_rem);
                int choice = -1;
                float cur_frac = float(D - l_unused_rem) / float(D);

                for (int i = 0; i < D; ++i) {
                    if (l_used[i] != 0) continue;
                    if (!c.decode && i == enc_ev->local_idx) choice = int(cand.size());
                    cand.push_back(i);
                    U v = L[i];
                    U wt = 16;

                    // 1. Calibrated Link-to-Link Bigram (scales up to 16000 for 99%+ template transitions!)
                    if (prev_link_node != ~0u) {
                        auto [bc, bt] = link_bigram[h_prev_l].query(prev_link_node, v);
                        if (bc) {
                            double prob = double(bc) / double(bt + 3);
                            U scale = min(U(16000), U(16 * l_unused_rem) * 4u + 2048u);
                            wt += U(prob * double(scale));
                        }
                    }
                    // 2. Calibrated Word-to-Link affinity
                    if (w1) {
                        auto [wc, wt_tot] = word_to_node[h_w1].query(w1, v);
                        if (wc) {
                            double prob = double(wc) / double(wt_tot + 5);
                            wt += U(prob * 1024.0);
                        }
                    }
                    // 3. Direct word overlap between target string and w1/w2
                    for (U wh : l_word_hashes[i]) {
                        if (wh == w1) { wt += 64; break; }
                        if (wh == w2) { wt += 24; break; }
                    }
                    // 4. Reference-article relative order prior
                    if (!ref_pos_map.empty()) {
                        auto it = ref_pos_map.find(v);
                        if (it != ref_pos_map.end()) {
                            int rp = it->second;
                            if (prev_ref_pos >= 0) {
                                int d = rp - prev_ref_pos;
                                if (d == 1) wt += 512;
                                else if (d == 2) wt += 128;
                                else if (d >= 3 && d <= 5) wt += 36;
                            } else if (rp <= 2) {
                                wt += 40;
                            }
                        }
                    }
                    // 5. Lexicographical / shared-prefix next-unused prior
                    if (i == lex_next_idx) wt += 96;
                    if (prev_str) {
                        const string &s = G->node_str(v);
                        if (s.size() >= 4 && prev_str->size() >= 4 && memcmp(s.data(), prev_str->data(), 4) == 0) {
                            wt += 64;
                        }
                    }
                    // 6. Running average relative position
                    if (pos_cnt[v] >= 2) {
                        float diff = fabsf(avg_pos[v] - cur_frac);
                        if (diff < 0.15f) wt += 20;
                        else if (diff < 0.30f) wt += 8;
                    }
                    if (after_digit_cue && G->node_class[v] == 0) wt += 20;
                    if (cur_frac < 0.35f) wt += min(U(12), logb(G->link_deg[v] + 1u));
                    w.push_back(wt);
                }
                k = cand[code_discrete(c, choice, w, &bits_l_unused_id)];
            }
            l_unused_rem--;
            U v = L[k];
            art_order[cur_u].push_back(v);
            float fpos = float(art_order[cur_u].size() - 1) / float(max(1, D));
            if (pos_cnt[v] < 256) pos_cnt[v]++;
            avg_pos[v] += (fpos - avg_pos[v]) / float(pos_cnt[v]);
        } else {
            cnt_l_rep++;
            int n_used = D - l_unused_rem;
            if (n_used == 1) {
                for (int i = 0; i < D; ++i) if (l_used[i] > 0) { k = i; break; }
            } else {
                vector<int> cand; vector<U> w;
                cand.reserve(n_used); w.reserve(n_used);
                int choice = -1;
                for (int i = 0; i < D; ++i) {
                    if (l_used[i] == 0) continue;
                    if (!c.decode && i == enc_ev->local_idx) choice = int(cand.size());
                    cand.push_back(i);
                    U v = L[i];
                    U age = U(l_step) - l_last_step[i];
                    U wt = 8u + (64u / (1u + age)) + min(U(64), l_used[i] * 12u);
                    if (prev_link_node != ~0u) {
                        auto [bc, bt] = link_bigram[h_prev_l].query(prev_link_node, v);
                        if (bc) wt += U((double(bc) / double(bt + 3)) * 1024.0);
                    }
                    if (w1) {
                        auto [wc, wt_tot] = word_to_node[h_w1].query(w1, v);
                        if (wc) wt += U((double(wc) / double(wt_tot + 5)) * 512.0);
                    }
                    w.push_back(wt);
                }
                k = cand[code_discrete(c, choice, w, &bits_l_rep_id)];
            }
        }

        U v = L[k];
        if (prev_link_node != ~0u) link_bigram[h_prev_l].add(prev_link_node, v);
        if (w1) word_to_node[h_w1].add(w1, v);
        if (!ref_pos_map.empty()) {
            auto it = ref_pos_map.find(v);
            if (it != ref_pos_map.end()) prev_ref_pos = it->second;
        }
        l_used[k]++; l_last_step[k] = l_step; l_used_total++; prev_link_node = v;

        const string &tstr = G->node_str(v);
        B cflip = 0;
        if (!tstr.empty() && is_alpha((B)tstr[0])) {
            int sent_start = (prev_byte == '\n' || prev_byte == 0 || prev_byte == 0x03 ||
                              (prev_byte == ' ' && (prev2_byte == '.' || prev2_byte == '*' || prev2_byte == '|')))
                                 ? 1 : 0;
            int lf = int(last_flip[v]);
            int fctx = (lf << 4) | (sent_start << 3) | ((kind == B_GPIPED ? 1 : 0) << 2) |
                       ((v < U(G->N) ? 1 : 0) << 1) | (is_lower((B)tstr[0]) ? 1 : 0);
            int cf = c.decode ? 0 : int(enc_ev->flag);
            cf = bm_case_flip[fctx & 63].code(c, cf, 256, &bits_l_flip);
            cflip = B(cf);
            last_flip[v] = B(cf + 1);
        }

        ev.local_idx = k; ev.flag = cflip;
        return ev;
    }
};

// ============================================================
// Unified Orbit Entropy Engine (v2: 6 Graph/Art Maps + Universal Piped Match)
// ============================================================
constexpr int base_ctx_map = 56;
constexpr int extra_g4_map = 8;       // 4 Graph-Community + 4 Per-Article local maps
constexpr int max_ctx_map = base_ctx_map + extra_g4_map; // 64
constexpr int nicm = 8;
constexpr int max_sm = max_ctx_map + nicm; // 72
constexpr int base_nbh = 8;
constexpr int max_nbh = 10;           // +2 Graph-Community / Per-Article BH-ICMs
constexpr int base_width = 112;
#include "network.hpp"
constexpr int max_width = 136;        // 112 base + 8 graph/art maps + 2 graph BH-ICMs + 10 graph experts
constexpr int base_banks = 12;
constexpr int max_banks = 15;         // +1 graph-comm +1 per-article decaying +1 graph-activity
constexpr int base_l2_width = 20;
constexpr int max_l2_width = 28;
#ifndef RING_BITS
#define RING_BITS 24
#endif
#ifndef MTAB_SHIFT
#define MTAB_SHIFT 0
#endif
constexpr U ringmask = (1u << RING_BITS) - 1;

static int g_state_weight[256];

struct Cell { B tag; B counts[15]; };
struct alignas(64) Bucket {
    Cell cells[4];
    B *find(U h) {
        B tag = (h >> 24) | 1;
        for (int i = 0; i < 4; i++)
            if (cells[i].tag == tag) return cells[i].counts;
        int id = 0, minscore = 1000000;
        for (int i = 0; i < 4; i++) {
            int score = g_state_weight[cells[i].counts[0]];
            if (score < minscore) { minscore = score; id = i; }
        }
        Cell &c = cells[id]; c = Cell{}; c.tag = tag;
        return c.counts;
    }
};

inline int cl(B b) {
    if ((b | 32) >= 'a' && (b | 32) <= 'z') return b < 'a' ? 1 : 2;
    if (b >= '0' && b <= '9') return 3;
    if (b == 32) return 4;
    if (b >= 128) return 5;
    if (b == '\n') return 6;
    if (b < 32) return 7;
    if (b == '[' || b == ']' || b == '<' || b == '>') return 8;
    return 9;
}

struct alignas(64) Model { F w[max_width] = {}; U visits = 0; };
struct alignas(64) L2Model { F w[max_l2_width] = {}; U visits = 0; };
struct StateInfo { int n0, n1, last; };

struct APM {
    static constexpr int NBINS = 33;
    int nctx, limit;
    F c0;
    vector<F> p;
    vector<uint16_t> cnt;
    int last_idx = 0;
    F last_frac = 0.f;

    APM(int n, int lim = 128, F init_c0 = 12.f)
        : nctx(n), limit(lim), c0(init_c0), p(size_t(n) * NBINS), cnt(size_t(n) * NBINS, 0) {
        F init_p[NBINS];
        for (int b = 0; b < NBINS; ++b) {
            F z = (b - 16) * 0.5f;
            init_p[b] = 1.f / (1.f + expf(-z));
        }
        for (int c = 0; c < n; ++c) memcpy(&p[size_t(c) * NBINS], init_p, sizeof(init_p));
    }
    inline F predict(F logit, U ctx) {
        F x = clamp((logit + 8.f) * 2.f, 0.f, F(NBINS - 1) - 1e-4f);
        int b = int(x); F f = x - F(b);
        int idx = int(ctx) * NBINS + b;
        last_idx = idx; last_frac = f;
        return p[idx] * (1.f - f) + p[idx + 1] * f;
    }
    inline void update(int y) {
        F fy = F(y); int idx = last_idx; F f = last_frac;
        uint16_t &c_lo = cnt[idx]; if (c_lo < limit) c_lo++;
        p[idx] += (fy - p[idx]) * (1.f - f) / (F(c_lo) + c0);
        uint16_t &c_hi = cnt[idx + 1]; if (c_hi < limit) c_hi++;
        p[idx + 1] += (fy - p[idx + 1]) * f / (F(c_hi) + c0);
    }
};

struct DirectICM {
    static constexpr U HMASK = (1u << 20) - 1;
    static constexpr U SMASK = (1u << 22) - 1;
    vector<uint16_t> byte_hist;
    vector<B> state_tab;
    U last_ctx = 0, last_sidx = 0;
    DirectICM() : byte_hist(HMASK + 1, 0), state_tab(SMASK + 1, 0) {}
    inline B predict(U ctx, U prefix) {
        last_ctx = ctx & HMASK;
        U bh = byte_hist[last_ctx];
        last_sidx = scramble(bh * 257u + prefix + (last_ctx & 255u) * 65537u) & SMASK;
        return state_tab[last_sidx];
    }
    inline void update_bit(int y, const B step[2][256]) { state_tab[last_sidx] = step[y][state_tab[last_sidx]]; }
    inline void update_byte(B x) { byte_hist[last_ctx] = uint16_t((byte_hist[last_ctx] << 8) | x); }
};

struct BHEntry {
    U tag; B sym[6]; B cnt[6];
    inline F bit_logit(int q, U prefix, const F *stretch_tab) const {
        U mask_hi = prefix & ((1u << (7 - q)) - 1u);
        U w0 = 0, w1 = 0;
        for (int i = 0; i < 6; ++i) {
            if (!cnt[i]) break;
            if (U(sym[i] >> (q + 1)) == mask_hi) {
                if ((sym[i] >> q) & 1) w1 += cnt[i]; else w0 += cnt[i];
            }
        }
        if ((w0 | w1) == 0) return 0.f;
        F p = (F(w1) + 0.75f) / (F(w0 + w1) + 1.5f);
        return stretch_tab[clamp(int(p * 4096.f + 0.5f), 1, 4095)];
    }
    inline void update(B x) {
        int found = -1, empty = -1, min_i = 0; B min_c = 255;
        for (int i = 0; i < 6; ++i) {
            if (!cnt[i]) { if (empty < 0) empty = i; break; }
            if (sym[i] == x) { found = i; break; }
            if (cnt[i] <= min_c) { min_c = cnt[i]; min_i = i; }
        }
        if (found >= 0) {
            if (cnt[found] >= 248) for (int i = 0; i < 6 && cnt[i]; ++i) cnt[i] = B((cnt[i] + 1) >> 1);
            cnt[found] += 3;
            if (found > 0) { swap(sym[found], sym[found - 1]); swap(cnt[found], cnt[found - 1]); }
        } else if (empty >= 0) { sym[empty] = x; cnt[empty] = 3; }
        else { sym[min_i] = x; cnt[min_i] = 3; }
    }
};
struct alignas(64) BHBucket {
    BHEntry e[4];
    inline BHEntry *find(U h) {
        U tag = h | 1u;
        for (int i = 0; i < 4; ++i) if (e[i].tag == tag) return &e[i];
        int id = 0, min_s = 10000;
        for (int i = 0; i < 4; ++i) {
            int s = int(e[i].cnt[0]) + int(e[i].cnt[1]);
            if (s < min_s) { min_s = s; id = i; }
        }
        e[id] = BHEntry{}; e[id].tag = tag;
        return &e[id];
    }
};

struct PPMModel {
    struct Edge { int next; U rest; H weight; B sym, unused; };
    struct State { U suffix, head; H total; B depth, used; };
    struct Dense { int next[256]; H w[256], count; B order[256]; };
    struct Rate {
        H ok = 0, miss = 0;
        inline U p(U prior, U support) const { return (ok * 4096u + prior * support) / (ok + miss + support); }
        inline void update(bool hit) {
            if (hit) ++ok; else ++miss;
            if (ok + miss >= 1024) { ok >>= 1; miss >>= 1; }
        }
    };
    static constexpr U HIGH = 1u << 31;
    vector<Dense> dense; vector<State> state; vector<Edge> edges;
    vector<Rate> gate; vector<int> esc_w;
    int esc_logits[4097], esc_sig[8193];
    U excluded[256] = {};
    U path = 1, run = 0;
    int maxOrder = 20, delta = 8, start = 6, cap = 2048;

    F tree_excl[512], tree_interp[512], tree_high[512], tree_vhigh[512];
    bool has_high = false, has_vhigh = false;
    B top_sym[16]; U top_cnt[16]; U top_n = 0;
    B sym_order[256];
    struct Visit { U key, k2, k3, k4, p_esc; U feats[18]; B nf; };
    Visit visited[32];
    int nvis = 0, top_depth = 0; F top_stay = 0.f;

    PPMModel(int order = 20, int upd = 8, int st = 6, int c = 2048)
        : gate(1 << 21), esc_w(1 << 21, 0), maxOrder(order), delta(upd), start(st), cap(c) {
        // Recursive suffix insertion keeps references alive until the next reset.
        state.reserve(18000128); edges.reserve(45000128); dense.reserve(32768);
        for (int i = 0; i < 8193; i++) esc_sig[i] = clamp(int(4096. / (1. + exp((4096. - i) / 512.)) + 0.5), 1, 4095);
        for (int i = 0; i <= 4096; i++) esc_logits[i] = int(512. * log((i + 0.5) / (4096.5 - i)));
        reset();
    }
    void reset() {
        state.clear(); edges.clear(); dense.clear();
        state.resize(258); edges.resize(1);
        for (int b = 0; b < 256; ++b) { state[b + 2] = {1, 0, 0, 1, 0}; add(1, B(b), b + 2, 1); }
        path = 1; run = 0;
    }
    U add(U id, B b, int next, U w) {
        auto &s = state[id];
        if (s.head >= HIGH) {
            auto &d = dense[s.head - HIGH];
            d.next[b] = next; d.w[b] = H(w); d.order[d.count++] = b; s.total += H(w);
            return 0;
        }
        if (s.used >= 16 && dense.size() < 32768) {
            U h = U(dense.size()); dense.emplace_back(); auto &d = dense.back();
            memset(&d, 0, sizeof(d));
            for (U j = s.head; j; j = edges[j].rest) {
                auto &e = edges[j]; d.w[e.sym] = e.weight; d.next[e.sym] = e.next; d.order[d.count++] = e.sym;
            }
            s.head = h + HIGH; return add(id, b, next, w);
        }
        ++s.used; edges.push_back({next, s.head, H(w), b, 0}); s.head = U(edges.size()) - 1; s.total += H(w);
        return s.head;
    }
    U advance(U id, B b, bool active, const vector<B> &ring, U t) {
        auto &s = state[id]; int *dest = nullptr;
        if (s.head >= HIGH) {
            Dense &d = dense[s.head - HIGH];
            if (d.next[b]) {
                dest = &d.next[b];
                if (active) {
                    if (s.total >= cap) {
                        s.total = 0;
                        for (U i = 0; i < d.count; ++i) { auto &w = d.w[d.order[i]]; w = (w + 1) >> 1; s.total += w; }
                    }
                    d.w[b] += H(delta); s.total += H(delta);
                }
            }
        } else {
            U j = s.head, prev_e = 0;
            while (j && edges[j].sym != b) { prev_e = j; j = edges[j].rest; }
            if (j) {
                dest = &edges[j].next;
                if (active) {
                    if (s.total >= cap) {
                        s.total = 0;
                        for (U e = s.head; e; e = edges[e].rest) { Edge &a = edges[e]; a.weight = (a.weight + 1) >> 1; s.total += a.weight; }
                    }
                    edges[j].weight += H(delta); s.total += H(delta);
                    if (prev_e) { edges[prev_e].rest = edges[j].rest; edges[j].rest = s.head; s.head = j; }
                }
            }
        }
        if (!dest) { add(id, b, -int(t + 1), min(start, 128)); return advance(s.suffix, b, true, ring, t); }
        if (s.depth >= maxOrder) return advance(s.suffix, b, false, ring, t);
        int to = *dest;
        if (to > 0) return U(to);
        U past = U(-to);
        if (past > t || (t - past) >= ringmask) { *dest = -int(t + 1); return advance(s.suffix, b, false, ring, t); }
        U link = advance(s.suffix, b, false, ring, t);
        U child = U(state.size());
        state.push_back({link, 0, 0, B(s.depth + 1), 0});
        *dest = int(child);
        add(child, ring[past & ringmask], -int(past + 1), start);
        return child;
    }
    inline F top_bit_logit(int q, U prefix, const F *stretch_tab) const {
        if (!top_n) return 0.f;
        U mask_hi = prefix & ((1u << (7 - q)) - 1u);
        U w0 = 0, w1 = 0;
        for (U i = 0; i < top_n; ++i) {
            if (U(top_sym[i] >> (q + 1)) == mask_hi) {
                if ((top_sym[i] >> q) & 1) w1 += top_cnt[i]; else w0 += top_cnt[i];
            }
        }
        if ((w0 | w1) == 0) return 0.f;
        F p = (F(w1) + 0.5f) / (F(w0 + w1) + 1.0f);
        return stretch_tab[clamp(int(p * 4096.f + 0.5f), 1, 4095)];
    }
    inline U predict_esc(Visit &vis, U prior, U idx2, U idx3, U total, U count, U skip,
                         U parentVotes, U parentTotal, U sym, U last, U before,
                         U best, U depth, U esc_cnt) {
        U nf = 0;
        const U wmask = U(esc_w.size()) - 1u;
        U key = (min(11u, logb(total)) * 8u + min(7u, logb(count))) * 2u + (skip != 0);
        U classSym = (sym >> 5) * 8u + (last >> 5);
        U bin = parentVotes == parentTotal ? 0u : 1u + min(7u, logb(parentTotal / (parentVotes ? parentVotes : 1u)));
        U rbin = min(7u, logb(run + 1u));
        U pred = (best * 4u > total * 3u ? 2u : best * 2u > total ? 1u : 0u);
        U hist = (esc_cnt ? 1u : 0u) + (run ? 2u : 0u);
        U len = min(15u, depth);
        auto feat = [&](U a) { U j = (a + nf * 0x9e3779b9u) * 0x3ca23023u; j ^= j >> 14; vis.feats[nf++] = j & wmask; };
        feat(key); feat(key * 4u + pred); feat(key * 9u + bin); feat(key * 8u + rbin);
        feat(key * 16u + len); feat((key * 16u + len) * 9u + bin);
        feat(key * 256u + last); feat(key * 256u + sym);
        feat(key * 64u + classSym); feat((key * 64u + classSym) * 9u + bin);
        feat((key * 256u + sym) * 256u + last); feat((key * 256u + before) * 256u + last);
        feat(idx2 * 4u + hist); feat(idx2 * 9u + bin); feat(idx3);
        feat((key * 16u + min(15u, logb(parentTotal))) * 9u + bin);
        feat((key * 8u + min(7u, logb(parentVotes))) * 16u + len);
        vis.nf = B(nf);
        int y = esc_logits[prior];
        for (U i = 0; i < nf; ++i) y += esc_w[vis.feats[i]] >> 11;
        U p = U(esc_sig[clamp(4096 + y, 0, 8192)]);
        vis.p_esc = p; return p;
    }
    void predict_byte(U t, B prev, B prev2) {
        if (state.size() > 18000000 || edges.size() > 45000000) reset();
        F *Pe = tree_excl + 256, *Pi = tree_interp + 256, *Ph = tree_high + 256, *Pv = tree_vhigh + 256;
        memset(Pe, 0, 256 * sizeof(F)); memset(Pi, 0, 256 * sizeof(F));
        has_high = (state[path].depth >= 4); has_vhigh = (state[path].depth >= 8);
        if (has_high) memset(Ph, 0, 256 * sizeof(F));
        if (has_vhigh) memset(Pv, 0, 256 * sizeof(F));

        F rem_e = 1.0f, rem_i = 1.0f, rem_h = 1.0f, rem_v = 1.0f;
        nvis = 0; top_depth = 0; top_stay = 0.f; top_n = 0;
        U cur[256], cnt[256];
        const U stamp = t + 1;

        for (U id = path; id; id = state[id].suffix) {
            const auto &s = state[id];
            U sum = 0, count = 0, skip = 0, big = 0, first = 0, all_sum = 0, all_count = 0;
            if (s.head >= HIGH) {
                const auto &d = dense[s.head - HIGH]; all_count = d.count;
                for (U j = 0; j < d.count; ++j) {
                    U c = d.order[j], w = d.w[c]; all_sum += w;
                    if (excluded[c] == stamp) { ++skip; continue; }
                    if (!count) first = w;
                    cur[count] = c; cnt[count++] = w; sum += w; if (w > big) big = w;
                }
            } else {
                for (U j = s.head; j; j = edges[j].rest) {
                    const auto &e = edges[j]; U c = e.sym, w = e.weight;
                    all_sum += w; ++all_count;
                    if (excluded[c] == stamp) { ++skip; continue; }
                    if (!count) first = w;
                    cur[count] = c; cnt[count++] = w; sum += w; if (w > big) big = w;
                }
            }
            if (!count) continue;

            F p_stay = 1.0f;
            if (id != 1) {
                const U mass = min(11u, logb(sum)), cardinal = min(7u, logb(count));
                U key = (mass * 8 + cardinal) * 2 + (skip != 0);
                U k2 = 512 + key * 64 + min(7u, U(s.depth)) * 8 + (first == big ? 4 : 0) + (big * 2 > sum ? 2 : 0) + (run >= 2);
                U k3 = 32768 + (k2 - 512) * 64 + (prev & 63);
                U p = (sum * 4096u) / (sum + 2u * count);
                p = gate[key].p(p, 4); p = gate[k2].p(p, 18); p = gate[k3].p(p, 20);
                const auto &parent = state[s.suffix]; U sf = 0;
                if (parent.head >= HIGH) sf = dense[parent.head - HIGH].w[cur[0]];
                else for (U i = parent.head; i; i = edges[i].rest) if (edges[i].sym == cur[0]) { sf = edges[i].weight; break; }
                U bank = (sf == parent.total ? 0u : 1u + min(7u, logb(parent.total / (sf ? sf : 1u))));
                U k4 = 1200000u + (k2 - 512) * 9u + bank;
                p = clamp(gate[k4].p(p, 24), 1u, 4095u);
                if (nvis < 32) {
                    visited[nvis].key = key; visited[nvis].k2 = k2; visited[nvis].k3 = k3; visited[nvis].k4 = k4;
                    p = predict_esc(visited[nvis], p, k2, k3, sum, count, skip, sf, parent.total, cur[0], prev, prev2, big, s.depth, U(nvis));
                }
                p_stay = p * (1.0f / 4096.0f);
            }
            if (top_depth == 0 && id != 1) {
                top_depth = s.depth; top_stay = p_stay;
                if (count <= 16) {
                    top_n = count;
                    for (U i = 0; i < count; ++i) { top_sym[i] = B(cur[i]); top_cnt[i] = cnt[i]; }
                }
            }
            if (count > 1 && id != 1 && sum < 1024) {
                const auto &parent = state[s.suffix]; U prior[256], v = 0;
                if (parent.head >= HIGH) {
                    const auto &d = dense[parent.head - HIGH];
                    for (U i = 0; i < count; ++i) { prior[i] = d.w[cur[i]]; v += prior[i]; }
                } else {
                    H f[256] = {};
                    for (U j = parent.head; j; j = edges[j].rest) f[edges[j].sym] = edges[j].weight;
                    for (U i = 0; i < count; ++i) { prior[i] = f[cur[i]]; v += prior[i]; }
                }
                sum = 0; U inv_v = max(v, 1u);
                for (U i = 0; i < count; ++i) {
                    cnt[i] = cnt[i] * 8u + (16u * U(delta) * prior[i]) / inv_v + (i ? 0u : U(delta) * 2u);
                    sum += cnt[i];
                }
            }
            F scale_e = ((id == 1) ? rem_e : (rem_e * p_stay)) / F(sum);
            for (U i = 0; i < count; ++i) { U c = cur[i]; Pe[c] = cnt[i] * scale_e; excluded[c] = stamp; sym_order[c] = B(nvis); }
            rem_e *= (1.0f - p_stay);
            if (has_high && s.depth >= 4) {
                F scale_h = (rem_h * p_stay) / F(sum);
                for (U i = 0; i < count; ++i) Ph[cur[i]] = cnt[i] * scale_h;
                rem_h *= (1.0f - p_stay);
            }
            if (has_vhigh && s.depth >= 8) {
                F scale_v = (rem_v * p_stay) / F(sum);
                for (U i = 0; i < count; ++i) Pv[cur[i]] = cnt[i] * scale_v;
                rem_v *= (1.0f - p_stay);
            }
            if (all_sum > 0) {
                F p_stay_i = (id == 1) ? 1.0f : (F(all_sum) / F(all_sum + 2u * all_count));
                F scale_i = ((id == 1) ? rem_i : (rem_i * p_stay_i)) / F(all_sum);
                if (s.head >= HIGH) {
                    const auto &d = dense[s.head - HIGH];
                    for (U j = 0; j < d.count; ++j) Pi[d.order[j]] += d.w[d.order[j]] * scale_i;
                } else {
                    for (U j = s.head; j; j = edges[j].rest) Pi[edges[j].sym] += edges[j].weight * scale_i;
                }
                rem_i *= (1.0f - p_stay_i);
            }
            ++nvis;
        }
        for (int i = 255; i >= 1; --i) {
            tree_excl[i] = tree_excl[2 * i] + tree_excl[2 * i + 1];
            tree_interp[i] = tree_interp[2 * i] + tree_interp[2 * i + 1];
        }
        if (has_high) for (int i = 255; i >= 1; --i) tree_high[i] = tree_high[2 * i] + tree_high[2 * i + 1];
        if (has_vhigh) for (int i = 255; i >= 1; --i) tree_vhigh[i] = tree_vhigh[2 * i] + tree_vhigh[2 * i + 1];
    }
    void update_byte(B b, const vector<B> &ring, U t) {
        int hit_idx = sym_order[b];
        int lim = min(hit_idx + 1, min(nvis - 1, 32));
        for (int i = 0; i < lim; ++i) {
            bool ok = (i == hit_idx);
            const auto &v = visited[i];
            gate[v.key].update(ok); gate[v.k2].update(ok); gate[v.k3].update(ok); gate[v.k4].update(ok);
            int upd = (int(ok) * 4096 - int(v.p_esc)) * 2;
            for (B f = 0; f < v.nf; ++f) esc_w[v.feats[f]] += upd;
        }
        if (hit_idx > 0) run = 0; else ++run;
        path = advance(path, b, true, ring, t);
    }
};

struct MSlot { U p[2] = {0, 0}; };
enum StreamPhase { PHASE_RAW = 0, PHASE_SHELL0 = 1, PHASE_HEADERS = 2, PHASE_PROSE = 3 };

struct Orbit {
    std::unique_ptr<Online2LayerCIFG<LSTM_H,LSTM_T>> net;
    F calibration[8][65]{};
    vector<Bucket> stats;
    vector<BHBucket> bh_stats;
    vector<MSlot> mtab[6];
    vector<B> ring;
    PPMModel ppm;
    U mask, bh_mask;
    B step[2][256];
    F odds[256], sigmoid[8193], reliable[256];
    F stretch_tab[4097];
    vector<Model> bank;
    Model art_bank[256];
    L2Model l2_bank[1024];
    APM apm1a, apm1b, apm1c, apm2a, apm2b, apm3a, apm3b;
    DirectICM icms[nicm];
    U letters[65536] = {};
    U lastword[65536] = {};
    F sm_p[max_sm][256];
    uint16_t sm_cnt[max_sm][256] = {};
    F match1_sm_p[512], match2_sm_p[512];
    uint16_t match1_sm_cnt[512] = {}, match2_sm_cnt[512] = {};
    F title_sm_p[256], piped_sm_p[256];
    uint16_t title_sm_cnt[256] = {}, piped_sm_cnt[256] = {};
    F lens[4096];
    int mode, rate, gmode;

    // Persistent stream state across phases
    U t = 0;
    U hist[28] = {}, word = 0, w1 = 0, w2 = 0, w3 = 0, w4 = 0, classes = 0;
    U match1 = 0, ptr1 = 0, match2 = 0, ptr2 = 0, position = 0;
    U word_cs = 0, w1_cs = 0, w2_cs = 0;
    B prev = 0, prev2 = 0, prev3 = 0, prev4 = 0;
    U runs = 0, opening = 0, line = 0, left = 0, positionWord = 0, previousType = 0, style = 0, token = 0;
    U xx[256] = {};
    U in_xml_tag = 0, xml_tag_hash = 0, xml_tag_reading = 0, in_wikilink = 0, in_template = 0;
    U last_xml_tag = 0, prev_line_start = 0, cur_line_start = 0, dist_xml = 0;

    // Graph-conditioning state
    const Shell0Graph *G = nullptr;
    EdgeConsumer consumer;
    ArtTrie art_trie;
    int cur_art = -1;
    U cur_top_cat = 0, cur_graph_sig = 0, cur_comm_id = 0, cur_art_key = 0;
    string cur_title;
    U art_bytes = 0;
    bool in_esc = false;
    bool in_body_dict = false;
    int body_dict_rem_lines = -1;
    string body_dict_cur;
    vector<string> body_dict;
    unordered_map<string, B> body_dict_map;
    int g_pending_cap = 0;

    // Universal Piped-Link Target-to-Display state (works on BOTH B_GPIPED and inline [[Target|Display]]!)
    bool capturing_inline_tgt = false;
    string inline_tgt_buf;
    bool piped_active = false;
    string piped_target;
    string piped_disp;

    void build_state_machine() {
        StateInfo info[256]; int nstates = 0;
        auto add = [&](int n0, int n1, int last) { if (nstates < 256) info[nstates++] = {n0, n1, last}; };
        add(0, 0, -1);
        for (int k = 1; k <= 32; ++k) add(k, 0, 0);
        for (int k = 1; k <= 32; ++k) add(0, k, 1);
        for (int s = 2; s <= 9; ++s)
            for (int n0 = 1; n0 < s; ++n0) {
                int n1 = s - n0;
                if (n0 <= 6 && n1 <= 6) { add(n0, n1, 0); add(n0, n1, 1); }
            }
        for (int s = 8; s <= 28 && nstates < 256; ++s)
            for (int n0 = 1; n0 < s && nstates < 256; ++n0) {
                int n1 = s - n0;
                if (s <= 9 && n0 <= 6 && n1 <= 6) continue;
                if (n0 <= 18 && n1 <= 18) {
                    if (s > 18 && ((n0 ^ n1) & 1)) continue;
                    add(n0, n1, -1);
                }
            }
        while (nstates < 256) add(18, 18, -1);

        auto find_state = [&](int tn0, int tn1, int tlast) -> B {
            for (int i = 0; i < 256; ++i)
                if (info[i].n0 == tn0 && info[i].n1 == tn1 && (info[i].last == tlast || info[i].last == -1))
                    return B(i);
            int best = 0; double best_cost = 1e18;
            double tr = (tn1 + 0.5) / (tn0 + tn1 + 1.0), ts = log(tn0 + tn1 + 1.0);
            for (int i = 1; i < 256; ++i) {
                if ((tn0 == 0) != (info[i].n0 == 0)) continue;
                if ((tn1 == 0) != (info[i].n1 == 0)) continue;
                double r = (info[i].n1 + 0.5) / (info[i].n0 + info[i].n1 + 1.0);
                double s = log(info[i].n0 + info[i].n1 + 1.0);
                double cost = (r - tr) * (r - tr) * 100.0 + (s - ts) * (s - ts) * 0.5;
                if (info[i].last != -1 && info[i].last != tlast) cost += 2.0;
                if (cost < best_cost) { best_cost = cost; best = i; }
            }
            return B(best);
        };
        for (int i = 0; i < 256; ++i) {
            int n0 = info[i].n0, n1 = info[i].n1;
            g_state_weight[i] = n0 + n1;
            F p0 = F(n1 + 0.25f) / F(n0 + n1 + 0.5f);
            if (info[i].last == 0 && n0 > 0 && n1 > 0) p0 = p0 * 0.92f;
            if (info[i].last == 1 && n0 > 0 && n1 > 0) p0 = 1.0f - (1.0f - p0) * 0.92f;
            odds[i] = logf(p0 / (1.0f - p0));
            if (n0 == 0 && n1 == 0) reliable[i] = 0.f;
            else if (n0 == 0) reliable[i] = 0.85f * log2f(1.f + F(n1));
            else if (n1 == 0) reliable[i] = -0.85f * log2f(1.f + F(n0));
            else reliable[i] = 0.f;
            for (int y = 0; y < 2; ++y) {
                int on = y ? n1 : n0, off = y ? n0 : n1;
                if (off >= 4 && on == 0) off = max(1, int(sqrtf(float(off)) + 0.5f));
                else if (off >= 6 && on <= 1) off = (off + 3) / 2;
                else if (on >= 18 && off > 1) { on = (on * 3) / 4; off = max(1, (off * 3) / 4); }
                int nn0 = y ? off : min(32, on + 1);
                int nn1 = y ? min(32, on + 1) : off;
                step[y][i] = find_state(nn0, nn1, y);
            }
        }
    }

    inline F stretch(F p) const { return stretch_tab[clamp(int(p * 4096.f + 0.5f), 1, 4095)]; }
    inline U verify_match(U cand, U cur_t, U maxcheck) const {
        if (!cand || cand >= cur_t || cur_t - cand >= ringmask) return 0;
        U lim = min({cand, maxcheck, cur_t}); U k = 0;
        while (k < lim && ring[(cand - 1 - k) & ringmask] == ring[(cur_t - 1 - k) & ringmask]) k++;
        return k;
    }

    explicit Orbit(int m, int feature, int lr, int gm, bool recurrent = false)
        : stats(size_t(1) << m), bh_stats(size_t(1) << 20), ring(1u << RING_BITS),
          ppm(20, 8, 6, 2048), mask(U(stats.size() - 1)), bh_mask(U(bh_stats.size() - 1)),
          bank(21000),
          apm1a(2048, 128, 12.f), apm1b(2048, 128, 12.f), apm1c(2048, 128, 12.f),
          apm2a(4096, 96, 14.f), apm2b(65536, 64, 16.f),
          apm3a(65536, 64, 18.f), apm3b(65536, 64, 18.f),
          mode(feature), rate(lr), gmode(gm) {
        mtab[0].resize(1u << (18 + MTAB_SHIFT)); mtab[1].resize(1u << (19 + MTAB_SHIFT)); mtab[2].resize(1u << (20 + MTAB_SHIFT));
        mtab[3].resize(1u << (20 + MTAB_SHIFT)); mtab[4].resize(1u << (20 + MTAB_SHIFT)); mtab[5].resize(1u << (19 + MTAB_SHIFT));
        if (recurrent) {
            net = make_unique<Online2LayerCIFG<LSTM_H,LSTM_T>>();
            for (int q=0; q<8; ++q)
                for (int k=0; k<65; ++k) calibration[q][k] = (k-32)*0.25f;
            for (int k=0; k<256; ++k) bank[k].w[132] = 0.20f;
        }
        build_state_machine();
        for (int i = 1; i < 4096; i++) { F p = F(i) / 4096.f; stretch_tab[i] = logf(p / (1.f - p)); }
        stretch_tab[0] = stretch_tab[1]; stretch_tab[4096] = stretch_tab[4095];

        for (int j = 0; j < 256; ++j) {
            F p0 = 1.f / (1.f + expf(-odds[j]));
            for (int i = 0; i < max_sm; i++) { sm_p[i][j] = p0; sm_cnt[i][j] = 0; }
        }
        for (int b = 0; b < 32; b++) {
            F conf1 = 0.5f + 0.48f * (F(b) / 31.f), conf2 = 0.5f + 0.42f * (F(b) / 31.f);
            for (int q = 0; q < 8; q++) {
                match1_sm_p[(b << 4) | (q << 1) | 0] = 1.f - conf1;
                match1_sm_p[(b << 4) | (q << 1) | 1] = conf1;
                match2_sm_p[(b << 4) | (q << 1) | 0] = 1.f - conf2;
                match2_sm_p[(b << 4) | (q << 1) | 1] = conf2;
            }
        }
        for (int b = 0; b < 16; b++) {
            F ct = 0.5f + 0.44f * (F(b) / 15.f), cp = 0.5f + 0.46f * (F(b) / 15.f);
            for (int q = 0; q < 8; q++) {
                title_sm_p[(b << 4) | (q << 1) | 0] = 1.f - ct;
                title_sm_p[(b << 4) | (q << 1) | 1] = ct;
                piped_sm_p[(b << 4) | (q << 1) | 0] = 1.f - cp;
                piped_sm_p[(b << 4) | (q << 1) | 1] = cp;
            }
        }
        for (int j = 0; j < 4096; j++) lens[j] = log2f(j + 1);
        for (int i = 0; i <= 8192; i++) sigmoid[i] = 1.f / (1.f + expf((4096 - i) / 320.f));

        for (int i = 0; i < 256; i++) {
            bank[i].w[64] = 0.35f;
            bank[i].w[78] = 0.20f;
            if (gmode & 2) {
                bank[i].w[122] = 0.12f;
                bank[i].w[124] = 0.08f;
                bank[i].w[126] = 0.22f;
            }
            if (gmode & 8) {
                bank[i].w[128] = 0.32f;
            }
        }
    }

    void attach_graph(const Shell0Graph *g) {
        G = g;
        if (G) consumer.init(G);
    }

    void inject_virtual_words(const string &str) {
        size_t i = 0, n = str.size();
        while (i < n) {
            if (!is_alpha((B)str[i])) { ++i; continue; }
            size_t j = i + 1;
            while (j < n && is_alpha((B)str[j])) ++j;
            U hw = 0, hw_cs = 0;
            for (size_t k = i; k < j; ++k) {
                hw = hw * 317u + ((B)str[k] | 32u);
                hw_cs = hw_cs * 317u + (B)str[k];
            }
            if (hw) {
                lastword[(w1 ^ (w1 >> 16)) & 65535] = hw;
                w4 = w3; w3 = w2; w2 = w1; w1 = hw;
                w2_cs = w1_cs; w1_cs = hw_cs;
            }
            i = j;
        }
    }

    // Helper: map next character position in a reference string to encoded body byte (handles 1-byte body_dict!)
    inline B encode_expected_byte(const string &ref, size_t pos) const {
        if (pos >= ref.size()) return 0x0B;
        B c0 = (B)ref[pos];
        if (!body_dict_map.empty() && is_lower(c0) && (pos == 0 || !is_alpha((B)ref[pos - 1]))) {
            size_t j = pos;
            while (j < ref.size() && is_lower((B)ref[j])) ++j;
            if (j > pos && j < ref.size() && ref[j] == ' ' && j - pos <= 16) {
                auto it = body_dict_map.find(ref.substr(pos, j - pos));
                if (it != body_dict_map.end()) return it->second;
            }
        }
        return c0;
    }

    void enter_article(int u) {
        cur_art = u;
        art_bytes = 0;
        capturing_inline_tgt = false; inline_tgt_buf.clear();
        piped_active = false; piped_target.clear(); piped_disp.clear();
        g_pending_cap = 0;
        if (gmode & 4) {
            // Smoothly decay per-article fast-adapting mixer bank (keeps 35% carryover for adjacent topic!)
            for (int i = 0; i < 256; ++i) {
                if (art_bank[i].visits > 0) {
                    for (int j = 0; j < max_width; ++j) art_bank[i].w[j] *= 0.35f;
                    art_bank[i].visits = 0;
                }
            }
        }
        if (!G || u < 0 || u >= G->N) {
            cur_top_cat = 0; cur_graph_sig = 0; cur_comm_id = 0; cur_art_key = 0;
            cur_title.clear();
            return;
        }
        cur_title = G->titles[u];
        cur_top_cat = G->top_cat[u];
        cur_graph_sig = G->graph_sig[u];
        cur_comm_id = cur_top_cat ? (scramble(cur_top_cat) & 63u) : 0u;
        cur_art_key = scramble(U(u + 1) * 0x9e3779b9u);
        if (gmode & 1) consumer.enter_article(u);
        if (!cur_title.empty()) inject_virtual_words(cur_title);

        if (gmode & 2) {
            art_trie.clear();
            if (!cur_title.empty()) art_trie.insert_entity(cur_title, 0, 6);
            int lim_out = min(int(G->L_out[u].size()), 256);
            for (int i = 0; i < lim_out; ++i) art_trie.insert_entity(G->node_str(G->L_out[u][i]), 0, 3);
            for (U cid : G->C_out[u]) art_trie.insert_entity(G->cats[cid], 0, 2);

            int lim_in = min(int(G->E_in[u].size()), 64);
            for (int i = 0; i < lim_in; ++i) art_trie.insert_entity(G->titles[G->E_in[u][i]], 1, 3);
            if (!G->C_out[u].empty()) {
                U best_cid = G->C_out[u][0], best_df = G->cat_deg[best_cid];
                for (U cid : G->C_out[u]) if (G->cat_deg[cid] < best_df) { best_cid = cid; best_df = G->cat_deg[cid]; }
                int added = 0;
                for (U sib : G->cat_members[best_cid]) {
                    if (int(sib) == u) continue;
                    art_trie.insert_entity(G->titles[sib], 1, 2);
                    if (++added >= 16) break;
                }
            }
            // Adjacent community-tour titles (lookahead/lookbehind, 0 bits!)
            if (u > 0 && !G->titles[u - 1].empty()) art_trie.insert_entity(G->titles[u - 1], 1, 1);
            if (u + 1 < G->N && !G->titles[u + 1].empty()) art_trie.insert_entity(G->titles[u + 1], 1, 1);
        }
    }

    inline int match_cur_title(B &pred_byte) const {
        size_t tn = cur_title.size();
        if (tn < 2) return 0;
        if (art_bytes <= 8 && (prev == 0x0F || prev == 0x10 || prev == 0x00 || prev == '\n')) {
            pred_byte = encode_expected_byte(cur_title, 0);
            return 1;
        }
        int best_len = 0; size_t best_next_pos = 0;
        size_t max_k = min<size_t>(tn - 1, 16);
        if (t < 2) return 0;
        B last1 = ring[(t - 1) & ringmask];
        for (size_t pos = 0; pos + 1 < tn; ++pos) {
            if (((B)cur_title[pos] | 32) != (last1 | 32)) continue;
            int k = 1;
            while (size_t(k) < max_k && size_t(k) <= pos &&
                   ((B)cur_title[pos - k] | 32) == (ring[(t - 1 - k) & ringmask] | 32)) {
                ++k;
            }
            if (k >= 2 && k > best_len) { best_len = k; best_next_pos = pos + 1; }
        }
        if (best_len >= 2) {
            pred_byte = encode_expected_byte(cur_title, best_next_pos);
            return best_len;
        }
        return 0;
    }

    inline int match_piped_target(B &pred_byte, bool &at_end_cue) const {
        at_end_cue = false;
        size_t tn = piped_target.size(), dn = piped_disp.size();
        if (tn == 0) return 0;
        if (dn == 0) {
            pred_byte = encode_expected_byte(piped_target, 0);
            return 1;
        }
        if (dn <= tn) {
            bool exact = true;
            for (size_t i = 0; i < dn; ++i) {
                if (piped_disp[i] != piped_target[i] && !(i == 0 && (piped_disp[0] | 32) == (piped_target[0] | 32))) {
                    exact = false; break;
                }
            }
            if (exact) {
                if (dn == tn) { at_end_cue = true; pred_byte = 0x0B; return min(15, int(dn)); }
                if ((piped_target[dn] == ' ' && dn + 1 < tn && piped_target[dn + 1] == '(') ||
                    piped_target[dn] == ',') at_end_cue = true;
                pred_byte = encode_expected_byte(piped_target, dn);
                return min(15, int(dn) + 1);
            }
        }
        int best_len = 0; size_t best_next_pos = tn; bool best_end = false;
        B last1 = (B)piped_disp.back();
        for (size_t pos = 0; pos < tn; ++pos) {
            if (((B)piped_target[pos] | 32) != (last1 | 32)) continue;
            int k = 1;
            while (size_t(k) < dn && size_t(k) <= pos &&
                   ((B)piped_target[pos - k] | 32) == ((B)piped_disp[dn - 1 - k] | 32)) ++k;
            if (k > best_len) {
                best_len = k;
                if (pos + 1 == tn) { best_next_pos = tn; best_end = true; }
                else {
                    best_next_pos = pos + 1;
                    best_end = (piped_target[pos + 1] == ' ' && pos + 2 < tn && piped_target[pos + 2] == '(');
                }
            }
        }
        if (best_len >= 1) {
            pred_byte = (best_next_pos >= tn) ? B(0x0B) : encode_expected_byte(piped_target, best_next_pos);
            at_end_cue = best_end;
            return min(15, best_len);
        }
        return 0;
    }

    inline void append_expanded_byte(string &dst, B x, bool is_esc) {
        if (dst.size() >= 120) return;
        if (is_esc) { dst.push_back((char)x); return; }
        if (x == B_CAP) { g_pending_cap = 1; return; }
        if (x == B_ALLCAPS) { g_pending_cap = 2; return; }
        if (x == B_NOSPACE) { if (!dst.empty() && dst.back() == ' ') dst.pop_back(); return; }
        if (x >= 0x80) {
            int idx = int(x) - 0x80;
            if (idx < (int)body_dict.size()) {
                const string &w = body_dict[idx];
                size_t st = dst.size();
                dst.append(w);
                if (g_pending_cap == 1 && !w.empty()) dst[st] = (char)((B)dst[st] & ~32);
                else if (g_pending_cap == 2) for (size_t k = st; k < dst.size(); ++k) dst[k] = (char)((B)dst[k] & ~32);
                g_pending_cap = 0;
                dst.push_back(' ');
            }
            return;
        }
        g_pending_cap = 0;
        dst.push_back((char)x);
    }

    void run_buffer(string &buf, U n, Code &c, StreamPhase phase,
                    const vector<LinkEvent> *enc_events = nullptr,
                    vector<LinkEvent> *dec_events = nullptr) {
        static constexpr int morders[6] = {3, 5, 7, 10, 14, 20};
        if (c.decode) { buf.clear(); buf.reserve(n); }
        const bool use_graph = (gmode != 0);
        const int active_width = net ? max_width : use_graph ? 132 : base_width;
        const int active_l2 = net ? max_l2_width : use_graph ? 24 : base_l2_width;

        size_t ev_pos = 0;
        in_esc = false;
        g_pending_cap = 0;
        if (phase == PHASE_PROSE && use_graph) {
            in_body_dict = true;
            body_dict_rem_lines = -1;
            body_dict.clear(); body_dict_map.clear(); body_dict_cur.clear();
            cur_art = -1; cur_top_cat = 0; cur_graph_sig = 0; cur_comm_id = 0; cur_art_key = 0;
            cur_title.clear();
            capturing_inline_tgt = false; piped_active = false;
        } else {
            in_body_dict = false;
            cur_art = -1; cur_top_cat = 0; cur_graph_sig = 0; cur_comm_id = 0; cur_art_key = 0;
            cur_title.clear();
            capturing_inline_tgt = false; piped_active = false;
        }

        for (U step_i = 0; step_i < n; step_i++, t++) {
            int value = c.decode ? 0 : int((B)buf[step_i]);
            ppm.predict_byte(t, prev, prev2);

            MSlot cands[6];
            for (int i = 0; i < 6; i++) {
                U h = scramble(hist[morders[i]]) & (U(mtab[i].size()) - 1);
                cands[i] = mtab[i][h];
                mtab[i][h].p[1] = mtab[i][h].p[0];
                mtab[i][h].p[0] = t;
            }
            if (t >= 3) {
                for (int i = 5; i >= 0; i--) {
                    for (int s = 0; s < 2; s++) {
                        U cand = cands[i].p[s];
                        if (!cand || cand == ptr1 || cand == ptr2 || t - cand >= ringmask) continue;
                        if (ring[(cand - 1) & ringmask] != ring[(t - 1) & ringmask]) continue;
                        if (cand >= 2 && ring[(cand - 2) & ringmask] != ring[(t - 2) & ringmask]) continue;
                        U k = verify_match(cand, t, 512);
                        if (k < 3) continue;
                        if (!match1 || k >= match1 + 2) {
                            if (match1 && match1 > match2) { match2 = match1; ptr2 = ptr1; }
                            match1 = k; ptr1 = cand;
                        } else if (!match2 || k > match2) {
                            match2 = k; ptr2 = cand;
                        }
                    }
                    if (match1 >= 32 && match2 >= 8) break;
                }
            }
            U target1 = ring[ptr1 & ringmask], target2 = ring[ptr2 & ringmask];
            U dist1 = match1 ? (t - ptr1) : 0;

            U head = word + (left << 29), head_cs = word_cs + (left << 29);
            U wrecent = lastword[(w1 ^ (w1 >> 16)) & 65535];
            U follow = letters[hist[2] & 65535];
            U tokenHist = head * 449u + token;
            U markup_state = (in_xml_tag & 1u) | ((in_wikilink & 3u) << 1) | ((in_template & 3u) << 3);

            if (net) {
                U keys[8] = {head ? head : w1*1151u + w2, w1, w2, hist[2], hist[3],
                             (opening << 16) ^ (markup_state << 24) ^ (classes & 65535u),
                             token ? token : last_xml_tag*257u + prev, hist[4]};
                net->predict(keys);
            }
            B col_prev = (prev_line_start + position < cur_line_start) ? ring[(prev_line_start + position) & ringmask] : B(0);
            B col_prev_next = (prev_line_start + position + 1 < cur_line_start) ? ring[(prev_line_start + position + 1) & ringmask] : B(0);

            bool prose_art_active = (phase == PHASE_PROSE && !in_body_dict && cur_art >= 0);
            bool g4_active = (prose_art_active && (gmode & 4));
            U bh_keys[max_nbh] = {
                head * 1151u + w1, head * 1151u + w2, (w1 * 1151u + w2) * 1151u + head,
                U(prev3) * 257u + prev, U(prev4) * 257u + prev, token * 257u + prev,
                (opening * 88117u + head) * 337u + prev, wrecent * 31u + head,
                cur_top_cat * 1151u + head, cur_art_key * 1151u + head
            };
            BHEntry *bh_e[max_nbh] = {};
            int active_nbh = g4_active ? max_nbh : base_nbh;
            for (int i = 0; i < active_nbh; i++) {
                U h = scramble(bh_keys[i] + U(i + 100) * 0x9e3779b9u);
                bh_e[i] = bh_stats[h & bh_mask].find(h);
            }

            const ArtTrieSlot *g_out_slot = nullptr, *g_in_slot = nullptr;
            int g_out_len = 0, g_in_len = 0;
            int title_mlen = 0; B title_pred = 0;
            int piped_mlen = 0; B piped_pred = 0; bool piped_end_cue = false;
            if (prose_art_active) {
                if (gmode & 2) {
                    bool ws = (prev2 == ' ' || prev2 == '\n' || prev2 == '(' || prev2 == 0x08 || prev2 == 0x0F || prev2 == 0x10 || prev2 == 0x00);
                    g_out_slot = art_trie.query(0, prev4, prev3, prev2, prev, ws, g_out_len);
                    g_in_slot  = art_trie.query(1, prev4, prev3, prev2, prev, ws, g_in_len);
                    title_mlen = match_cur_title(title_pred);
                }
                if ((gmode & 8) && piped_active) {
                    piped_mlen = match_piped_target(piped_pred, piped_end_cue);
                }
            }

            U keys[max_ctx_map] = {
                0, hist[1], hist[2], hist[3], hist[4], hist[5], hist[6], hist[7], hist[8], hist[9],
                hist[10], hist[12], hist[15], hist[20], hist[25],
                U(prev2), U(prev3) * 256u + prev, U(prev2) * 256u + prev3, U(prev4) * 256u + prev, U(prev4) * 256u + prev2,
                classes & 65535u, classes,
                head, head * 1151u + w1, head * 1151u + w2, head * 1151u + w3, w1 * 1151u + hist[2], (w1 * 1151u + w2) * 1151u + head,
                (w1 * 1151u + w3) * 1151u + head, (w2 * 1151u + w3) * 1151u + head, w1 * 1151u + w2,
                head_cs, head_cs * 1151u + w1_cs, (w1_cs * 1151u + w2_cs) * 1151u + head_cs,
                classes * 257u + hist[2], (classes & 0xfffffu) * 257u + prev, U(prev + (position & 63u) * 257u), head * 193u + (classes & 0xfffu),
                tokenHist, token * 23u + prev, head + lastword[(w2 ^ (w2 >> 16)) & 65535] * 65537u, head * 1151u + w4,
                token * 223u + w2, (opening * 88117u + head) * 337u + prev, head * 37u + style,
                ((classes & 0xfffu) * 87u + prev) * 255u + prev4, follow + (hist[2] * 903u), prev + 257u * xx[prev], wrecent * 31u + head,
                last_xml_tag * 257u + prev, last_xml_tag * 1151u + head, last_xml_tag * 65537u + hist[3],
                last_xml_tag * 65537u + (min(dist_xml, 63u) * 257u + prev),
                markup_state * 65537u + hist[2], (line * 1151u + (position & 31u)) * 257u + prev,
                (U(col_prev) * 257u + U(col_prev_next)) * 257u + prev,
                // 56..63: 4 Graph-Community + 4 Per-Article local ContextMaps (gmode & 4)
                cur_top_cat * 257u + prev,
                cur_top_cat * 65537u + hist[2],
                cur_top_cat * 1151u + head,
                cur_graph_sig * 257u + prev,
                cur_art_key * 257u + prev,
                cur_art_key * 65537u + hist[2],
                cur_art_key * 1151u + head,
                cur_art_key * 1151u + (head * 1151u + w1)
            };

            U icm_keys[nicm] = {
                scramble(hist[2]), scramble(hist[3]), scramble(hist[4]), scramble(hist[5]),
                scramble(w1 * 257u + prev), scramble(w1 * 1151u + w2),
                scramble(last_xml_tag * 65537u + hist[2]), scramble((classes & 0xffffu) * 257u + prev)
            };

            U hash[max_ctx_map];
            B *cells[max_ctx_map];
            U prefix = 1, sub = 1;
            int known = 0;
            int query_ctx_map = g4_active ? max_ctx_map : base_ctx_map;
            for (int j = 0; j < query_ctx_map; j++) {
                hash[j] = scramble(keys[j] + j * 0x9e3779b9u);
                __builtin_prefetch(&stats[hash[j] & mask], 1);
            }
            U ppm_tier = U(min(7, ppm.top_depth >> 1));
            int title_alive = title_mlen;
            int piped_alive = piped_mlen;
            U g_act_state = ((piped_alive > 0) ? 8u : 0u) | ((title_alive > 0) ? 4u : 0u) |
                            ((g_out_len >= 2) ? 2u : 0u) | ((g_in_len >= 2) ? 1u : 0u);

            for (int q = 7; q >= 0; q--) {
                if (q == 7 || q == 3) {
                    if (q == 3) {
                        for (int j = 0; j < query_ctx_map; j++) {
                            hash[j] = scramble(hash[j] + prefix * 641);
                            __builtin_prefetch(&stats[hash[j] & mask], 1);
                        }
                    }
                    for (int j = 0; j < query_ctx_map; j++) cells[j] = stats[hash[j] & mask].find(hash[j]);
                    sub = 1;
                }
                F features[max_width];
                B state[max_sm];
                for (int j = 0; j < base_ctx_map; j++) {
                    state[j] = cells[j][sub - 1];
                    features[j] = stretch(sm_p[j][state[j]]);
                }
                for (int k = 0; k < nicm; k++) {
                    state[base_ctx_map + k] = icms[k].predict(icm_keys[k], prefix);
                    features[base_ctx_map + k] = stretch(sm_p[base_ctx_map + k][state[base_ctx_map + k]]);
                }
                if (q == 7) {
                    known = 0;
                    static constexpr int ord_idx[8] = {1, 2, 3, 4, 5, 7, 10, 12};
                    for (int j = 0; j < 8; j++) if (state[ord_idx[j]]) known = j + 1;
                }

                // PPM features (64..75)
                F pe0 = ppm.tree_excl[prefix * 2], pe1 = ppm.tree_excl[prefix * 2 + 1];
                F pe_sum = pe0 + pe1;
                F logit_e = pe_sum > 1e-12f ? stretch(pe1 / pe_sum) : 0.f;
                F pi0 = ppm.tree_interp[prefix * 2], pi1 = ppm.tree_interp[prefix * 2 + 1];
                F pi_sum = pi0 + pi1;
                F logit_i = pi_sum > 1e-12f ? stretch(pi1 / pi_sum) : 0.f;
                F logit_h = 0.f;
                if (ppm.has_high) {
                    F ph0 = ppm.tree_high[prefix * 2], ph1 = ppm.tree_high[prefix * 2 + 1];
                    if (ph0 + ph1 > 1e-9f) logit_h = stretch(ph1 / (ph0 + ph1));
                }
                F logit_vh = 0.f;
                if (ppm.has_vhigh) {
                    F pv0 = ppm.tree_vhigh[prefix * 2], pv1 = ppm.tree_vhigh[prefix * 2 + 1];
                    if (pv0 + pv1 > 1e-9f) logit_vh = stretch(pv1 / (pv0 + pv1));
                }
                F logit_top = ppm.top_bit_logit(q, prefix, stretch_tab);
                F pe_clamped = pe_sum + 1e-7f; uint32_t pe_bits; memcpy(&pe_bits, &pe_clamped, 4);
                F pe_log2 = F(int((pe_bits >> 23) & 0xFF) - 127) + F(pe_bits & 0x7FFFFFu) * (1.f / 8388608.f);

                features[64] = logit_e; features[65] = logit_i; features[66] = logit_h; features[67] = logit_vh;
                features[68] = logit_top; features[69] = logit_e - logit_i;
                features[70] = (ppm.top_depth >= 5) ? logit_e * 0.5f : 0.f;
                features[71] = (ppm.top_depth >= 9) ? logit_e * 0.5f : 0.f;
                features[72] = (ppm.top_depth >= 12) ? logit_e * 0.5f : 0.f;
                features[73] = logit_e * ppm.top_stay * 0.5f;
                features[74] = (fabsf(logit_e) > 2.5f) ? logit_e * 0.5f : 0.f;
                features[75] = clamp(pe_log2 * 0.25f, -3.f, 0.f);

                // Dual-pointer LZ match features (76..87)
                int exp_bit1 = (target1 >> q) & 1, exp_bit2 = (target2 >> q) & 1;
                F sign1 = match1 ? (exp_bit1 ? 1.f : -1.f) : 0.f;
                F sign2 = match2 ? (exp_bit2 ? 1.f : -1.f) : 0.f;
                U m1_idx = 0, m2_idx = 0; F match1_logit = 0.f, match2_logit = 0.f;
                if (match1) {
                    U lb1 = min(31u, U(lens[match1] * 2.5f));
                    m1_idx = (lb1 << 4) | (U(q) << 1) | U(exp_bit1);
                    match1_logit = stretch(match1_sm_p[m1_idx]);
                }
                if (match2) {
                    U lb2 = min(31u, U(lens[match2] * 2.5f));
                    m2_idx = (lb2 << 4) | (U(q) << 1) | U(exp_bit2);
                    match2_logit = stretch(match2_sm_p[m2_idx]);
                }
                features[76] = 1.f; features[77] = sign1 * lens[match1]; features[78] = match1_logit;
                features[79] = match2_logit; features[80] = sign2 * lens[match2];
                features[81] = match1 >= 6 ? sign1 * 1.5f : 0.f;
                features[82] = match1 >= 12 ? sign1 * 2.0f : 0.f;
                features[83] = match1 >= 24 ? sign1 * 2.5f : 0.f;
                features[84] = (match1 && match2 && sign1 == sign2) ? sign1 * 1.5f : 0.f;
                features[85] = (match1 && match2 && sign1 != sign2) ? sign1 * 1.0f : 0.f;
                features[86] = match1 ? sign1 * (dist1 < 4096u ? 2.0f : dist1 < 65536u ? 0.8f : -0.3f) : 0.f;
                features[87] = (match1 && (sign1 * logit_e > 0.f)) ? sign1 * 1.5f : 0.f;

                static constexpr int rel_ord[8] = {1, 2, 3, 4, 5, 6, 7, 8};
                for (int j = 0; j < 8; j++) features[88 + j] = reliable[state[rel_ord[j]]];
                for (int j = 0; j < 4; j++) features[96 + j] = reliable[state[22 + j]];

                F bh_sum = 0.f; int bh_act = 0;
                for (int i = 0; i < base_nbh; i++) {
                    F lv = bh_e[i]->bit_logit(q, prefix, stretch_tab);
                    features[100 + i] = lv;
                    if (lv != 0.f) { bh_sum += lv; ++bh_act; }
                }
                features[108] = bh_act ? (bh_sum / F(bh_act)) : 0.f;
                features[109] = match1 ? ((logit_e - match1_logit) * 0.25f) : 0.f;
                features[110] = match2 >= 8 ? sign2 * 1.5f : 0.f;
                features[111] = (ppm.top_depth >= 3 && !match1) ? logit_e * 0.5f : 0.f;

                // Graph-Conditioned Features (112..131)
                F g_out_logit = 0.f, g_in_logit = 0.f, title_logit = 0.f, piped_logit = 0.f;
                U t_sm_idx = 0, p_sm_idx = 0;
                int title_exp_bit = 0, piped_exp_bit = 0;
                if (use_graph) {
                    if (g4_active) {
                        for (int j = 0; j < extra_g4_map; ++j) {
                            int m_idx = base_ctx_map + j;
                            int sm_i = base_ctx_map + nicm + j; // 64..71
                            state[sm_i] = cells[m_idx][sub - 1];
                            features[112 + j] = stretch(sm_p[sm_i][state[sm_i]]);
                        }
                        features[120] = bh_e[8]->bit_logit(q, prefix, stretch_tab);
                        features[121] = bh_e[9]->bit_logit(q, prefix, stretch_tab);
                    } else {
                        for (int j = 0; j < extra_g4_map + 2; ++j) features[112 + j] = 0.f;
                    }
                    if (g_out_slot) g_out_logit = ArtTrie::slot_bit_logit(g_out_slot, q, prefix, stretch_tab);
                    if (g_in_slot)  g_in_logit  = ArtTrie::slot_bit_logit(g_in_slot, q, prefix, stretch_tab);

                    F title_sign = 0.f;
                    if (title_alive > 0) {
                        title_exp_bit = (title_pred >> q) & 1;
                        title_sign = title_exp_bit ? 1.f : -1.f;
                        t_sm_idx = (min(15u, U(title_alive)) << 4) | (U(q) << 1) | U(title_exp_bit);
                        title_logit = stretch(title_sm_p[t_sm_idx]);
                    }
                    F piped_sign = 0.f;
                    if (piped_alive > 0) {
                        piped_exp_bit = (piped_pred >> q) & 1;
                        piped_sign = piped_exp_bit ? 1.f : -1.f;
                        p_sm_idx = (min(15u, U(piped_alive)) << 4) | (U(q) << 1) | U(piped_exp_bit);
                        piped_logit = stretch(piped_sm_p[p_sm_idx]);
                    }
                    F piped_end_feat = 0.f;
                    if (piped_end_cue) {
                        U mask_hi = prefix & ((1u << (7 - q)) - 1u);
                        if (U(0x0B >> (q + 1)) == mask_hi) piped_end_feat = ((0x0B >> q) & 1) ? 2.0f : -2.0f;
                    }
                    F rem_feat = 0.f;
                    if (prose_art_active && (gmode & 1)) {
                        rem_feat = (consumer.l_unused_rem > 0 ? 1.0f : -1.0f) +
                                   (consumer.c_unused_rem > 0 ? 0.5f : 0.0f);
                    }

                    features[122] = g_out_logit;
                    features[123] = (g_out_len >= 3) ? g_out_logit : 0.f;
                    features[124] = g_in_logit;
                    features[125] = (g_in_len >= 3) ? g_in_logit : 0.f;
                    features[126] = title_logit;
                    features[127] = title_alive > 0 ? title_sign * lens[title_alive + 1] : 0.f;
                    features[128] = piped_logit;
                    features[129] = piped_alive > 0 ? piped_sign * lens[piped_alive + 1] : 0.f;
                    features[130] = piped_end_feat;
                    features[131] = rem_feat;
                }

                F calibrated = 0.f;
                int bin = 0;
                if (net) {
                    F z, bounded;
                    net->bit_features(prefix, z, bounded);
                    bin = clamp(32 + int(z * 4.f), 0, 64);
                    calibrated = calibration[q][bin];
                    features[132] = calibrated;
                    features[133] = z * 0.5f;
                    features[134] = bounded * 2.f;
                    features[135] = calibrated * (1.f - net->cur_entropy);
                }
                U context = known * 16 + q + (match1 ? 8 : 0);
                U type = (mode & 1) ? (left ? left + 10 : cl(prev)) : cl(prev);
                U deep = (classes & 0xff) * 8 + q;
                U m_tier = match1 == 0 ? 0u : match1 < 7 ? 1u : match1 < 14 ? 2u : 3u;
                Model *banks[max_banks];
                banks[0]  = &bank[prefix];
                banks[1]  = &bank[256 + context];
                banks[2]  = &bank[512 + prev];
                banks[3]  = &bank[768 + (classes & 255)];
                banks[4]  = &bank[1024 + deep];
                banks[5]  = &bank[3072 + known * 64 + (prefix & 63)];
                banks[6]  = &bank[3712 + type * 32 + (state[3] ? 16 : 0) + q + (match1 ? 8 : 0)];
                banks[7]  = &bank[4300 + ((mode & 8) ? (positionWord & 15) * 256 + prev : (classes & 4095))];
                banks[8]  = &bank[10240 + ((last_xml_tag & 255u) << 3) + U(q)];
                banks[9]  = &bank[12288 + ((markup_state & 31u) << 6) + (prefix & 63u)];
                banks[10] = &bank[14336 + ppm_tier * 256 + prefix];
                banks[11] = &bank[16384 + m_tier * 256 + prefix];
                int nb_cur = base_banks;
                if (use_graph && (gmode & 4)) {
                    banks[nb_cur++] = &bank[18432 + (cur_comm_id << 5) + (prefix & 31u)];
                    if (prose_art_active) banks[nb_cur++] = &art_bank[prefix & 255u];
                }
                if (use_graph && (gmode & 10)) {
                    banks[nb_cur++] = &bank[20480 + (g_act_state << 5) + (prefix & 31u)];
                }

                auto sig = [&](F z) { return sigmoid[clamp(4096 + int(z * 320.f), 0, 8192)]; };

                F norm2 = 0.f;
                for (int j = 0; j < active_width; j += 4) {
                    norm2 += features[j] * features[j] + features[j + 1] * features[j + 1] +
                             features[j + 2] * features[j + 2] + features[j + 3] * features[j + 3];
                }

                F z_bank[max_banks] = {};
                F score_l1 = 0.f;
                for (int h = 0; h < nb_cur; h++) {
                    const F *w = banks[h]->w;
                    F s0 = 0, s1 = 0, s2 = 0, s3 = 0;
                    for (int j = 0; j < active_width; j += 4) {
                        s0 += features[j] * w[j]; s1 += features[j + 1] * w[j + 1];
                        s2 += features[j + 2] * w[j + 2]; s3 += features[j + 3] * w[j + 3];
                    }
                    z_bank[h] = (s0 + s1) + (s2 + s3);
                    score_l1 += z_bank[h];
                }

                F z_mean = score_l1 * (1.f / F(nb_cur));
                F z_var = 0.f;
                for (int h = 0; h < nb_cur; h++) { F d = z_bank[h] - z_mean; z_var += d * d; }
                F z_std = sqrtf(z_var * (1.f / F(nb_cur)) + 1e-6f);
                F l2f[max_l2_width] = {
                    z_bank[0], z_bank[1], z_bank[2], z_bank[3],
                    z_bank[4], z_bank[5], z_bank[6], z_bank[7],
                    z_bank[8], z_bank[9], z_bank[10], z_bank[11],
                    score_l1 * fabsf(score_l1) * 0.05f,
                    score_l1 / (1.f + z_std), z_std, fabsf(score_l1),
                    match1_logit * 0.25f, logit_e * 0.25f, (logit_e - score_l1) * 0.15f, 1.f,
                    z_bank[12], z_bank[13], z_bank[14],
                    (piped_alive > 0 ? piped_logit : (title_alive > 0 ? title_logit : g_out_logit)) * 0.25f,
                    calibrated * 0.25f, (calibrated - score_l1) * 0.15f,
                    clamp(calibrated * logit_e * 0.05f, -3.f, 3.f),
                    fabsf(calibrated - logit_e) * 0.25f
                };
                L2Model *l2b[2] = {&l2_bank[context & 255u], &l2_bank[256u + (prefix & 255u)]};
                F l2_res = 0.f;
                for (int j = 0; j < active_l2; j++) l2_res += l2f[j] * (l2b[0]->w[j] + l2b[1]->w[j]);
                F score = score_l1 + l2_res;

                F base = sig(score), p = base;
                if (mode & 2) {
                    U m_bucket = match1 ? min(7u, 1u + (U(lens[match1]) >> 1)) : 0u;
                    U ctx1a = ((U(known) & 7u) << 8) | (prefix & 255u);
                    U ctx1b = (m_bucket << 8) | (prefix & 255u);
                    U ctx1c = ((ppm_tier & 7u) << 8) | (prefix & 255u);
                    F p1a = apm1a.predict(score, ctx1a), p1b = apm1b.predict(score, ctx1b), p1c = apm1c.predict(score, ctx1c);
                    F z1 = 0.45f * score + 0.19f * stretch(p1a) + 0.18f * stretch(p1b) + 0.18f * stretch(p1c);

                    U ctx2a = ((classes & 0xffu) << 4) | (match1 ? 8u : 0u) | U(q);
                    U ctx2b = (U(prev) << 8) | (prefix & 255u);
                    F p2a = apm2a.predict(z1, ctx2a), p2b = apm2b.predict(z1, ctx2b);
                    F z2 = 0.55f * z1 + 0.20f * stretch(p2a) + 0.25f * stretch(p2b);

                    U ctx3a = ((last_xml_tag & 255u) << 8) | (prefix & 255u);
                    U ctx3b = ((U(prev2) & 15u) << 12) | ((U(prev) & 15u) << 8) | (prefix & 255u);
                    F p3a = apm3a.predict(z2, ctx3a), p3b = apm3b.predict(z2, ctx3b);
                    F z3 = 0.65f * z2 + 0.17f * stretch(p3a) + 0.18f * stretch(p3b);
                    p = sig(z3);
                }
                int y = c.bit((value >> q) & 1, clamp(U(p * 65536 + 0.5f), 1u, 65535u));
                if (mode & 2) {
                    apm1a.update(y); apm1b.update(y); apm1c.update(y);
                    apm2a.update(y); apm2b.update(y); apm3a.update(y); apm3b.update(y);
                }

                if (net) calibration[q][bin] += (F(y) - sig(calibrated)) * 0.015f;
                F diff_l2 = F(y) - base;
                for (int b = 0; b < 2; b++) {
                    L2Model *m2 = l2b[b];
                    if (m2->visits < 1000000u) m2->visits++;
                    F g2 = diff_l2 * (0.0004f / sqrtf(1.f + F(m2->visits) * 0.001f));
                    for (int j = 0; j < active_l2; j++) m2->w[j] += g2 * l2f[j];
                }

                F diff_l1 = F(y) - sig(score_l1);
                F base_lr = F(rate) * 0.000038f / (1.f + 0.0015f * norm2);
                for (int h = 0; h < nb_cur; h++) {
                    Model *mptr = banks[h];
                    if (mptr->visits < 1000000u) mptr->visits++;
                    F grad = diff_l1 * base_lr * (0.65f + 2.8f / sqrtf(1.f + F(mptr->visits) * 0.002f));
                    F *a = mptr->w;
                    for (int j = 0; j < active_width; j++) a[j] += grad * features[j];
                }

                if (match1) {
                    uint16_t &mc = match1_sm_cnt[m1_idx]; if (mc < 512) mc++;
                    match1_sm_p[m1_idx] += (F(y) - match1_sm_p[m1_idx]) / F(mc + 8);
                    if (y != exp_bit1) match1 = 0;
                }
                if (match2) {
                    uint16_t &mc = match2_sm_cnt[m2_idx]; if (mc < 512) mc++;
                    match2_sm_p[m2_idx] += (F(y) - match2_sm_p[m2_idx]) / F(mc + 8);
                    if (y != exp_bit2) match2 = 0;
                }
                if (!match1 && match2) {
                    match1 = match2; ptr1 = ptr2; target1 = target2; dist1 = t - ptr1; match2 = 0;
                }
                if (title_alive > 0) {
                    uint16_t &tc = title_sm_cnt[t_sm_idx]; if (tc < 512) tc++;
                    title_sm_p[t_sm_idx] += (F(y) - title_sm_p[t_sm_idx]) / F(tc + 8);
                    if (y != title_exp_bit) title_alive = 0;
                }
                if (piped_alive > 0) {
                    uint16_t &pc = piped_sm_cnt[p_sm_idx]; if (pc < 512) pc++;
                    piped_sm_p[p_sm_idx] += (F(y) - piped_sm_p[p_sm_idx]) / F(pc + 8);
                    if (y != piped_exp_bit) piped_alive = 0;
                }

                for (int j = 0; j < base_ctx_map; j++) {
                    B st = state[j]; cells[j][sub - 1] = step[y][st];
                    uint16_t &cnt = sm_cnt[j][st]; if (cnt < 512) cnt++;
                    sm_p[j][st] += (F(y) - sm_p[j][st]) / F(cnt + 4);
                }
                for (int k = 0; k < nicm; k++) {
                    icms[k].update_bit(y, step);
                    int idx = base_ctx_map + k; B st = state[idx];
                    uint16_t &cnt = sm_cnt[idx][st]; if (cnt < 512) cnt++;
                    sm_p[idx][st] += (F(y) - sm_p[idx][st]) / F(cnt + 4);
                }
                if (g4_active) {
                    for (int j = 0; j < extra_g4_map; ++j) {
                        int m_idx = base_ctx_map + j; int sm_i = base_ctx_map + nicm + j;
                        B st = state[sm_i]; cells[m_idx][sub - 1] = step[y][st];
                        uint16_t &cnt = sm_cnt[sm_i][st]; if (cnt < 512) cnt++;
                        sm_p[sm_i][st] += (F(y) - sm_p[sm_i][st]) / F(cnt + 4);
                    }
                }

                sub = sub * 2 + y;
                prefix = prefix * 2 + y;
            }
            B x = prefix & 255;
            if (c.decode) buf.push_back((char)x);
            for (int k = 0; k < nicm; k++) icms[k].update_byte(x);
            if (match1) { match1 = min(match1 + 1, 4095u); ptr1++; }
            if (match2) { match2 = min(match2 + 1, 4095u); ptr2++; }
            ring[t & ringmask] = x;
            if (net) net->update(x);
            ppm.update_byte(x, ring, t);
            for (int i = 0; i < active_nbh; i++) bh_e[i]->update(x);

            for (int j = 25; j >= 1; j--) hist[j] = hist[j - 1] * 313 + 1 + x;
            U type = cl(x);
            xx[prev] = xx[prev] * 256u + x;
            U ix = (prev2 * 313u + prev + 314u) & 65535;
            letters[ix] = letters[ix] * 256u + x;

            if ((mode & 1) && !left && x < 32 && x != '\n' && x != '\r' && x != '\t') {
                if (x == 0x00 || x == 0x01 || (x == 0x02 && !(gmode & 1))) {
                    in_xml_tag = 0; xml_tag_reading = 0; in_wikilink = 0; in_template = 0; opening = 0;
                    last_xml_tag = 0x100u + x; dist_xml = 0;
                } else if (x == 0x08 || x == 0x03 || x == 0x18 || x == 0x19 || (use_graph && (gmode & 1) && x == B_GPIPED)) {
                    if (in_wikilink < 3) in_wikilink++;
                    opening = '['; last_xml_tag = 0x100u + x; dist_xml = 0;
                } else if (x == 0x0B) {
                    if (in_wikilink > 0) in_wikilink--;
                    opening = 0; dist_xml = 0;
                } else if (x == 0x0C) {
                    if (in_template < 3) in_template++;
                    opening = '{'; last_xml_tag = 0x100u + x; dist_xml = 0;
                } else if (x == 0x0E) {
                    if (in_template > 0) in_template--;
                    opening = 0; dist_xml = 0;
                } else if (x == 0x06) {
                    in_xml_tag = 1; xml_tag_reading = 1; xml_tag_hash = 0; opening = '<'; dist_xml = 0;
                } else if (x == 0x07) {
                    in_xml_tag = 0; xml_tag_reading = 0; opening = 0;
                    if (xml_tag_hash) last_xml_tag = xml_tag_hash;
                    dist_xml = 0;
                } else if (x != 0x1B && x != 0x1C && x != 0x1F) {
                    last_xml_tag = 0x100u + x; dist_xml = 0;
                } else dist_xml++;
            } else if (x == '<') {
                in_xml_tag = 1; xml_tag_reading = 1; xml_tag_hash = 0; dist_xml = 0;
            } else if (x == '>') {
                in_xml_tag = 0; xml_tag_reading = 0;
                if (xml_tag_hash) last_xml_tag = xml_tag_hash;
                dist_xml = 0;
            } else if (x == '\n') {
                in_xml_tag = 0; xml_tag_reading = 0; dist_xml++;
            } else {
                dist_xml++;
                if (xml_tag_reading) {
                    if (x == ' ' || x == '\t' || x == '/') {
                        if (xml_tag_hash) last_xml_tag = xml_tag_hash;
                        if (x == ' ' || x == '\t') xml_tag_reading = 0;
                    } else xml_tag_hash = xml_tag_hash * 131u + (x | 32u);
                }
            }
            if (x == '[' && prev == '[') { if (in_wikilink < 3) in_wikilink++; }
            else if (x == ']' && prev == ']') { if (in_wikilink > 0) in_wikilink--; }
            if (x == '{' && prev == '{') { if (in_template < 3) in_template++; }
            else if (x == '}' && prev == '}') { if (in_template > 0) in_template--; }

            auto finish = [&]() {
                if (!word) return;
                lastword[(w1 ^ (w1 >> 16)) & 65535] = word;
                w4 = w3; w3 = w2; w2 = w1; w1 = word; word = 0; positionWord = 0;
                w2_cs = w1_cs; w1_cs = word_cs; word_cs = 0;
            };
            if ((mode & 1) && left) {
                word = word * 317u + x; word_cs = word_cs * 317u + x;
                positionWord++; type = 10 + left; --left;
                if (left == 0) finish();
            } else if ((mode & 1) && x >= 128) {
                finish();
                word = x + 1; word_cs = x + 1; positionWord = 1;
                left = x < 224 ? 0 : x == 254 ? 2 : 1;
                if (!left) { finish(); token = 0; }
                if (position < 4) line = line * 257 + x;
                type = x < 224 ? 5 : x == 254 ? 12 : 10;
            } else {
                if (type <= 3 || type == 5) {
                    word = word * 317 + (x | 32); word_cs = word_cs * 317 + x; positionWord++;
                } else finish();
                if (x == '[' || x == '(' || x == '{' || x == '<') opening = x;
                if (x == ']' || x == ')' || x == '}' || x == '>') opening = 0;
                if (x == ' ' || x == '\n') token = 0; else token = token * 257 + x;
                if (x == '\n') line = 0; else if (position < 4) line = line * 257 + x;
            }
            if (type != previousType) runs = runs * 16 + type;
            previousType = type; classes = classes * 16 + type;

            B old_prev = prev, old_prev2 = prev2;
            prev4 = prev3; prev3 = prev2; prev2 = prev; prev = x;
            style = (style * 2 + (x >= 128)) & 4095;
            if (x == '\n') { prev_line_start = cur_line_start; cur_line_start = t + 1; position = 0; }
            else position++;

            // PHASE_PROSE Graph Synchronization, Edge Consumption, Universal Piped Match & Virtual Context Injection
            if (phase == PHASE_PROSE && use_graph) {
                if (in_body_dict) {
                    if (body_dict_rem_lines < 0) {
                        body_dict_rem_lines = int(x);
                        if (body_dict_rem_lines == 0) { in_body_dict = false; enter_article(0); }
                    } else if (x == '\n') {
                        body_dict_map[body_dict_cur] = B(0x80 + body_dict.size());
                        body_dict.push_back(std::move(body_dict_cur));
                        body_dict_cur.clear();
                        if (--body_dict_rem_lines == 0) { in_body_dict = false; enter_article(0); }
                    } else {
                        body_dict_cur.push_back((char)x);
                    }
                } else {
                    art_bytes++;
                    if (in_esc) {
                        in_esc = false;
                        if (capturing_inline_tgt) append_expanded_byte(inline_tgt_buf, x, true);
                        else if (piped_active) append_expanded_byte(piped_disp, x, true);
                    } else if (x == B_ESC) {
                        in_esc = true;
                    } else if (x == 0x00) {
                        enter_article(cur_art + 1);
                    } else if ((gmode & 1) && (x == B_GLINK || x == B_GPIPED || x == B_GCAT)) {
                        capturing_inline_tgt = false;
                        const LinkEvent *ev_in = (!c.decode && enc_events) ? &(*enc_events)[ev_pos++] : nullptr;
                        LinkEvent ev = consumer.code_event(c, x, ev_in, w1, w2, old_prev, old_prev2);
                        if (c.decode && dec_events) dec_events->push_back(ev);

                        if (x == B_GLINK || x == B_GPIPED) {
                            U node_v = G->L_out[cur_art][ev.local_idx];
                            string tstr = G->node_str(node_v);
                            if (ev.flag && !tstr.empty() && is_alpha((B)tstr[0])) tstr[0] ^= 32;
                            if (x == B_GLINK) {
                                inject_virtual_words(tstr);
                                piped_active = false;
                            } else {
                                piped_active = true; piped_target = std::move(tstr); piped_disp.clear();
                            }
                        } else if (x == B_GCAT) {
                            U cid = G->C_out[cur_art][ev.local_idx];
                            inject_virtual_words(G->cats[cid]);
                            if (ev.flag) { piped_active = true; piped_target = cur_title; piped_disp.clear(); }
                            else piped_active = false;
                        }
                    } else if (gmode & 8) {
                        // Universal inline [[Target|Display]] capture + piped_disp tracking
                        if (x == 0x08 || x == 0x18) {
                            capturing_inline_tgt = true; inline_tgt_buf.clear();
                            piped_active = false; piped_disp.clear(); g_pending_cap = 0;
                        } else if (capturing_inline_tgt) {
                            if (x == '|') {
                                capturing_inline_tgt = false;
                                if (!inline_tgt_buf.empty()) {
                                    piped_active = true;
                                    piped_target = inline_tgt_buf;
                                    piped_disp.clear();
                                    g_pending_cap = 0;
                                }
                            } else if (x == 0x0B || x == '\n' || x == '[' || x == '#' || inline_tgt_buf.size() >= 120) {
                                capturing_inline_tgt = false; inline_tgt_buf.clear();
                            } else {
                                append_expanded_byte(inline_tgt_buf, x, false);
                            }
                        } else if (piped_active) {
                            if (x == 0x0B || x == '\n') {
                                piped_active = false; piped_disp.clear(); g_pending_cap = 0;
                            } else {
                                append_expanded_byte(piped_disp, x, false);
                            }
                        }
                    }
                }
            }
        }
    }
};

// ============================================================
// Stage 3: Body Encoder/Decoder (with Graph Link Replacement)
// ============================================================
static string encode_bodies_graph(const vector<Doc> &docs, const Shell0Graph &G,
                                  int gmode, vector<LinkEvent> &out_events) {
    bool graph_links = (gmode & 1) != 0;
    size_t tot_l = 0;
    for (int u = 0; u < G.N; ++u) tot_l += G.L_out[u].size();
    bool has_l_edges = graph_links;
    auto mrules = get_body_markup(has_l_edges);

    bool reserved_ctrl[256] = {};
    for (const auto &r : mrules) reserved_ctrl[r.code] = true;
    reserved_ctrl[0x00] = true;
    reserved_ctrl[B_CAP] = reserved_ctrl[B_ALLCAPS] = reserved_ctrl[B_NOSPACE] = true;
    if (graph_links) {
        reserved_ctrl[B_GCAT] = reserved_ctrl[B_GLINK] = reserved_ctrl[B_GPIPED] = true;
    }

    vector<size_t> by_first[256];
    for (size_t i = 0; i < mrules.size(); ++i) by_first[(B)mrules[i].text[0]].push_back(i);

    unordered_map<string_view, U> title_map, ext_map, cat_map;
    if (graph_links) {
        title_map.reserve(G.N * 2 + 1);
        for (int u = 0; u < G.N; ++u) if (!G.titles[u].empty()) title_map.emplace(G.titles[u], U(u));
        ext_map.reserve(G.M_link * 2 + 1);
        for (int i = 0; i < G.M_link; ++i) ext_map.emplace(G.ext_links[i], U(G.N + i));
        cat_map.reserve(G.M_cat * 2 + 1);
        for (int i = 0; i < G.M_cat; ++i) cat_map.emplace(G.cats[i], U(i));
    }

    auto resolve_link = [&](string_view tgt, U &node_id, B &case_flip) -> bool {
        case_flip = 0;
        auto it = title_map.find(tgt);
        if (it != title_map.end()) { node_id = it->second; return true; }
        if (!tgt.empty() && is_alpha((B)tgt[0])) {
            string flipped(tgt); flipped[0] ^= 32;
            it = title_map.find(flipped);
            if (it != title_map.end()) { node_id = it->second; case_flip = 1; return true; }
        }
        auto eit = ext_map.find(tgt);
        if (eit != ext_map.end()) { node_id = eit->second; return true; }
        if (!tgt.empty() && is_alpha((B)tgt[0])) {
            string flipped(tgt); flipped[0] ^= 32;
            eit = ext_map.find(flipped);
            if (eit != ext_map.end()) { node_id = eit->second; case_flip = 1; return true; }
        }
        return false;
    };

    unordered_map<string, pair<int64_t, int64_t>> stats;
    stats.reserve(1 << 16);

    for (int u = 0; u < G.N; ++u) {
        string_view in = docs[G.ids[u]].body;
        const auto &Lu = G.L_out[u];
        const auto &Cu = G.C_out[u];
        size_t n = in.size();
        for (size_t i = 0; i < n; ) {
            B c0 = (B)in[i];
            if (graph_links && c0 == '[' && i + 1 < n && in[i + 1] == '[') {
                ParsedLink pl;
                if (parse_wiki_link(in, i, pl)) {
                    if (pl.is_cat) {
                        auto it = cat_map.find(pl.target);
                        if (it != cat_map.end() && binary_search(Cu.begin(), Cu.end(), it->second)) {
                            i = pl.end_pos; continue;
                        }
                    } else {
                        U nid = 0; B cf = 0;
                        if (resolve_link(pl.target, nid, cf) && binary_search(Lu.begin(), Lu.end(), nid)) {
                            i = pl.end_pos; continue;
                        }
                    }
                }
            }
            bool m_hit = false;
            for (size_t idx : by_first[c0]) {
                const auto &sv = mrules[idx].text;
                if (i + sv.size() <= n && memcmp(in.data() + i, sv.data(), sv.size()) == 0) {
                    i += sv.size(); m_hit = true; break;
                }
            }
            if (m_hit) continue;
            if (!is_alpha(c0)) { ++i; continue; }
            size_t j = i;
            bool all_lower = true, all_upper = true, title = is_upper(c0);
            while (j < n && is_alpha((B)in[j])) {
                B c = (B)in[j];
                if (!is_lower(c)) all_lower = false;
                if (!is_upper(c)) all_upper = false;
                if (j > i && !is_lower(c)) title = false;
                ++j;
            }
            size_t len = j - i;
            bool has_sp = (j < n && in[j] == ' ');
            bool ok_case = all_lower || title || (all_upper && len >= 2);
            if (ok_case && len >= 1 && len <= 32) {
                int code_cost = 1 + (!all_lower ? 1 : 0) + (!has_sp ? 1 : 0);
                int raw_len = (int)len + (has_sp ? 1 : 0);
                int gain = raw_len - code_cost;
                if (gain > 0) {
                    string w(len, '\0');
                    for (size_t k = 0; k < len; ++k) w[k] = (char)((B)in[i + k] | 32);
                    auto &st = stats[w]; st.first += gain; st.second += 1;
                }
            }
            i = j;
        }
    }

    struct Item { int64_t gain, count; string w; };
    vector<Item> items; items.reserve(stats.size());
    for (auto &kv : stats) if (kv.second.first >= 40) items.push_back({kv.second.first, kv.second.second, kv.first});
    sort(items.begin(), items.end(), [](const Item &a, const Item &b) {
        return (a.gain != b.gain) ? (a.gain > b.gain) : (a.w < b.w);
    });
    int nw = min((int)items.size(), MAX_1B);
    items.resize(nw);
    sort(items.begin(), items.end(), [](const Item &a, const Item &b) {
        return (a.count != b.count) ? (a.count > b.count) : (a.w < b.w);
    });

    vector<string> dict; dict.reserve(nw);
    for (int i = 0; i < nw; ++i) dict.push_back(std::move(items[i].w));
    unordered_map<string_view, int> w2id;
    w2id.reserve(dict.size() * 2 + 1);
    for (int i = 0; i < (int)dict.size(); ++i) w2id[dict[i]] = i;

    string out; out.reserve(4 << 20);
    out.push_back((char)dict.size());
    for (const auto &w : dict) { out.append(w); out.push_back('\n'); }

    out_events.clear();
    string tmp;
    for (int u = 0; u < G.N; ++u) {
        string_view in = docs[G.ids[u]].body;
        const auto &Lu = G.L_out[u];
        const auto &Cu = G.C_out[u];
        vector<B> l_seen(Lu.size(), 0), c_seen(Cu.size(), 0);
        size_t n = in.size();

        for (size_t i = 0; i < n; ) {
            B c0 = (B)in[i];
            if (graph_links && c0 == '[' && i + 1 < n && in[i + 1] == '[') {
                ParsedLink pl;
                if (parse_wiki_link(in, i, pl)) {
                    if (pl.is_cat) {
                        auto it = cat_map.find(pl.target);
                        if (it != cat_map.end()) {
                            auto lit = lower_bound(Cu.begin(), Cu.end(), it->second);
                            if (lit != Cu.end() && *lit == it->second) {
                                int lidx = int(lit - Cu.begin());
                                c_seen[lidx] = 1;
                                out.push_back((char)B_GCAT);
                                out_events.push_back({B_GCAT, lidx, B(pl.is_piped ? 1 : 0)});
                                i = pl.end_pos; continue;
                            }
                        }
                    } else {
                        U nid = 0; B cf = 0;
                        if (resolve_link(pl.target, nid, cf)) {
                            auto lit = lower_bound(Lu.begin(), Lu.end(), nid);
                            if (lit != Lu.end() && *lit == nid) {
                                int lidx = int(lit - Lu.begin());
                                l_seen[lidx] = 1;
                                B kind = pl.is_piped ? B_GPIPED : B_GLINK;
                                out.push_back((char)kind);
                                out_events.push_back({kind, lidx, cf});
                                i = pl.end_pos; continue;
                            }
                        }
                    }
                }
            }
            bool m_hit = false;
            for (size_t idx : by_first[c0]) {
                const auto &sv = mrules[idx].text;
                if (i + sv.size() <= n && memcmp(in.data() + i, sv.data(), sv.size()) == 0) {
                    out.push_back((char)mrules[idx].code); i += sv.size(); m_hit = true; break;
                }
            }
            if (m_hit) continue;
            if (is_alpha(c0) && !dict.empty()) {
                size_t j = i;
                bool all_lower = true, all_upper = true, title = is_upper(c0);
                while (j < n && is_alpha((B)in[j])) {
                    B c = (B)in[j];
                    if (!is_lower(c)) all_lower = false;
                    if (!is_upper(c)) all_upper = false;
                    if (j > i && !is_lower(c)) title = false;
                    ++j;
                }
                size_t len = j - i;
                bool has_sp = (j < n && in[j] == ' ');
                bool ok_case = all_lower || title || (all_upper && len >= 2);
                if (ok_case && len >= 1 && len <= 32) {
                    int code_cost = 1 + (!all_lower ? 1 : 0) + (!has_sp ? 1 : 0);
                    int raw_len = (int)len + (has_sp ? 1 : 0);
                    if (code_cost <= raw_len) {
                        tmp.resize(len);
                        for (size_t k = 0; k < len; ++k) tmp[k] = (char)((B)in[i + k] | 32);
                        auto it = w2id.find(tmp);
                        if (it != w2id.end()) {
                            if (!all_lower) out.push_back((char)(title ? B_CAP : B_ALLCAPS));
                            out.push_back((char)(0x80 + it->second));
                            if (has_sp) i = j + 1;
                            else { out.push_back((char)B_NOSPACE); i = j; }
                            continue;
                        }
                    }
                }
                out.append(in.data() + i, len); i = j; continue;
            }
            if (c0 >= 0x80 || reserved_ctrl[c0]) { out.push_back((char)B_ESC); out.push_back((char)c0); }
            else out.push_back((char)c0);
            ++i;
        }
        if (graph_links) {
            for (B s : l_seen) check(s == 1, "invariant broken: unused L_out edge");
            for (B s : c_seen) check(s == 1, "invariant broken: unused C_out edge");
        }
        out.push_back('\0');
    }
    return out;
}

static vector<string> decode_bodies_graph(string_view in, const Shell0Graph &G,
                                          int gmode, const vector<LinkEvent> &events) {
    bool graph_links = (gmode & 1) != 0;
    size_t tot_l = 0;
    for (int u = 0; u < G.N; ++u) tot_l += G.L_out[u].size();
    bool has_l_edges = graph_links;
    check(!in.empty(), "trunc body");
    int nw = (B)in[0]; in.remove_prefix(1);
    string_view map_code[256];
    for (const auto &r : get_body_markup(has_l_edges)) map_code[r.code] = r.text;

    vector<string> dict; dict.reserve(nw);
    for (int i = 0; i < nw; ++i) {
        size_t nl = in.find('\n'); check(nl != string_view::npos, "bad b dict");
        dict.emplace_back(in.data(), nl); in.remove_prefix(nl + 1);
    }

    vector<string> bodies(G.N);
    size_t i = 0, n = in.size(), ev_pos = 0;
    for (int u = 0; u < G.N; ++u) {
        string out; int pending_cap = 0;
        while (i < n) {
            B c = (B)in[i++];
            if (c == 0x00) break;
            if (c == B_ESC) { check(i < n, "trunc b esc"); out.push_back(in[i++]); }
            else if (graph_links && (c == B_GLINK || c == B_GPIPED || c == B_GCAT)) {
                check(ev_pos < events.size(), "trunc link events");
                const auto &ev = events[ev_pos++];
                if (c == B_GCAT) {
                    out.append("[[Category:");
                    out.append(G.cats[G.C_out[u][ev.local_idx]]);
                    if (ev.flag) out.push_back('|'); else out.append("]]");
                } else {
                    string ts = G.node_str(G.L_out[u][ev.local_idx]);
                    if (ev.flag && !ts.empty() && is_alpha((B)ts[0])) ts[0] ^= 32;
                    out.append("[["); out.append(ts);
                    if (c == B_GPIPED) out.push_back('|'); else out.append("]]");
                }
            } else if (c == B_CAP) pending_cap = 1;
            else if (c == B_ALLCAPS) pending_cap = 2;
            else if (c == B_NOSPACE) { if (!out.empty() && out.back() == ' ') out.pop_back(); }
            else if (c >= 0x80) {
                int idx = c - 0x80; check(idx < (int)dict.size(), "bad dict idx");
                const string &w = dict[idx]; size_t start = out.size(); out.append(w);
                if (pending_cap == 1 && !w.empty()) out[start] = (char)((B)out[start] & ~32);
                else if (pending_cap == 2) for (size_t k = start; k < out.size(); ++k) out[k] = (char)((B)out[k] & ~32);
                pending_cap = 0; out.push_back(' ');
            } else if (!map_code[c].empty()) out.append(map_code[c]);
            else out.push_back((char)c);
        }
        bodies[G.ids[u]] = std::move(out);
    }
    return bodies;
}

// ============================================================
// Exact best_prep encode/decode for gmode == 0 Control Baseline
// ============================================================
static string best_prep_encode_bodies(string_view in) {
    auto mrules = get_body_markup(false);
    bool reserved_ctrl[256] = {};
    for (const auto &r : mrules) reserved_ctrl[r.code] = true;
    reserved_ctrl[B_CAP] = reserved_ctrl[B_ALLCAPS] = reserved_ctrl[B_NOSPACE] = true;
    vector<size_t> by_first[256];
    for (size_t i = 0; i < mrules.size(); ++i) by_first[(B)mrules[i].text[0]].push_back(i);

    unordered_map<string, pair<int64_t, int64_t>> stats; stats.reserve(1 << 16);
    size_t n = in.size();
    for (size_t i = 0; i < n; ) {
        B c0 = (B)in[i]; bool m_hit = false;
        for (size_t idx : by_first[c0]) {
            const auto &sv = mrules[idx].text;
            if (i + sv.size() <= n && memcmp(in.data() + i, sv.data(), sv.size()) == 0) { i += sv.size(); m_hit = true; break; }
        }
        if (m_hit) continue;
        if (!is_alpha(c0)) { ++i; continue; }
        size_t j = i; bool all_lower = true, all_upper = true, title = is_upper(c0);
        while (j < n && is_alpha((B)in[j])) {
            B c = (B)in[j];
            if (!is_lower(c)) all_lower = false;
            if (!is_upper(c)) all_upper = false;
            if (j > i && !is_lower(c)) title = false;
            ++j;
        }
        size_t len = j - i; bool has_sp = (j < n && in[j] == ' ');
        if ((all_lower || title || (all_upper && len >= 2)) && len >= 1 && len <= 32) {
            int gain = ((int)len + (has_sp ? 1 : 0)) - (1 + (!all_lower ? 1 : 0) + (!has_sp ? 1 : 0));
            if (gain > 0) {
                string w(len, '\0');
                for (size_t k = 0; k < len; ++k) w[k] = (char)((B)in[i + k] | 32);
                auto &st = stats[w]; st.first += gain; st.second += 1;
            }
        }
        i = j;
    }
    struct Item { int64_t gain, count; string w; };
    vector<Item> items;
    for (auto &kv : stats) if (kv.second.first >= 40) items.push_back({kv.second.first, kv.second.second, kv.first});
    sort(items.begin(), items.end(), [](const Item &a, const Item &b) { return a.gain != b.gain ? a.gain > b.gain : a.w < b.w; });
    int nw = min((int)items.size(), MAX_1B); items.resize(nw);
    sort(items.begin(), items.end(), [](const Item &a, const Item &b) { return a.count != b.count ? a.count > b.count : a.w < b.w; });
    vector<string> dict; for (int i = 0; i < nw; ++i) dict.push_back(std::move(items[i].w));
    unordered_map<string_view, int> w2id; for (int i = 0; i < nw; ++i) w2id[dict[i]] = i;

    string out; out.reserve(in.size()); out.push_back((char)dict.size());
    for (const auto &w : dict) { out.append(w); out.push_back('\n'); }
    string tmp;
    for (size_t i = 0; i < n; ) {
        B c0 = (B)in[i]; bool m_hit = false;
        for (size_t idx : by_first[c0]) {
            const auto &sv = mrules[idx].text;
            if (i + sv.size() <= n && memcmp(in.data() + i, sv.data(), sv.size()) == 0) { out.push_back((char)mrules[idx].code); i += sv.size(); m_hit = true; break; }
        }
        if (m_hit) continue;
        if (is_alpha(c0) && !dict.empty()) {
            size_t j = i; bool all_lower = true, all_upper = true, title = is_upper(c0);
            while (j < n && is_alpha((B)in[j])) {
                B c = (B)in[j];
                if (!is_lower(c)) all_lower = false;
                if (!is_upper(c)) all_upper = false;
                if (j > i && !is_lower(c)) title = false;
                ++j;
            }
            size_t len = j - i; bool has_sp = (j < n && in[j] == ' ');
            if ((all_lower || title || (all_upper && len >= 2)) && len >= 1 && len <= 32) {
                int code_cost = 1 + (!all_lower ? 1 : 0) + (!has_sp ? 1 : 0);
                int raw_len = (int)len + (has_sp ? 1 : 0);
                if (code_cost <= raw_len) {
                    tmp.resize(len);
                    for (size_t k = 0; k < len; ++k) tmp[k] = (char)((B)in[i + k] | 32);
                    auto it = w2id.find(tmp);
                    if (it != w2id.end()) {
                        if (!all_lower) out.push_back((char)(title ? B_CAP : B_ALLCAPS));
                        out.push_back((char)(0x80 + it->second));
                        if (has_sp) i = j + 1; else { out.push_back((char)B_NOSPACE); i = j; }
                        continue;
                    }
                }
            }
            out.append(in.data() + i, len); i = j; continue;
        }
        if (c0 >= 0x80 || reserved_ctrl[c0]) { out.push_back((char)B_ESC); out.push_back((char)c0); }
        else out.push_back((char)c0);
        ++i;
    }
    return out;
}

static string best_prep_decode_bodies(string_view in) {
    check(!in.empty(), "trunc bp body");
    int nw = (B)in[0]; in.remove_prefix(1);
    string_view map_code[256];
    for (const auto &r : get_body_markup(false)) map_code[r.code] = r.text;
    vector<string> dict;
    for (int i = 0; i < nw; ++i) {
        size_t nl = in.find('\n'); check(nl != string_view::npos, "bad bp dict");
        dict.emplace_back(in.data(), nl); in.remove_prefix(nl + 1);
    }
    string out; out.reserve(in.size() * 2);
    size_t i = 0, n = in.size(); int pending_cap = 0;
    while (i < n) {
        B c = (B)in[i++];
        if (c == B_ESC) { check(i < n, "trunc bp esc"); out.push_back(in[i++]); }
        else if (c == B_CAP) pending_cap = 1;
        else if (c == B_ALLCAPS) pending_cap = 2;
        else if (c == B_NOSPACE) { if (!out.empty() && out.back() == ' ') out.pop_back(); }
        else if (c >= 0x80) {
            int idx = c - 0x80; check(idx < (int)dict.size(), "bad bp idx");
            const string &w = dict[idx]; size_t start = out.size(); out.append(w);
            if (pending_cap == 1 && !w.empty()) out[start] = (char)((B)out[start] & ~32);
            else if (pending_cap == 2) for (size_t k = start; k < out.size(); ++k) out[k] = (char)((B)out[k] & ~32);
            pending_cap = 0; out.push_back(' ');
        } else if (!map_code[c].empty()) out.append(map_code[c]);
        else out.push_back((char)c);
    }
    return out;
}

static string best_prep_encode_all(string_view in) {
    vector<Doc> docs;
    string_view marker = "<text xml:space=\"preserve\">", x = in;
    while (!x.empty()) {
        size_t end = x.find("  <page>\n", 1);
        string_view p = (end == string_view::npos) ? x : x.substr(0, end);
        size_t pos = p.find(marker);
        size_t cut = (pos == string_view::npos) ? p.size() : pos + marker.size();
        string_view h = p.substr(0, cut), b = p.substr(cut), title;
        size_t t1 = h.find("<title>");
        if (t1 != string_view::npos) {
            t1 += 7; size_t t2 = h.find("</title>", t1);
            if (t2 != string_view::npos) title = h.substr(t1, t2 - t1);
        }
        docs.push_back({h, title, false, b, {}, 1.0});
        x.remove_prefix(p.size());
    }
    int n = (int)docs.size();
    vector<int> ids = route_docs_exact_best_prep(docs, 0.75);
    string h_raw, b_raw;
    h_raw.reserve(in.size() / 4); b_raw.reserve(in.size());
    for (int i = 0; i < n; ++i) {
        auto h = docs[i].header;
        size_t t1 = h.find("<title>"), t2 = (t1 == string_view::npos) ? string_view::npos : h.find("</title>", t1);
        if (t1 != string_view::npos && t2 != string_view::npos) {
            h_raw.append(h.substr(0, t1 + 7)); h_raw.push_back('\x01'); h_raw.append(h.substr(t2)); h_raw.push_back('\0');
        } else { h_raw.append(h); h_raw.push_back('\0'); }
    }
    for (int id : ids) {
        auto h = docs[id].header;
        size_t t1 = h.find("<title>"), t2 = (t1 == string_view::npos) ? string_view::npos : h.find("</title>", t1);
        if (t1 != string_view::npos && t2 != string_view::npos) {
            b_raw.append(h.substr(t1 + 7, t2 - (t1 + 7))); b_raw.push_back('\x02');
        }
        b_raw.append(docs[id].body); b_raw.push_back('\0');
    }
    string h_enc = encode_headers(h_raw);
    string b_enc = best_prep_encode_bodies(b_raw);
    string out; out.reserve(h_enc.size() + b_enc.size() + n * 3 + 32);
    put_u32(out, U(n));
    int prev = 0;
    for (int id : ids) { int d = id - prev; prev = id; put_varint(out, (U(d) << 1) ^ U(-(d < 0))); }
    put_u32(out, U(h_enc.size()));
    out.append(h_enc); out.append(b_enc);
    return out;
}

static string best_prep_decode_all(string_view in) {
    uint32_t n = get_u32(in);
    vector<int> ids(n); int prev = 0;
    for (uint32_t i = 0; i < n; ++i) { uint32_t zz = get_varint(in); prev += (int)((zz >> 1) ^ -(int)(zz & 1)); ids[i] = prev; }
    uint32_t hlen = get_u32(in); check(in.size() >= hlen, "trunc bp hlen");
    string h_raw = decode_headers(in.substr(0, hlen));
    string b_raw = best_prep_decode_bodies(in.substr(hlen));
    string_view hv = h_raw, bv = b_raw;
    vector<string_view> headers(n), bodies(n);
    for (uint32_t i = 0; i < n; ++i) { size_t z = hv.find('\0'); check(z != string_view::npos, "bad bp h nul"); headers[i] = hv.substr(0, z); hv.remove_prefix(z + 1); }
    for (uint32_t i = 0; i < n; ++i) { size_t z = bv.find('\0'); check(z != string_view::npos, "bad bp b nul"); bodies[ids[i]] = bv.substr(0, z); bv.remove_prefix(z + 1); }
    string out; out.reserve(h_raw.size() + b_raw.size());
    for (uint32_t i = 0; i < n; ++i) {
        auto h = headers[i], b = bodies[i];
        size_t ph = h.find('\x01'), sep = b.find('\x02');
        if (ph != string_view::npos && sep != string_view::npos) {
            out.append(h.substr(0, ph)); out.append(b.substr(0, sep)); out.append(h.substr(ph + 1)); out.append(b.substr(sep + 1));
        } else { out.append(h); out.append(b); }
    }
    return out;
}

// ============================================================
// Stage 1b: Build Shell 0 Graph from Raw Corpus (with Smart Min-Length Filter)
// ============================================================
static void build_shell0(string_view raw, vector<Doc> &docs, Shell0Graph &G,
                         int min_ext_freq, int min_int_freq, int min_link_len, bool graph_links) {
    string_view marker = "<text xml:space=\"preserve\">", x = raw;
    while (!x.empty()) {
        size_t end = x.find("  <page>\n", 1);
        string_view p = (end == string_view::npos) ? x : x.substr(0, end);
        size_t pos = p.find(marker);
        size_t cut = (pos == string_view::npos) ? p.size() : pos + marker.size();
        string_view h = p.substr(0, cut), b = p.substr(cut), title;
        bool clean_t = false;
        size_t t1 = h.find("<title>");
        if (t1 != string_view::npos) {
            size_t ts = t1 + 7, t2 = h.find("</title>", ts);
            if (t2 != string_view::npos) {
                title = h.substr(ts, t2 - ts);
                if (title.find('\n') == string_view::npos &&
                    title.find('\0') == string_view::npos &&
                    h.find('\x01') == string_view::npos) clean_t = true;
            }
        }
        docs.push_back({h, title, clean_t, b, {}, 1.0});
        x.remove_prefix(p.size());
    }

    G.N = (int)docs.size();
    G.ids = route_docs(docs, 0.75, true);
    G.titles.resize(G.N);
    unordered_map<string_view, U> title2u;
    title2u.reserve(G.N * 2 + 1);
    for (int u = 0; u < G.N; ++u) {
        const auto &d = docs[G.ids[u]];
        if (d.has_clean_title) {
            G.titles[u].assign(d.title.data(), d.title.size());
            if (!G.titles[u].empty()) title2u.emplace(G.titles[u], U(u));
        }
    }

    auto mrules = get_body_markup(graph_links);
    vector<size_t> by_first[256];
    for (size_t i = 0; i < mrules.size(); ++i) by_first[(B)mrules[i].text[0]].push_back(i);

    vector<U> int_df(G.N, 0);
    struct ExtStat { int df = 0; int lower_cnt = 0; int upper_cnt = 0; };
    unordered_map<string, ExtStat> ext_stats; ext_stats.reserve(1 << 16);
    unordered_map<string, int> cat_stats; cat_stats.reserve(1 << 12);

    vector<vector<U>> raw_int(G.N);
    vector<vector<string>> raw_ext_keys(G.N);
    vector<vector<string>> raw_cats(G.N);

    for (int u = 0; u < G.N; ++u) {
        string_view body = docs[G.ids[u]].body;
        size_t n = body.size();
        vector<U> u_int; vector<string> u_ext, u_cat;
        for (size_t i = 0; i < n; ) {
            B c0 = (B)body[i];
            if (c0 == '[' && i + 1 < n && body[i + 1] == '[') {
                ParsedLink pl;
                if (parse_wiki_link(body, i, pl)) {
                    if (pl.is_cat) {
                        u_cat.emplace_back(pl.target.data(), pl.target.size());
                    } else {
                        auto it = title2u.find(pl.target);
                        if (it == title2u.end() && !pl.target.empty() && is_alpha((B)pl.target[0])) {
                            string fl(pl.target); fl[0] ^= 32;
                            it = title2u.find(fl);
                        }
                        if (it != title2u.end()) {
                            u_int.push_back(it->second);
                        } else {
                            string key(pl.target);
                            bool was_lower = (!key.empty() && is_lower((B)key[0]));
                            if (was_lower) key[0] -= 32;
                            auto &es = ext_stats[key];
                            if (was_lower) es.lower_cnt++; else es.upper_cnt++;
                            u_ext.push_back(std::move(key));
                        }
                    }
                    i = pl.end_pos; continue;
                }
            }
            bool m_hit = false;
            for (size_t idx : by_first[c0]) {
                const auto &sv = mrules[idx].text;
                if (i + sv.size() <= n && memcmp(body.data() + i, sv.data(), sv.size()) == 0) { i += sv.size(); m_hit = true; break; }
            }
            if (m_hit) continue;
            ++i;
        }
        sort(u_int.begin(), u_int.end()); u_int.erase(unique(u_int.begin(), u_int.end()), u_int.end());
        for (U v : u_int) int_df[v]++;
        raw_int[u] = std::move(u_int);

        sort(u_ext.begin(), u_ext.end()); u_ext.erase(unique(u_ext.begin(), u_ext.end()), u_ext.end());
        for (const auto &k : u_ext) ext_stats[k].df++;
        raw_ext_keys[u] = std::move(u_ext);

        sort(u_cat.begin(), u_cat.end()); u_cat.erase(unique(u_cat.begin(), u_cat.end()), u_cat.end());
        for (const auto &c : u_cat) cat_stats[c]++;
        raw_cats[u] = std::move(u_cat);
    }

    auto passes_link_filter = [&](string_view s, bool is_int, int df) -> bool {
        if (min_link_len > 0) {
            if (is_all_digits(s)) return false;
            int req_len = is_int ? min_link_len : max(min_link_len + 2, 10);
            if ((int)s.size() < req_len) return false;
            if (!is_int && df * ((int)s.size() - 6) < 32) return false;
        }
        return true;
    };

    G.ext_links.clear();
    unordered_map<string, string> canon_to_str;
    for (auto &kv : ext_stats) {
        if (kv.second.df >= min_ext_freq && passes_link_filter(kv.first, false, kv.second.df)) {
            string s = kv.first;
            if (!s.empty() && is_upper((B)s[0]) && kv.second.lower_cnt > kv.second.upper_cnt) s[0] += 32;
            if (title2u.find(s) != title2u.end()) continue;
            if (!s.empty() && is_alpha((B)s[0])) {
                string fl = s; fl[0] ^= 32;
                if (title2u.find(fl) != title2u.end()) continue;
            }
            canon_to_str[kv.first] = s;
            G.ext_links.push_back(std::move(s));
        }
    }
    sort(G.ext_links.begin(), G.ext_links.end());
    G.ext_links.erase(unique(G.ext_links.begin(), G.ext_links.end()), G.ext_links.end());
    G.M_link = (int)G.ext_links.size();

    unordered_map<string_view, U> ext2id; ext2id.reserve(G.M_link * 2 + 1);
    for (int i = 0; i < G.M_link; ++i) ext2id.emplace(G.ext_links[i], U(G.N + i));

    G.cats.clear();
    for (auto &kv : cat_stats) if (kv.second >= 2) G.cats.push_back(kv.first);
    sort(G.cats.begin(), G.cats.end());
    G.M_cat = (int)G.cats.size();

    unordered_map<string_view, U> cat2id; cat2id.reserve(G.M_cat * 2 + 1);
    for (int i = 0; i < G.M_cat; ++i) cat2id.emplace(G.cats[i], U(i));

    G.L_out.assign(G.N, {});
    G.C_out.assign(G.N, {});
    for (int u = 0; u < G.N; ++u) {
        auto &Lu = G.L_out[u];
        for (U v : raw_int[u]) {
            if (int(int_df[v]) >= min_int_freq && passes_link_filter(G.titles[v], true, int(int_df[v]))) {
                Lu.push_back(v);
            }
        }
        for (const auto &k : raw_ext_keys[u]) {
            auto cit = canon_to_str.find(k);
            if (cit != canon_to_str.end()) {
                auto eit = ext2id.find(cit->second);
                if (eit != ext2id.end()) Lu.push_back(eit->second);
            }
        }
        sort(Lu.begin(), Lu.end());
        Lu.erase(unique(Lu.begin(), Lu.end()), Lu.end());

        auto &Cu = G.C_out[u];
        for (const auto &c : raw_cats[u]) {
            auto it = cat2id.find(c);
            if (it != cat2id.end()) Cu.push_back(it->second);
        }
        sort(Cu.begin(), Cu.end());
        Cu.erase(unique(Cu.begin(), Cu.end()), Cu.end());
    }
}

// ============================================================

static constexpr U MAGIC = 0x47525031u;
static void graph_encode(const string &raw, FILE *fout, int m, int gmode, bool neural, int min_ext_freq, int min_int_freq) {
    const int min_link_len=12;
    const size_t raw_size=raw.size();
    const auto t_start=chrono::steady_clock::now();
    check(gmode || !neural);
        if (gmode == 0) {
            string pre = best_prep_encode_all(raw);
            U hdr[4] = {MAGIC, U(m & 0xFF), U(raw_size), U(pre.size())};
            fwrite(hdr, sizeof(U), 4, fout);
            Code c(fout, false);
            auto *orbit = new Orbit(m, 11, 3, 0);
            orbit->run_buffer(pre, U(pre.size()), c, PHASE_RAW);
            c.finish();
            long total = ftell(fout);
            check(!ferror(fout));
            double secs = chrono::duration<double>(chrono::steady_clock::now() - t_start).count();
            fprintf(stderr, "[gmode=0 m=%d] raw=%zu pre=%zu total=%ld (%.4f bpb) time=%.2fs\n",
                    m, raw_size, pre.size(), total, total * 8.0 / max<size_t>(1, raw_size), secs);
            delete orbit;
            return;
        }

        vector<Doc> docs;
        Shell0Graph G;
        build_shell0(raw, docs, G, min_ext_freq, min_int_freq, min_link_len, (gmode & 1) != 0);

        string h_raw;
        h_raw.reserve(raw_size / 4);
        for (int i = 0; i < G.N; ++i) {
            auto h = docs[i].header;
            if (docs[i].has_clean_title) {
                size_t t1 = h.find("<title>"), t2 = h.find("</title>", t1 + 7);
                h_raw.append(h.substr(0, t1 + 7)); h_raw.push_back('\x01');
                h_raw.append(h.substr(t2)); h_raw.push_back('\0');
            } else { h_raw.append(h); h_raw.push_back('\0'); }
        }
        string h_enc = encode_headers(h_raw);

        vector<LinkEvent> link_events;
        string b_enc = encode_bodies_graph(docs, G, gmode, link_events);
        string s0_str = G.encode_strings_buf();

        U hdr[4] = {MAGIC, U((m & 0xFF) | ((gmode & 0xFF) << 8)), U(raw_size), U(0)};
        fwrite(hdr, sizeof(U), 4, fout);

        Code c(fout, false);
        auto *orbit = new Orbit(m, 11, 3, gmode, neural);

        uint64_t b0 = c.bytes_io;
        U uN = U(G.N), uMl = U(G.M_link), uMc = U(G.M_cat);
        U uS0len = U(s0_str.size()), uHlen = U(h_enc.size()), uBlen = U(b_enc.size());
        code_raw_u32(c, uN, 24);
        code_raw_u32(c, uMl, 24);
        code_raw_u32(c, uMc, 24);
        code_raw_u32(c, uS0len, 32);
        code_raw_u32(c, uHlen, 32);
        code_raw_u32(c, uBlen, 32);
        code_permutation(c, G.ids, G.N);
        uint64_t b_s0a = c.bytes_io;

        orbit->run_buffer(s0_str, U(s0_str.size()), c, PHASE_SHELL0);
        uint64_t b_s0b = c.bytes_io;

        double bits_c_graph = 0, bits_l_graph = 0;
        code_webgraph(c, G.C_out, G.C_ref, G.N, U(G.M_cat), 0u, false, &bits_c_graph);
        uint64_t b_s0c_cat = c.bytes_io;
        code_webgraph(c, G.L_out, G.L_ref, G.N, U(G.N + G.M_link), U(G.N), true, &bits_l_graph);
        uint64_t b_s0c_lnk = c.bytes_io;

        G.build_derived();
        orbit->attach_graph(&G);

        orbit->run_buffer(h_enc, U(h_enc.size()), c, PHASE_HEADERS);
        uint64_t b_hdr = c.bytes_io;

        orbit->run_buffer(b_enc, U(b_enc.size()), c, PHASE_PROSE, &link_events, nullptr);
        c.finish();
        uint64_t b_end = c.bytes_io;
        long total = ftell(fout);
        check(!ferror(fout));

        size_t total_l_edges = 0, total_c_edges = 0;
        for (int u = 0; u < G.N; ++u) { total_l_edges += G.L_out[u].size(); total_c_edges += G.C_out[u].size(); }
        double secs = chrono::duration<double>(chrono::steady_clock::now() - t_start).count();
        const auto &ec = orbit->consumer;
        double link_ev_bytes = (ec.bits_l_unused_flag + ec.bits_l_unused_id + ec.bits_l_rep_id + ec.bits_l_flip + ec.bits_c_total) / 8.0;
        fprintf(stderr,
                "[gmode=%d m=%d ext>=%d int>=%d len>=%d] N=%d M_link=%d M_cat=%d L_edges=%zu C_edges=%zu\n"
                "  BREAKDOWN: s0_meta=%llu s0_str=%llu s0_catG=%llu(%.1fB) s0_lnkG=%llu(%.1fB, %.2fb/e) hdr=%llu prose=%llu (link_ev=%.1fB: flg=%.0f uid=%.0f rep=%.0f flip=%.0f cat=%.0f)\n"
                "  TOTAL: %ld B (%.4f bpb) time=%.2fs\n",
                gmode, m, min_ext_freq, min_int_freq, min_link_len, G.N, G.M_link, G.M_cat, total_l_edges, total_c_edges,
                (unsigned long long)(b_s0a - b0 + 16),
                (unsigned long long)(b_s0b - b_s0a),
                (unsigned long long)(b_s0c_cat - b_s0b), bits_c_graph / 8.0,
                (unsigned long long)(b_s0c_lnk - b_s0c_cat), bits_l_graph / 8.0,
                total_l_edges ? bits_l_graph / double(total_l_edges) : 0.0,
                (unsigned long long)(b_hdr - b_s0c_lnk),
                (unsigned long long)(b_end - b_hdr),
                link_ev_bytes,
                ec.bits_l_unused_flag / 8.0, ec.bits_l_unused_id / 8.0, ec.bits_l_rep_id / 8.0,
                ec.bits_l_flip / 8.0, ec.bits_c_total / 8.0,
                total, total * 8.0 / max<size_t>(1, raw_size), secs);
        delete orbit;
}

static string graph_decode(FILE *fin, bool neural) {
        U hdr[4];
        check(fread(hdr, sizeof(U), 4, fin) == 4, "trunc arch hdr");
        check(hdr[0] == MAGIC, "bad magic");
        int m = int(hdr[1] & 0xFF);
        int gmode = int((hdr[1] >> 8) & 0xFF);
        U raw_size = hdr[2], extra = hdr[3];
        check(m >= 12 && m <= 25, "bad m in hdr");

        Code c(fin, true);
        auto *orbit = new Orbit(m, 11, 3, gmode, neural);

        string reconstructed;
        if (gmode == 0) {
            string pre;
            orbit->run_buffer(pre, extra, c, PHASE_RAW);
            reconstructed = best_prep_decode_all(pre);
        } else {
            Shell0Graph G;
            U uN = 0, uMl = 0, uMc = 0, uS0len = 0, uHlen = 0, uBlen = 0;
            code_raw_u32(c, uN, 24);
            code_raw_u32(c, uMl, 24);
            code_raw_u32(c, uMc, 24);
            code_raw_u32(c, uS0len, 32);
            code_raw_u32(c, uHlen, 32);
            code_raw_u32(c, uBlen, 32);
            G.N = int(uN); G.M_link = int(uMl); G.M_cat = int(uMc);
            code_permutation(c, G.ids, G.N);

            string s0_str;
            orbit->run_buffer(s0_str, uS0len, c, PHASE_SHELL0);
            G.decode_strings_buf(s0_str);

            code_webgraph(c, G.C_out, G.C_ref, G.N, U(G.M_cat), 0u, false, nullptr);
            code_webgraph(c, G.L_out, G.L_ref, G.N, U(G.N + G.M_link), U(G.N), true, nullptr);

            G.build_derived();
            orbit->attach_graph(&G);

            string h_enc;
            orbit->run_buffer(h_enc, uHlen, c, PHASE_HEADERS);

            string b_enc;
            vector<LinkEvent> dec_events;
            orbit->run_buffer(b_enc, uBlen, c, PHASE_PROSE, nullptr, &dec_events);

            string h_raw = decode_headers(h_enc);
            vector<string> bodies = decode_bodies_graph(b_enc, G, gmode, dec_events);

            vector<int> inv_ids(G.N, 0);
            for (int u = 0; u < G.N; ++u) inv_ids[G.ids[u]] = u;

            string_view hv = h_raw;
            reconstructed.reserve(raw_size);
            for (int i = 0; i < G.N; ++i) {
                size_t z = hv.find('\0'); check(z != string_view::npos, "bad dec h nul");
                string_view h = hv.substr(0, z); hv.remove_prefix(z + 1);
                size_t ph = h.find('\x01');
                if (ph != string_view::npos) {
                    reconstructed.append(h.substr(0, ph));
                    reconstructed.append(G.titles[inv_ids[i]]);
                    reconstructed.append(h.substr(ph + 1));
                } else reconstructed.append(h);
                reconstructed.append(bodies[i]);
            }
        }
        check(reconstructed.size() == raw_size, "decoded size mismatch");
        return reconstructed;
}
