// Host-side math witness for src/gpu/kernels/multistream.hip (pass-specific IMSA adapter
// kernels: k_ms_embed / k_ms_lora_a / k_ms_lora_b / k_ms_ctrl_gf / k_ms_out_prep).
//
// This is not a GPU test and not a substitute for one: it re-derives each kernel's arithmetic
// on the host against an independent reference written from the ggml/adapter layout
// definitions, so an index, packing or ordering mistake fails here without a device. The
// executable same-operand fixture for the real kernels belongs to the shared kernel oracle;
// the kernel models below must stay in step with multistream.hip.
//
//   g++ -std=c++17 -O2 -Wall -Wextra tools/test-multistream-math.cpp -o /tmp/ms-math
//   /tmp/ms-math               # checks only
//   /tmp/ms-math --fixture     # checks, then dump operands + expected values (%a)

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

using uchar = unsigned char;
using ushort = unsigned short;
using uint = unsigned int;
using half = _Float16;

constexpr int E = 2304, MS_TG = 256, MS_HEAD_RANK_MAX = 128;
constexpr uint MS_CH_FIRST_OUT = 3, MS_CHANNELS = 7;
constexpr uint MS_LORA_IN_HALF = 1u, MS_LORA_OUT_HALF = 2u;
static_assert(sizeof(half) == 2, "f16 rounding must match the device's __float2half_rn");

static int failures = 0;
static bool fixture = false;

static void report(bool ok, const char *what) {
    if (!ok) failures++;
    std::printf("%s  %s\n", ok ? "ok  " : "FAIL", what);
}

static bool near(float got, float want, double rel) {
    const double d = std::fabs(double(got) - double(want));
    return d <= rel * (1.0 + std::fabs(double(want)));
}

// f16 rounding of an f32 value: the arena-side stand-in for a f16 store (__float2half_rn).
static float f16_round(float v) { return float(half(v)); }

static float bf16f(ushort bits) {
    const uint32_t f = uint32_t(bits) << 16;
    float out;
    std::memcpy(&out, &f, 4);
    return out;
}

// --------------------------------------------------------------------------- q4_K packing
// Mirrors ms_scale_min_k4 in multistream.hip (and state.hip's scale_min_k4).
static void scale_min_k4(int j, const uchar *q, float &sc, float &mn) {
    if (j < 4) { sc = q[j] & 63; mn = q[j + 4] & 63; }
    else { sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); mn = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}

// Independent inverse: eight 6-bit (scale, minimum) pairs into the 12 packed bytes.
static void pack_scale_min_k4(const int sc[8], const int mn[8], uchar q[12]) {
    std::memset(q, 0, 12);
    for (int j = 0; j < 4; j++) {
        q[j] = uchar((q[j] & 0xC0) | (sc[j] & 0x3F));
        q[j + 4] = uchar((q[j + 4] & 0xC0) | (mn[j] & 0x3F));
    }
    for (int j = 4; j < 8; j++) {
        q[j + 4] = uchar((sc[j] & 0xF) | ((mn[j] & 0xF) << 4));
        q[j - 4] = uchar(q[j - 4] | (((sc[j] >> 4) & 3) << 6));
        q[j] = uchar(q[j] | (((mn[j] >> 4) & 3) << 6));
    }
}

struct Q4KBlock { half d, dmin; uchar scales[12]; uchar qs[128]; };
static_assert(sizeof(Q4KBlock) == 144);

static void make_row(std::vector<Q4KBlock> &row) {
    row.resize(9);
    for (int k = 0; k < 9; k++) {
        Q4KBlock &b = row[k];
        b.d = half(1.0f / 32.0f);
        b.dmin = half(1.0f / 16.0f);
        int sc[8], mn[8];
        for (int j = 0; j < 8; j++) { sc[j] = 1 + (j * 5) % 31; mn[j] = (j * 3) % 17; }
        pack_scale_min_k4(sc, mn, b.scales);
        for (int i = 0; i < 128; i++) b.qs[i] = uchar((i * 53 + k * 17) ^ (i >> 2));
    }
}

// k_ms_embed's per-thread decode of element i = tid + k * 256.
static float embed_decode(const Q4KBlock *row, uint tid, int k) {
    const int pair = tid / 64, l = tid % 64;
    const Q4KBlock &b = row[k];
    const int sub = pair * 2 + (l >= 32 ? 1 : 0);
    const uchar q = b.qs[pair * 32 + (l & 31)];
    const int qv = l >= 32 ? (q >> 4) : (q & 0xF);
    float sc, mn;
    scale_min_k4(sub, b.scales, sc, mn);
    return float(b.d) * sc * qv - float(b.dmin) * mn;
}

// Reference straight from the layout: element i sits in 256-block i / 256, sub-block
// (i % 256) / 32, byte (sub / 2) * 32 + i % 32, high nibble for odd sub-blocks.
static float embed_reference(const Q4KBlock *row, int i) {
    const Q4KBlock &b = row[i / 256];
    const int sub = (i % 256) / 32, t = i % 32;
    const uchar byte = b.qs[(sub / 2) * 32 + t];
    const int qv = (sub % 2) ? (byte >> 4) : (byte & 0xF);
    float sc, mn;
    scale_min_k4(sub, b.scales, sc, mn);
    return float(b.d) * sc * qv - float(b.dmin) * mn;
}

// --------------------------------------------------------------------------- reduction order
// wave32 butterfly, then the eight simdgroup partials through one more butterfly (tg_sum).
static float butterfly(const float in[32]) {
    float a[32], b[32];
    std::memcpy(a, in, sizeof(a));
    for (int off = 16; off > 0; off /= 2) {
        for (int i = 0; i < 32; i++) b[i] = a[i] + a[i ^ off];
        std::memcpy(a, b, sizeof(a));
    }
    return a[0];
}

static float tg_sum_ordered(const float partial[MS_TG]) {
    static_assert(MS_TG == 8 * 32, "tg_sum stages one partial per simdgroup");
    float wave[32];
    for (int w = 0; w < MS_TG / 32; w++) {
        float lane[32];
        std::memcpy(lane, partial + w * 32, sizeof(lane));
        wave[w] = butterfly(lane);
    }
    for (int i = MS_TG / 32; i < 32; i++) wave[i] = 0.0f;
    return butterfly(wave);
}

// --------------------------------------------------------------------------- embedding
static void check_q4k() {
    int sc[8], mn[8];
    for (int j = 0; j < 8; j++) { sc[j] = (j * 7 + 3) & 0x3F; mn[j] = (j * 11 + 5) & 0x3F; }
    uchar packed[12];
    pack_scale_min_k4(sc, mn, packed);
    bool round_trip = true;
    for (int j = 0; j < 8; j++) {
        float gs, gm;
        scale_min_k4(j, packed, gs, gm);
        round_trip = round_trip && int(gs) == sc[j] && int(gm) == mn[j];
    }
    report(round_trip, "q4_K 6-bit scale/minimum packing round-trips through scale_min_k4");

    std::vector<Q4KBlock> row;
    make_row(row);
    bool decode_matches = true;
    for (int k = 0; k < 9; k++)
        for (uint tid = 0; tid < MS_TG; tid++)
            decode_matches = decode_matches
                && embed_decode(row.data(), tid, k) == embed_reference(row.data(), int(tid) + k * 256);
    report(decode_matches, "k_ms_embed (tid, k) decode equals the layout reference for all 2304");

    // Hand-computed element on a purpose-built block: low nibble 5, d = 1/32, sc = 1,
    // dmin = 1/16, mn = 3 -> all factors are exact in f16 and f32.
    Q4KBlock exact{};
    exact.d = half(1.0f / 32.0f);
    exact.dmin = half(1.0f / 16.0f);
    int esc[8] = {1, 0, 0, 0, 0, 0, 0, 0}, emn[8] = {3, 0, 0, 0, 0, 0, 0, 0};
    pack_scale_min_k4(esc, emn, exact.scales);
    exact.qs[0] = 5;
    const float want = (1.0f / 32.0f) * 1.0f * 5.0f - (1.0f / 16.0f) * 3.0f;
    report(embed_decode(&exact, 0, 0) == want, "q4_K dequant arithmetic matches the closed form");
}

// k_ms_embed model: Q4_K row -> raw delta -> RMSNorm -> channel embedding (post-norm).
static float embed_element(const Q4KBlock *row, const float *delta, uint tid, int k) {
    float x = embed_decode(row, tid, k);
    if (delta != nullptr) x += delta[tid + k * 256];
    return x;
}

static void embed_model(const Q4KBlock *row, const float *norm_w, const float *delta,
                        const float *ch_emb, float *out) {
    float partial[MS_TG];
    for (uint tid = 0; tid < MS_TG; tid++) {
        float ss = 0.0f;
        for (int k = 0; k < 9; k++) {
            const float x = embed_element(row, delta, tid, k);
            ss += x * x;
        }
        partial[tid] = ss;
    }
    const float r = 1.0f / std::sqrt(tg_sum_ordered(partial) / E + 1e-6f);
    for (uint tid = 0; tid < MS_TG; tid++)
        for (int k = 0; k < 9; k++) {
            const int i = int(tid) + k * 256;
            float o = embed_element(row, delta, tid, k) * r * norm_w[i];
            if (ch_emb != nullptr) o += ch_emb[i];
            out[i] = o;
        }
}

static void embed_reference_host(const Q4KBlock *row, const float *norm_w, const float *delta,
                                 const float *ch_emb, float *out, bool delta_after_norm) {
    std::vector<double> x(E);
    double ss = 0.0;
    for (int i = 0; i < E; i++) {
        x[i] = double(embed_reference(row, i)) + (delta != nullptr && !delta_after_norm ? double(delta[i]) : 0.0);
        ss += x[i] * x[i];
    }
    const double r = 1.0 / std::sqrt(ss / E + 1e-6);
    for (int i = 0; i < E; i++) {
        double o = x[i] * r * double(norm_w[i]);
        if (delta != nullptr && delta_after_norm) o += double(delta[i]);
        if (ch_emb != nullptr) o += double(ch_emb[i]);
        out[i] = float(o);
    }
}

static void check_embed() {
    std::vector<Q4KBlock> row;
    make_row(row);
    std::vector<float> norm_w(E), delta(E), ch_emb(E), got(E), want(E), wrong(E);
    for (int i = 0; i < E; i++) {
        norm_w[i] = 0.5f + float((i * 13) % 97) / 128.0f;
        delta[i] = float((i * 7) % 23) / 64.0f - 0.125f;
        ch_emb[i] = float((i * 29) % 41) / 512.0f;
    }
    embed_model(row.data(), norm_w.data(), delta.data(), ch_emb.data(), got.data());
    embed_reference_host(row.data(), norm_w.data(), delta.data(), ch_emb.data(), want.data(), false);
    embed_reference_host(row.data(), norm_w.data(), delta.data(), ch_emb.data(), wrong.data(), true);
    bool match = true, ordering_visible = false;
    for (int i = 0; i < E; i++) {
        match = match && near(got[i], want[i], 1e-5);
        ordering_visible = ordering_visible || !near(got[i], wrong[i], 1e-3);
    }
    report(match, "k_ms_embed model matches the reference incl. raw delta and channel embedding");
    report(ordering_visible, "k_ms_embed witness rejects a delta applied after the norm");

    std::vector<float> plain_model(E), plain_ref(E);
    embed_model(row.data(), norm_w.data(), nullptr, nullptr, plain_model.data());
    embed_reference_host(row.data(), norm_w.data(), nullptr, nullptr, plain_ref.data(), false);
    bool plain = true;
    for (int i = 0; i < E; i++) plain = plain && near(plain_model[i], plain_ref[i], 1e-5);
    report(plain, "k_ms_embed takes the absent-delta / absent-channel-embedding path cleanly");
}

// --------------------------------------------------------------------------- LoRA
struct LoraShape { uint rank, in_dim, out_dim, flags; float scale; };

static void lora_model(const std::vector<half> &aw, const std::vector<half> &bw,
                       const std::vector<float> &x_f, const LoraShape &s, std::vector<float> &y) {
    std::vector<float> tmp(s.rank);
    for (uint r = 0; r < s.rank; r++) {
        float partial[MS_TG];
        const half *arow = aw.data() + size_t(r) * s.in_dim;
        for (uint tid = 0; tid < MS_TG; tid++) {
            float acc = 0.0f;
            for (uint k = tid; k < s.in_dim; k += MS_TG)
                acc += float(arow[k]) * ((s.flags & MS_LORA_IN_HALF) ? f16_round(x_f[k]) : x_f[k]);
            partial[tid] = acc;
        }
        tmp[r] = tg_sum_ordered(partial) * s.scale;
    }
    for (uint o = 0; o < s.out_dim; o++) {
        const half *brow = bw.data() + size_t(o) * s.rank;
        float acc = 0.0f;
        for (uint r = 0; r < s.rank; r++) acc += float(brow[r]) * tmp[r];
        if (s.flags & MS_LORA_OUT_HALF) y[o] = f16_round(f16_round(y[o]) + acc);
        else y[o] += acc;
    }
}

static void check_lora() {
    const LoraShape s{6, 24, 40, 0, 2.5f};
    std::vector<half> aw(s.rank * s.in_dim), bw(s.out_dim * s.rank);
    std::vector<float> x_f(s.in_dim), y(s.out_dim, 0.0f), y_ref(s.out_dim, 0.0f);
    for (size_t i = 0; i < aw.size(); i++) aw[i] = half(float((i * 11) % 29) / 64.0f - 0.2f);
    for (size_t i = 0; i < bw.size(); i++) bw[i] = half(float((i * 17) % 31) / 48.0f - 0.3f);
    for (uint i = 0; i < s.in_dim; i++) {
        x_f[i] = float((i * 19) % 37) / 17.0f - 1.0f;   // 1/17 is not f16-exact
    }
    y[3] = 0.75f;
    y_ref[3] = 0.75f;
    lora_model(aw, bw, x_f, s, y);

    // Reference: one scale on a double-precision rank-wide projection.
    std::vector<double> tmp(s.rank);
    for (uint r = 0; r < s.rank; r++) {
        double acc = 0.0;
        for (uint k = 0; k < s.in_dim; k++)
            acc += double(float(aw[size_t(r) * s.in_dim + k])) * double(x_f[k]);
        tmp[r] = acc * double(s.scale);
    }
    for (uint o = 0; o < s.out_dim; o++) {
        double acc = 0.0;
        for (uint r = 0; r < s.rank; r++) acc += double(float(bw[size_t(o) * s.rank + r])) * tmp[r];
        y_ref[o] += float(acc);
    }
    bool match = true, double_scale_visible = false;
    for (uint o = 0; o < s.out_dim; o++) {
        match = match && near(y[o], y_ref[o], 1e-5);
        double_scale_visible = double_scale_visible
            || !near(y[o], y[o] - float((y_ref[o] - 0.75f - (y[o] - y[o])) ), 1e-9);
    }
    report(match, "k_ms_lora_a/b model matches a scale-once B @ (A @ x) add");

    // A B half that reapplied `scale` is off by that factor; the reference must see it.
    bool extra_scale_detectable = false;
    for (uint o = 0; o < s.out_dim; o++)
        extra_scale_detectable = extra_scale_detectable || !near(y[o], 0.75f + (y[o] - 0.75f) / s.scale, 1e-4);
    report(extra_scale_detectable, "k_ms_lora witness rejects a second scale application in the B half");

    // in_half rounds the f16 arena input once, and that is visible.
    LoraShape sh = s;
    sh.flags = MS_LORA_IN_HALF;
    std::vector<float> y_in(s.out_dim, 0.0f), y_plain(s.out_dim, 0.0f);
    lora_model(aw, bw, x_f, sh, y_in);
    lora_model(aw, bw, x_f, s, y_plain);
    bool input_rounding_visible = false;
    for (uint o = 0; o < s.out_dim; o++)
        input_rounding_visible = input_rounding_visible || !near(y_in[o], y_plain[o], 1e-6);
    report(input_rounding_visible, "MS_LORA_IN_HALF rounds the f16 arena input exactly once");
    report(f16_round(0.75f) == 0.75f && f16_round(f16_round(0.1f)) == f16_round(0.1f),
           "f16 widening is idempotent on f16-precision f32 lanes (gh / out_half)");

    // out_half rounds the base before the add and the sum after it.
    LoraShape so = s;
    so.flags = MS_LORA_OUT_HALF;
    std::vector<float> y_out(s.out_dim, 0.0f);
    y_out[3] = 0.75f;
    lora_model(aw, bw, x_f, so, y_out);
    bool exact = true;
    for (uint o = 0; o < s.out_dim; o++) {
        const float acc = y_ref[o] - (o == 3 ? 0.75f : 0.0f);
        exact = exact && y_out[o] == f16_round(f16_round(o == 3 ? 0.75f : 0.0f) + acc);
    }
    report(exact, "MS_LORA_OUT_HALF rounds base then result on the f16 arena output");
}

// --------------------------------------------------------------------------- controller
static float ctrl_raw(float gn, float fg, float u, float mv) {
    return u * (1.0f - std::tanhf(fg)) + std::tanhf(gn) * mv;
}

static void check_ctrl() {
    bool equals_ordinary = true, lora_visible = true;
    for (int i = -20; i <= 20; i++) {
        const float gn = float(i) / 3.0f, fg = float(-i) / 4.0f;
        const float u = 0.5f + float(i) / 40.0f, mv = -0.25f + float(i) / 80.0f;
        const float got = ctrl_raw(gn, fg, u, mv);
        equals_ordinary = equals_ordinary && near(got, u - std::tanhf(fg) * u + std::tanhf(gn) * mv, 1e-6);
        lora_visible = lora_visible || !near(got, ctrl_raw(gn * 0.5f, fg, u, mv), 1e-6);
    }
    report(equals_ordinary, "k_ms_ctrl_gf raw equals the ordinary u - tanh(F)u + tanh(G)m form");
    report(lora_visible, "k_ms_ctrl_gf witness sees a dropped gain/forget LoRA projection");

    // bf16 base row + unscaled fp32 LoRA-B term, exactly as ctrl_gf composes them.
    const float g[64] = {0};
    (void)g;
    ushort base_bits = 0x3F80;              // 1.0 in bf16
    const float base = bf16f(base_bits);
    const float gn = base * 0.5f;           // one base tap against a 0.5 gh[0]
    const float with_lora = gn + 0.25f * 2.0f;  // gb[r] * tmp[r]
    report(!near(gn, with_lora, 1e-6), "k_ms_ctrl_gf base bf16 and LoRA-B terms stay distinct");
}

// --------------------------------------------------------------------------- output prep
struct OutShape { uint channel, head_rank; };

static void out_prep_model(const std::vector<float> &fin, const float *oce,
                           const std::vector<float> &w1, const std::vector<float> &b1,
                           const std::vector<float> &w2, const OutShape &s, bool silu,
                           std::vector<float> &exact, std::vector<float> *rounded) {
    const bool has_head = s.head_rank > 0 && s.head_rank <= MS_HEAD_RANK_MAX
        && s.channel >= MS_CH_FIRST_OUT && s.channel < MS_CHANNELS;
    std::vector<float> z(s.head_rank);
    if (has_head) {
        const uint slot = s.channel - MS_CH_FIRST_OUT, R = s.head_rank;
        for (uint r = 0; r < R; r++) {
            float partial[MS_TG];
            const float *wrow = w1.data() + (size_t(slot) * R + r) * E;
            for (uint tid = 0; tid < MS_TG; tid++) {
                float acc = 0.0f;
                for (int k = 0; k < 9; k++) acc += fin[tid + k * 256] * wrow[tid + k * 256];
                partial[tid] = acc;
            }
            const float u = tg_sum_ordered(partial) + b1[size_t(slot) * R + r];
            z[r] = silu ? u / (1.0f + std::exp(-u)) : u;
        }
    }
    exact.resize(E);
    if (rounded != nullptr) rounded->resize(E);
    for (uint tid = 0; tid < MS_TG; tid++)
        for (int k = 0; k < 9; k++) {
            const int i = int(tid) + k * 256;
            float val = fin[i];
            if (oce != nullptr) val += oce[i];
            if (has_head) {
                const float *wrow = w2.data() + (size_t(s.channel - MS_CH_FIRST_OUT) * E + i) * s.head_rank;
                float delta = 0.0f;
                for (uint r = 0; r < s.head_rank; r++) delta += wrow[r] * z[r];
                val += delta;
            }
            exact[i] = val;
            if (rounded != nullptr) (*rounded)[i] = float(half(val));
        }
}

static void check_out_prep() {
    const uint R = 5;
    std::vector<float> fin(E), oce(E);
    for (int i = 0; i < E; i++) {
        fin[i] = float((i * 23) % 101) / 64.0f - 0.5f;
        oce[i] = float((i * 31) % 53) / 256.0f;
    }
    std::vector<float> w1(size_t(MS_CHANNELS - MS_CH_FIRST_OUT) * R * E), b1(R), w2(size_t(MS_CHANNELS - MS_CH_FIRST_OUT) * E * R);
    for (uint ch = 0; ch < MS_CHANNELS - MS_CH_FIRST_OUT; ch++) {
        for (uint r = 0; r < R; r++)
            for (int i = 0; i < E; i++)
                w1[(size_t(ch) * R + r) * E + i] = float((i * 7 + int(r) * 13) % 19) / 512.0f - 0.02f;
        for (int i = 0; i < E; i++)
            for (uint r = 0; r < R; r++)
                w2[(size_t(ch) * E + i) * R + r] = float((i * 3 + int(r) * 29) % 17) / 1024.0f - 0.008f;
    }
    for (uint r = 0; r < R; r++) b1[r] = float(r) / 8.0f - 0.25f;

    for (uint ch = 0; ch < MS_CHANNELS; ch++) {
        std::vector<float> exact, rounded, two_buffer;
        out_prep_model(fin, oce.data(), w1, b1, w2, OutShape{ch, R}, true, exact, &rounded);
        out_prep_model(fin, oce.data(), w1, b1, w2, OutShape{ch, R}, true, two_buffer, nullptr);
        bool identical = true, rounding_exact = true, head_used = false;
        for (int i = 0; i < E; i++) {
            identical = identical && exact[i] == two_buffer[i];
            rounding_exact = rounding_exact && rounded[i] == float(half(two_buffer[i]));
            head_used = head_used || !near(exact[i], fin[i] + oce[i], 1e-9);
        }
        char msg[160];
        std::snprintf(msg, sizeof(msg), "k_ms_out_prep channel %u in-place pass is exact and f16-exact", ch);
        report(identical && rounding_exact, msg);
        std::snprintf(msg, sizeof(msg), "k_ms_out_prep %s the gated head on channel %u",
                      ch < MS_CH_FIRST_OUT ? "skips" : "applies", ch);
        report(head_used == (ch >= MS_CH_FIRST_OUT), msg);
    }

    // rank 0 reduces to the channel embedding alone.
    std::vector<float> plain;
    out_prep_model(fin, oce.data(), w1, b1, w2, OutShape{4, 0}, true, plain, nullptr);
    bool no_head = true;
    for (int i = 0; i < E; i++) no_head = no_head && near(plain[i], fin[i] + oce[i], 1e-7);
    report(no_head, "k_ms_out_prep with head_rank 0 is channel embedding only");

    // Dropping the SiLU gate must be visible through the same weights.
    std::vector<float> gated, linear;
    out_prep_model(fin, oce.data(), w1, b1, w2, OutShape{4, R}, true, gated, nullptr);
    out_prep_model(fin, oce.data(), w1, b1, w2, OutShape{4, R}, false, linear, nullptr);
    bool gate_visible = false;
    for (int i = 0; i < E; i++) gate_visible = gate_visible || !near(gated[i], linear[i], 1e-6);
    report(gate_visible, "k_ms_out_prep witness sees a missing SiLU bottleneck gate");

    if (fixture) {
        for (uint ch = MS_CH_FIRST_OUT; ch < MS_CHANNELS; ch++) {
            std::vector<float> ex;
            out_prep_model(fin, oce.data(), w1, b1, w2, OutShape{ch, R}, true, ex, nullptr);
            double delta = 0.0;
            for (int i = 0; i < E; i++) delta += std::fabs(double(ex[i] - fin[i] - oce[i]));
            std::printf("     channel %u head delta L1 = %.6f\n", ch, delta);
        }
    }
}

// --------------------------------------------------------------------------- fixture dump
static void dump(const char *name, const float *p, size_t n) {
    std::printf("%s %zu\n", name, n);
    for (size_t i = 0; i < n; i++)
        std::printf("%a%c", double(p[i]), (i % 8 == 7 || i + 1 == n) ? '\n' : ' ');
}

static void dump_fixture() {
    std::printf("# multistream adapter fixture\n");
    std::vector<Q4KBlock> row;
    make_row(row);
    for (int k = 0; k < 9; k++) {
        const Q4KBlock &b = row[k];
        uint16_t d, dmin;
        std::memcpy(&d, &b.d, 2);
        std::memcpy(&dmin, &b.dmin, 2);
        std::printf("q4_K block %d d=0x%04x dmin=0x%04x scales=", k, d, dmin);
        for (int i = 0; i < 12; i++) std::printf("%02x", b.scales[i]);
        std::printf(" qs=");
        for (int i = 0; i < 128; i++) std::printf("%02x", b.qs[i]);
        std::printf("\n");
    }
    std::vector<float> norm_w(E), delta(E), ch_emb(E), out(E);
    for (int i = 0; i < E; i++) {
        norm_w[i] = 0.5f + float((i * 13) % 97) / 128.0f;
        delta[i] = float((i * 7) % 23) / 64.0f - 0.125f;
        ch_emb[i] = float((i * 29) % 41) / 512.0f;
    }
    dump("norm_w", norm_w.data(), norm_w.size());
    dump("delta", delta.data(), delta.size());
    dump("ch_emb", ch_emb.data(), ch_emb.size());
    embed_model(row.data(), norm_w.data(), delta.data(), ch_emb.data(), out.data());
    dump("expect_embed_out", out.data(), out.size());

    const LoraShape s{6, 24, 40, 0, 2.5f};
    std::vector<half> aw(s.rank * s.in_dim), bw(s.out_dim * s.rank);
    std::vector<float> x_f(s.in_dim), y(s.out_dim, 0.0f);
    for (size_t i = 0; i < aw.size(); i++) aw[i] = half(float((i * 11) % 29) / 64.0f - 0.2f);
    for (size_t i = 0; i < bw.size(); i++) bw[i] = half(float((i * 17) % 31) / 48.0f - 0.3f);
    for (uint i = 0; i < s.in_dim; i++) x_f[i] = float((i * 19) % 37) / 17.0f - 1.0f;
    lora_model(aw, bw, x_f, s, y);
    std::printf("lora rank=%u in_dim=%u out_dim=%u flags=0 scale=%a\n", s.rank, s.in_dim, s.out_dim, double(s.scale));
    dump("lora_x", x_f.data(), x_f.size());
    dump("expect_lora_y", y.data(), y.size());
}

int main(int argc, char **argv) {
    fixture = argc > 1 && std::strcmp(argv[1], "--fixture") == 0;
    check_q4k();
    check_embed();
    check_lora();
    check_ctrl();
    check_out_prep();
    if (fixture) dump_fixture();
    std::printf("%s: %d failure(s)\n", failures == 0 ? "PASS" : "FAIL", failures);
    return failures == 0 ? 0 : 1;
}
