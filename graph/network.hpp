#include "vectors.hpp"
#ifndef LSTM_H
#define LSTM_H 64
#endif
#ifndef LSTM_T
#define LSTM_T 32
#endif
#ifndef LSTM_LR
#define LSTM_LR 0.009f
#endif
#ifndef LR_DECAY
#define LR_DECAY 2.5e-5f
#endif
#ifndef ADAM_BETA2
#define ADAM_BETA2 0.995f
#endif
struct Rng {
    uint64_t s = 0x9e3779b97f4a7c15ULL;
    uint32_t next() {
        uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return uint32_t(z ^ (z >> 31));
    }
    F uniform(F scale) {
        return ((F(next()) / F(4294967296.0)) * 2.0f - 1.0f) * scale;
    }
};

static inline float32x4_t neon_expf4(float32x4_t x) {
    x = vmaxq_f32(vminq_f32(x, vdupq_n_f32(20.0f)), vdupq_n_f32(-20.0f));
    float32x4_t inv_ln2 = vdupq_n_f32(1.44269504088896341f);
    float32x4_t ln2_hi  = vdupq_n_f32(0.693359375f);
    float32x4_t ln2_lo  = vdupq_n_f32(-2.12194440e-4f);
    float32x4_t fx = vrndnq_f32(vmulq_f32(x, inv_ln2));
    float32x4_t r = vsubq_f32(x, vmulq_f32(fx, ln2_hi));
    r = vsubq_f32(r, vmulq_f32(fx, ln2_lo));
    float32x4_t p = vdupq_n_f32(1.9875691500e-4f);
    p = vfmaq_f32(vdupq_n_f32(1.3981999507e-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(8.3334519073e-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(4.1665795894e-2f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.6666665459e-1f), p, r);
    p = vfmaq_f32(vdupq_n_f32(5.0000001201e-1f), p, r);
    p = vfmaq_f32(r, p, vmulq_f32(r, r));
    p = vaddq_f32(p, vdupq_n_f32(1.0f));
    int32x4_t emm = vaddq_s32(vcvtq_s32_f32(fx), vdupq_n_s32(127));
    float32x4_t pow2n = vreinterpretq_f32_s32(vshlq_n_s32(emm, 23));
    return vmulq_f32(p, pow2n);
}

static inline float32x4_t neon_rcp_f4(float32x4_t x) {
    float32x4_t r = vrecpeq_f32(x);
    r = vmulq_f32(vrecpsq_f32(x, r), r);
    r = vmulq_f32(vrecpsq_f32(x, r), r);
    return r;
}

static inline float32x4_t neon_rsqrt_f4(float32x4_t x) {
    float32x4_t r = vrsqrteq_f32(x);
    r = vmulq_f32(vrsqrtsq_f32(vmulq_f32(x, r), r), r);
    return r;
}

static inline float32x4_t neon_sigmoidf4(float32x4_t x) {
    float32x4_t e = neon_expf4(vnegq_f32(x));
    return neon_rcp_f4(vaddq_f32(vdupq_n_f32(1.0f), e));
}

static inline float32x4_t neon_tanhf4(float32x4_t x) {
    float32x4_t e = neon_expf4(vmulq_f32(vdupq_n_f32(-2.0f), x));
    float32x4_t one = vdupq_n_f32(1.0f);
    return vmulq_f32(vsubq_f32(one, e), neon_rcp_f4(vaddq_f32(one, e)));
}

static inline float32x4_t hsum4(float32x4_t a0, float32x4_t a1, float32x4_t a2, float32x4_t a3) {
    float32x4_t p01 = vpaddq_f32(a0, a1);
    float32x4_t p23 = vpaddq_f32(a2, a3);
    return vpaddq_f32(p01, p23);
}

template <int NH>
static inline void matvec_add(const F* __restrict__ W, const F* __restrict__ x,
                              const F* __restrict__ b, F* __restrict__ y, int M) {
    for (int r = 0; r < M; r += 4) {
        const F* w0 = W + (r + 0) * NH;
        const F* w1 = W + (r + 1) * NH;
        const F* w2 = W + (r + 2) * NH;
        const F* w3 = W + (r + 3) * NH;
        float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
        float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
        for (int j = 0; j < NH; j += 8) {
            float32x4_t x0 = vld1q_f32(x + j);
            float32x4_t x1 = vld1q_f32(x + j + 4);
            a0 = vfmaq_f32(a0, vld1q_f32(w0 + j), x0);
            a1 = vfmaq_f32(a1, vld1q_f32(w1 + j), x0);
            a2 = vfmaq_f32(a2, vld1q_f32(w2 + j), x0);
            a3 = vfmaq_f32(a3, vld1q_f32(w3 + j), x0);
            a0 = vfmaq_f32(a0, vld1q_f32(w0 + j + 4), x1);
            a1 = vfmaq_f32(a1, vld1q_f32(w1 + j + 4), x1);
            a2 = vfmaq_f32(a2, vld1q_f32(w2 + j + 4), x1);
            a3 = vfmaq_f32(a3, vld1q_f32(w3 + j + 4), x1);
        }
        vst1q_f32(y + r, vaddq_f32(hsum4(a0, a1, a2, a3), vld1q_f32(b + r)));
    }
}

template <int NH>
static inline void matvec_acc(const F* __restrict__ W, const F* __restrict__ x,
                              F* __restrict__ y, int M) {
    for (int r = 0; r < M; r += 4) {
        const F* w0 = W + (r + 0) * NH;
        const F* w1 = W + (r + 1) * NH;
        const F* w2 = W + (r + 2) * NH;
        const F* w3 = W + (r + 3) * NH;
        float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
        float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
        for (int j = 0; j < NH; j += 8) {
            float32x4_t x0 = vld1q_f32(x + j);
            float32x4_t x1 = vld1q_f32(x + j + 4);
            a0 = vfmaq_f32(a0, vld1q_f32(w0 + j), x0);
            a1 = vfmaq_f32(a1, vld1q_f32(w1 + j), x0);
            a2 = vfmaq_f32(a2, vld1q_f32(w2 + j), x0);
            a3 = vfmaq_f32(a3, vld1q_f32(w3 + j), x0);
            a0 = vfmaq_f32(a0, vld1q_f32(w0 + j + 4), x1);
            a1 = vfmaq_f32(a1, vld1q_f32(w1 + j + 4), x1);
            a2 = vfmaq_f32(a2, vld1q_f32(w2 + j + 4), x1);
            a3 = vfmaq_f32(a3, vld1q_f32(w3 + j + 4), x1);
        }
        vst1q_f32(y + r, vaddq_f32(vld1q_f32(y + r), hsum4(a0, a1, a2, a3)));
    }
}

template <int NH>
static inline void matvec_add2(const F* __restrict__ W, const F* __restrict__ x,
                               const F* __restrict__ b1, const F* __restrict__ b2,
                               F* __restrict__ y, int M) {
    for (int r = 0; r < M; r += 4) {
        const F* w0 = W + (r + 0) * NH;
        const F* w1 = W + (r + 1) * NH;
        const F* w2 = W + (r + 2) * NH;
        const F* w3 = W + (r + 3) * NH;
        float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
        float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
        for (int j = 0; j < NH; j += 8) {
            float32x4_t x0 = vld1q_f32(x + j);
            float32x4_t x1 = vld1q_f32(x + j + 4);
            a0 = vfmaq_f32(a0, vld1q_f32(w0 + j), x0);
            a1 = vfmaq_f32(a1, vld1q_f32(w1 + j), x0);
            a2 = vfmaq_f32(a2, vld1q_f32(w2 + j), x0);
            a3 = vfmaq_f32(a3, vld1q_f32(w3 + j), x0);
            a0 = vfmaq_f32(a0, vld1q_f32(w0 + j + 4), x1);
            a1 = vfmaq_f32(a1, vld1q_f32(w1 + j + 4), x1);
            a2 = vfmaq_f32(a2, vld1q_f32(w2 + j + 4), x1);
            a3 = vfmaq_f32(a3, vld1q_f32(w3 + j + 4), x1);
        }
        float32x4_t sum = vaddq_f32(vld1q_f32(b1 + r), vld1q_f32(b2 + r));
        vst1q_f32(y + r, vaddq_f32(hsum4(a0, a1, a2, a3), sum));
    }
}

template <int NH>
static inline void matvec_t_acc(const F* __restrict__ W, const F* __restrict__ y,
                                F* __restrict__ x_out, int M) {
    if constexpr (NH == 64) {
        float32x4_t x0  = vld1q_f32(x_out + 0),  x1  = vld1q_f32(x_out + 4);
        float32x4_t x2  = vld1q_f32(x_out + 8),  x3  = vld1q_f32(x_out + 12);
        float32x4_t x4  = vld1q_f32(x_out + 16), x5  = vld1q_f32(x_out + 20);
        float32x4_t x6  = vld1q_f32(x_out + 24), x7  = vld1q_f32(x_out + 28);
        float32x4_t x8  = vld1q_f32(x_out + 32), x9  = vld1q_f32(x_out + 36);
        float32x4_t x10 = vld1q_f32(x_out + 40), x11 = vld1q_f32(x_out + 44);
        float32x4_t x12 = vld1q_f32(x_out + 48), x13 = vld1q_f32(x_out + 52);
        float32x4_t x14 = vld1q_f32(x_out + 56), x15 = vld1q_f32(x_out + 60);
        const F* wp = W;
        for (int r = 0; r < M; r++) {
            float32x4_t yr = vdupq_n_f32(y[r]);
            x0  = vfmaq_f32(x0,  vld1q_f32(wp + 0),  yr);
            x1  = vfmaq_f32(x1,  vld1q_f32(wp + 4),  yr);
            x2  = vfmaq_f32(x2,  vld1q_f32(wp + 8),  yr);
            x3  = vfmaq_f32(x3,  vld1q_f32(wp + 12), yr);
            x4  = vfmaq_f32(x4,  vld1q_f32(wp + 16), yr);
            x5  = vfmaq_f32(x5,  vld1q_f32(wp + 20), yr);
            x6  = vfmaq_f32(x6,  vld1q_f32(wp + 24), yr);
            x7  = vfmaq_f32(x7,  vld1q_f32(wp + 28), yr);
            x8  = vfmaq_f32(x8,  vld1q_f32(wp + 32), yr);
            x9  = vfmaq_f32(x9,  vld1q_f32(wp + 36), yr);
            x10 = vfmaq_f32(x10, vld1q_f32(wp + 40), yr);
            x11 = vfmaq_f32(x11, vld1q_f32(wp + 44), yr);
            x12 = vfmaq_f32(x12, vld1q_f32(wp + 48), yr);
            x13 = vfmaq_f32(x13, vld1q_f32(wp + 52), yr);
            x14 = vfmaq_f32(x14, vld1q_f32(wp + 56), yr);
            x15 = vfmaq_f32(x15, vld1q_f32(wp + 60), yr);
            wp += 64;
        }
        vst1q_f32(x_out + 0,  x0);  vst1q_f32(x_out + 4,  x1);
        vst1q_f32(x_out + 8,  x2);  vst1q_f32(x_out + 12, x3);
        vst1q_f32(x_out + 16, x4);  vst1q_f32(x_out + 20, x5);
        vst1q_f32(x_out + 24, x6);  vst1q_f32(x_out + 28, x7);
        vst1q_f32(x_out + 32, x8);  vst1q_f32(x_out + 36, x9);
        vst1q_f32(x_out + 40, x10); vst1q_f32(x_out + 44, x11);
        vst1q_f32(x_out + 48, x12); vst1q_f32(x_out + 52, x13);
        vst1q_f32(x_out + 56, x14); vst1q_f32(x_out + 60, x15);
    } else {
        for (int j = 0; j < NH; j += 16) {
            float32x4_t x0 = vld1q_f32(x_out + j), x1 = vld1q_f32(x_out + j + 4);
            float32x4_t x2 = vld1q_f32(x_out + j + 8), x3 = vld1q_f32(x_out + j + 12);
            const F* wp = W + j;
            for (int r = 0; r < M; r++) {
                float32x4_t yr = vdupq_n_f32(y[r]);
                x0 = vfmaq_f32(x0, vld1q_f32(wp + 0), yr);
                x1 = vfmaq_f32(x1, vld1q_f32(wp + 4), yr);
                x2 = vfmaq_f32(x2, vld1q_f32(wp + 8), yr);
                x3 = vfmaq_f32(x3, vld1q_f32(wp + 12), yr);
                wp += NH;
            }
            vst1q_f32(x_out + j, x0); vst1q_f32(x_out + j + 4, x1);
            vst1q_f32(x_out + j + 8, x2); vst1q_f32(x_out + j + 12, x3);
        }
    }
}

static inline void adam_update_vec(F* __restrict__ w, F* __restrict__ m, F* __restrict__ v,
                                   const F* __restrict__ g, int N,
                                   F lr_t, F beta1, F beta2, F eps2, F g_scale) {
    float32x4_t v_b1 = vdupq_n_f32(beta1), v_1mb1 = vdupq_n_f32(1.0f - beta1);
    float32x4_t v_b2 = vdupq_n_f32(beta2), v_1mb2 = vdupq_n_f32(1.0f - beta2);
    float32x4_t v_lr = vdupq_n_f32(lr_t), v_eps2 = vdupq_n_f32(eps2);
    float32x4_t v_gs = vdupq_n_f32(g_scale);
    float32x4_t v_hi = vdupq_n_f32(2.0f), v_lo = vdupq_n_f32(-2.0f);
    for (int j = 0; j < N; j += 4) {
        float32x4_t gv = vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(g + j), v_gs), v_lo), v_hi);
        float32x4_t mv = vfmaq_f32(vmulq_f32(vld1q_f32(m + j), v_b1), gv, v_1mb1);
        float32x4_t vv = vfmaq_f32(vmulq_f32(vld1q_f32(v + j), v_b2), vmulq_f32(gv, gv), v_1mb2);
        vst1q_f32(m + j, mv); vst1q_f32(v + j, vv);
        float32x4_t inv_d = neon_rsqrt_f4(vaddq_f32(vv, v_eps2));
        vst1q_f32(w + j, vsubq_f32(vld1q_f32(w + j), vmulq_f32(vmulq_f32(v_lr, mv), inv_d)));
    }
}

template <int NH, int T>
static inline void fused_gemm_adam(F* __restrict__ W, F* __restrict__ m, F* __restrict__ v,
                                   const F* __restrict__ A, int A_stride,
                                   const F* const* __restrict__ B_ptrs, int M,
                                   F lr_t, F beta1, F beta2, F eps2, F invT) {
    float32x4_t v_b1 = vdupq_n_f32(beta1), v_1mb1 = vdupq_n_f32(1.0f - beta1);
    float32x4_t v_b2 = vdupq_n_f32(beta2), v_1mb2 = vdupq_n_f32(1.0f - beta2);
    float32x4_t v_lr = vdupq_n_f32(lr_t), v_eps2 = vdupq_n_f32(eps2);
    float32x4_t v_gs = vdupq_n_f32(invT);
    float32x4_t v_hi = vdupq_n_f32(2.0f), v_lo = vdupq_n_f32(-2.0f);

    auto upd4 = [&](F* wp, F* mp, F* vp, float32x4_t g) {
        float32x4_t gv = vminq_f32(vmaxq_f32(vmulq_f32(g, v_gs), v_lo), v_hi);
        float32x4_t mv = vfmaq_f32(vmulq_f32(vld1q_f32(mp), v_b1), gv, v_1mb1);
        float32x4_t vv = vfmaq_f32(vmulq_f32(vld1q_f32(vp), v_b2), vmulq_f32(gv, gv), v_1mb2);
        vst1q_f32(mp, mv); vst1q_f32(vp, vv);
        float32x4_t inv_d = neon_rsqrt_f4(vaddq_f32(vv, v_eps2));
        vst1q_f32(wp, vsubq_f32(vld1q_f32(wp), vmulq_f32(vmulq_f32(v_lr, mv), inv_d)));
    };

    for (int r = 0; r < M; r += 4) {
        for (int j = 0; j < NH; j += 16) {
            float32x4_t g00 = vdupq_n_f32(0.0f), g01 = vdupq_n_f32(0.0f), g02 = vdupq_n_f32(0.0f), g03 = vdupq_n_f32(0.0f);
            float32x4_t g10 = vdupq_n_f32(0.0f), g11 = vdupq_n_f32(0.0f), g12 = vdupq_n_f32(0.0f), g13 = vdupq_n_f32(0.0f);
            float32x4_t g20 = vdupq_n_f32(0.0f), g21 = vdupq_n_f32(0.0f), g22 = vdupq_n_f32(0.0f), g23 = vdupq_n_f32(0.0f);
            float32x4_t g30 = vdupq_n_f32(0.0f), g31 = vdupq_n_f32(0.0f), g32 = vdupq_n_f32(0.0f), g33 = vdupq_n_f32(0.0f);
            for (int k = 0; k < T; k++) {
                const F* Ak = A + k * A_stride + r;
                float32x4_t a0 = vdupq_n_f32(Ak[0]), a1 = vdupq_n_f32(Ak[1]);
                float32x4_t a2 = vdupq_n_f32(Ak[2]), a3 = vdupq_n_f32(Ak[3]);
                const F* Bk = B_ptrs[k] + j;
                float32x4_t b0 = vld1q_f32(Bk), b1 = vld1q_f32(Bk + 4);
                float32x4_t b2 = vld1q_f32(Bk + 8), b3 = vld1q_f32(Bk + 12);
                g00 = vfmaq_f32(g00, b0, a0); g01 = vfmaq_f32(g01, b1, a0); g02 = vfmaq_f32(g02, b2, a0); g03 = vfmaq_f32(g03, b3, a0);
                g10 = vfmaq_f32(g10, b0, a1); g11 = vfmaq_f32(g11, b1, a1); g12 = vfmaq_f32(g12, b2, a1); g13 = vfmaq_f32(g13, b3, a1);
                g20 = vfmaq_f32(g20, b0, a2); g21 = vfmaq_f32(g21, b1, a2); g22 = vfmaq_f32(g22, b2, a2); g23 = vfmaq_f32(g23, b3, a2);
                g30 = vfmaq_f32(g30, b0, a3); g31 = vfmaq_f32(g31, b1, a3); g32 = vfmaq_f32(g32, b2, a3); g33 = vfmaq_f32(g33, b3, a3);
            }
            int o0 = (r + 0) * NH + j, o1 = (r + 1) * NH + j, o2 = (r + 2) * NH + j, o3 = (r + 3) * NH + j;
            upd4(W + o0, m + o0, v + o0, g00); upd4(W + o0 + 4, m + o0 + 4, v + o0 + 4, g01);
            upd4(W + o0 + 8, m + o0 + 8, v + o0 + 8, g02); upd4(W + o0 + 12, m + o0 + 12, v + o0 + 12, g03);
            upd4(W + o1, m + o1, v + o1, g10); upd4(W + o1 + 4, m + o1 + 4, v + o1 + 4, g11);
            upd4(W + o1 + 8, m + o1 + 8, v + o1 + 8, g12); upd4(W + o1 + 12, m + o1 + 12, v + o1 + 12, g13);
            upd4(W + o2, m + o2, v + o2, g20); upd4(W + o2 + 4, m + o2 + 4, v + o2 + 4, g21);
            upd4(W + o2 + 8, m + o2 + 8, v + o2 + 8, g22); upd4(W + o2 + 12, m + o2 + 12, v + o2 + 12, g23);
            upd4(W + o3, m + o3, v + o3, g30); upd4(W + o3 + 4, m + o3 + 4, v + o3 + 4, g31);
            upd4(W + o3 + 8, m + o3 + 8, v + o3 + 8, g32); upd4(W + o3 + 12, m + o3 + 12, v + o3 + 12, g33);
        }
    }
}

template <int NH, int T>
struct CIFGLayer {
    static constexpr int G3 = 3 * NH;
    alignas(64) F Wh[G3 * NH];
    alignas(64) F b[G3];
    alignas(64) F ln_g[NH];
    alignas(64) F m_Wh[G3 * NH] = {}, v_Wh[G3 * NH] = {};
    alignas(64) F m_b[G3] = {}, v_b[G3] = {};
    alignas(64) F m_lng[NH] = {}, v_lng[NH] = {};

    alignas(64) F h_init[NH] = {};
    alignas(64) F c_init[NH] = {};
    alignas(64) F h_buf[T][NH];
    alignas(64) F c_buf[T][NH];
    alignas(64) F cn_buf[T][NH];
    F rms_inv_buf[T];
    alignas(64) F tc_buf[T][NH];
    alignas(64) F f_buf[T][NH];
    alignas(64) F g_buf[T][NH];
    alignas(64) F o_buf[T][NH];
    alignas(64) F da_buf[T][G3];

    void init(Rng& rng) {
        F scale_h = 0.5f / sqrtf(F(NH));
        for (int i = 0; i < G3 * NH; i++) Wh[i] = rng.uniform(scale_h);
        for (int i = 0; i < NH; i++) b[i] = 1.0f;
        for (int i = NH; i < G3; i++) b[i] = 0.0f;
        for (int i = 0; i < NH; i++) ln_g[i] = 1.0f;
    }

    void forward_gates(int s, const F* a) {
        const F* c_prev = (s == 0) ? c_init : c_buf[s - 1];
        F* fg = f_buf[s]; F* gg = g_buf[s]; F* og = o_buf[s];
        F* cs = c_buf[s]; F* cns = cn_buf[s]; F* tc = tc_buf[s]; F* hs = h_buf[s];
        float32x4_t one = vdupq_n_f32(1.0f);
        float32x4_t sum_sq = vdupq_n_f32(0.0f);
        for (int j = 0; j < NH; j += 4) {
            float32x4_t fv = neon_sigmoidf4(vld1q_f32(a + j));
            float32x4_t gv = neon_tanhf4(vld1q_f32(a + NH + j));
            float32x4_t ov = neon_sigmoidf4(vld1q_f32(a + 2 * NH + j));
            float32x4_t iv = vsubq_f32(one, fv);
            float32x4_t cv = vfmaq_f32(vmulq_f32(fv, vld1q_f32(c_prev + j)), iv, gv);
            vst1q_f32(fg + j, fv); vst1q_f32(gg + j, gv); vst1q_f32(og + j, ov);
            vst1q_f32(cs + j, cv);
            sum_sq = vfmaq_f32(sum_sq, cv, cv);
        }
        F inv_rms = 1.0f / sqrtf(vaddvq_f32(sum_sq) / F(NH) + 1e-5f);
        rms_inv_buf[s] = inv_rms;
        float32x4_t v_ir = vdupq_n_f32(inv_rms);
        for (int j = 0; j < NH; j += 4) {
            float32x4_t cnv = vmulq_f32(vld1q_f32(cs + j), v_ir);
            vst1q_f32(cns + j, cnv);
            float32x4_t tcv = neon_tanhf4(vmulq_f32(cnv, vld1q_f32(ln_g + j)));
            vst1q_f32(tc + j, tcv);
            vst1q_f32(hs + j, vmulq_f32(vld1q_f32(og + j), tcv));
        }
    }

    void backward_step(int k, const F* dh, F* dc_next, F* dh_next, F* db, F* dlng) {
        const F* c_prev = (k == 0) ? c_init : c_buf[k - 1];
        const F* fg = f_buf[k]; const F* gg = g_buf[k]; const F* og = o_buf[k];
        const F* tc = tc_buf[k]; const F* cnk = cn_buf[k];
        F* dak = da_buf[k];

        alignas(64) F dcn[NH];
        F dot_dcn_cn = 0.0f;
        for (int j = 0; j < NH; j++) {
            F dtc = dh[j] * og[j] * (1.0f - tc[j] * tc[j]);
            dlng[j] += dtc * cnk[j];
            F dcnj = dtc * ln_g[j];
            dcn[j] = dcnj;
            dot_dcn_cn += dcnj * cnk[j];
        }
        F ir = rms_inv_buf[k];
        F mean_dot = dot_dcn_cn / F(NH);
        for (int j = 0; j < NH; j++) {
            F dhj = dh[j], tcj = tc[j], oj = og[j], fj = fg[j], gj = gg[j];
            F doj = dhj * tcj * oj * (1.0f - oj);
            F dcj = dc_next[j] + ir * (dcn[j] - cnk[j] * mean_dot);
            dak[j]          = dcj * (c_prev[j] - gj) * fj * (1.0f - fj);
            dak[NH + j]     = dcj * (1.0f - fj) * (1.0f - gj * gj);
            dak[2 * NH + j] = doj;
            dc_next[j] = dcj * fj;
        }
        for (int r = 0; r < G3; r += 4)
            vst1q_f32(db + r, vaddq_f32(vld1q_f32(db + r), vld1q_f32(dak + r)));
        memset(dh_next, 0, sizeof(F) * NH);
        matvec_t_acc<NH>(Wh, dak, dh_next, G3);
    }

    void update_weights(F lr_t, F beta1, F beta2, F eps2, F invT, const F* db, const F* dlng) {
        const F* hp_ptrs[T];
        for (int k = 0; k < T; k++) hp_ptrs[k] = (k == 0) ? h_init : h_buf[k - 1];
        fused_gemm_adam<NH, T>(Wh, m_Wh, v_Wh, &da_buf[0][0], G3, hp_ptrs, G3, lr_t, beta1, beta2, eps2, invT);
        adam_update_vec(b, m_b, v_b, db, G3, lr_t, beta1, beta2, eps2, invT);
        adam_update_vec(ln_g, m_lng, v_lng, dlng, NH, lr_t, beta1, beta2, eps2, invT);
    }

    void carry_state() {
        memcpy(h_init, h_buf[T - 1], sizeof(h_init));
        memcpy(c_init, c_buf[T - 1], sizeof(c_init));
    }
};

template <int NH, int T>
struct Online2LayerCIFG {
    static constexpr int G3 = 3 * NH;
    static constexpr int V = 256;
    static constexpr int WD = 8;
    static constexpr int NS = 8;
    static constexpr int WE_IN = NS * WD; // 64 (register-resident in NEON!)
    static constexpr int NW = 32768;

    CIFGLayer<NH, T> L1, L2;
    alignas(64) F Wx1[V * G3];
    alignas(64) F m_Wx1[V * G3] = {}, v_Wx1[V * G3] = {};
    U wx_step[V] = {};

    alignas(64) F Wx2[G3 * NH];
    alignas(64) F m_Wx2[G3 * NH] = {}, v_Wx2[G3 * NH] = {};

    alignas(64) F hout_buf[T][NH];
    alignas(64) F Wy[V * NH], by[V];
    alignas(64) F m_Wy[V * NH] = {}, v_Wy[V * NH] = {};
    alignas(64) F m_by[V] = {}, v_by[V] = {};
    alignas(64) F p_buf[T][V], dz_buf[T][V];
    F tree[512];

    vector<F> E_slot[NS], m_Es[NS], v_Es[NS];
    vector<U> st_s[NS];
    alignas(64) F We[G3 * WE_IN];
    alignas(64) F m_We[G3 * WE_IN] = {}, v_We[G3 * WE_IN] = {};
    U id_buf[T][NS];
    alignas(64) F emb_buf[T][WE_IN];

    alignas(64) F dWx_rows[T][G3];
    B in_x[T], tgt_x[T];

    F cur_entropy = 1.0f;
    double total_bits = 0.0;
    U total_bytes = 0;

    int pos = 0;
    U step_num = 0;
    B prev_byte = 0;
    F base_lr = LSTM_LR;

    Online2LayerCIFG() {
        Rng rng;
        L1.init(rng);
        L2.init(rng);
        F scale_x = 0.1f;
        F scale_h = 0.5f / sqrtf(F(NH));
        F scale_y = 0.05f / sqrtf(F(NH));
        for (int i = 0; i < V * G3; i++) Wx1[i] = rng.uniform(scale_x);
        for (int i = 0; i < G3 * NH; i++) Wx2[i] = rng.uniform(scale_h);
        for (int i = 0; i < V * NH; i++) Wy[i] = rng.uniform(scale_y);
        for (int i = 0; i < V; i++) by[i] = 0.0f;
        for (int s = 0; s < NS; s++) {
            E_slot[s].resize(NW * WD);
            m_Es[s].assign(NW * WD, 0.f);
            v_Es[s].assign(NW * WD, 0.f);
            st_s[s].assign(NW, 0u);
            for (F& x : E_slot[s]) x = rng.uniform(0.08f);
        }
        F scale_e = 0.5f / sqrtf(F(WE_IN));
        for (int i = 0; i < G3 * WE_IN; i++) We[i] = rng.uniform(scale_e);
    }

    void predict(const U keys[NS]) {
        int s = pos;
        in_x[s] = prev_byte;

        const F* h1_prev = (s == 0) ? L1.h_init : L1.h_buf[s - 1];
        alignas(64) F a1[G3];
        matvec_add2<NH>(L1.Wh, h1_prev, Wx1 + int(prev_byte) * G3, L1.b, a1, G3);

        for (int sl = 0; sl < NS; sl++) {
            U id = scramble(keys[sl]) & (NW - 1);
            id_buf[s][sl] = id;
            memcpy(emb_buf[s] + sl * WD, &E_slot[sl][id * WD], sizeof(F) * WD);
        }
        matvec_acc<WE_IN>(We, emb_buf[s], a1, G3);
        L1.forward_gates(s, a1);

        const F* h2_prev = (s == 0) ? L2.h_init : L2.h_buf[s - 1];
        alignas(64) F a2[G3];
        matvec_add<NH>(L2.Wh, h2_prev, L2.b, a2, G3);
        matvec_acc<NH>(Wx2, L1.h_buf[s], a2, G3);
        L2.forward_gates(s, a2);

        F* ho = hout_buf[s];
        for (int j = 0; j < NH; j += 4)
            vst1q_f32(ho + j, vaddq_f32(vld1q_f32(L1.h_buf[s] + j), vld1q_f32(L2.h_buf[s] + j)));

        alignas(64) F z[V];
        matvec_add<NH>(Wy, ho, by, z, V);
        float32x4_t vmax = vld1q_f32(z);
        for (int v = 4; v < V; v += 4) vmax = vmaxq_f32(vmax, vld1q_f32(z + v));
        float32x4_t v_maxz = vdupq_n_f32(vmaxvq_f32(vmax));
        float32x4_t v_sum = vdupq_n_f32(0.0f);
        F* ps = p_buf[s];
        for (int v = 0; v < V; v += 4) {
            float32x4_t ev = neon_expf4(vsubq_f32(vld1q_f32(z + v), v_maxz));
            vst1q_f32(ps + v, ev);
            v_sum = vaddq_f32(v_sum, ev);
        }
        float32x4_t v_is = vdupq_n_f32(1.0f / vaddvq_f32(v_sum));
        float32x4_t v_maxp = vdupq_n_f32(0.0f);
        for (int v = 0; v < V; v += 4) {
            float32x4_t pv = vmulq_f32(vld1q_f32(ps + v), v_is);
            vst1q_f32(ps + v, pv);
            vst1q_f32(tree + 256 + v, pv);
            v_maxp = vmaxq_f32(v_maxp, pv);
        }
        for (int i = 255; i >= 1; i--) tree[i] = tree[2 * i] + tree[2 * i + 1];
        cur_entropy = 1.0f - vmaxvq_f32(v_maxp);
    }

    inline void bit_features(U prefix, F& out_logit, F& out_tanh) const {
        F p0 = tree[prefix * 2];
        F p1 = tree[prefix * 2 + 1];
        F logit = logf((p1 + 1e-6f) / (p0 + 1e-6f));
        out_logit = clamp(logit, -8.0f, 8.0f);
        out_tanh = (p1 - p0) / (p1 + p0 + 1e-7f);
    }

    void update(B actual_byte) {
        total_bits += -log2f(max(p_buf[pos][actual_byte], 1e-7f));
        total_bytes++;
        tgt_x[pos] = actual_byte;
        prev_byte = actual_byte;
        pos++;
        if (pos < T) return;

        step_num++;
        alignas(64) F dh1_next[NH] = {}, dc1_next[NH] = {};
        alignas(64) F dh2_next[NH] = {}, dc2_next[NH] = {};
        alignas(64) F db1[G3] = {}, db2[G3] = {};
        alignas(64) F dlng1[NH] = {}, dlng2[NH] = {};
        alignas(64) F dby[V] = {};

        for (int k = T - 1; k >= 0; k--) {
            F* dzk = dz_buf[k];
            memcpy(dzk, p_buf[k], sizeof(F) * V);
            dzk[tgt_x[k]] -= 1.0f;
            for (int v = 0; v < V; v += 4)
                vst1q_f32(dby + v, vaddq_f32(vld1q_f32(dby + v), vld1q_f32(dzk + v)));

            alignas(64) F dho[NH] = {};
            matvec_t_acc<NH>(Wy, dzk, dho, V);

            alignas(64) F dh2[NH];
            for (int j = 0; j < NH; j += 4)
                vst1q_f32(dh2 + j, vaddq_f32(vld1q_f32(dho + j), vld1q_f32(dh2_next + j)));
            L2.backward_step(k, dh2, dc2_next, dh2_next, db2, dlng2);

            alignas(64) F dh1[NH];
            for (int j = 0; j < NH; j += 4)
                vst1q_f32(dh1 + j, vaddq_f32(vld1q_f32(dho + j), vld1q_f32(dh1_next + j)));
            matvec_t_acc<NH>(Wx2, L2.da_buf[k], dh1, G3);
            L1.backward_step(k, dh1, dc1_next, dh1_next, db1, dlng1);
        }

        constexpr F beta1 = 0.9f, beta2 = ADAM_BETA2, eps2 = 1e-12f;
        F lr = base_lr / sqrtf(1.0f + F(step_num) * LR_DECAY);
        F bc1 = 1.0f - powf(beta1, F(min(step_num, 1000u)));
        F bc2 = 1.0f - powf(beta2, F(min(step_num, 10000u)));
        F lr_t = lr * sqrtf(bc2) / bc1;
        F invT = 1.0f / F(T);

        const F* ho_ptrs[T];
        const F* h1_ptrs[T];
        for (int k = 0; k < T; k++) { ho_ptrs[k] = hout_buf[k]; h1_ptrs[k] = L1.h_buf[k]; }

        fused_gemm_adam<NH, T>(Wy, m_Wy, v_Wy, &dz_buf[0][0], V, ho_ptrs, V, lr_t, beta1, beta2, eps2, invT);
        adam_update_vec(by, m_by, v_by, dby, V, lr_t, beta1, beta2, eps2, invT);

        L2.update_weights(lr_t, beta1, beta2, eps2, invT, db2, dlng2);
        fused_gemm_adam<NH, T>(Wx2, m_Wx2, v_Wx2, &L2.da_buf[0][0], G3, h1_ptrs, G3, lr_t, beta1, beta2, eps2, invT);
        L1.update_weights(lr_t, beta1, beta2, eps2, invT, db1, dlng1);

        alignas(64) F demb[T][WE_IN];
        const F* e_ptrs[T];
        for (int k = 0; k < T; k++) {
            memset(demb[k], 0, sizeof(F) * WE_IN);
            matvec_t_acc<WE_IN>(We, L1.da_buf[k], demb[k], G3);
            e_ptrs[k] = emb_buf[k];
        }
        fused_gemm_adam<WE_IN, T>(We, m_We, v_We, &L1.da_buf[0][0], G3, e_ptrs, G3, lr_t, beta1, beta2, eps2, invT);

        for (int sl = 0; sl < NS; sl++) {
            U uniq[T]; alignas(64) F acc[T][WD]; int nu = 0;
            for (int k = 0; k < T; k++) {
                U id = id_buf[k][sl]; int fi = -1;
                for (int u = 0; u < nu; u++) if (uniq[u] == id) { fi = u; break; }
                const F* gx = demb[k] + sl * WD;
                if (fi < 0) { fi = nu++; uniq[fi] = id; memcpy(acc[fi], gx, sizeof(F) * WD); }
                else for (int d = 0; d < WD; d += 4)
                    vst1q_f32(acc[fi] + d, vaddq_f32(vld1q_f32(acc[fi] + d), vld1q_f32(gx + d)));
            }
            for (int u = 0; u < nu; u++) {
                U id = uniq[u]; st_s[sl][id]++;
                F b1x = 1.0f - powf(beta1, F(min(st_s[sl][id], 1000u)));
                F b2x = 1.0f - powf(beta2, F(min(st_s[sl][id], 10000u)));
                F lrx = lr * 1.5f * sqrtf(b2x) / b1x;
                adam_update_vec(&E_slot[sl][id * WD], &m_Es[sl][id * WD], &v_Es[sl][id * WD], acc[u], WD, lrx, beta1, beta2, eps2, invT);
            }
        }

        int uniq_x[T], n_uniq = 0;
        for (int k = 0; k < T; k++) {
            int x = in_x[k], idx = -1;
            for (int u = 0; u < n_uniq; u++) if (uniq_x[u] == x) { idx = u; break; }
            if (idx < 0) { idx = n_uniq++; uniq_x[idx] = x; memcpy(dWx_rows[idx], L1.da_buf[k], sizeof(F) * G3); }
            else for (int r = 0; r < G3; r += 4)
                vst1q_f32(dWx_rows[idx] + r, vaddq_f32(vld1q_f32(dWx_rows[idx] + r), vld1q_f32(L1.da_buf[k] + r)));
        }
        for (int u = 0; u < n_uniq; u++) {
            int x = uniq_x[u]; wx_step[x]++;
            F bc1x = 1.0f - powf(beta1, F(min(wx_step[x], 1000u)));
            F bc2x = 1.0f - powf(beta2, F(min(wx_step[x], 10000u)));
            F lr_tx = lr * sqrtf(bc2x) / bc1x;
            adam_update_vec(Wx1 + x * G3, m_Wx1 + x * G3, v_Wx1 + x * G3, dWx_rows[u], G3, lr_tx, beta1, beta2, eps2, invT);
        }

        L1.carry_state();
        L2.carry_state();
        pos = 0;
    }
};

