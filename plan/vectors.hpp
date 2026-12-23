#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#elif defined(__x86_64__)
#include <emmintrin.h>

// Probability updates must use the same floating-point build on both sides.
using float32x4_t = __m128;
using int32x4_t = __m128i;
inline __m128 vdupq_n_f32(float x) { return _mm_set1_ps(x); }
inline __m128i vdupq_n_s32(int x) { return _mm_set1_epi32(x); }
inline __m128 vld1q_f32(const float *x) { return _mm_loadu_ps(x); }
inline void vst1q_f32(float *x, __m128 a) { _mm_storeu_ps(x,a); }
inline __m128 vaddq_f32(__m128 a,__m128 b) { return _mm_add_ps(a,b); }
inline __m128 vsubq_f32(__m128 a,__m128 b) { return _mm_sub_ps(a,b); }
inline __m128 vmulq_f32(__m128 a,__m128 b) { return _mm_mul_ps(a,b); }
inline __m128 vfmaq_f32(__m128 a,__m128 b,__m128 c) { return _mm_add_ps(a,_mm_mul_ps(b,c)); }
inline __m128 vminq_f32(__m128 a,__m128 b) { return _mm_min_ps(a,b); }
inline __m128 vmaxq_f32(__m128 a,__m128 b) { return _mm_max_ps(a,b); }
inline __m128 vnegq_f32(__m128 x) { return _mm_sub_ps(_mm_setzero_ps(),x); }
inline __m128 vrndnq_f32(__m128 x) { return _mm_cvtepi32_ps(_mm_cvtps_epi32(x)); }
inline __m128i vcvtq_s32_f32(__m128 x) { return _mm_cvttps_epi32(x); }
inline __m128i vaddq_s32(__m128i a,__m128i b) { return _mm_add_epi32(a,b); }
inline __m128i vshlq_n_s32(__m128i a,int shift) { return _mm_sll_epi32(a,_mm_cvtsi32_si128(shift)); }
inline __m128 vreinterpretq_f32_s32(__m128i x) { return _mm_castsi128_ps(x); }
inline __m128 vrecpeq_f32(__m128 x) { return _mm_rcp_ps(x); }
inline __m128 vrecpsq_f32(__m128 a,__m128 b) { return _mm_sub_ps(_mm_set1_ps(2),_mm_mul_ps(a,b)); }
inline __m128 vrsqrteq_f32(__m128 x) { return _mm_rsqrt_ps(x); }
inline __m128 vrsqrtsq_f32(__m128 a,__m128 b) {
    return _mm_mul_ps(_mm_set1_ps(0.5f), _mm_sub_ps(_mm_set1_ps(3),_mm_mul_ps(a,b)));
}
inline __m128 vpaddq_f32(__m128 a,__m128 b) {
    return _mm_add_ps(_mm_shuffle_ps(a,b,_MM_SHUFFLE(2,0,2,0)),
                      _mm_shuffle_ps(a,b,_MM_SHUFFLE(3,1,3,1)));
}
inline float vaddvq_f32(__m128 x) {
    auto y=vpaddq_f32(x,x);
    return _mm_cvtss_f32(vpaddq_f32(y,y));
}
inline float vmaxvq_f32(__m128 x) {
    auto y=_mm_max_ps(x,_mm_movehl_ps(x,x));
    return _mm_cvtss_f32(_mm_max_ss(y,_mm_shuffle_ps(y,y,1)));
}
#else
#error "Build for x86-64 or ARM64"
#endif
