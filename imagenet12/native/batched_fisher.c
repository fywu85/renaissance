/* Batched soft Fisher coding for VLFeat 0.9.21 on x86-64.
 * The upstream Mahalanobis dispatch determines the reduction order. Tiling
 * bounds posterior storage and preserves patch order for every statistic.
 * Compare vl/gmm.c, vl/fisher.c and vl/mathop_sse2.c in the upstream BSD release.
 */
#include <fenv.h>
#include <math.h>
#include <immintrin.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <vl/mathop.h>

/* Eight independent patches share AVX2 lanes. Each patch retains upstream's
 * four sums over coordinates 0,4,..., 1,5,... and its exact SSE2 final reduction. */
extern float _vl_distance_mahalanobis_sq_sse2_f(vl_size,const float *,const float *,const float *) __attribute__((weak));

__attribute__((target("avx2")))
static void distances66(const float *packed, const float *mean, const float *inv, float result[8]) {
    __m256 sums[4];
    for (size_t lane = 0; lane < 4; lane++) sums[lane] = _mm256_setzero_ps();
    for (size_t block = 0; block < 64; block += 4) {
        #pragma GCC unroll 4
        for (size_t lane = 0; lane < 4; lane++) {
            size_t j = block+lane;
            __m256 x = _mm256_loadu_ps(packed + j*8);
            __m256 diff = _mm256_sub_ps(x, _mm256_set1_ps(mean[j]));
            __m256 term = _mm256_mul_ps(_mm256_mul_ps(diff,diff), _mm256_set1_ps(inv[j]));
            sums[lane] = _mm256_add_ps(sums[lane], term);
        }
    }
    __m256 v = _mm256_add_ps(_mm256_add_ps(sums[0],sums[2]),_mm256_add_ps(sums[1],sums[3]));
    for (size_t j = 64; j < 66; j++) {
        __m256 diff = _mm256_sub_ps(_mm256_loadu_ps(packed+j*8),_mm256_set1_ps(mean[j]));
        v = _mm256_add_ps(v,_mm256_mul_ps(_mm256_mul_ps(diff,diff),_mm256_set1_ps(inv[j])));
    }
    _mm256_storeu_ps(result,v);
}

int streamed_fisher(float *out, const float *data, size_t n, size_t d,
                    const float *mu, const float *variance, const float *prior,
                    size_t k, size_t tile) {
    if (!n || !d || !k || !tile) return -1;
    float *inv = malloc(k*d*sizeof(*inv));
    float *scale = malloc(k*d*sizeof(*scale));
    double *base = malloc(k*sizeof(*base));
    float *post = malloc(tile*k*sizeof(*post));
    float *peak = malloc(tile*sizeof(*peak));
    if (!inv || !scale || !base || !post || !peak) {
        free(inv); free(scale); free(base); free(post); free(peak);
        return -2;
    }
    VlFloatVector3ComparisonFunction dist = vl_get_vector_3_comparison_function_f(VlDistanceMahalanobis);
    const int vectorized = d == 66 && __builtin_cpu_supports("avx2")
        && _vl_distance_mahalanobis_sq_sse2_f && dist == _vl_distance_mahalanobis_sq_sse2_f;
    const int round_to_nearest = fegetround() == FE_TONEAREST;
    float normal = (d / 2.0) * log(2.0 * VL_PI);
    for (size_t c = 0; c < k; c++) {
        float log_prior = prior[c] < 1e-6 ? -INFINITY : log(prior[c]);
        float log_det = 0;
        for (size_t j = 0; j < d; j++) {
            size_t a = c*d+j;
            log_det += log(variance[a]);
            inv[a] = 1.0f / variance[a];
            scale[a] = sqrt(1.0 / variance[a]);
        }
        base[c] = (log_prior - normal) - 0.5 * log_det;
    }
    memset(out, 0, 2*k*d*sizeof(*out));
    for (size_t start = 0; start < n; start += tile) {
        const size_t rows = n-start < tile ? n-start : tile;
        for (size_t r = 0; r < rows; r++) peak[r] = -INFINITY;
        size_t vector_rows = vectorized ? rows - rows % 8 : 0;
        for (size_t r = 0; r < vector_rows; r += 8) {
            float packed[66*8], values[8];
            for (size_t j = 0; j < 66; j++)
                for (size_t h = 0; h < 8; h++)
                    packed[j*8+h] = data[(start+r+h)*d+j];
            for (size_t c = 0; c < k; c++) {
                distances66(packed, mu+c*d, inv+c*d, values);
                for (size_t h = 0; h < 8; h++) {
                    float p = base[c] - 0.5 * values[h];
                    post[(r+h)*k+c] = p;
                    if (p > peak[r+h]) peak[r+h] = p;
                }
            }
        }
        for (size_t c = 0; c < k; c++) {
            const float *center = mu + c*d, *precision = inv + c*d;
            for (size_t r = vector_rows; r < rows; r++) {
                float p = base[c] - 0.5 * dist(d, data+(start+r)*d, center, precision);
                post[r*k+c] = p;
                if (p > peak[r]) peak[r] = p;
            }
        }
        for (size_t r = 0; r < rows; r++) {
            float sum = 0;
            float *row = post+r*k;
            for (size_t c = 0; c < k; c++) {
                float shift = row[c] - peak[r];
                /* exp(-105) rounds to zero in IEEE binary32, including subnormals. */
                float p = round_to_nearest && shift < -105.0f ? 0.0f : (float)exp(shift);
                row[c] = p;
                sum += p;
            }
            const float *x = data+(start+r)*d;
            for (size_t c = 0; c < k; c++) {
                float p = row[c] / sum;
                if (p < 1e-6 || prior[c] < 1e-6) continue;
                float *u = out + c*d, *v = out + (k+c)*d;
                const float *center = mu+c*d, *sigma = scale+c*d;
                for (size_t j = 0; j < d; j++) {
                    float diff = (x[j] - center[j]) * sigma[j];
                    u[j] += p * diff;
                    v[j] += p * (diff * diff - 1);
                }
            }
        }
    }
    for (size_t c = 0; c < k; c++) {
        if (prior[c] < 1e-6) continue;
        float a = 1 / (n * sqrt(prior[c])), b = 1 / (n * sqrt(2*prior[c]));
        for (size_t j = 0; j < d; j++) {
            out[c*d+j] *= a;
            out[(k+c)*d+j] *= b;
        }
    }
    float norm = 0;
    for (size_t i = 0; i < 2*k*d; i++) {
        float value = out[i];
        out[i] = value >= 0 ? vl_sqrt_f(value) : -vl_sqrt_f(-value);
        norm += out[i]*out[i];
    }
    norm = vl_sqrt_f(norm);
    if (norm < 1e-12) norm = 1e-12;
    for (size_t i = 0; i < 2*k*d; i++) out[i] /= norm;
    free(inv); free(scale); free(base); free(post); free(peak);
    return 0;
}
