/* One exact block of coordinate updates for one-vs-rest hinge losses.
   The caller adds a constant feature of value one to the Gram matrix. */
#include <stdint.h>
#include <stddef.h>
#include <math.h>

void dual_block(const float *gram, float *scores, const int32_t *labels,
                float *alpha, float *delta, int n, int k, float cost) {
    for (int i = 0; i < n; ++i) {
        const float diag = gram[(size_t)i*n+i];
        float *di = delta + (size_t)i*k;
        for (int c = 0; c < k; ++c) {
            size_t t = (size_t)i*k+c;
            float y = (labels[i] == c) ? 1.f : -1.f;
            float updated = fminf(cost, fmaxf(0.f, alpha[t] + (1.f-y*scores[t])/diag));
            di[c] = y*(updated-alpha[t]);
            alpha[t] = updated;
        }
        for (int j = i+1; j < n; ++j) {
            float g = gram[(size_t)i*n+j];
            float *sj = scores + (size_t)j*k;
            for (int c = 0; c < k; ++c) sj[c] += g*di[c];
        }
    }
}
