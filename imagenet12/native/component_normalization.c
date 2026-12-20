/* Group the two VLFeat Fisher moments without changing the classifier's coordinate order. */
#include <math.h>
#include <stddef.h>
#include <stdlib.h>

int normalize_fisher_pairs(const float *input, float *output, size_t rows,
                                size_t channels, size_t components, size_t width,
                                double floor_norm) {
    if (!rows || !channels || !components || !width || !(floor_norm > 0)) return 1;
    double *energy = malloc(components * sizeof(double));
    double *gain = malloc(components * sizeof(double));
    if (!energy || !gain) {
        free(energy);
        free(gain);
        return 2;
    }
    const size_t moment = components * width;
    for (size_t row = 0; row < rows; row++) {
        for (size_t channel = 0; channel < channels; channel++) {
            const size_t base = (row * channels + channel) * (2 * moment);
            const float *first = input + base, *second = first + moment;
            for (size_t k = 0; k < components; k++) {
                double total = 0;
                for (size_t j = 0; j < width; j++) {
                    size_t i = k * width + j;
                    double a = first[i], b = second[i];
                    double pair_energy = a*a + b*b;
                    total += pair_energy;
                }
                energy[k] = total;
            }
            double norm2 = 0;
            for (size_t k = 0; k < components; k++) {
                gain[k] = 1.0 / fmax(sqrt(energy[k]), floor_norm);
                norm2 += energy[k] * gain[k] * gain[k];
            }
            double channel_scale = norm2 > 0 ? 1.0 / sqrt(norm2) : 0.0;
            for (size_t k = 0; k < components; k++) gain[k] *= channel_scale;
            for (size_t k = 0; k < components; k++) {
                for (size_t j = 0; j < width; j++) {
                    size_t i = k * width + j;
                    output[base + i] = (float)(first[i] * gain[k]);
                    output[base + moment + i] = (float)(second[i] * gain[k]);
                }
            }
        }
    }
    free(energy);
    free(gain);
    return 0;
}
