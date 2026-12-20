/* Group the two VLFeat Fisher moments without changing the classifier's coordinate order. */
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

int normalize_fisher_components(const float *input, float *output, size_t rows,
                                size_t channels, size_t components, size_t width,
                                const int32_t *offsets, int scrambled, double floor_norm) {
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
            const int32_t *shift = offsets + channel * width;
            memset(energy, 0, components * sizeof(double));
            for (size_t k = 0; k < components; k++) {
                double total = 0;
                for (size_t j = 0; j < width; j++) {
                    size_t i = k * width + j;
                    double a = first[i], b = second[i];
                    double pair_energy = a*a + b*b;
                    if (scrambled) {
                        size_t group = k + (size_t)shift[j];
                        if (group >= components) group -= components;
                        energy[group] += pair_energy;
                    } else {
                        total += pair_energy;
                    }
                }
                if (!scrambled) energy[k] = total;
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
                    size_t i = k * width + j, group = k;
                    if (scrambled) {
                        group += (size_t)shift[j];
                        if (group >= components) group -= components;
                    }
                    output[base + i] = (float)(first[i] * gain[group]);
                    output[base + moment + i] = (float)(second[i] * gain[group]);
                }
            }
        }
    }
    free(energy);
    free(gain);
    return 0;
}
