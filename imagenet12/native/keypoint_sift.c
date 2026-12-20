/* One VLFeat dominant orientation per DoG keypoint, followed by spatially balanced retention. */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <vl/sift.h>

typedef struct {
    float frame[4];
    float descriptor[128];
    int cell;
    int ordinal;
} Candidate;

static int compare(const void *left, const void *right) {
    const Candidate *a = left, *b = right;
    if (a->cell != b->cell) return a->cell - b->cell;
    if (a->frame[2] != b->frame[2]) return a->frame[2] > b->frame[2] ? -1 : 1;
    if (a->frame[0] != b->frame[0]) return a->frame[0] < b->frame[0] ? -1 : 1;
    if (a->frame[1] != b->frame[1]) return a->frame[1] < b->frame[1] ? -1 : 1;
    return a->ordinal - b->ordinal;
}

int keypoint_sift(const float *pixels, int width, int height, int limit, float *frames, float *roots) {
    if (width < 16 || height < 16 || limit <= 0) return -1;
    VlSiftFilt *filter = vl_sift_new(width, height, -1, 3, 0);
    if (!filter) return -1;
    vl_sift_set_peak_thresh(filter, 3.);
    vl_sift_set_edge_thresh(filter, 10.);
    Candidate *items = NULL;
    int count = 0, capacity = 0;
    int status = vl_sift_process_first_octave(filter, pixels);
    while (status == VL_ERR_OK) {
        vl_sift_detect(filter);
        const VlSiftKeypoint *keys = vl_sift_get_keypoints(filter);
        const int n = vl_sift_get_nkeypoints(filter);
        for (int i = 0; i < n; ++i) {
            double angles[4];
            if (vl_sift_calc_keypoint_orientations(filter, angles, &keys[i]) == 0) continue;
            if (count == capacity) {
                int next = capacity ? capacity * 2 : 128;
                Candidate *buffer = realloc(items, (size_t)next * sizeof(*items));
                if (!buffer) { free(items); vl_sift_delete(filter); return -2; }
                items = buffer;
                capacity = next;
            }
            Candidate *v = &items[count];
            v->ordinal = count;
            v->frame[0] = keys[i].x; v->frame[1] = keys[i].y;
            v->frame[2] = keys[i].sigma; v->frame[3] = (float)angles[0];
            int x = (int)(4 * keys[i].x / width), y = (int)(4 * keys[i].y / height);
            if (x < 0 || x >= 4 || y < 0 || y >= 4) continue;
            v->cell = 4*y+x;
            /* VLFeat can return at the octave border before clearing the output. */
            memset(v->descriptor, 0, sizeof(v->descriptor));
            vl_sift_calc_keypoint_descriptor(filter, v->descriptor, &keys[i], angles[0]);
            double sum = 0.;
            for (int k = 0; k < 128; ++k) sum += v->descriptor[k];
            if (!(sum > 0.)) continue;
            for (int k = 0; k < 128; ++k) v->descriptor[k] = (float)sqrt(v->descriptor[k]/sum);
            ++count;
        }
        status = vl_sift_process_next_octave(filter);
    }
    vl_sift_delete(filter);
    if (status != VL_ERR_EOF) { free(items); return -3; }
    if (count > 1) qsort(items, (size_t)count, sizeof(*items), compare);
    int offset[17] = {0}, cursor[16];
    for (int i = 0; i < count; ++i) ++offset[items[i].cell+1];
    for (int k = 0; k < 16; ++k) offset[k+1] += offset[k];
    memcpy(cursor, offset, sizeof(cursor));
    int used = 0;
    while (used < limit && used < count) {
        for (int k = 0; k < 16 && used < limit; ++k) {
            if (cursor[k] == offset[k+1]) continue;
            const Candidate *v = &items[cursor[k]++];
            memcpy(frames + 4*used, v->frame, 4*sizeof(float));
            memcpy(roots + 128*used, v->descriptor, 128*sizeof(float));
            ++used;
        }
    }
    free(items);
    return used;
}
