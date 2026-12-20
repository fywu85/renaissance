#include <string.h>
#include <vl/dsift.h>

/* RGB cells and SIFT bins share patch origins. Six-pixel bins put the
   discrete DSIFT centre half a pixel to the right/below the cell centroid. */
int dense(const float *gray, int w, int h, int step, float *out, int capacity) {
    const int bin = 6;
    VlDsiftFilter *f = vl_dsift_new_basic(w, h, step, bin);
    vl_dsift_set_flat_window(f, VL_TRUE);
    vl_dsift_set_bounds(f, 3, 3, w - 3, h - 3);
    int n = vl_dsift_get_keypoint_num(f);
    if (n != capacity || vl_dsift_get_descriptor_size(f) != 128) {
        vl_dsift_delete(f);
        return -1;
    }
    vl_dsift_process(f, gray);
    memcpy(out, vl_dsift_get_descriptors(f), (size_t)n * 128 * sizeof(float));
    vl_dsift_delete(f);
    return n;
}
