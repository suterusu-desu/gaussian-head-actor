// SPDX-License-Identifier: MIT
// Read the unmodified center draw's sorted 16x16 tiles. Each thread
// integrates two rays. All occluding carriers participate in transmission.
// The original center draw remains authoritative for covered area.
namespace {
struct Footprint {
    float x, y, a, b, c, peak;
    int slot;
};

struct Ray {
    float red = 0.f, green = 0.f, blue = 0.f;
    float mass = 0.f, transmittance = 1.f;
};

__device__ __forceinline__ void sample(
    Ray& result, int x, int y, const Footprint& g,
    const float* slope, const float* inverse, const float* light
) {
    const float dx = (x + .5f) - g.x;
    const float dy = (y + .5f) - g.y;
    const float power = .5f * (g.a * dx * dx + g.c * dy * dy) + g.b * dx * dy;
    // Match the exposure raster's arithmetic at the discrete opacity
    // threshold. An ulp of disagreement can retain or drop a whole hit.
    const float alpha = fminf(.999f, g.peak * __expf(-power));
    if (power < 0.f || alpha < 1.f / 255.f) return;
    const float weight = result.transmittance * alpha;
    result.transmittance *= 1.f - alpha;
    if (result.transmittance <= 1.e-4f || g.slot < 0) return;

    const float mu = dx * slope[2 * g.slot] + dy * slope[2 * g.slot + 1];
    const float inv = inverse[g.slot];
    const float edge[] = {-1.40f, -.83f, -.43f, -.15f, .15f, .43f, .83f, 1.40f};
    const float* band = light + 27 * g.slot;
    float previous = 0.f, r = 0.f, green = 0.f, b = 0.f;
    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        const float next = i < 8 ? normcdff((edge[i] - mu) * inv) : 1.f;
        const float fraction = next - previous;
        r += fraction * band[3 * i];
        green += fraction * band[3 * i + 1];
        b += fraction * band[3 * i + 2];
        previous = next;
    }
    result.red += r * weight;
    result.green += green * weight;
    result.blue += b * weight;
    result.mass += weight;
}
}

extern "C" __global__ void fiber_integral(
    int threads, const int* sizes, const int* offsets, const int* sorted,
    const float* xy, const float* q, const float* opacity, const int* lookup,
    const float* slope, const float* inverse, const float* light,
    const float* target, float* image, float* error
) {
    constexpr int step = 128;
    __shared__ Footprint cache[step];
    const int tid = threadIdx.x, tile = blockIdx.x;
    const int width = sizes[0], height = sizes[1], entries = sizes[2];
    const int cols = (width + 15) / 16;
    const int x = (tile % cols) * 16 + tid % 16;
    const int top = (tile / cols) * 16 + tid / 16;
    const int stop = tile + 1 < threads / step ? offsets[tile + 1] : entries;
    Ray rays[2];
    float mass[2];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int y = top + 8 * i;
        mass[i] = x < width && y < height ? target[y * width + x] : 0.f;
    }
    for (int begin = offsets[tile]; begin < stop; begin += step) {
        const bool live = (mass[0] > 0.f && rays[0].transmittance > 1.e-4f)
                       || (mass[1] > 0.f && rays[1].transmittance > 1.e-4f);
        if (__syncthreads_count(live) == 0) break;
        if (begin + tid < stop) {
            const int j = sorted[begin + tid];
            cache[tid] = {xy[2*j], xy[2*j+1], q[3*j], q[3*j+1], q[3*j+2],
                          opacity[j], lookup[j]};
        }
        __syncthreads();
        if (!live) continue;
        const int count = min(stop - begin, step);
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (mass[i] <= 0.f) continue;
            for (int k = 0; k < count && rays[i].transmittance > 1.e-4f; ++k) {
                sample(rays[i], x, top + i * 8, cache[k], slope, inverse, light);
            }
        }
    }
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int y = top + 8 * i;
        if (x >= width || y >= height) continue;
        const int pixel = y * width + x;
        const Ray& r = rays[i];
        const float scale = r.mass > 1.e-14f ? mass[i] / r.mass : 0.f;
        image[3 * pixel] = r.red * scale;
        image[3 * pixel + 1] = r.green * scale;
        image[3 * pixel + 2] = r.blue * scale;
        error[pixel] = fabsf(r.mass - mass[i]);
    }
}
