// Visibility for calibrated pinhole cameras and ordered EWA tiles.
// Positive camera depth sorts lexicographically by float bits then face ID.
// Foreground color and remaining transmission are differentiable.
// Tile layout is the unpacked one-camera gsplat intersection order.

extern "C" __global__ void idbuffer(const float3 *__restrict__ camera,
                                    const int3 *__restrict__ faces, int nf,
                                    int w, int h,
                                    unsigned long long *__restrict__ out) {
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= nf)
    return;
  int3 ff = faces[k];
  float3 a = camera[ff.x], b = camera[ff.y], c = camera[ff.z];
  if (!isfinite(a.x + a.y + a.z + b.x + b.y + b.z + c.x + c.y + c.z))
    return;
  if (fminf(fminf(a.z, b.z), c.z) < 1.f)
    return;
  int x0 = max(0, (int)ceilf(fminf(a.x, fminf(b.x, c.x)) - .5f));
  int y0 = max(0, (int)ceilf(fminf(a.y, fminf(b.y, c.y)) - .5f));
  int x1 = min(w - 1, (int)floorf(fmaxf(a.x, fmaxf(b.x, c.x)) - .5f));
  int y1 = min(h - 1, (int)floorf(fmaxf(a.y, fmaxf(b.y, c.y)) - .5f));
  if (x0 > x1 || y0 > y1)
    return;
  float bx = b.x - a.x, by = b.y - a.y, cx = c.x - a.x, cy = c.y - a.y;
  float den = bx * cy - cx * by;
  if (fabsf(den) < 1e-9f)
    return;
  float inv = 1.f / den;
  for (int y = y0; y <= y1; ++y) {
    float hy = (float)y + .5f - a.y;
    for (int x = x0; x <= x1; ++x) {
      float hx = (float)x + .5f - a.x;
      float u = (hx * cy - hy * cx) * inv, v = (hy * bx - hx * by) * inv;
      if (u < -1e-6f || v < -1e-6f || u + v > 1.000001f)
        continue;
      float z = 1.f / ((1.f - u - v) / a.z + u / b.z + v / c.z);
      unsigned long long code =
          ((unsigned long long)__float_as_uint(z) << 32u) |
          ((unsigned int)(k + 1));
      atomicMin(out + y * w + x, code);
    }
  }
}

struct Site {
  float2 uv;
  float3 a;
  float3 c;
  float o, z;
  int id;
};
extern "C" __global__ void
blend(const float2 *xy, const float3 *quad, const float3 *rgb,
      const float *opacity, const float *depth, const int *list,
      const int *offsets, int n, int w, int h, const float *surface,
      float3 *col, float *transmission, int backward, const float3 *dc,
      const float *dt, float2 *gxy, float3 *gq, float3 *gc, float *go,
      float2 *absgrad) {
  int ix = blockIdx.x, iy = blockIdx.y;
  int x = ix * 16 + (threadIdx.x % 16), y = iy * 16 + (threadIdx.x / 16);
  int pid = y * w + x;
  int tid = iy * gridDim.x + ix;
  int first = offsets[tid],
      last = (tid + 1 == gridDim.x * gridDim.y) ? n : offsets[tid + 1];
  bool done = x >= w || y >= h;
  float Z = done ? 0.f : surface[pid];
  float3 c = make_float3(0.f, 0.f, 0.f);
  float3 g = c, tail = c;
  float T = 1.f, tau = 0.f;
  if (backward && !done) {
    g = dc[pid];
    tail = col[pid];
    tau = dt[pid] * transmission[pid];
  }
  __shared__ Site buf[256];
  for (int batch = first; batch < last; batch += 256) {
    if (__syncthreads_count(!done) == 0)
      break;
    int j = batch + threadIdx.x;
    if (j < last) {
      int i = list[j];
      buf[threadIdx.x] = Site{xy[i], quad[i], rgb[i], opacity[i], depth[i], i};
    }
    __syncthreads();
    if (done)
      continue;
    int limit = min(last - batch, 256);
    for (int k = 0; k < limit; k++) {
      const Site &s = buf[k];
      if (s.z >= Z) {
        done = true;
        break;
      }
      float dx = s.uv.x - x - .5f, dy = s.uv.y - y - .5f;
      float fac = .5f * (s.a.x * dx * dx + s.a.z * dy * dy) + s.a.y * dx * dy;
      float density = __expf(-fac);
      float a = fminf(.999f, s.o * density);
      if (fac < 0.f || a < 1.f / 255.f)
        continue;
      float t = T * (1.f - a);
      if (t <= 1.e-4f) {
        done = true;
        break;
      }
      float v = T * a;
      c.x += v * s.c.x;
      c.y += v * s.c.y;
      c.z += v * s.c.z;
      if (backward) {
        int i = s.id;
        atomicAdd(&gc[i].x, v * g.x);
        atomicAdd(&gc[i].y, v * g.y);
        atomicAdd(&gc[i].z, v * g.z);
        if (s.o * density < .999f) {
          float da = T * (s.c.x * g.x + s.c.y * g.y + s.c.z * g.z) -
                     ((tail.x - c.x) * g.x + (tail.y - c.y) * g.y +
                      (tail.z - c.z) * g.z + tau) /
                         (1.f - a);
          atomicAdd(&go[i], da * density);
          float ds = -da * a;
          float gx = ds * (s.a.x * dx + s.a.y * dy),
                gy = ds * (s.a.z * dy + s.a.y * dx);
          atomicAdd(&gxy[i].x, gx);
          atomicAdd(&gxy[i].y, gy);
          atomicAdd(&absgrad[i].x, fabsf(gx));
          atomicAdd(&absgrad[i].y, fabsf(gy));
          atomicAdd(&gq[i].x, ds * .5f * dx * dx);
          atomicAdd(&gq[i].y, ds * dx * dy);
          atomicAdd(&gq[i].z, ds * .5f * dy * dy);
        }
      }
      T = t;
    }
  }
  if (!backward && x < w && y < h) {
    col[pid] = c;
    transmission[pid] = T;
  }
}

extern "C" __global__ void arcs(const float3 *pts, const int count,
                                const float3 *anchors, const int N,
                                float2 *result) {
  int p = blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= count)
    return;
  float3 q = pts[p];
  float ret[2];
  for (int s = 0; s < 2; s++) {
    float m = 1e6f;
    float3 a = anchors[s * N];
    for (int j = 1; j < N; j++) {
      float3 b = anchors[s * N + j];
      float u = b.x - a.x, v = b.y - a.y, w = b.z - a.z;
      float x = q.x - a.x, y = q.y - a.y, z = q.z - a.z;
      float d = fmaxf(u * u + v * v + w * w, 1.e-10f);
      float t = fminf(1.f, fmaxf(0.f, (x * u + y * v + z * w) / d));
      // Interpolate a normalized chord on the sphere. Project back
      // onto the globe before computing the angular separation.
      float len = rsqrtf(fmaxf(1.e-4f, 1.f - t * (1.f - t) * d));
      float X = q.x - (a.x + t * u) * len;
      float Y = q.y - (a.y + t * v) * len;
      float Z = q.z - (a.z + t * w) * len;
      m = fminf(m, X * X + Y * Y + Z * Z);
      a = b;
    }
    ret[s] = sqrtf(m);
  }
  result[p] = make_float2(ret[0], ret[1]);
}

extern "C" __global__ void shade(const float3 *pts, const float3 *rays,
                                 const int count, const int ns, const float3 *x,
                                 const float *R, const float *op,
                                 float *transmission) {
  int thread = blockIdx.x * blockDim.x + threadIdx.x;
  if (thread >= count)
    return;
  float3 p = pts[thread], d = rays[thread];
  float through = 1.f;
  for (int i = 0; i < ns; i++) {
    float3 o = x[i];
    float a = o.x - p.x, b = o.y - p.y, c = o.z - p.z;
    float dd = a * d.x + b * d.y + c * d.z;
    if (dd < .03f || dd > 17.f)
      continue;
    if (a * a + b * b + c * c - dd * dd > 3.5f)
      continue;
    float u = 0, v = 0, w = 0;
    const float *M = R + 9 * i;
#pragma unroll
    for (int j = 0; j < 3; j++) {
      float k = M[j * 3] * a + M[j * 3 + 1] * b + M[j * 3 + 2] * c;
      float t = M[j * 3] * d.x + M[j * 3 + 1] * d.y + M[j * 3 + 2] * d.z;
      u += k * k;
      v += k * t;
      w += t * t;
    }
    float sep = fmaxf(0.f, u - v * v / w);
    if (sep < 13.f && v > 0.f)
      through *= 1.f - fminf(.999f, op[i] * __expf(-.5f * sep));
  }
  transmission[thread] = through;
}

__device__ float3 project_bite(float3 x, const float *s, float size,
                               float center) {
  // Coordinates are centered and normalized by the fitted shadow volume.
  return make_float3((s[0] * x.x + s[1] * x.y + s[2] * x.z) * size + center,
                     (s[3] * x.x + s[4] * x.y + s[5] * x.z) * size + center,
                     2.f + s[6] * x.x + s[7] * x.y + s[8] * x.z);
}
extern "C" __global__ void shadow(const float3 *__restrict__ v,
                                  const int3 *__restrict__ tri,
                                  const float *__restrict__ basis, int n,
                                  int side, int span,
                                  unsigned int *__restrict__ zbuf) {
  float scale = .5f * side;
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= n)
    return;
  int l = blockIdx.y;
  int3 f = tri[k];
  const float *R = basis + l * 9;
  float3 a = project_bite(v[f.x], R, scale, side * .5f);
  float3 b = project_bite(v[f.y], R, scale, side * .5f);
  float3 c = project_bite(v[f.z], R, scale, side * .5f);
  float bx = b.x - a.x, by = b.y - a.y, cx = c.x - a.x, cy = c.y - a.y;
  float den = bx * cy - cx * by;
  if (fabsf(den) < 1.e-8f)
    return;
  float inv = 1.f / den;
  int x0 = max(0, (int)ceilf(fminf(a.x, fminf(b.x, c.x)) - .5f));
  int y0 = max(0, (int)ceilf(fminf(a.y, fminf(b.y, c.y)) - .5f));
  int x1 = min(side - 1, (int)floorf(fmaxf(a.x, fmaxf(b.x, c.x)) - .5f));
  int y1 = min(side - 1, (int)floorf(fmaxf(a.y, fmaxf(b.y, c.y)) - .5f));
  unsigned int *layer = zbuf + side * side * l;
  for (int y = y0; y <= y1; y++) {
    float dy = y + .5f - a.y;
    for (int x = x0; x <= x1; x++) {
      float dx = x + .5f - a.x;
      float u = (dx * cy - dy * cx) * inv, w = (dy * bx - dx * by) * inv;
      if (u >= -0.000002f && w >= -0.000002f && u + w <= 1.000002f) {
        float d = a.z + u * (b.z - a.z) + w * (c.z - a.z);
        atomicMin(layer + y * side + x, __float_as_uint(d));
      }
    }
  }
}
extern "C" __global__ void pcf(const float3 *__restrict__ v,
                               const float3 *__restrict__ normal,
                               const float *__restrict__ basis, int n, int side,
                               int span, const float *__restrict__ zbuf,
                               float *__restrict__ output) {
  float scale = .5f * side;
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= n)
    return;
  int l = blockIdx.y;
  const float *R = basis + l * 9;
  float3 a = project_bite(v[k], R, scale, side * .5f), N = normal[k];
  float cos = fabsf(R[6] * N.x + R[7] * N.y + R[8] * N.z);
  float offset = .095f / span + (.64f / scale) * (1.f - cos);
  float u = a.x - .5f, w = a.y - .5f;
  int i = (int)floorf(u), j = (int)floorf(w);
  u -= i;
  w -= j;
  float val = 0;
  const float *layer = zbuf + side * side * l;
  if (i >= 0 && j >= 0 && i < side - 1 && j < side - 1) {
#pragma unroll
    for (int dy = 0; dy < 2; dy++) {
#pragma unroll
      for (int dx = 0; dx < 2; dx++) {
        float z = layer[(j + dy) * side + i + dx];
        float f = fminf(1.f, fmaxf(0.f, (z - a.z + offset) * span * 4.f + .5f));
        val += (dx ? u : 1 - u) * (dy ? w : 1 - w) * f;
      }
    }
  }
  output[k * gridDim.y + l] = val;
}
