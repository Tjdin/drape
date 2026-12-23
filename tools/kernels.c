// The heavy arithmetic of the depth network for browsers without WebGPU.
// Build: clang --target=wasm32 -O3 -msimd128 -nostdlib -Wl,--no-entry -Wl,--import-memory -o js/kernels.wasm tools/kernels.c

#include <wasm_simd128.h>

#define OUT __attribute__((visibility("default")))
typedef float f;
typedef v128_t v;
#define L wasm_v128_load
#define S wasm_v128_store
#define ADD wasm_f32x4_add
#define SUB wasm_f32x4_sub
#define MUL wasm_f32x4_mul
#define K1(x) wasm_f32x4_splat(x)
#define MA(a, b, c) ADD(a, MUL(b, c))

void *memset(void *d, int c, unsigned long n) { char *p = d; while (n--) *p++ = c; return d; }
void *memcpy(void *d, const void *s, unsigned long n) { char *p = d; const char *q = s; while (n--) *p++ = *q++; return d; }

static inline v vexp(v x) {
  x = wasm_f32x4_max(wasm_f32x4_min(x, K1(88.f)), K1(-87.f));
  v n = wasm_f32x4_nearest(MUL(x, K1(1.44269504f)));
  v r = SUB(SUB(x, MUL(n, K1(0.693359375f))), MUL(n, K1(-2.12194440e-4f)));
  v p = K1(1.9875691500e-4f);
  p = MA(K1(1.3981999507e-3f), p, r); p = MA(K1(8.3334519073e-3f), p, r); p = MA(K1(4.1665795894e-2f), p, r);
  p = MA(K1(1.6666665459e-1f), p, r); p = MA(K1(5.0000001201e-1f), p, r);
  p = ADD(MUL(MUL(p, r), r), ADD(r, K1(1.f)));
  return MUL(p, wasm_i32x4_shl(wasm_i32x4_add(wasm_i32x4_trunc_sat_f32x4(n), wasm_i32x4_splat(127)), 23));
}

// out[row][0..7] (+)= sum over k of a[row][k] * w[k][0..7], for four rows at once
static inline void four(const f *a, int la, const f *w, int K, f *o, int lo, int more) {
  const f *a1 = a + la, *a2 = a1 + la, *a3 = a2 + la;
  f *o1 = o + lo, *o2 = o1 + lo, *o3 = o2 + lo;
  v p0, q0, p1, q1, p2, q2, p3, q3;
  if (more) { p0 = L(o); q0 = L(o + 4); p1 = L(o1); q1 = L(o1 + 4); p2 = L(o2); q2 = L(o2 + 4); p3 = L(o3); q3 = L(o3 + 4); }
  else p0 = q0 = p1 = q1 = p2 = q2 = p3 = q3 = K1(0.f);
  for (int k = 0; k < K; k++, w += 8) {
    v x = L(w), y = L(w + 4), s;
    s = wasm_v128_load32_splat(a + k); p0 = MA(p0, s, x); q0 = MA(q0, s, y);
    s = wasm_v128_load32_splat(a1 + k); p1 = MA(p1, s, x); q1 = MA(q1, s, y);
    s = wasm_v128_load32_splat(a2 + k); p2 = MA(p2, s, x); q2 = MA(q2, s, y);
    s = wasm_v128_load32_splat(a3 + k); p3 = MA(p3, s, x); q3 = MA(q3, s, y);
  }
  S(o, p0); S(o + 4, q0); S(o1, p1); S(o1 + 4, q1); S(o2, p2); S(o2 + 4, q2); S(o3, p3); S(o3 + 4, q3);
}
static inline void one(const f *a, const f *w, int K, f *o, int more) {
  v p = more ? L(o) : K1(0.f), q = more ? L(o + 4) : K1(0.f);
  for (int k = 0; k < K; k++, w += 8) { v s = wasm_v128_load32_splat(a + k); p = MA(p, s, L(w)); q = MA(q, s, L(w + 4)); }
  S(o, p); S(o + 4, q);
}
static inline void strip(const f *a, int la, const f *w, int rows, int K, f *o, int lo, int more) {
  int r = 0;
  for (; r + 4 <= rows; r += 4) four(a + r * la, la, w, K, o + r * lo, lo, more);
  for (; r < rows; r++) one(a + r * la, w, K, o + r * lo, more);
}

// Fully connected layer. Weights stay 8-bit in memory; eight outputs' worth is opened up at a time.
OUT void linear(const f *a, int la, const signed char *w, const f *scale, const f *bias, int rows, int K, int M, f *o, int lo, f *room) {
  for (int m = 0; m < M; m += 8) {
    for (int from = 0; from < K; from += 512) {
      int n = K - from < 512 ? K - from : 512;
      for (int j = 0; j < 8; j++) {
        const signed char *s = w + (m + j) * K + from;
        const f q = scale[m + j];
        for (int k = 0; k < n; k++) room[k * 8 + j] = s[k] * q;
      }
      strip(a + from, la, room, rows, n, o + m, lo, from > 0);
    }
    v b0 = L(bias + m), b1 = L(bias + m + 4);
    for (int r = 0; r < rows; r++) { f *p = o + r * lo + m; S(p, ADD(L(p), b0)); S(p + 4, ADD(L(p + 4), b1)); }
  }
}

OUT void gelu(f *x, int n) {
  for (int i = 0; i < n; i += 4) {
    v a = L(x + i), z = MUL(wasm_f32x4_abs(a), K1(0.70710678f));
    v t = wasm_f32x4_div(K1(1.f), MA(K1(1.f), K1(0.3275911f), z));
    v p = K1(1.061405429f);
    p = MA(K1(-1.453152027f), p, t); p = MA(K1(1.421413741f), p, t); p = MA(K1(-0.284496736f), p, t); p = MA(K1(0.254829592f), p, t);
    v y = SUB(K1(1.f), MUL(MUL(p, t), vexp(wasm_f32x4_neg(MUL(z, z)))));
    y = wasm_v128_or(wasm_v128_and(a, wasm_i32x4_splat(0x80000000)), y);     // y takes a's sign
    S(x + i, MUL(MUL(K1(0.5f), a), ADD(K1(1.f), y)));
  }
}

OUT void norm(const f *x, int rows, int C, const f *w, const f *b, f *o) {
  for (int r = 0; r < rows; r++, x += C, o += C) {
    v s = K1(0.f), q = K1(0.f);
    for (int i = 0; i < C; i += 4) s = ADD(s, L(x + i));
    f mean = (wasm_f32x4_extract_lane(s, 0) + wasm_f32x4_extract_lane(s, 1) + wasm_f32x4_extract_lane(s, 2) + wasm_f32x4_extract_lane(s, 3)) / C;
    v m = K1(mean);
    for (int i = 0; i < C; i += 4) { v d = SUB(L(x + i), m); q = MA(q, d, d); }
    f var = (wasm_f32x4_extract_lane(q, 0) + wasm_f32x4_extract_lane(q, 1) + wasm_f32x4_extract_lane(q, 2) + wasm_f32x4_extract_lane(q, 3)) / C;
    v k = K1(1.f / __builtin_sqrtf(var + 1e-6f));
    for (int i = 0; i < C; i += 4) S(o + i, MA(L(b + i), MUL(SUB(L(x + i), m), k), L(w + i)));
  }
}

// x += y * gain
OUT void addScaled(f *x, const f *y, const f *gain, int rows, int C) {
  for (int r = 0; r < rows; r++, x += C, y += C) for (int i = 0; i < C; i += 4) S(x + i, MA(L(x + i), L(y + i), L(gain + i)));
}
OUT void addTo(f *x, const f *y, int n) { for (int i = 0; i < n; i += 4) S(x + i, ADD(L(x + i), L(y + i))); }
OUT void relu(const f *x, f *o, int n) { for (int i = 0; i < n; i += 4) S(o + i, wasm_f32x4_max(L(x + i), K1(0.f))); }

// Six-headed attention over N tokens. qkv: N x 1152. pack: (N + 8) x 64 x 8 floats at most. score: N x stride.
OUT void attention(const f *qkv, int N, f *out, f *pack, f *score) {
  const int Q = 1152, W = (N + 7) & ~7;
  for (int h = 0; h < 6; h++) {
    const f *q = qkv + h * 64, *k = q + 384, *val = q + 768;
    for (int p = 0; p < W; p += 8) {
      for (int j = 0; j < 8; j++) for (int c = 0; c < 64; c++) pack[c * 8 + j] = p + j < N ? k[(p + j) * Q + c] * 0.125f : 0.f;
      strip(q, Q, pack, N, 64, score + p, W, 0);
    }
    for (int r = 0; r < N; r++) {
      f *s = score + r * W;
      for (int i = N; i < W; i++) s[i] = -1e9f;
      v m = L(s);
      for (int i = 4; i < W; i += 4) m = wasm_f32x4_max(m, L(s + i));
      f top = wasm_f32x4_extract_lane(m, 0);
      for (int i = 0; i < 4; i++) { f t = i == 0 ? wasm_f32x4_extract_lane(m, 0) : i == 1 ? wasm_f32x4_extract_lane(m, 1) : i == 2 ? wasm_f32x4_extract_lane(m, 2) : wasm_f32x4_extract_lane(m, 3); if (t > top) top = t; }
      v t = K1(top), sum = K1(0.f);
      for (int i = 0; i < W; i += 4) { v e = vexp(SUB(L(s + i), t)); S(s + i, e); sum = ADD(sum, e); }
      for (int i = N; i < W; i++) s[i] = 0.f;
      v g = K1(1.f / (wasm_f32x4_extract_lane(sum, 0) + wasm_f32x4_extract_lane(sum, 1) + wasm_f32x4_extract_lane(sum, 2) + wasm_f32x4_extract_lane(sum, 3)));
      for (int i = 0; i < W; i += 4) S(s + i, MUL(L(s + i), g));
    }
    for (int p = 0; p < 64; p += 8) {
      for (int c = 0; c < N; c++) { S(pack + c * 8, L(val + c * Q + p)); S(pack + c * 8 + 4, L(val + c * Q + p + 4)); }
      strip(score, W, pack, N, N, out + h * 64 + p, 384, 0);
    }
  }
}

// 3x3 convolution. x: H x W x I. weights: [O / 8][9 * I][8]. line: W x 9I scratch.
OUT void conv(const f *x, int W, int H, int I, const f *w, const f *bias, int O, int stride, int pre, f *o, f *line) {
  const int OW = (W - 1) / stride + 1, OH = (H - 1) / stride + 1, K = 9 * I;
  for (int y = 0; y < OH; y++, o += OW * O) {
    for (int ky = 0; ky < 3; ky++) {
      const int sy = y * stride + ky - 1;
      for (int c = 0; c < OW; c++) for (int kx = 0; kx < 3; kx++) {
        const int sx = c * stride + kx - 1;
        f *d = line + c * K + (ky * 3 + kx) * I;
        if (sx < 0 || sy < 0 || sx >= W || sy >= H) { for (int i = 0; i < I; i += 4) S(d + i, K1(0.f)); continue; }
        const f *s = x + (sy * W + sx) * I;
        if (pre) for (int i = 0; i < I; i += 4) S(d + i, wasm_f32x4_max(L(s + i), K1(0.f)));
        else for (int i = 0; i < I; i += 4) S(d + i, L(s + i));
      }
    }
    for (int m = 0; m < O; m += 8) {
      strip(line, K, w + m * K, OW, K, o + m, O, 0);
      if (bias) { v b0 = L(bias + m), b1 = L(bias + m + 4); for (int c = 0; c < OW; c++) { f *p = o + c * O + m; S(p, ADD(L(p), b0)); S(p + 4, ADD(L(p + 4), b1)); } }
    }
  }
}

// Bilinear, corners aligned, optionally on top of what is already there.
OUT void upsample(const f *x, int SW, int SH, int C, int W, int H, f *o, int more) {
  const f kx = (f)(SW - 1) / (W - 1), ky = (f)(SH - 1) / (H - 1);
  for (int y = 0; y < H; y++) {
    f sy = y * ky; int y0 = (int)sy; if (y0 > SH - 1) y0 = SH - 1; int y1 = y0 + 1 < SH ? y0 + 1 : SH - 1; v fy = K1(sy - y0);
    for (int c = 0; c < W; c++, o += C) {
      f sx = c * kx; int x0 = (int)sx; if (x0 > SW - 1) x0 = SW - 1; int x1 = x0 + 1 < SW ? x0 + 1 : SW - 1; v fx = K1(sx - x0);
      const f *a = x + (y0 * SW + x0) * C, *b = x + (y0 * SW + x1) * C, *d = x + (y1 * SW + x0) * C, *e = x + (y1 * SW + x1) * C;
      for (int i = 0; i < C; i += 4) {
        v p = L(a + i), q = L(d + i);
        p = MA(p, SUB(L(b + i), p), fx); q = MA(q, SUB(L(e + i), q), fx); p = MA(p, SUB(q, p), fy);
        S(o + i, more ? ADD(L(o + i), p) : p);
      }
    }
  }
}

// RGBA picture to patches of 588 numbers
OUT void patches(const unsigned char *px, int gw, int gh, f *o) {
  static const f mean[3] = { 0.485f, 0.456f, 0.406f }, dev[3] = { 0.229f, 0.224f, 0.225f };
  for (int y = 0; y < gh; y++) for (int x = 0; x < gw; x++) for (int c = 0; c < 3; c++) for (int j = 0; j < 14; j++) {
    const unsigned char *s = px + ((y * 14 + j) * gw * 14 + x * 14) * 4 + c;
    for (int i = 0; i < 14; i++) *o++ = (s[i * 4] / 255.f - mean[c]) / dev[c];
  }
}
