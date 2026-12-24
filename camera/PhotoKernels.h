/*
 * Copyright (C) 2026 The LineageOS Project
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *      http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*
 * The inner loops of the photo processing in HdrFusion.cpp, written with NEON:
 * 8 or 16 pixels at a time. A photo has 13 million of them.
 */

#pragma once

#include <arm_neon.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <functional>
#include <thread>
#include <vector>

namespace hdr {
namespace kernels {

/* Threads for the image work (the Note 3 has 4 cores). */
const int WORK_THREADS = 4;
/* The filters go down the picture in strips of this many samples, see Strip. */
const int STRIP = 64;
/* Rows a Strip holds: a power of two, more than the filters look at. */
const int STRIP_ROWS = 64;
/* Largest radius of the filters. */
const int MAX_RADIUS = 16;
/*
 * The edge-preserving filters weigh a neighbour by how much its brightness differs: (1 - d^2 / c^2)^4,
 * zero from c on. With c this many times sigma, that is as good as a Gaussian of that sigma, and it
 * needs a few multiplications instead of a table, so it can be done for 8 pixels at once.
 */
const double RANGE_CUT = 3.03;

/*
 * Brief: clamp an int into [lo, hi].
 * Params: v - value; lo/hi - bounds.
 * Returns: the clamped value.
 */
inline int clampi(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

/*
 * Brief: run fn over [0, n) split into contiguous chunks on up to WORK_THREADS
 *        threads (the calling thread takes the first chunk). The chunks must
 *        not write to each other's data.
 * Params: n - number of items (rows); fn - fn(first, last) handles [first, last);
 *         grain - how many items make a thread of their own worthwhile.
 * Returns: when every chunk is done.
 */
inline void parallelFor(int n, const std::function<void(int, int)> &fn, int grain = 64) {
    const int t = std::min(WORK_THREADS, std::max(1, n / grain));
    if (t <= 1) {
        fn(0, n);
        return;
    }
    std::vector<std::thread> threads;
    for (int i = 1; i < t; i++)
        threads.emplace_back(fn, (int)((int64_t)n * i / t), (int)((int64_t)n * (i + 1) / t));
    fn(0, n / t);
    for (auto &th : threads)
        th.join();
}

/*
 * Brief: halve two rows into one: the rounded mean of every 2x2 block.
 * Params: r0/r1 - the rows (2 * n samples); d - receives n samples.
 * Returns: nothing.
 */
inline void halveRows(const uint8_t *r0, const uint8_t *r1, uint8_t *d, int n) {
    int x = 0;
    for (; x + 8 <= n; x += 8) {
        const uint16x8_t s = vpadalq_u8(vpaddlq_u8(vld1q_u8(r0 + 2 * x)), vld1q_u8(r1 + 2 * x));
        vst1_u8(d + x, vrshrn_n_u16(s, 2));
    }
    for (; x < n; x++)
        d[x] = (r0[2 * x] + r0[2 * x + 1] + r1[2 * x] + r1[2 * x + 1] + 2) >> 2;
}

/*
 * Brief: like halveRows(), but with the sums of the 2x2 blocks, so no precision is lost.
 * Params: r0/r1 - the rows (2 * n samples); d - receives n sums.
 * Returns: nothing.
 */
inline void sumRows(const uint8_t *r0, const uint8_t *r1, uint16_t *d, int n) {
    int x = 0;
    for (; x + 8 <= n; x += 8)
        vst1q_u16(d + x, vpadalq_u8(vpaddlq_u8(vld1q_u8(r0 + 2 * x)), vld1q_u8(r1 + 2 * x)));
    for (; x < n; x++)
        d[x] = (uint16_t)(r0[2 * x] + r0[2 * x + 1] + r1[2 * x] + r1[2 * x + 1]);
}
inline void sumRows(const uint16_t *r0, const uint16_t *r1, uint16_t *d, int n) {
    int x = 0;
    for (; x + 8 <= n; x += 8) {
        const uint16x8_t a = vaddq_u16(vld1q_u16(r0 + 2 * x), vld1q_u16(r1 + 2 * x));
        const uint16x8_t b = vaddq_u16(vld1q_u16(r0 + 2 * x + 8), vld1q_u16(r1 + 2 * x + 8));
        vst1q_u16(d + x, vcombine_u16(vpadd_u16(vget_low_u16(a), vget_high_u16(a)),
                                      vpadd_u16(vget_low_u16(b), vget_high_u16(b))));
    }
    for (; x < n; x++)
        d[x] = (uint16_t)(r0[2 * x] + r0[2 * x + 1] + r1[2 * x] + r1[2 * x + 1]);
}

/*
 * Brief: two chroma rows (Cb Cr Cb Cr ...) into one row of each, averaged.
 * Params: r0/r1 - the rows (2 * n bytes); u/v - receive n samples each.
 * Returns: nothing.
 */
inline void splitChroma(const uint8_t *r0, const uint8_t *r1, uint8_t *u, uint8_t *v, int n) {
    int x = 0;
    for (; x + 16 <= n; x += 16) {
        const uint8x16x2_t a = vld2q_u8(r0 + 2 * x), b = vld2q_u8(r1 + 2 * x);
        vst1q_u8(u + x, vrhaddq_u8(a.val[0], b.val[0]));
        vst1q_u8(v + x, vrhaddq_u8(a.val[1], b.val[1]));
    }
    for (; x < n; x++) {
        u[x] = (r0[2 * x] + r1[2 * x] + 1) >> 1;
        v[x] = (r0[2 * x + 1] + r1[2 * x + 1] + 1) >> 1;
    }
}

/*
 * Brief: mark the pixels above a level, and those clearly away from it.
 * Params: p - n pixels; level - the level; margin - how far is clearly;
 *         above - receives 1 for pixels above it, else 0; clear - receives 1 for
 *         pixels more than margin away from it, else 0.
 * Returns: nothing.
 */
inline void threshold(const uint8_t *p, int n, uint8_t level, uint8_t margin, uint8_t *above, uint8_t *clear) {
    const uint8x16_t l = vdupq_n_u8(level), m = vdupq_n_u8(margin), one = vdupq_n_u8(1);
    int x = 0;
    for (; x + 16 <= n; x += 16) {
        const uint8x16_t v = vld1q_u8(p + x);
        vst1q_u8(above + x, vandq_u8(vcgtq_u8(v, l), one));
        vst1q_u8(clear + x, vandq_u8(vcgtq_u8(vabdq_u8(v, l), m), one));
    }
    for (; x < n; x++) {
        above[x] = p[x] > level;
        clear[x] = abs(p[x] - level) > margin;
    }
}

/*
 * Brief: count the places where two rows of marks differ and both can be trusted.
 * Params: a/b - marks (0 or 1); ta/tb - 1 where they can be trusted; n - length.
 * Returns: the count.
 */
inline uint32_t countDifferent(const uint8_t *a, const uint8_t *ta, const uint8_t *b, const uint8_t *tb, int n) {
    uint32x4_t total = vdupq_n_u32(0);
    int x = 0;
    while (x + 16 <= n) {
        const int end = std::min(n - 15, x + 16 * 255);  /* so that the bytes can't overflow */
        uint8x16_t part = vdupq_n_u8(0);
        for (; x < end; x += 16) {
            const uint8x16_t t = vandq_u8(vld1q_u8(ta + x), vld1q_u8(tb + x));
            part = vaddq_u8(part, vandq_u8(veorq_u8(vld1q_u8(a + x), vld1q_u8(b + x)), t));
        }
        total = vpadalq_u16(total, vpaddlq_u8(part));
    }
    uint32_t sum = vgetq_lane_u32(total, 0) + vgetq_lane_u32(total, 1) + vgetq_lane_u32(total, 2) +
                   vgetq_lane_u32(total, 3);
    for (; x < n; x++)
        sum += (a[x] ^ b[x]) & ta[x] & tb[x];
    return sum;
}

/*
 * How much a neighbour counts in the 8-bit filters, from the difference in brightness d:
 * (1 - d^2 / c^2)^4, see RANGE_CUT.
 */
struct Range8 {
    uint8x8_t limit;    /* c: from here on it doesn't count */
    uint16x8_t scale;   /* 255 * 256 / c^2 */

    /*
     * Brief: set up the weights.
     * Params: sigma - of the Gaussian they stand for.
     */
    explicit Range8(double sigma) {
        const double c = floor(std::max(1.0, std::min(RANGE_CUT * sigma, 255.0)));
        limit = vdup_n_u8((uint8_t)c);
        scale = vdupq_n_u16((uint16_t)(65535.0 / (c * c)));
    }

    /*
     * Brief: the square root of the weights.
     * Params: d - differences.
     * Returns: (1 - d^2 / c^2)^2, 0 to 254.
     */
    inline uint8x8_t root(uint8x8_t d) const {
        d = vmin_u8(d, limit);
        const uint8x8_t t = vmvn_u8(vshrn_n_u16(vmulq_u16(vmull_u8(d, d), scale), 8));
        return vshrn_n_u16(vmull_u8(t, t), 8);
    }

    /*
     * Brief: weights small enough to add up 4 weighted bytes in 16 bits.
     * Params: d - differences.
     * Returns: weights, 0 to 63.
     */
    inline uint8x8_t weight6(uint8x8_t d) const {
        const uint8x8_t t = root(d);
        return vrshr_n_u8(vshrn_n_u16(vmull_u8(t, t), 8), 2);
    }

    /*
     * Brief: weights with 8 bits.
     * Params: d - differences.
     * Returns: weights, 0 to 252.
     */
    inline uint8x8_t weight8(uint8x8_t d) const {
        const uint8x8_t t = root(d);
        return vrshrn_n_u16(vmull_u8(t, t), 8);
    }
};

/*
 * Brief: divide sums of weighted samples by the sums of the weights.
 * Params: lo/hi - 8 sums; norm - 8 sums of weights, none 0.
 * Returns: the 8 rounded means (up to 255).
 */
inline uint8x8_t divide(uint32x4_t lo, uint32x4_t hi, uint16x8_t norm) {
    const float32x4_t n0 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(norm)));
    const float32x4_t n1 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(norm)));
    float32x4_t r0 = vrecpeq_f32(n0), r1 = vrecpeq_f32(n1);
    r0 = vmulq_f32(r0, vrecpsq_f32(n0, r0));
    r1 = vmulq_f32(r1, vrecpsq_f32(n1, r1));
    const float32x4_t half = vdupq_n_f32(0.5f);
    const uint32x4_t a = vcvtq_u32_f32(vmlaq_f32(half, vcvtq_f32_u32(lo), r0));
    const uint32x4_t b = vcvtq_u32_f32(vmlaq_f32(half, vcvtq_f32_u32(hi), r1));
    return vmovn_u16(vcombine_u16(vmovn_u32(a), vmovn_u32(b)));
}

/*
 * Brief: one row of the colour filter: every sample of two planes becomes the
 *        mean of its neighbours in one direction, weighted by how close their
 *        brightness is.
 * Params: g/u/v - per neighbour, the brightness and the two planes, aligned so
 *         that index x belongs to output x; taps - neighbours (odd, the middle
 *         one is the sample itself); range - the weights; n - samples (at least
 *         8; the last group of 8 overlaps the one before if need be); du/dv -
 *         receive the result.
 * Returns: nothing.
 */
inline void bilateralColour(const uint8_t *const *g, const uint8_t *const *u, const uint8_t *const *v, int taps,
                            const Range8 &range, int n, uint8_t *du, uint8_t *dv) {
    const uint8_t *centre = g[taps / 2];
    for (int x = 0; x < n; x += 8) {
        if (x + 8 > n)
            x = n - 8;
        const uint8x8_t c = vld1_u8(centre + x);
        uint16x8_t norm = vdupq_n_u16(0);
        uint32x4_t u0 = vdupq_n_u32(0), u1 = u0, v0 = u0, v1 = u0;
        for (int k = 0; k < taps;) {
            const int end = std::min(k + 4, taps);  /* 4 * 63 * 255 fits into 16 bits */
            uint16x8_t pu = vdupq_n_u16(0), pv = pu;
            for (; k < end; k++) {
                const uint8x8_t w = range.weight6(vabd_u8(c, vld1_u8(g[k] + x)));
                norm = vaddw_u8(norm, w);
                pu = vmlal_u8(pu, w, vld1_u8(u[k] + x));
                pv = vmlal_u8(pv, w, vld1_u8(v[k] + x));
            }
            u0 = vaddw_u16(u0, vget_low_u16(pu));
            u1 = vaddw_u16(u1, vget_high_u16(pu));
            v0 = vaddw_u16(v0, vget_low_u16(pv));
            v1 = vaddw_u16(v1, vget_high_u16(pv));
        }
        vst1_u8(du + x, divide(u0, u1, norm));
        vst1_u8(dv + x, divide(v0, v1, norm));
    }
}

/*
 * Brief: like bilateralColour() for one plane, with weights that also fall with the distance.
 * Params: g/s - per neighbour, the brightness and the plane; near - weight of each
 *         neighbour by its distance (255 = full); taps, range, n - as there; d - receives
 *         the result.
 * Returns: nothing.
 */
inline void bilateralNear(const uint8_t *const *g, const uint8_t *const *s, const uint8_t *near, int taps,
                          const Range8 &range, int n, uint8_t *d) {
    const uint8_t *centre = g[taps / 2];
    for (int x = 0; x < n; x += 8) {
        if (x + 8 > n)
            x = n - 8;
        const uint8x8_t c = vld1_u8(centre + x);
        uint16x8_t norm = vdupq_n_u16(0);
        uint32x4_t a0 = vdupq_n_u32(0), a1 = a0;
        for (int k = 0; k < taps; k++) {
            const uint8x8_t w = vrshrn_n_u16(
                    vmull_u8(range.weight8(vabd_u8(c, vld1_u8(g[k] + x))), vdup_n_u8(near[k])), 8);
            const uint16x8_t p = vmull_u8(w, vld1_u8(s[k] + x));
            norm = vaddw_u8(norm, w);
            a0 = vaddw_u16(a0, vget_low_u16(p));
            a1 = vaddw_u16(a1, vget_high_u16(p));
        }
        vst1_u8(d + x, divide(a0, a1, norm));
    }
}

/* The weights of the 16-bit luma filter, like Range8. */
struct Range16 {
    int16x8_t limit;   /* c */
    int16_t scale;     /* 32767 / c */

    /*
     * Brief: set up the weights.
     * Params: sigma - of the Gaussian they stand for, in sample units.
     */
    explicit Range16(double sigma) {
        /* At most 4000: a sample then changes by less than 8000, and addUpsampledRow() can count on that. */
        const int c = clampi((int)(RANGE_CUT * sigma + 0.5), 1, 4000);
        limit = vdupq_n_s16((int16_t)c);
        scale = (int16_t)(32767 / c);
    }
};

/*
 * Brief: one row of the luma filter: every sample becomes the mean of its
 *        neighbours in one direction, weighted by distance and by how close
 *        they are to it.
 * Params: s - per neighbour, its samples (up to 16383), aligned so that index x
 *         belongs to output x; near - weight of each neighbour by its distance
 *         (4096 = full, at most 7 neighbours); taps - neighbours (odd); range - the
 *         weights; n - samples (at least 8); d - receives the result.
 * Returns: nothing.
 */
inline void bilateralLuma(const uint16_t *const *s, const int16_t *near, int taps, const Range16 &range, int n,
                          uint16_t *d) {
    const int mid = taps / 2;
    const int16x8_t full = vdupq_n_s16(32767);
    const float32x4_t half = vdupq_n_f32(0.5f);
    for (int x = 0; x < n; x += 8) {
        if (x + 8 > n)
            x = n - 8;
        const int16x8_t c = vreinterpretq_s16_u16(vld1q_u16(s[mid] + x));
        int16x8_t norm = vdupq_n_s16(near[mid]);
        int32x4_t a0 = vdupq_n_s32(0), a1 = a0;
        for (int k = 0; k < taps; k++) {
            if (k == mid)
                continue;
            const int16x8_t diff = vsubq_s16(vreinterpretq_s16_u16(vld1q_u16(s[k] + x)), c);
            int16x8_t t = vmulq_n_s16(vminq_s16(vabsq_s16(diff), range.limit), range.scale);
            t = vsubq_s16(full, vqdmulhq_s16(t, t));
            t = vqdmulhq_s16(t, t);
            t = vqdmulhq_s16(t, t);
            t = vqdmulhq_n_s16(t, near[k]);
            norm = vaddq_s16(norm, t);
            a0 = vmlal_s16(a0, vget_low_s16(t), vget_low_s16(diff));
            a1 = vmlal_s16(a1, vget_high_s16(t), vget_high_s16(diff));
        }
        const float32x4_t n0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(norm)));
        const float32x4_t n1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(norm)));
        float32x4_t r0 = vrecpeq_f32(n0), r1 = vrecpeq_f32(n1);
        r0 = vmulq_f32(r0, vrecpsq_f32(n0, r0));
        r1 = vmulq_f32(r1, vrecpsq_f32(n1, r1));
        const float32x4_t c0 = vaddq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(c))), half);
        const float32x4_t c1 = vaddq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(c))), half);
        const uint32x4_t o0 = vcvtq_u32_f32(vmlaq_f32(c0, vcvtq_f32_s32(a0), r0));
        const uint32x4_t o1 = vcvtq_u32_f32(vmlaq_f32(c1, vcvtq_f32_s32(a1), r1));
        vst1q_u16(d + x, vcombine_u16(vmovn_u32(o0), vmovn_u32(o1)));
    }
}

/*
 * A strip of a plane, STRIP samples wide, for the filters that go down the
 * picture. Rows of a picture are nearly a multiple of 2 KB apart, and the first
 * level cache can only keep four of those at the same place, so a filter that
 * looks at 17 rows would miss it all the time. Here the last rows are next to
 * each other.
 */
template <typename T>
struct Strip {
    T rows[STRIP_ROWS][STRIP];

    /*
     * Brief: take a row of the strip over.
     * Params: p - first sample of the plane; stride - samples per row; h - rows of the
     *         plane; x - where the strip starts; n - its width; y - which row (rows
     *         outside the plane are filled with the nearest one).
     * Returns: nothing.
     */
    inline void load(const T *p, int stride, int h, int x, int n, int y) {
        memcpy(rows[y & (STRIP_ROWS - 1)], p + (size_t)clampi(y, 0, h - 1) * stride + x, n * sizeof(T));
    }

    /*
     * Brief: a row taken over before.
     * Params: y - which row.
     * Returns: its samples.
     */
    inline const T *row(int y) const { return rows[y & (STRIP_ROWS - 1)]; }
};

/*
 * Brief: copy a row and repeat its first and last sample beyond the ends.
 * Params: s - the row; n - samples; r - how many to add on each side; d - receives
 *         n + 2 * r samples.
 * Returns: nothing.
 */
template <typename T>
inline void padRow(const T *s, int n, int r, T *d) {
    std::fill(d, d + r, s[0]);
    memcpy(d + r, s, n * sizeof(T));
    std::fill(d + r + n, d + 2 * r + n, s[n - 1]);
}

/*
 * Brief: add the change a filter made at half resolution to a row, smoothly
 *        enlarged (weights 3/4 and 1/4 between the half resolution samples). The
 *        half resolution samples are sums of 4.
 * Params: s - the row (2 * n samples); nf/no - filtered and original samples of the
 *         nearer half resolution row; ff/fo - of the row further away; n - samples in
 *         them; col - room for n + 2 numbers; d - receives the row (may be s).
 * Returns: nothing.
 */
template <typename T>
inline void addUpsampledRow(const T *s, const uint16_t *nf, const uint16_t *no, const uint16_t *ff,
                            const uint16_t *fo, int n, int16_t *col, T *d) {
    /* Between the two rows first. The changes are below 8000, see Range16, so 16 bits are enough. */
    int16_t *c = col + 1;
    int x = 0;
    for (; x + 8 <= n; x += 8) {
        const int16x8_t a = vreinterpretq_s16_u16(vsubq_u16(vld1q_u16(nf + x), vld1q_u16(no + x)));
        const int16x8_t b = vreinterpretq_s16_u16(vsubq_u16(vld1q_u16(ff + x), vld1q_u16(fo + x)));
        vst1q_s16(c + x, vrshrq_n_s16(vaddq_s16(vaddq_s16(a, b), vaddq_s16(a, a)), 2));
    }
    for (; x < n; x++)
        c[x] = (int16_t)((3 * (nf[x] - no[x]) + (ff[x] - fo[x]) + 2) >> 2);
    c[-1] = c[0];
    c[n] = c[n - 1];

    /* Then between the columns: samples 2x and 2x + 1 lie on either side of half resolution sample x. */
    const int maxv = sizeof(T) == 1 ? 255 : 1020;
    x = 0;
    for (; x + 8 <= n; x += 8) {
        const int16x8_t m = vld1q_s16(c + x);
        const int16x8_t m3 = vaddq_s16(m, vaddq_s16(m, m));
        const int16x8x2_t z = vzipq_s16(vrshrq_n_s16(vaddq_s16(m3, vld1q_s16(c + x - 1)), 4),
                                        vrshrq_n_s16(vaddq_s16(m3, vld1q_s16(c + x + 1)), 4));
        if constexpr (sizeof(T) == 1) {
            const uint8x16_t v = vld1q_u8(s + 2 * x);
            const uint16x8_t lo = vaddw_u8(vreinterpretq_u16_s16(z.val[0]), vget_low_u8(v));
            const uint16x8_t hi = vaddw_u8(vreinterpretq_u16_s16(z.val[1]), vget_high_u8(v));
            vst1q_u8(d + 2 * x, vcombine_u8(vqmovun_s16(vreinterpretq_s16_u16(lo)),
                                            vqmovun_s16(vreinterpretq_s16_u16(hi))));
        } else {
            const int16x8_t zero = vdupq_n_s16(0), top = vdupq_n_s16((int16_t)maxv);
            const int16x8_t lo = vaddq_s16(z.val[0], vreinterpretq_s16_u16(vld1q_u16(s + 2 * x)));
            const int16x8_t hi = vaddq_s16(z.val[1], vreinterpretq_s16_u16(vld1q_u16(s + 2 * x + 8)));
            vst1q_u16(d + 2 * x, vreinterpretq_u16_s16(vminq_s16(vmaxq_s16(lo, zero), top)));
            vst1q_u16(d + 2 * x + 8, vreinterpretq_u16_s16(vminq_s16(vmaxq_s16(hi, zero), top)));
        }
    }
    for (; x < n; x++) {
        d[2 * x] = (T)clampi(s[2 * x] + ((3 * c[x] + c[x - 1] + 8) >> 4), 0, maxv);
        d[2 * x + 1] = (T)clampi(s[2 * x + 1] + ((3 * c[x] + c[x + 1] + 8) >> 4), 0, maxv);
    }
}

/*
 * Brief: add one row of 2x2 blocks of a moved frame to the sums of a burst,
 *        except the blocks that differ too much from the first frame.
 * Params: r0/r1 - the first frame's two luma rows; f0/f1 - this frame's, already moved;
 *         fu/fv - its chroma row, already moved; n - blocks; base/slope - a block's
 *         mean may differ by base + brightness / slope (slope 24); s0/s1/su/sv -
 *         the sums; count - per block, how many frames are in them.
 * Returns: how many blocks it did, a multiple of 8.
 */
inline int addBlocks(const uint8_t *r0, const uint8_t *r1, const uint8_t *f0, const uint8_t *f1, const uint8_t *fu,
                     const uint8_t *fv, int n, int base, uint16_t *s0, uint16_t *s1, uint16_t *su, uint16_t *sv,
                     uint8_t *count) {
    const uint16x8_t b = vdupq_n_u16((uint16_t)base);
    int c = 0;
    for (; c + 8 <= n; c += 8) {
        const uint8x16_t a0 = vld1q_u8(f0 + 2 * c), a1 = vld1q_u8(f1 + 2 * c);
        const uint16x8_t gr = vpadalq_u8(vpaddlq_u8(vld1q_u8(r0 + 2 * c)), vld1q_u8(r1 + 2 * c));
        const uint16x8_t gf = vpadalq_u8(vpaddlq_u8(a0), a1);
        /* v * 171 / 4096 is v / 24 for all bytes */
        const uint16x8_t t = vaddq_u16(b, vshrq_n_u16(vmulq_n_u16(vshrq_n_u16(gr, 2), 171), 12));
        const uint16x8_t use = vcleq_u16(vabdq_u16(gf, gr), vshlq_n_u16(t, 2));
        const uint8x16_t use2 = vreinterpretq_u8_u16(use);  /* a block is two pixels wide */
        const uint8x8_t use1 = vmovn_u16(use);
        const uint8x16_t p0 = vandq_u8(a0, use2), p1 = vandq_u8(a1, use2);
        vst1q_u16(s0 + 2 * c, vaddw_u8(vld1q_u16(s0 + 2 * c), vget_low_u8(p0)));
        vst1q_u16(s0 + 2 * c + 8, vaddw_u8(vld1q_u16(s0 + 2 * c + 8), vget_high_u8(p0)));
        vst1q_u16(s1 + 2 * c, vaddw_u8(vld1q_u16(s1 + 2 * c), vget_low_u8(p1)));
        vst1q_u16(s1 + 2 * c + 8, vaddw_u8(vld1q_u16(s1 + 2 * c + 8), vget_high_u8(p1)));
        vst1q_u16(su + c, vaddw_u8(vld1q_u16(su + c), vand_u8(vld1_u8(fu + c), use1)));
        vst1q_u16(sv + c, vaddw_u8(vld1q_u16(sv + c), vand_u8(vld1_u8(fv + c), use1)));
        vst1_u8(count + c, vsub_u8(vld1_u8(count + c), use1));
    }
    return c;
}

/* Most frames a burst can have for averageBlocks(). */
const int MAX_FRAMES = 15;

/*
 * Brief: turn one row of sums into means.
 * Params: s - the sums, scale samples per block; count - per block, how many
 *         samples are in each sum (1..MAX_FRAMES); n - blocks; d - receives
 *         scale * n samples.
 * Returns: nothing.
 */
template <int scale>
inline void averageBlocks(const uint16_t *s, const uint8_t *count, int n, uint8_t *d) {
    static_assert(scale == 1 || scale == 2);
    /* 32768 / count, looked up by the byte */
    uint16_t recip[16];
    recip[0] = 32768;
    for (int c = 1; c < 16; c++)
        recip[c] = (uint16_t)((32768 + c / 2) / c);
    uint8x8x2_t lo, hi;
    uint8_t bytes[2][16];
    for (int c = 0; c < 16; c++) {
        bytes[0][c] = (uint8_t)recip[c];
        bytes[1][c] = (uint8_t)(recip[c] >> 8);
    }
    lo.val[0] = vld1_u8(bytes[0]);
    lo.val[1] = vld1_u8(bytes[0] + 8);
    hi.val[0] = vld1_u8(bytes[1]);
    hi.val[1] = vld1_u8(bytes[1] + 8);
    /* mean of 8 sums with their factors */
    auto mean = [](uint16x8_t v, uint16x8_t r) {
        return vmovn_u16(vcombine_u16(vrshrn_n_u32(vmull_u16(vget_low_u16(v), vget_low_u16(r)), 15),
                                      vrshrn_n_u32(vmull_u16(vget_high_u16(v), vget_high_u16(r)), 15)));
    };
    int c = 0;
    for (; c + 8 <= n; c += 8) {
        const uint8x8_t k = vld1_u8(count + c);
        const uint8x8x2_t rb = vzip_u8(vtbl2_u8(lo, k), vtbl2_u8(hi, k));
        const uint16x8_t r = vreinterpretq_u16_u8(vcombine_u8(rb.val[0], rb.val[1]));
        if constexpr (scale == 1) {
            vst1_u8(d + c, mean(vld1q_u16(s + c), r));
        } else {
            const uint16x8x2_t r2 = vzipq_u16(r, r);
            vst1_u8(d + 2 * c, mean(vld1q_u16(s + 2 * c), r2.val[0]));
            vst1_u8(d + 2 * c + 8, mean(vld1q_u16(s + 2 * c + 8), r2.val[1]));
        }
    }
    for (; c < n; c++)
        for (int k = 0; k < scale; k++)
            d[scale * c + k] = (uint8_t)((s[scale * c + k] * (uint32_t)recip[count[c]] + 16384) >> 15);
}

/* How much an area is brightened, from the brightness b (0..1) of its surroundings: 1 + lift * (1 - b)^3. */
struct ShadowGain {
    int16_t lift;         /* lift, for fixed point */
    float32x4_t colour;   /* largest gain of the colours */

    /*
     * Brief: set up the curve.
     * Params: l - lift (up to 2); c - the colours follow with the square root of the
     *         gain, up to this.
     */
    ShadowGain(double l, double c) {
        /* t^3 comes as (t * t / 256) * t / 2, up to 254 * 255 / 2, and the gain has 8 fraction bits */
        lift = (int16_t)lround(l * 256.0 * 32768.0 / (254.0 * 255.0 / 2.0));
        colour = vdupq_n_f32((float)c);
    }
};

/*
 * Brief: square root.
 * Params: v - numbers above 0.
 * Returns: their square roots, to about 16 bits.
 */
inline float32x4_t squareRoot(float32x4_t v) {
    float32x4_t r = vrsqrteq_f32(v);
    r = vmulq_f32(r, vrsqrtsq_f32(vmulq_f32(v, r), r));
    return vmulq_f32(v, r);
}

/*
 * Brief: brighten the dark areas of one row of 2x2 blocks. Each block's surroundings
 *        come from the four nearest points of a coarse grid, weighted by distance and
 *        by how close their brightness is to the block's.
 * Params: luma - the blocks' own brightness; node - brightness of the four points per
 *         block (top left, top right, bottom left, bottom right), then their surroundings;
 *         tx - position between left and right points per block (0..255); ty - between top and
 *         bottom; range, gain - the curves; n - blocks (at least 8, a multiple of 8 is
 *         fastest); y0/y1/u/v - the rows, changed in place.
 * Returns: nothing.
 */
inline void brightenRow(const uint8_t *luma, const uint8_t *const *node, const uint8_t *tx, uint8_t ty,
                        const Range8 &range, const ShadowGain &gain, int n, uint8_t *y0, uint8_t *y1, uint8_t *u,
                        uint8_t *v) {
    const uint8x8_t down = vdup_n_u8(ty), up = vdup_n_u8((uint8_t)(255 - ty));
    uint8_t rest[8 * 4];
    for (int x = 0; x < n; x += 8) {
        /* The last blocks, if fewer than 8, are worked on in copies: the rows are changed in place. */
        const int left = n - x;
        uint8_t *py0 = y0 + 2 * x, *py1 = y1 + 2 * x, *pu = u + x, *pv = v + x;
        uint8_t in[10][8], ry[2][16];
        const uint8_t *l = luma + x, *t = tx + x, *nd[8];
        for (int k = 0; k < 8; k++)
            nd[k] = node[k] + x;
        if (left < 8) {
            memset(in, 0, sizeof(in));
            memcpy(in[8], l, left);
            memcpy(in[9], t, left);
            for (int k = 0; k < 8; k++) {
                memcpy(in[k], nd[k], left);
                nd[k] = in[k];
            }
            l = in[8];
            t = in[9];
            memcpy(ry[0], py0, 2 * left);
            memcpy(ry[1], py1, 2 * left);
            memcpy(rest, pu, left);
            memcpy(rest + 8, pv, left);
            py0 = ry[0];
            py1 = ry[1];
            pu = rest;
            pv = rest + 8;
        }
        const uint8x8_t c = vld1_u8(l), right = vld1_u8(t), leftw = vmvn_u8(right);
        uint16x8_t norm = vdupq_n_u16(0), plain = norm, dist = norm;
        uint32x4_t a0 = vdupq_n_u32(0), a1 = a0;
        for (int k = 0; k < 4; k++) {
            /* distance: the four add up to 255 at most */
            const uint8x8_t d = vrshrn_n_u16(vmull_u8(k & 1 ? right : leftw, k & 2 ? down : up), 8);
            const uint16x8_t wk = vmull_u8(d, range.weight8(vabd_u8(c, vld1_u8(nd[k]))));
            const uint8x8_t s = vld1_u8(nd[4 + k]);
            const uint16x8_t b = vmovl_u8(s);
            norm = vaddq_u16(norm, wk);
            a0 = vmlal_u16(a0, vget_low_u16(wk), vget_low_u16(b));
            a1 = vmlal_u16(a1, vget_high_u16(wk), vget_high_u16(b));
            plain = vmlal_u8(plain, d, s);
            dist = vaddw_u8(dist, d);
        }
        /*
         * If none of the points resembles the block, all four count, by distance only, or its own
         * brightness if that is higher. So the edge of a lamp isn't brightened like the dark around it.
         */
        const uint8x8_t none = vmovn_u16(vcltq_u16(norm, vdupq_n_u16(64)));
        const uint8x8_t alike = divide(a0, a1, vmaxq_u16(norm, vdupq_n_u16(1)));
        const uint8x8_t any = vmax_u8(c, divide(vmovl_u16(vget_low_u16(plain)), vmovl_u16(vget_high_u16(plain)),
                                                vmaxq_u16(dist, vdupq_n_u16(1))));
        const uint8x8_t dark = vmvn_u8(vbsl_u8(none, any, alike));
        const uint16x8_t cube = vmull_u8(vshrn_n_u16(vmull_u8(dark, dark), 8), dark);
        /* what comes on top of the pixels, 8 fraction bits */
        const int16x8_t add = vqrdmulhq_n_s16(vreinterpretq_s16_u16(vshrq_n_u16(cube, 1)), gain.lift);
        const int16x8x2_t add2 = vzipq_s16(add, add);
        auto lighter = [](uint8_t *p, const int16x8x2_t &a) {
            const uint8x16_t s = vld1q_u8(p);
            const int16x8_t lo = vqrdmulhq_s16(vreinterpretq_s16_u16(vshll_n_u8(vget_low_u8(s), 7)), a.val[0]);
            const int16x8_t hi = vqrdmulhq_s16(vreinterpretq_s16_u16(vshll_n_u8(vget_high_u8(s), 7)), a.val[1]);
            vst1q_u8(p, vcombine_u8(vqmovun_s16(vreinterpretq_s16_u16(vaddw_u8(vreinterpretq_u16_s16(lo), vget_low_u8(s)))),
                                    vqmovun_s16(vreinterpretq_s16_u16(vaddw_u8(vreinterpretq_u16_s16(hi), vget_high_u8(s))))));
        };
        lighter(py0, add2);
        lighter(py1, add2);
        /* the colours, around 128 */
        const float32x4_t scale = vdupq_n_f32(1.0f / 256), fone = vdupq_n_f32(1.0f), q8 = vdupq_n_f32(256.0f);
        const float32x4_t g0 = vmlaq_f32(fone, vcvtq_f32_s32(vmovl_s16(vget_low_s16(add))), scale);
        const float32x4_t g1 = vmlaq_f32(fone, vcvtq_f32_s32(vmovl_s16(vget_high_s16(add))), scale);
        const int16x8_t cg = vcombine_s16(vmovn_s32(vcvtq_s32_f32(vmulq_f32(vminq_f32(squareRoot(g0), gain.colour), q8))),
                                          vmovn_s32(vcvtq_s32_f32(vmulq_f32(vminq_f32(squareRoot(g1), gain.colour), q8))));
        const uint8x8_t mid = vdup_n_u8(128);
        for (uint8_t *p : { pu, pv }) {
            const int16x8_t d = vshlq_n_s16(vreinterpretq_s16_u16(vsubl_u8(vld1_u8(p), mid)), 7);
            vst1_u8(p, vqmovun_s16(vaddq_s16(vqrdmulhq_s16(d, cg), vdupq_n_s16(128))));
        }
        if (left < 8) {
            memcpy(y0 + 2 * x, ry[0], 2 * left);
            memcpy(y1 + 2 * x, ry[1], 2 * left);
            memcpy(u + x, rest, left);
            memcpy(v + x, rest + 8, left);
        }
    }
}

}  // namespace kernels
}  // namespace hdr
