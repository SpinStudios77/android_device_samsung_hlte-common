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
#include <atomic>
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

/* Pieces per thread, see parallelFor(). */
const int WORK_PIECES = 4;

/*
 * Brief: run fn over [0, n) split into contiguous chunks on up to WORK_THREADS
 *        threads, the calling one included. There are more chunks than threads, and
 *        each thread takes the next one when it is done with the last: the phone often
 *        has a core switched off or busy, and the others shouldn't wait for the thread
 *        that has to share. The chunks must not write to each other's data.
 * Params: n - number of items (rows); fn - fn(first, last) handles [first, last);
 *         grain - how many items make a chunk of their own worthwhile.
 * Returns: when every chunk is done.
 */
inline void parallelFor(int n, const std::function<void(int, int)> &fn, int grain = 64) {
    const int chunks = std::min(WORK_THREADS * WORK_PIECES, std::max(1, n / grain));
    const int t = std::min(WORK_THREADS, chunks);
    if (t <= 1) {
        fn(0, n);
        return;
    }
    std::atomic<int> next(0);
    auto work = [&]() {
        for (int i = next++; i < chunks; i = next++)
            fn((int)((int64_t)n * i / chunks), (int)((int64_t)n * (i + 1) / chunks));
    };
    std::vector<std::thread> threads;
    for (int i = 1; i < t; i++)
        threads.emplace_back(work);
    work();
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
 * Brief: the first or the last four of 8 numbers as floats.
 * Params: v - the numbers.
 * Returns: four of them.
 */
inline float32x4_t lowFloats(uint16x8_t v) {
    return vcvtq_f32_u32(vmovl_u16(vget_low_u16(v)));
}
inline float32x4_t highFloats(uint16x8_t v) {
    return vcvtq_f32_u32(vmovl_u16(vget_high_u16(v)));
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

/* A table of 64 bytes in registers, for 8 look-ups at a time. */
struct Table64 {
    uint8x8x4_t lo, hi;

    /*
     * Brief: load the table.
     * Params: t - 64 bytes.
     */
    explicit Table64(const uint8_t *t)
        : lo{ { vld1_u8(t), vld1_u8(t + 8), vld1_u8(t + 16), vld1_u8(t + 24) } },
          hi{ { vld1_u8(t + 32), vld1_u8(t + 40), vld1_u8(t + 48), vld1_u8(t + 56) } } {}

    /*
     * Brief: look up.
     * Params: i - 8 positions.
     * Returns: the bytes there, 0 for positions from 64 on.
     */
    inline uint8x8_t at(uint8x8_t i) const {
        return vtbx4_u8(vtbl4_u8(lo, i), hi, vsub_u8(i, vdup_n_u8(32)));
    }
};

/*
 * Brief: how much a neighbour counts by its brightness, the formula of the filters (see RANGE_CUT).
 * Params: d - difference; sigma - of the Gaussian it stands for.
 * Returns: 0 to 1. It ends hard, so nothing leaks over the edge of a lamp.
 */
inline double rangeWeight(double d, double sigma) {
    const double c = floor(RANGE_CUT * sigma);
    return d >= c ? 0 : pow(1 - d * d / (c * c), 4);
}

/*
 * How much a neighbour counts, by its distance (Gaussian) and by how much its brightness differs
 * (rangeWeight()), as tables. Multiplying it out like Range8 takes three times as long on Krait.
 */
struct NearTable {
    uint8_t t[MAX_RADIUS + 1][64];  /* [distance][difference], 0 to 63 */

    /*
     * Brief: work out the tables.
     * Params: near - sigma of the distance; range - sigma of the brightness (up to 21, the tables
     *         end at a difference of 63); r - largest distance.
     */
    NearTable(double near, double range, int r) {
        for (int i = 0; i <= r; i++)
            for (int d = 0; d < 64; d++)
                t[i][d] = (uint8_t)lround(63 * exp(-0.5 * i * i / (near * near)) * rangeWeight(d, range));
    }
};

/*
 * Brief: one row of a filter for small maps: every sample becomes the mean of its neighbours in one
 *        direction, weighted by distance and by how close their brightness is.
 * Params: g/s - per neighbour, the brightness and the map, aligned so that index x belongs to
 *         output x (2 * r + 1 rows, the middle one is the sample itself); near - the weights; r -
 *         how far to look; n - samples (at least 8; the last group of 8 overlaps the one before if
 *         need be); d - receives the result.
 * Returns: nothing.
 */
inline void bilateralNear(const uint8_t *const *g, const uint8_t *const *s, const NearTable &near, int r, int n,
                          uint8_t *d) {
    const uint8x8_t most = vdup_n_u8(63);
    for (int x = 0; x < n; x += 8) {
        if (x + 8 > n)
            x = n - 8;
        const uint8x8_t c = vld1_u8(g[r] + x);
        uint16x8_t norm = vdupq_n_u16(63), part = vmull_u8(vld1_u8(s[r] + x), most);
        uint32x4_t a0 = vmovl_u16(vget_low_u16(part)), a1 = vmovl_u16(vget_high_u16(part));
        for (int i = 1; i <= r;) {
            const int end = std::min(i + 2, r + 1);  /* 4 * 63 fits into 8 bits, 4 * 63 * 255 into 16 */
            uint8x8_t sum = vdup_n_u8(0);
            part = vdupq_n_u16(0);
            for (; i < end; i++) {
                const Table64 t(near.t[i]);
                for (int at : { r - i, r + i }) {
                    const uint8x8_t w = t.at(vabd_u8(c, vld1_u8(g[at] + x)));
                    sum = vadd_u8(sum, w);
                    part = vmlal_u8(part, w, vld1_u8(s[at] + x));
                }
            }
            norm = vaddw_u8(norm, sum);
            a0 = vaddw_u16(a0, vget_low_u16(part));
            a1 = vaddw_u16(a1, vget_high_u16(part));
        }
        vst1_u8(d + x, divide(a0, a1, norm));
    }
}

/*
 * How much the four nearest points of a coarse grid count for a block of 2x2 pixels, by distance only
 * (bilinear, about 255 together). The grid has a point in the middle of every 8x8 pixels, so this
 * repeats every 4 blocks along a row. The points outside of the picture are taken as copies of the
 * ones at its edge.
 */
struct Distance {
    uint8_t w[4][12];  /* top left, top right, bottom left, bottom right */

    /*
     * Brief: weights for a row.
     * Params: row - row of blocks.
     */
    explicit Distance(int row) {
        static const int at[4] = { 160, 224, 32, 96 };  /* way from one point to the next, of 256 */
        const int ty = at[row & 3];
        for (int i = 0; i < 12; i++) {
            const int tx = at[i & 3];
            w[0][i] = (uint8_t)(((256 - tx) * (256 - ty) * 255 + 32768) >> 16);
            w[1][i] = (uint8_t)((tx * (256 - ty) * 255 + 32768) >> 16);
            w[2][i] = (uint8_t)(((256 - tx) * ty * 255 + 32768) >> 16);
            w[3][i] = (uint8_t)((tx * ty * 255 + 32768) >> 16);
        }
    }

    /*
     * Brief: the first of the two grid points around a block, in one direction.
     * Params: i - number of the block; n - grid points.
     * Returns: its number, at the edge the one inside.
     */
    static int before(int i, int n) { return clampi((i - 2) >> 2, 0, n - 1); }

    /*
     * Brief: the second one.
     * Params: as for before().
     * Returns: its number, at the edge the one inside.
     */
    static int after(int i, int n) { return clampi(((i - 2) >> 2) + 1, 0, n - 1); }
};

/*
 * Brief: the grid point before and the one after each block of a row of 2x2 blocks (Distance::before()
 *        and after()).
 * Params: s - a row of the grid; n - its points; left/right - receive cw values each; cw - blocks.
 * Returns: nothing.
 */
inline void spreadRow(const uint8_t *s, int n, uint8_t *left, uint8_t *right, int cw) {
    for (int x = 0; x < std::min(2, cw); x++)
        left[x] = right[x] = s[0];
    uint32_t next = s[0] * 0x01010101u;
    for (int x = 2, i = 0; x < cw; x += 4, i++) {
        const uint32_t now = next;
        next = s[std::min(i + 1, n - 1)] * 0x01010101u;
        const int part = std::min(4, cw - x);
        if (part == 4) {
            memcpy(left + x, &now, 4);
            memcpy(right + x, &next, 4);
        } else {
            memcpy(left + x, &now, part);
            memcpy(right + x, &next, part);
        }
    }
}

/*
 * Brief: brightness of a row of 8x8 blocks, the mean of 16 pixels of each.
 * Params: r - the 4 odd rows of the blocks; n - blocks; d - receives n samples.
 * Returns: how many blocks it did, a multiple of 4.
 */
inline int blockRow(const uint8_t *const *r, int n, uint8_t *d) {
    int b = 0;
    for (; b + 4 <= n; b += 4) {
        uint16x8_t s0 = vdupq_n_u16(0), s1 = s0;
        for (int i = 0; i < 4; i++) {  /* the odd pixels */
            s0 = vsraq_n_u16(s0, vreinterpretq_u16_u8(vld1q_u8(r[i] + 8 * b)), 8);
            s1 = vsraq_n_u16(s1, vreinterpretq_u16_u8(vld1q_u8(r[i] + 8 * b + 16)), 8);
        }
        const uint16x4_t p = vpadd_u16(vpadd_u16(vget_low_u16(s0), vget_high_u16(s0)),
                                       vpadd_u16(vget_low_u16(s1), vget_high_u16(s1)));
        const uint8x8_t m = vshrn_n_u16(vcombine_u16(p, p), 4);
        const uint32_t four = vget_lane_u32(vreinterpret_u32_u8(m), 0);
        memcpy(d + b, &four, 4);  /* the address may be odd */
    }
    return b;
}

/*
 * Brief: bring out the detail of a row: differences to a smoothed picture grow.
 * Params: s - the row (up to 16383); soft - the same row of the smoothed picture; n - length; least - smaller
 *         differences stay as they are, and all lose as much before they grow; most - larger ones grow like this
 *         one; share - how much they grow, of 256; d - receives n values, may be s.
 * Returns: nothing.
 */
inline void crispRow(const uint16_t *s, const uint16_t *soft, int n, int least, int most, int share, uint16_t *d) {
    const int16x8_t low = vdupq_n_s16((int16_t)least), high = vdupq_n_s16((int16_t)(most - least)), zero = vdupq_n_s16(0);
    int x = 0;
    for (; x + 8 <= n; x += 8) {
        const int16x8_t v = vreinterpretq_s16_u16(vld1q_u16(s + x));
        const int16x8_t e = vsubq_s16(v, vreinterpretq_s16_u16(vld1q_u16(soft + x))), sign = vshrq_n_s16(e, 15);
        const int16x8_t part = vminq_s16(vmaxq_s16(vsubq_s16(vabsq_s16(e), low), zero), high);
        const int16x8_t more = vshrq_n_s16(vmulq_n_s16(part, (int16_t)share), 8);
        vst1q_u16(d + x, vreinterpretq_u16_s16(vmaxq_s16(vaddq_s16(v, vsubq_s16(veorq_s16(more, sign), sign)), zero)));
    }
    for (; x < n; x++) {
        const int e = s[x] - soft[x], part = std::min(std::max(abs(e) - least, 0), most - least) * share >> 8;
        d[x] = (uint16_t)std::max(0, s[x] + (e < 0 ? -part : part));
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
 * Brief: remove small dark dots, up to three pixels wide: a pixel that is darker than everything on a
 *        ring around it, while the ring itself is even, gets the ring's mean. How much darker
 *        depends on the noise: far darker spots are real.
 * Params: r - seven rows, readable from -3 to n + 2; even - per brightness, how far the ring's pixels may
 *         be apart; n - pixels (at least 8); d - receives the row.
 * Returns: nothing.
 */
inline void dotsRow(const uint8_t *const *r, const uint8_t *even, int n, uint8_t *d) {
    const Table64 table(even);  /* for brightnesses in steps of 4 */
    for (int x = 0; x < n; x += 8) {
        if (x + 8 > n)
            x = n - 8;
        const uint8x8_t c = vld1_u8(r[3] + x);
        const uint8x8_t p[8] = { vld1_u8(r[3] + x - 3), vld1_u8(r[3] + x + 3), vld1_u8(r[0] + x), vld1_u8(r[6] + x),
                                 vld1_u8(r[1] + x - 2), vld1_u8(r[1] + x + 2), vld1_u8(r[5] + x - 2), vld1_u8(r[5] + x + 2) };
        uint8x8_t low = p[0], high = p[0];
        for (int k = 1; k < 8; k++) {
            low = vmin_u8(low, p[k]);
            high = vmax_u8(high, p[k]);
        }
        const uint8x8_t mean = vrhadd_u8(vrhadd_u8(vrhadd_u8(p[0], p[1]), vrhadd_u8(p[2], p[3])),
                                         vrhadd_u8(vrhadd_u8(p[4], p[5]), vrhadd_u8(p[6], p[7])));
        const uint8x8_t most = table.at(vshr_n_u8(mean, 2));
        const uint8x8_t deep = vqsub_u8(low, c);  /* 0 if it isn't darker than the whole ring */
        const uint8x8_t dot = vand_u8(vand_u8(vcgt_u8(deep, vshr_n_u8(most, 2)), vcle_u8(vsub_u8(high, low), most)),
                                      vcle_u8(deep, vqadd_u8(most, vqadd_u8(most, most))));
        vst1_u8(d + x, vbsl_u8(dot, mean, c));
    }
}

/* For grainRow(): per brightness in steps of 4, the limit (1..127), and 32767 / limit in two bytes. */
struct GrainLimit {
    uint8_t near[64], low[64], high[64];

    /*
     * Brief: set one entry.
     * Params: i - brightness / 4; v - the limit.
     * Returns: nothing.
     */
    void set(int i, int v) {
        near[i] = (uint8_t)clampi(v, 1, 127);
        low[i] = (uint8_t)((32767 / near[i]) & 255);
        high[i] = (uint8_t)((32767 / near[i]) >> 8);
    }
};

/* Samples per side of a cell of the texture map, see textureMap() in HdrFusion.cpp. activeRow() counts on 8. */
const int TEXTURE_CELL = 8;

/*
 * Brief: count the samples of a row that differ from their 4 neighbours by more than a limit.
 * Params: s - the row, with rows above and below it (up to 4095); w - its length; limit - for each cell of TEXTURE_CELL samples;
 *         cells - how many; count - grows by the number found in each cell. The last cell may be cut off, it looks
 *         at the last TEXTURE_CELL samples then. The first and the last sample are never counted.
 * Returns: nothing.
 */
inline void activeRow(const uint16_t *s, int w, const uint16_t *limit, int cells, uint8_t *count) {
    for (int c = 0; c < cells; c++) {
        const uint16_t *p = s + clampi(c * TEXTURE_CELL, 1, w - 1 - TEXTURE_CELL);
        const uint16x8_t near = vaddq_u16(vaddq_u16(vld1q_u16(p - 1), vld1q_u16(p + 1)), vaddq_u16(vld1q_u16(p - w), vld1q_u16(p + w)));
        const uint16x8_t much = vcgtq_u16(vabdq_u16(vshlq_n_u16(vld1q_u16(p), 2), near), vdupq_n_u16(limit[c]));
        count[c] = (uint8_t)(count[c] + vget_lane_u64(vpaddl_u32(vpaddl_u16(vpaddl_u8(vshr_n_u8(vmovn_u16(much), 7)))), 0));
    }
}

/*
 * Brief: mix a filtered row with the original one.
 * Params: s - original; f - filtered (up to 4095); share - how much of the filtered one counts, 128 = all; n - length (at least 8);
 *         d - receives n values, may be f.
 * Returns: nothing.
 */
inline void blendRow(const uint16_t *s, const uint16_t *f, const uint8_t *share, int n, uint16_t *d) {
    int x = 0;
    for (; x + 8 <= n; x += 8) {
        const int16x8_t a = vreinterpretq_s16_u16(vld1q_u16(s + x)), b = vreinterpretq_s16_u16(vld1q_u16(f + x));
        const int16x8_t part = vreinterpretq_s16_u16(vshll_n_u8(vld1_u8(share + x), 7));  /* 128 -> 16384 */
        vst1q_u16(d + x, vreinterpretq_u16_s16(vaddq_s16(a, vrshrq_n_s16(vqdmulhq_s16(vshlq_n_s16(vsubq_s16(b, a), 3), part), 2))));
    }
    for (; x < n; x++)
        d[x] = (uint16_t)(s[x] + (((f[x] - s[x]) * share[x] + 64) >> 7));
}

/*
 * Brief: the same for pixels.
 * Params: see above.
 * Returns: nothing.
 */
inline void blendRow(const uint8_t *s, const uint8_t *f, const uint8_t *share, int n, uint8_t *d) {
    int x = 0;
    for (; x + 8 <= n; x += 8) {
        const uint8x8_t a = vld1_u8(s + x), part = vld1_u8(share + x);
        /* a * (128 - part) + f * part, both products fit: 255 * 128 */
        const uint16x8_t sum = vmlal_u8(vmull_u8(a, vsub_u8(vdup_n_u8(128), part)), vld1_u8(f + x), part);
        vst1_u8(d + x, vrshrn_n_u16(sum, 7));
    }
    for (; x < n; x++)
        d[x] = (uint8_t)((s[x] * (128 - share[x]) + f[x] * share[x] + 64) >> 7);
}

/*
 * Brief: smooth the grain of single pixels: every pixel moves towards its 8 neighbours. A
 *        neighbour that differs by little counts fully, one that differs by the limit or more is
 *        across an edge and doesn't count (Tukey's biweight), so edges and strong detail stay.
 *        No pixel stays darker or brighter than all of its neighbours, so single dots disappear.
 * Params: up/row/down - three rows, readable from -1 to n; limit - the difference that is no longer
 *         noise, see GrainLimit; share - how far a pixel moves, 32767 = to the mean of the
 *         neighbours; n - pixels (at least 8); d - receives the row.
 * Returns: nothing.
 */
inline void grainRow(const uint8_t *up, const uint8_t *row, const uint8_t *down, const GrainLimit &limit,
                     int16_t share, int n, uint8_t *d) {
    const Table64 near(limit.near), low8(limit.low), high8(limit.high);
    const int16x8_t full = vdupq_n_s16(32767);
    const uint8_t *const at[8] = { row - 1, row + 1, up, down, up - 1, up + 1, down - 1, down + 1 };
    for (int x = 0; x < n; x += 8) {
        if (x + 8 > n)
            x = n - 8;
        const uint8x8_t c = vld1_u8(row + x);
        const uint8x8_t level = vshr_n_u8(c, 2);
        const int16x8_t most = vreinterpretq_s16_u16(vmovl_u8(near.at(level)));
        const int16x8_t one = vreinterpretq_s16_u16(vorrq_u16(vmovl_u8(low8.at(level)), vshll_n_u8(high8.at(level), 8)));
        int16x8_t sum[2] = { vdupq_n_s16(0), vdupq_n_s16(0) };
        uint8x8_t low = vdup_n_u8(255), high = vdup_n_u8(0);
        for (int k = 0; k < 8; k++) {
            const uint8x8_t o = vld1_u8(at[k] + x);
            low = vmin_u8(low, o);
            high = vmax_u8(high, o);
            const int16x8_t diff = vreinterpretq_s16_u16(vsubl_u8(o, c));
            int16x8_t t = vmulq_s16(vminq_s16(vabsq_s16(diff), most), one);
            t = vsubq_s16(full, vqdmulhq_s16(t, t));
            t = vqdmulhq_s16(t, t);
            sum[k >> 2] = vaddq_s16(sum[k >> 2], vqrdmulhq_s16(vshlq_n_s16(diff, 5), t));
        }
        /* the corners are further away and count 0.7; then the weights add up to 6.8; the sum is times 32, here also times 4 */
        const int16x8_t all = vaddq_s16(sum[0], vqdmulhq_n_s16(sum[1], 22937));
        const int16x8_t move = vrshrq_n_s16(vqdmulhq_n_s16(vqdmulhq_n_s16(vshlq_n_s16(all, 2), 4819), share), 7);
        const uint8x8_t moved = vqmovun_s16(vaddq_s16(vreinterpretq_s16_u16(vmovl_u8(c)), move));
        /* a pixel darker or brighter than all around it is a dot of noise; lines and corners have company */
        vst1_u8(d + x, vmin_u8(vmax_u8(moved, low), high));
    }
}

/*
 * Brief: one row of the filter for large colour patches: every block becomes the mean of its neighbours
 *        in one direction, weighted by distance and by how close their brightness and colour are.
 * Params: g/u/v - per neighbour, the blocks' brightness and colours, aligned so that index x belongs to
 *         output x; near - weight of each neighbour by its distance; taps - neighbours; luma/colour - what a
 *         squared difference counts, from 1 on a neighbour is left out; n - blocks (at least 4);
 *         dg/du/dv - receive the result.
 * Returns: nothing.
 */
inline void patchRow(const float *const *g, const float *const *u, const float *const *v, const float *near, int taps,
                     float luma, float colour, int n, float *dg, float *du, float *dv) {
    const int mid = taps / 2;
    const float32x4_t one = vdupq_n_f32(1), none = vdupq_n_f32(0);
    for (int x = 0; x < n; x += 4) {
        if (x + 4 > n)
            x = n - 4;
        const float32x4_t cg = vld1q_f32(g[mid] + x), cu = vld1q_f32(u[mid] + x), cv = vld1q_f32(v[mid] + x);
        float32x4_t norm = none, sg = none, su = none, sv = none;
        for (int k = 0; k < taps; k++) {
            const float32x4_t og = vsubq_f32(vld1q_f32(g[k] + x), cg), ou = vsubq_f32(vld1q_f32(u[k] + x), cu),
                              ov = vsubq_f32(vld1q_f32(v[k] + x), cv);
            const float32x4_t far = vmlaq_n_f32(vmulq_n_f32(vmulq_f32(og, og), luma), vmlaq_f32(vmulq_f32(ou, ou), ov, ov), colour);
            float32x4_t t = vmaxq_f32(vsubq_f32(one, far), none);
            t = vmulq_n_f32(vmulq_f32(t, t), near[k]);
            norm = vaddq_f32(norm, t);
            sg = vmlaq_f32(sg, t, og);
            su = vmlaq_f32(su, t, ou);
            sv = vmlaq_f32(sv, t, ov);
        }
        float32x4_t r = vrecpeq_f32(norm);
        r = vmulq_f32(r, vrecpsq_f32(norm, r));
        r = vmulq_f32(r, vrecpsq_f32(norm, r));
        vst1q_f32(dg + x, vmlaq_f32(cg, sg, r));
        vst1q_f32(du + x, vmlaq_f32(cu, su, r));
        vst1q_f32(dv + x, vmlaq_f32(cv, sv, r));
    }
}

/*
 * Brief: add a slowly changing correction to a row: one number for 4 samples, smoothly enlarged. A
 *        small regular pattern takes the place of plain rounding, or its steps would show.
 * Params: s - n corrections in 1/64 levels, readable from -1 to n; n - corrections; y - which row it
 *         is, for the pattern; cw - samples (those after the last 4 * n stay as they are); d - the
 *         row, changed in place.
 * Returns: nothing.
 */
inline void enlargeRow4(const int16_t *s, int n, int y, int cw, uint8_t *d) {
    /* sample 4x + i lies at (2i - 3) / 8 from the centre of number x */
    static const int16_t own[4] = { 5, 7, 7, 5 }, before[4] = { 3, 1, 0, 0 }, after[4] = { 0, 0, 1, 3 };
    static const int16_t pattern[2][4] = { { 64, 320, 64, 320 }, { 448, 192, 448, 192 } };  /* of 8 * 64 */
    const int16x4_t o = vld1_s16(own), b = vld1_s16(before), a = vld1_s16(after), r = vld1_s16(pattern[y & 1]);
    int x = 0;
    for (; x + 2 <= n && 4 * x + 8 <= cw; x += 2) {
        const int32x4_t v0 = vmlal_n_s16(vmlal_n_s16(vmlal_n_s16(vmovl_s16(r), o, s[x]), b, s[x - 1]), a, s[x + 1]);
        const int32x4_t v1 = vmlal_n_s16(vmlal_n_s16(vmlal_n_s16(vmovl_s16(r), o, s[x + 1]), b, s[x]), a, s[x + 2]);
        const int16x8_t add = vcombine_s16(vshrn_n_s32(v0, 9), vshrn_n_s32(v1, 9));  /* rounded down, the pattern is in it */
        vst1_u8(d + 4 * x, vqmovun_s16(vaddq_s16(vreinterpretq_s16_u16(vmovl_u8(vld1_u8(d + 4 * x))), add)));
    }
    for (x *= 4; x < std::min(4 * n, cw); x++) {
        const int i = x / 4, k = x & 3;
        d[x] = (uint8_t)clampi(d[x] + ((s[i] * own[k] + s[i - 1] * before[k] + s[i + 1] * after[k] + pattern[y & 1][k]) >> 9), 0, 255);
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
 *         them; maxv - the largest value a sample of the row can have; col - room for n + 2 numbers; d -
 *         receives the row (may be s).
 * Returns: nothing.
 */
template <typename T>
inline void addUpsampledRow(const T *s, const uint16_t *nf, const uint16_t *no, const uint16_t *ff,
                            const uint16_t *fo, int n, int maxv, int16_t *col, T *d) {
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
 *         mean may differ by base + brightness / slope (slope 24); still - per block, 255 if
 *         nothing moved around there, else 0; s0/s1/su/sv - the sums; count - per block, how
 *         many frames are in them.
 * Returns: how many blocks it did, a multiple of 8.
 */
inline int addBlocks(const uint8_t *r0, const uint8_t *r1, const uint8_t *f0, const uint8_t *f1, const uint8_t *fu,
                     const uint8_t *fv, int n, int base, const uint8_t *still, uint16_t *s0, uint16_t *s1, uint16_t *su, uint16_t *sv,
                     uint8_t *count) {
    const uint16x8_t b = vdupq_n_u16((uint16_t)base);
    int c = 0;
    for (; c + 8 <= n; c += 8) {
        const uint8x16_t a0 = vld1q_u8(f0 + 2 * c), a1 = vld1q_u8(f1 + 2 * c);
        const uint16x8_t gr = vpadalq_u8(vpaddlq_u8(vld1q_u8(r0 + 2 * c)), vld1q_u8(r1 + 2 * c));
        const uint16x8_t gf = vpadalq_u8(vpaddlq_u8(a0), a1);
        /* v * 171 / 4096 is v / 24 for all bytes */
        const uint16x8_t t = vaddq_u16(b, vshrq_n_u16(vmulq_n_u16(vshrq_n_u16(gr, 2), 171), 12));
        const uint16x8_t rest = vreinterpretq_u16_s16(vmovl_s8(vreinterpret_s8_u8(vld1_u8(still + c))));
        const uint16x8_t use = vandq_u16(vcleq_u16(vabdq_u16(gf, gr), vshlq_n_u16(t, 2)), rest);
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
 * Brief: keep the darkest and the brightest value each pixel of a row has had, where its block counts.
 * Params: f - this frame's row, already moved; still - per block (2 pixels), 255 if nothing moved there, else
 *         0; n - blocks; least/most - 2 * n values each, changed in place.
 * Returns: nothing.
 */
inline void keepEnds(const uint8_t *f, const uint8_t *still, int n, uint8_t *least, uint8_t *most) {
    int c = 0;
    for (; c + 8 <= n; c += 8) {
        const uint8x8_t s = vld1_u8(still + c);
        const uint8x8x2_t z = vzip_u8(s, s);
        const uint8x16_t s2 = vcombine_u8(z.val[0], z.val[1]), v = vld1q_u8(f + 2 * c);
        /* moving things become 255 or 0 and never win */
        vst1q_u8(least + 2 * c, vminq_u8(vld1q_u8(least + 2 * c), vornq_u8(v, s2)));
        vst1q_u8(most + 2 * c, vmaxq_u8(vld1q_u8(most + 2 * c), vandq_u8(v, s2)));
    }
    for (; c < n; c++)
        for (int k = 2 * c; k < 2 * c + 2; k++)
            if (still[c]) {
                least[k] = std::min(least[k], f[k]);
                most[k] = std::max(most[k], f[k]);
            }
}

/*
 * Brief: now and then a pixel of the sensor loses most of its light or gets far too much, and a mean over a few
 *        frames keeps such a spot as a dot. Where the darkest or the brightest value is far from the mean, take the
 *        mean without it.
 * Params: s - the sums of a row; least/most - the ends; count - per block (2 pixels), samples in the sums; n -
 *         blocks; far - from how many levels on; d - the means, changed in place.
 * Returns: nothing.
 */
inline void dropStray(const uint16_t *s, const uint8_t *least, const uint8_t *most, const uint8_t *count, int n, int far,
                      uint8_t *d) {
    const uint8x16_t limit = vdupq_n_u8((uint8_t)far);
    for (int c = 0; c < n; c += 8) {
        int end = std::min(c + 8, n);
        if (c + 8 <= n) {  /* mostly there is none */
            const uint8x16_t v = vld1q_u8(d + 2 * c);
            const uint8x16_t off = vmaxq_u8(vqsubq_u8(v, vld1q_u8(least + 2 * c)), vqsubq_u8(vld1q_u8(most + 2 * c), v));
            const uint64x2_t any = vreinterpretq_u64_u8(vcgtq_u8(off, limit));
            if ((vgetq_lane_u64(any, 0) | vgetq_lane_u64(any, 1)) == 0)
                end = c;
        }
        for (int b = c; b < end; b++)
            for (int k = 2 * b; k < 2 * b + 2; k++) {
                int sum = s[k], left = count[b];
                if (left < 3)
                    continue;
                if (d[k] - least[k] > far) {
                    sum -= least[k];
                    left--;
                }
                if (most[k] - d[k] > far) {
                    sum -= most[k];
                    left--;
                }
                d[k] = (uint8_t)((sum + left / 2) / left);
            }
    }
}

/*
 * Brief: how different two tiles of 64 x 64 pixels are.
 * Params: a/b - their first pixels; stride - bytes from row to row, the same for both.
 * Returns: the sum of the differences in every other row.
 */
inline uint32_t tileDifference(const uint8_t *a, const uint8_t *b, int stride) {
    uint16x8_t sum = vdupq_n_u16(0);  /* at most 128 additions of 2 * 255 */
    for (int y = 0; y < 64; y += 2)
        for (int x = 0; x < 64; x += 16)
            sum = vpadalq_u8(sum, vabdq_u8(vld1q_u8(a + y * stride + x), vld1q_u8(b + y * stride + x)));
    const uint64x2_t s = vpaddlq_u32(vpaddlq_u16(sum));
    return (uint32_t)(vgetq_lane_u64(s, 0) + vgetq_lane_u64(s, 1));
}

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
 * brightenRow(): differences to the surroundings grow up to this many levels. Larger ones are edges: they get less, and
 * nothing from CLARITY_END on, or they would get a dark and a bright line.
 */
const int CLARITY_MOST = 24, CLARITY_END = 72;
/* brightenRow(): a pixel that is more levels than that brighter than its surroundings doesn't belong to them. */
const int OWN_LIGHT = 10;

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
 * Brief: brighten the dark areas of one row of 2x2 blocks, and let everything stand out a
 *        little more from its surroundings. Each block's surroundings
 *        come from the four nearest points of a coarse grid, weighted by distance and
 *        by how close their brightness is to the block's.
 * Params: luma - the blocks' own brightness; node - brightness of the four points per
 *         block (top left, top right, bottom left, bottom right), then their surroundings;
 *         dist - how much the points count by distance; range - by difference in brightness
 *         (0..255, for 0..63); gain - the curve; clarity - share of the difference between a
 *         pixel and its surroundings that gets added, of 256; n - blocks (at least 8, a multiple of 8 is
 *         fastest); y0/y1/u/v - the rows, changed in place.
 * Returns: nothing.
 */
inline void brightenRow(const uint8_t *luma, const uint8_t *const *node, const Distance &dist,
                        const uint8_t *range, const ShadowGain &gain, int clarity, int n, uint8_t *y0,
                        uint8_t *y1, uint8_t *u, uint8_t *v) {
    const Table64 like(range);
    uint8_t rest[8 * 4];
    for (int x = 0; x < n; x += 8) {
        /* The last blocks, if fewer than 8, are worked on in copies: the rows are changed in place. */
        const int left = n - x;
        uint8_t *py0 = y0 + 2 * x, *py1 = y1 + 2 * x, *pu = u + x, *pv = v + x;
        uint8_t in[9][8], ry[2][16];
        const uint8_t *l = luma + x, *nd[8];
        for (int k = 0; k < 8; k++)
            nd[k] = node[k] + x;
        if (left < 8) {
            memset(in, 0, sizeof(in));
            memcpy(in[8], l, left);
            for (int k = 0; k < 8; k++) {
                memcpy(in[k], nd[k], left);
                nd[k] = in[k];
            }
            l = in[8];
            memcpy(ry[0], py0, 2 * left);
            memcpy(ry[1], py1, 2 * left);
            memcpy(rest, pu, left);
            memcpy(rest + 8, pv, left);
            py0 = ry[0];
            py1 = ry[1];
            pu = rest;
            pv = rest + 8;
        }
        const uint8x8_t c = vld1_u8(l);
        uint16x8_t norm = vdupq_n_u16(0), plain = norm;
        uint32x4_t a0 = vdupq_n_u32(0), a1 = a0;
        for (int k = 0; k < 4; k++) {
            const uint8x8_t d = vld1_u8(dist.w[k]);
            const uint16x8_t wk = vmull_u8(d, like.at(vabd_u8(c, vld1_u8(nd[k]))));
            const uint8x8_t s = vld1_u8(nd[4 + k]);
            const uint16x8_t b = vmovl_u8(s);
            norm = vaddq_u16(norm, wk);
            a0 = vmlal_u16(a0, vget_low_u16(wk), vget_low_u16(b));
            a1 = vmlal_u16(a1, vget_high_u16(wk), vget_high_u16(b));
            plain = vmlal_u8(plain, d, s);
        }
        /*
         * If none of the points resembles the block, all four count, by distance only, or its own
         * brightness if that is higher. So the edge of a lamp isn't brightened like the dark around it.
         */
        const uint8x8_t none = vmovn_u16(vcltq_u16(norm, vdupq_n_u16(64)));
        const uint8x8_t alike = divide(a0, a1, vmaxq_u16(norm, vdupq_n_u16(1)));
        const uint8x8_t any = vmax_u8(c, vrshrn_n_u16(vsraq_n_u16(plain, plain, 8), 8));  /* / 255 */
        /*
         * Where something bright begins, the pixels in between belong to the dark side. If they were brightened
         * like it, they would become a bright line: so pixels that are clearly brighter than their surroundings
         * only get what fits their own brightness.
         */
        const uint8x8_t around = vmax_u8(vbsl_u8(none, any, alike), vqsub_u8(c, vdup_n_u8(OWN_LIGHT)));
        const uint8x8_t dark = vmvn_u8(around);
        const uint16x8_t cube = vmull_u8(vshrn_n_u16(vmull_u8(dark, dark), 8), dark);
        /* what comes on top of the pixels, 8 fraction bits */
        const int16x8_t add = vqrdmulhq_n_s16(vreinterpretq_s16_u16(vshrq_n_u16(cube, 1)), gain.lift);
        const int16x8x2_t add2 = vzipq_s16(add, add);
        /*
         * The differences count most around medium brightness. In the dark they are mostly noise, and
         * bright things would turn white.
         */
        const uint8x8x2_t around2 = vzip_u8(around, around);
        const int16x8_t clear = vqrdmulhq_n_s16(vreinterpretq_s16_u16(vshlq_n_u16(vmull_u8(around, dark), 1)), (int16_t)clarity);
        const int16x8x2_t clear2 = vzipq_s16(clear, clear);
        const int16x8_t most = vdupq_n_s16(CLARITY_MOST), end = vdupq_n_s16(CLARITY_END);
        auto apart = [&](uint8x8_t p, uint8x8_t a, int16x8_t c) {
            const int16x8_t d = vreinterpretq_s16_u16(vsubl_u8(p, a)), size = vabsq_s16(d);
            const int16x8_t edge = vmaxq_s16(vshrq_n_s16(vsubq_s16(end, size), 1), vdupq_n_s16(0));
            const int16x8_t part = vminq_s16(vminq_s16(size, most), edge);
            const int16x8_t sign = vshrq_n_s16(d, 15);
            return vqrdmulhq_s16(vshlq_n_s16(vsubq_s16(veorq_s16(part, sign), sign), 7), c);
        };
        auto lighter = [&](uint8_t *p, const int16x8x2_t &a) {
            const uint8x16_t s = vld1q_u8(p);
            const int16x8_t lo = vaddq_s16(vqrdmulhq_s16(vreinterpretq_s16_u16(vshll_n_u8(vget_low_u8(s), 7)), a.val[0]),
                                           apart(vget_low_u8(s), around2.val[0], clear2.val[0]));
            const int16x8_t hi = vaddq_s16(vqrdmulhq_s16(vreinterpretq_s16_u16(vshll_n_u8(vget_high_u8(s), 7)), a.val[1]),
                                           apart(vget_high_u8(s), around2.val[1], clear2.val[1]));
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

/*
 * Brief: copy a row that moves sideways. What comes in from outside repeats the edge.
 * Params: s - the row; n - its length; shift - s[x + shift] becomes d[x]; d - receives n samples.
 * Returns: nothing.
 */
inline void shiftRow(const uint8_t *s, int n, int shift, uint8_t *d) {
    const int a = clampi(-shift, 0, n), b = clampi(n - shift, a, n);  /* d[a] to d[b - 1] come from inside */
    memset(d, s[0], a);
    if (b > a)
        memcpy(d + a, s + a + shift, b - a);
    memset(d + b, s[n - 1], n - b);
}

/*
 * Brief: look up a row of pixels in a table.
 * Params: s - n pixels; map - 256 values; n - length; d - receives n values.
 * Returns: nothing.
 */
inline void mapRow(const uint8_t *s, const uint16_t *map, int n, uint16_t *d) {
    int x = 0;
    for (; x + 4 <= n; x += 4) {
        uint32_t v;  /* four pixels with one access */
        memcpy(&v, s + x, 4);
        d[x] = map[v & 255];
        d[x + 1] = map[(v >> 8) & 255];
        d[x + 2] = map[(v >> 16) & 255];
        d[x + 3] = map[v >> 24];
    }
    for (; x < n; x++)
        d[x] = map[s[x]];
}

/* The three colours of a pixel. */
struct Rgb { int r, g, b; };

/*
 * Brief: colours of a sample.
 * Params: y/u/v - the sample, full range as in JPEG.
 * Returns: red, green and blue, 0 to 255.
 */
inline Rgb toRgb(int y, int u, int v) {
    u -= 128;
    v -= 128;
    return { clampi(y + ((359 * v + 128) >> 8), 0, 255), clampi(y - ((88 * u + 183 * v + 128) >> 8), 0, 255),
             clampi(y + ((454 * u + 128) >> 8), 0, 255) };
}

/*
 * Brief: a single picture has pixels that are far too dark or too bright. Keep it near another one that has none.
 * Params: ref - n brightnesses of the good one; slack - how far they may be apart where it is black; n - length;
 *         e - those of the other one on the same scale, changed in place: at most 3/8 and slack away.
 * Returns: nothing.
 */
inline void stayNearRow(const uint16_t *ref, int slack, int n, uint16_t *e) {
    int x = 0;
    for (; x + 8 <= n; x += 8) {
        const uint16x8_t r = vld1q_u16(ref + x);
        const uint16x8_t d = vaddq_u16(vaddq_u16(vshrq_n_u16(r, 2), vshrq_n_u16(r, 3)), vdupq_n_u16((uint16_t)slack));
        vst1q_u16(e + x, vmaxq_u16(vminq_u16(vld1q_u16(e + x), vqaddq_u16(r, d)), vqsubq_u16(r, d)));
    }
    for (; x < n; x++) {
        const int d = (ref[x] >> 2) + (ref[x] >> 3) + slack;
        e[x] = (uint16_t)clampi(e[x], std::max(0, ref[x] - d), std::min(65535, ref[x] + d));
    }
}

/*
 * Brief: where the middle exposure is clipped, the scene is at least that bright. If the dark one says
 *        something else, something moved; it must not leave a dark spot there.
 * Params: s - n pixels of the middle exposure; least - for each of the 256 values the brightness that has to be there, on the
 *         common scale; n - length; e - the brightnesses of the dark one, changed in place.
 * Returns: nothing.
 */
inline void atLeastRow(const uint8_t *s, const uint16_t *least, int n, uint16_t *e) {
    int x = 0;
    for (; x + 8 <= n; x += 8) {
        uint32_t v[2];
        memcpy(v, s + x, 8);
        /* mostly nothing is bright enough */
        if (!((v[0] | v[1]) & 0x80808080u))
            continue;
        uint16_t m[8];
        for (int k = 0; k < 8; k++)
            m[k] = least[s[x + k]];
        vst1q_u16(e + x, vmaxq_u16(vld1q_u16(e + x), vld1q_u16(m)));
    }
    for (; x < n; x++)
        e[x] = std::max(e[x], least[s[x]]);
}

/* One of the exposures for blendRow(), already moved into place. */
struct Exposure {
    const uint16_t *e0, *e1;     /* two rows of brightness on the common scale, 2 per block */
};

/*
 * Brief: blend one row of 2x2 blocks of three exposures. How much each of them counts comes
 *        from the four nearest points of a coarse grid, by distance and by how close their
 *        brightness is to the block's (like in brightenRow()).
 * Params: luma - the blocks' brightness in the middle exposure; node - per block: brightness of
 *         the four points (top left, top right, bottom left, bottom right), their weights of
 *         the dark exposure, their weights of the bright one (0..255, the rest is the middle
 *         one's); dist - how much the points count by distance; range - by difference in
 *         brightness (0..255, for all 256 differences; the usual way only sees the first 64);
 *         f - dark, middle and bright exposure; n - blocks (at least 8; the last group of 8
 *         overlaps the one before if need be); o0/o1 - receive the blended brightness on the
 *         common scale (2 * n each); wd/wb - receive the weights of the dark and the bright
 *         exposure, of 4096.
 * Returns: nothing.
 */
inline void blendRow(const uint8_t *luma, const uint8_t *const *node, const Distance &dist, const uint8_t *range,
                     const Exposure *f, int n, uint16_t *o0, uint16_t *o1, uint16_t *wd, uint16_t *wb) {
    const Table64 like(range);
    const uint16x8_t full = vdupq_n_u16(4096);
    const float32x4_t half = vdupq_n_f32(0.5f), scale = vdupq_n_f32(4096.0f / 255);
    for (int x = 0; x < n; x += 8) {
        if (x + 8 > n)
            x = n - 8;
        const uint8x8_t c = vld1_u8(luma + x);
        /* the factors add up to 256 at most, so the sums fit into 16 bits */
        uint16x8_t norm = vdupq_n_u16(0), a0 = norm, a2 = norm;
        for (int k = 0; k < 4; k++) {
            const uint8x8_t d = vld1_u8(dist.w[k] + (x & 3));
            const uint8x8_t w = vrshrn_n_u16(vmull_u8(d, like.at(vabd_u8(c, vld1_u8(node[k] + x)))), 8);
            norm = vaddw_u8(norm, w);
            a0 = vmlal_u8(a0, w, vld1_u8(node[4 + k] + x));
            a2 = vmlal_u8(a2, w, vld1_u8(node[8 + k] + x));
        }
        /*
         * None of the points resembles the block, like at the edge of a lamp: then the least
         * different one counts, or if all are very different, their distance only. That is rare, so
         * it is done one by one.
         */
        if (vget_lane_u64(vreinterpret_u64_u8(vmovn_u16(vcltq_u16(norm, vdupq_n_u16(8)))), 0)) {
            uint16_t s[3][8];
            vst1q_u16(s[0], a0);
            vst1q_u16(s[1], a2);
            vst1q_u16(s[2], norm);
            for (int j = 0; j < 8; j++) {
                if (s[2][j] >= 8)
                    continue;
                uint32_t w[4], sum = 0, m0 = 0, m2 = 0;
                for (int pass = 0; pass < 2 && sum < 64; pass++) {
                    sum = 0;
                    for (int k = 0; k < 4; k++) {
                        w[k] = dist.w[k][(x & 3) + j] * (pass ? 256 : range[abs(luma[x + j] - node[k][x + j])]);
                        sum += w[k];
                    }
                }
                for (int k = 0; k < 4; k++) {
                    m0 += w[k] * node[4 + k][x + j];
                    m2 += w[k] * node[8 + k][x + j];
                }
                s[0][j] = (uint16_t)((m0 + sum / 2) / sum);
                s[1][j] = (uint16_t)((m2 + sum / 2) / sum);
                s[2][j] = 1;
            }
            a0 = vld1q_u16(s[0]);
            a2 = vld1q_u16(s[1]);
            norm = vld1q_u16(s[2]);
        }
        /* Nothing to blend where only the middle exposure counts, and that is often half of the picture. */
        const uint16x8_t others = vorrq_u16(a0, a2);
        const uint16x4_t any = vorr_u16(vget_low_u16(others), vget_high_u16(others));
        const bool plain = !vget_lane_u64(vreinterpret_u64_u16(any), 0);
        const float32x4_t n0 = lowFloats(norm), n1 = highFloats(norm);
        float32x4_t r0 = vrecpeq_f32(n0), r1 = vrecpeq_f32(n1);
        r0 = vmulq_f32(vmulq_f32(r0, vrecpsq_f32(n0, r0)), scale);
        r1 = vmulq_f32(vmulq_f32(r1, vrecpsq_f32(n1, r1)), scale);
        /* shares of 4096 */
        auto share = [&](uint16x8_t a) {
            return vcombine_u16(vmovn_u32(vcvtq_u32_f32(vmlaq_f32(half, lowFloats(a), r0))),
                                vmovn_u32(vcvtq_u32_f32(vmlaq_f32(half, highFloats(a), r1))));
        };
        uint16x8_t p[3];
        if (plain) {
            p[0] = p[2] = vdupq_n_u16(0);
            for (int h = 0; h < 2; h++) {
                vst1q_u16(o0 + 2 * x + 8 * h, vld1q_u16(f[1].e0 + 2 * x + 8 * h));
                vst1q_u16(o1 + 2 * x + 8 * h, vld1q_u16(f[1].e1 + 2 * x + 8 * h));
            }
        } else {
            p[0] = vminq_u16(share(a0), full);
            p[2] = vminq_u16(share(a2), vsubq_u16(full, p[0]));
            p[1] = vsubq_u16(vsubq_u16(full, p[0]), p[2]);

            /* brightness: a block is two pixels wide */
            const uint16x8x2_t z0 = vzipq_u16(p[0], p[0]), z1 = vzipq_u16(p[1], p[1]), z2 = vzipq_u16(p[2], p[2]);
            auto blend = [&](const uint16_t *s0, const uint16_t *s1, const uint16_t *s2, uint16_t *d) {
                for (int h = 0; h < 2; h++) {
                    const uint16x8_t v0 = vld1q_u16(s0 + 8 * h), v1 = vld1q_u16(s1 + 8 * h),
                                     v2 = vld1q_u16(s2 + 8 * h);
                    uint32x4_t lo = vmull_u16(vget_low_u16(v0), vget_low_u16(z0.val[h]));
                    uint32x4_t hi = vmull_u16(vget_high_u16(v0), vget_high_u16(z0.val[h]));
                    lo = vmlal_u16(lo, vget_low_u16(v1), vget_low_u16(z1.val[h]));
                    hi = vmlal_u16(hi, vget_high_u16(v1), vget_high_u16(z1.val[h]));
                    lo = vmlal_u16(lo, vget_low_u16(v2), vget_low_u16(z2.val[h]));
                    hi = vmlal_u16(hi, vget_high_u16(v2), vget_high_u16(z2.val[h]));
                    vst1q_u16(d + 8 * h, vcombine_u16(vrshrn_n_u32(lo, 12), vrshrn_n_u32(hi, 12)));
                }
            };
            blend(f[0].e0 + 2 * x, f[1].e0 + 2 * x, f[2].e0 + 2 * x, o0 + 2 * x);
            blend(f[0].e1 + 2 * x, f[1].e1 + 2 * x, f[2].e1 + 2 * x, o1 + 2 * x);
        }
        vst1q_u16(wd + x, p[0]);
        vst1q_u16(wb + x, p[2]);
    }
}

}  // namespace kernels
}  // namespace hdr
