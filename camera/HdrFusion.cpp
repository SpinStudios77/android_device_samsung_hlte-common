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

#include "HdrFusion.h"
#include "PhotoKernels.h"

#include <math.h>
#include <setjmp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include <algorithm>
#include <functional>
#include <mutex>

extern "C" {
#include <jpeglib.h>
}

namespace hdr {

using namespace kernels;

namespace {

/* Weight maps are computed on blocks of LOW x LOW pixels, then blurred. */
const int LOW = 8;
/* Fixed-point scale of the normalised weights (they sum to WSCALE). */
const int WSHIFT = 12;
const int WSCALE = 1 << WSHIFT;
/* Largest alignment shift searched, in full-resolution pixels (each way). */
const int MAX_SHIFT = 128;
/*
 * Luma difference (0..255) at which two areas stop sharing fusion weights
 * (Gaussian sigma of the edge-aware smoothing and upsampling).
 */
const double RANGE_SIGMA = 20.0;
/*
 * Night merge ghost rejection: a 2x2 block of a frame is left out when its mean
 * luma differs from the reference by more than GHOST_BASE + luma / GHOST_SLOPE.
 */
const int GHOST_BASE = 14;
const int GHOST_SLOPE = 24;
/* Chroma smoothing of night shots: radius (chroma pixels) and luma range sigma. */
const int CHROMA_RADIUS = 3;
const double CHROMA_SIGMA = 12.0;
/*
 * Night local tone mapping (see nightToneMap): every area is brightened by a
 * gain chosen from the brightness of its surroundings b (0..1), the gain of the
 * curve b + NIGHT_LIFT * b * (1 - b)^3, at most NIGHT_MAX_GAIN. Averaging halves
 * the noise, which leaves room to open up the dark areas; bright areas barely
 * move, and textures keep their contrast because one area shares one gain.
 * Chroma follows with the square root of the gain, at most NIGHT_CHROMA_MAX.
 * The surroundings are the luma smoothed edge-aware over NIGHT_BASE_PASSES
 * passes (each one widens the area that is averaged).
 */
const double NIGHT_LIFT = 1.6;
/*
 * Night white balance (see neutralizeCast): share of the measured colour cast
 * that is removed, the largest shift in chroma levels, and the luma range the
 * cast is measured on.
 */
const double NIGHT_WB = 0.25;
const double WB_MAX_SHIFT = 12.0;
const int WB_LUMA_MIN = 24;
const int WB_LUMA_MAX = 235;
/* Luma noise reduction (see denoiseLuma): filter radius at each (half and quarter) level. */
const int LUMA_NR_RADIUS = 3;
/* Night shots: luma noise reduction strength (in units of the measured noise). */
const double NIGHT_NR = 1.5;
/*
 * HDR (see fuse and learnResponse): linear light above which highlights are
 * rolled off (0.5 = luma ~186), strength of the local shadow lift (gain
 * 1 + HDR_LIFT * (1 - b)^3, like Night's), and the reference luma range and
 * sample count used to learn how the other exposures map onto it.
 */
const double HDR_KNEE = 0.5;
const double HDR_LIFT = 0.6;
const int RESP_REF_MIN = 8;
const int RESP_REF_MAX = 230;
const uint32_t RESP_MIN_SAMPLES = 64;
const double NIGHT_MAX_GAIN = 3.0;
const double NIGHT_CHROMA_MAX = 1.4;
const int NIGHT_BASE_PASSES = 6;
/* Size of the full-resolution patch used for the one-pixel alignment refinement. */
const int REFINE_W = 1024;
const int REFINE_H = 768;

/*
 * Brief: round up to a multiple of a power of two.
 * Params: v - value; a - alignment (power of two).
 * Returns: the aligned value.
 */
inline int alignUp(int v, int a) {
    return (v + a - 1) & ~(a - 1);
}

/* A grayscale image used by the alignment pyramid. */
struct Gray {
    int w = 0;
    int h = 0;
    Buffer<uint8_t> p;
};

/*
 * Brief: halve a grayscale image (2x2 box average).
 * Params: src - input (any size >= 2x2); dst - receives the half-size image.
 * Returns: nothing.
 */
void halve(const Gray &src, Gray *dst) {
    dst->w = src.w / 2;
    dst->h = src.h / 2;
    dst->p.resize((size_t)dst->w * dst->h);
    for (int y = 0; y < dst->h; y++) {
        const uint8_t *r0 = &src.p[(size_t)(2 * y) * src.w];
        halveRows(r0, r0 + src.w, &dst->p[(size_t)y * dst->w], dst->w);
    }
}

/*
 * Brief: median threshold bitmap of an image: pixel above the median, and
 *        pixel far enough from the median to be trusted.
 * Params: g - image; tb - receives 1 where above the median; eb - receives 1
 *         where |pixel - median| > 4.
 * Returns: nothing.
 */
void bitmaps(const Gray &g, Buffer<uint8_t> *tb, Buffer<uint8_t> *eb) {
    const size_t n = (size_t)g.w * g.h;
    uint32_t hist[256] = {0};
    std::mutex lock;
    parallelFor(g.h, [&](int y0, int y1) {
        /* Four counters per value: neighbours are often equal, and each would wait for the one before. */
        uint32_t part[4][256] = {{0}};
        const uint8_t *p = g.p.data() + (size_t)y0 * g.w, *end = g.p.data() + (size_t)y1 * g.w;
        for (; p + 4 <= end; p += 4)
            for (int k = 0; k < 4; k++)
                part[k][p[k]]++;
        for (; p < end; p++)
            part[0][*p]++;
        std::lock_guard<std::mutex> guard(lock);
        for (int v = 0; v < 256; v++)
            hist[v] += part[0][v] + part[1][v] + part[2][v] + part[3][v];
    });
    size_t acc = 0;
    int median = 0;
    for (; median < 255; median++) {
        acc += hist[median];
        if (acc * 2 >= n)
            break;
    }
    tb->resize(n);
    eb->resize(n);
    parallelFor(g.h, [&](int y0, int y1) {
        const size_t at = (size_t)y0 * g.w;
        threshold(&g.p[at], (y1 - y0) * g.w, (uint8_t)median, 4, &(*tb)[at], &(*eb)[at]);
    });
}

/*
 * Brief: count mismatching trusted bits between two bitmaps for one shift.
 * Params: w/h - bitmap size; t1/e1 - reference bitmaps; t2/e2 - test bitmaps;
 *         sx/sy - the test bitmap is read at (x + sx, y + sy);
 *         ystep - compare every ystep-th row (2 on the largest level for speed).
 * Returns: the mismatch count over the overlapping area, scaled to the full
 *          area so that different shifts compare fairly.
 */
uint64_t mismatch(int w, int h, const Buffer<uint8_t> &t1, const Buffer<uint8_t> &e1,
                  const Buffer<uint8_t> &t2, const Buffer<uint8_t> &e2, int sx, int sy,
                  int ystep) {
    int x0 = std::max(0, -sx), x1 = std::min(w, w - sx);
    int y0 = std::max(0, -sy), y1 = std::min(h, h - sy);
    if (x1 <= x0 || y1 <= y0)
        return UINT64_MAX;
    uint64_t err = 0;
    for (int y = y0; y < y1; y += ystep) {
        const size_t a = (size_t)y * w + x0, b = (size_t)(y + sy) * w + sx + x0;
        err += countDifferent(&t1[a], &e1[a], &t2[b], &e2[b], x1 - x0);
    }
    uint64_t area = (uint64_t)(x1 - x0) * ((y1 - y0 + ystep - 1) / ystep);
    return err * ((uint64_t)w * h) / area;
}

/*
 * Brief: the best of the 9 shifts up to one step around a start.
 * Params: cost - cost(ox, oy) of an offset, -1..1 each way, a number of differing
 *         places; ox/oy - receive the best offset (the start itself, unless another one
 *         is better by more than chance: in the dark, noise is all there is to compare);
 *         threads - whether the comparisons are large enough for several threads.
 * Returns: nothing.
 */
void bestNeighbour(const std::function<uint64_t(int, int)> &cost, bool threads, int *ox, int *oy) {
    uint64_t e[9];
    parallelFor(9, [&](int first, int last) {
        for (int i = first; i < last; i++)
            e[i] = cost(i % 3 - 1, i / 3 - 1);
    }, threads ? 1 : 9);
    int best = 4;
    for (int i = 0; i < 9; i++)
        if (e[i] < e[best])
            best = i;
    if ((double)(e[4] - e[best]) < 5 * sqrt((double)e[4]))
        best = 4;
    *ox = best % 3 - 1;
    *oy = best / 3 - 1;
}

/*
 * Brief: half-resolution luma of a frame, the base of the alignment pyramid.
 * Params: f - frame; g - receives the image.
 * Returns: nothing.
 */
void halfLuma(const Frame &f, Gray *g) {
    g->w = f.width / 2;
    g->h = f.height / 2;
    g->p.resize((size_t)g->w * g->h);
    parallelFor(g->h, [&](int y0, int y1) {
        for (int y = y0; y < y1; y++) {
            const uint8_t *r0 = &f.y[(size_t)(2 * y) * f.width];
            halveRows(r0, r0 + f.width, &g->p[(size_t)y * g->w], g->w);
        }
    });
}

/*
 * Brief: share of pixels trusted by an exclusion bitmap.
 * Params: eb - exclusion bitmap (1 = trusted).
 * Returns: the trusted fraction, 0..1.
 */
double trustedShare(const Buffer<uint8_t> &eb) {
    size_t n = 0;
    for (uint8_t v : eb)
        n += v;
    return eb.empty() ? 0 : (double)n / eb.size();
}

}  // namespace

bool copyNv16(const uint8_t *data, size_t size, int width, int height, Frame *out) {
    if (!data || width < 16 || height < 16 || (width & 1) || (height & 1))
        return false;
    /* The HAL pads the stride and the plane height; find the layout that fits. */
    const int strides[] = { alignUp(width, 32), alignUp(width, 16), width };
    const int scans[] = { alignUp(height, 32), alignUp(height, 16), height };
    int stride = 0, scan = 0;
    for (int s : strides) {
        for (int h : scans) {
            size_t need = (size_t)s * h * 2;
            if (!stride && need <= size && size - need < (size_t)s * 16) {
                stride = s;
                scan = h;
            }
        }
    }
    if (!stride)
        return false;

    out->width = width;
    out->height = height;
    out->y.resize((size_t)width * height);
    out->u.resize((size_t)(width / 2) * (height / 2));
    out->v.resize((size_t)(width / 2) * (height / 2));
    const uint8_t *uv = data + (size_t)stride * scan;
    parallelFor(height / 2, [&](int y0, int y1) {
        for (int y = 2 * y0; y < 2 * y1; y++)
            memcpy(&out->y[(size_t)y * width], data + (size_t)y * stride, width);
        for (int y = y0; y < y1; y++) {
            const uint8_t *r0 = uv + (size_t)(2 * y) * stride;
            const size_t at = (size_t)y * (width / 2);
            splitChroma(r0, r0 + stride, &out->u[at], &out->v[at], width / 2);
        }
    });
    return true;
}

void Aligner::setReference(const Frame &ref) {
    /* Pyramid of the reference: level 0 is half resolution. */
    std::vector<Gray> pyr(1);
    halfLuma(ref, &pyr[0]);
    while (pyr.back().w >= 64 && pyr.back().h >= 64) {
        Gray next;
        halve(pyr.back(), &next);
        pyr.push_back(std::move(next));
    }
    mLevels = (int)pyr.size();
    mW.assign(mLevels, 0);
    mH.assign(mLevels, 0);
    mTb.assign(mLevels, {});
    mEb.assign(mLevels, {});
    for (int l = 0; l < mLevels; l++) {
        mW[l] = pyr[l].w;
        mH[l] = pyr[l].h;
        bitmaps(pyr[l], &mTb[l], &mEb[l]);
    }
    /* A flat reference (dark, featureless) gives no reliable match. */
    mFlat = trustedShare(mEb[0]) < 0.02;

    /*
     * Full-resolution patch (centre of the frame, away from the borders by more
     * than the largest shift) for the final one-pixel refinement: the pyramid
     * only resolves even shifts, and a one-pixel error softens merged detail.
     */
    mPw = std::min(ref.width - 2 * (MAX_SHIFT + 2), REFINE_W);
    mPh = std::min(ref.height - 2 * (MAX_SHIFT + 2), REFINE_H);
    if (mPw < 64 || mPh < 64) {
        mPw = mPh = 0;
        return;
    }
    mPx = (ref.width - mPw) / 2;
    mPy = (ref.height - mPh) / 2;
    Gray patch;
    patch.w = mPw;
    patch.h = mPh;
    patch.p.resize((size_t)mPw * mPh);
    for (int y = 0; y < mPh; y++)
        memcpy(&patch.p[(size_t)y * mPw], &ref.y[(size_t)(mPy + y) * ref.width + mPx], mPw);
    bitmaps(patch, &mPtb, &mPeb);
}

void Aligner::shiftOf(const Frame &f, int *dx, int *dy) const {
    *dx = *dy = 0;
    if (mFlat || mLevels == 0)
        return;
    std::vector<Gray> pyr(1);
    halfLuma(f, &pyr[0]);
    for (int l = 1; l < mLevels; l++) {
        Gray next;
        halve(pyr[l - 1], &next);
        pyr.push_back(std::move(next));
    }
    int sx = 0, sy = 0;
    for (int l = mLevels - 1; l >= 0; l--) {
        Buffer<uint8_t> tt, te;
        bitmaps(pyr[l], &tt, &te);
        sx *= 2;
        sy *= 2;
        if (l == mLevels - 1)
            sx = sy = 0;
        const int ystep = l == 0 ? 2 : 1;
        int bx, by;
        bestNeighbour([&](int ox, int oy) {
            return mismatch(mW[l], mH[l], mTb[l], mEb[l], tt, te, sx + ox, sy + oy, ystep);
        }, l < 2, &bx, &by);
        sx += bx;
        sy += by;
    }
    /* Level 0 is half resolution: full-resolution shifts are even. */
    *dx = clampi(sx * 2, -MAX_SHIFT, MAX_SHIFT);
    *dy = clampi(sy * 2, -MAX_SHIFT, MAX_SHIFT);

    /*
     * Refine to the pixel on the full-resolution patch: bitmaps of the frame's
     * patch at the even shift with a one-pixel margin, then the 9 neighbours.
     */
    if (mPw == 0)
        return;
    const int fw = mPw + 2, fh = mPh + 2;
    const int fx0 = mPx + *dx - 1, fy0 = mPy + *dy - 1;
    if (fx0 < 0 || fy0 < 0 || fx0 + fw > f.width || fy0 + fh > f.height)
        return;
    Gray patch;
    patch.w = fw;
    patch.h = fh;
    patch.p.resize((size_t)fw * fh);
    for (int y = 0; y < fh; y++)
        memcpy(&patch.p[(size_t)y * fw], &f.y[(size_t)(fy0 + y) * f.width + fx0], fw);
    Buffer<uint8_t> tb, eb;
    bitmaps(patch, &tb, &eb);
    int bx, by;
    bestNeighbour([&](int ox, int oy) {
        uint64_t err = 0;
        for (int y = 0; y < mPh; y++) {
            const size_t a = (size_t)y * mPw, b = (size_t)(y + 1 + oy) * fw + 1 + ox;
            err += countDifferent(&mPtb[a], &mPeb[a], &tb[b], &eb[b], mPw);
        }
        return err;
    }, true, &bx, &by);
    *dx = clampi(*dx + bx, -MAX_SHIFT, MAX_SHIFT);
    *dy = clampi(*dy + by, -MAX_SHIFT, MAX_SHIFT);
}

void align(const Frame *frames, int count, int ref, int *dx, int *dy) {
    for (int i = 0; i < count; i++)
        dx[i] = dy[i] = 0;
    if (count < 2 || ref < 0 || ref >= count)
        return;
    Aligner aligner;
    aligner.setReference(frames[ref]);
    for (int i = 0; i < count; i++) {
        if (i != ref)
            aligner.shiftOf(frames[i], &dx[i], &dy[i]);
    }
}

void NightMerger::start(Frame &&ref) {
    mRef = std::move(ref);
    mAligner.setReference(mRef);
    mFrames = 1;
    /* The sums start with the first frame. */
    auto widen = [](const Buffer<uint8_t> &from, Buffer<uint16_t> *to, size_t first, size_t last) {
        std::copy(from.begin() + first, from.begin() + last, to->begin() + first);
    };
    const int w = mRef.width, cw = w / 2, ch = mRef.height / 2;
    mSumY.resize(mRef.y.size());
    mSumU.resize(mRef.u.size());
    mSumV.resize(mRef.v.size());
    mCount.resize((size_t)cw * ch);
    parallelFor(ch, [&](int c0, int c1) {
        widen(mRef.y, &mSumY, (size_t)(2 * c0) * w, (size_t)(2 * c1) * w);
        widen(mRef.u, &mSumU, (size_t)c0 * cw, (size_t)c1 * cw);
        widen(mRef.v, &mSumV, (size_t)c0 * cw, (size_t)c1 * cw);
        memset(&mCount[(size_t)c0 * cw], 1, (size_t)(c1 - c0) * cw);
    });
}

void NightMerger::add(const Frame &f, int *dx, int *dy) {
    *dx = *dy = 0;
    if (mFrames == 0 || mFrames >= MAX_FRAMES || f.width != mRef.width || f.height != mRef.height)
        return;
    mAligner.shiftOf(f, dx, dy);
    const int w = mRef.width, h = mRef.height, cw = w / 2, ch = h / 2;
    const int sx = *dx, sy = *dy, csx = sx / 2, csy = sy / 2;
    /* The blocks whose pixels all lie inside the moved frame go through the fast loop. */
    int first = 0;
    while (first < cw && (2 * first + sx < 0 || first + csx < 0))
        first++;
    int last = cw;
    while (last > first && (2 * last - 1 + sx > w - 1 || last - 1 + csx > cw - 1))
        last--;
    parallelFor(ch, [&](int c0, int c1) {
        for (int cy = c0; cy < c1; cy++) {
            const uint8_t *r0 = &mRef.y[(size_t)(2 * cy) * w];
            const uint8_t *r1 = r0 + w;
            const uint8_t *f0 = &f.y[(size_t)clampi(2 * cy + sy, 0, h - 1) * w];
            const uint8_t *f1 = &f.y[(size_t)clampi(2 * cy + 1 + sy, 0, h - 1) * w];
            const uint8_t *fu = &f.u[(size_t)clampi(cy + csy, 0, ch - 1) * cw];
            const uint8_t *fv = &f.v[(size_t)clampi(cy + csy, 0, ch - 1) * cw];
            uint16_t *s0 = &mSumY[(size_t)(2 * cy) * w];
            uint16_t *s1 = s0 + w;
            uint16_t *su = &mSumU[(size_t)cy * cw], *sv = &mSumV[(size_t)cy * cw];
            uint8_t *count = &mCount[(size_t)cy * cw];
            const int done = first + addBlocks(r0 + 2 * first, r1 + 2 * first, f0 + 2 * first + sx, f1 + 2 * first + sx,
                                               fu + first + csx, fv + first + csx, last - first, GHOST_BASE,
                                               s0 + 2 * first, s1 + 2 * first, su + first, sv + first, count + first);
            for (int cx = 0; cx < cw; cx++) {
                if (cx == first)
                    cx = done;
                if (cx >= cw)
                    break;
                int x0 = 2 * cx;
                int xa = clampi(x0 + sx, 0, w - 1), xb = clampi(x0 + 1 + sx, 0, w - 1);
                int gr = r0[x0] + r0[x0 + 1] + r1[x0] + r1[x0 + 1];
                int gf = f0[xa] + f0[xb] + f1[xa] + f1[xb];
                /*
                 * Ghost rejection: skip this block of the frame when it differs from the
                 * reference by more than noise would explain (the threshold grows with
                 * brightness, like shot noise). Moving things stay as in the first frame.
                 */
                int thr = 4 * (GHOST_BASE + (gr >> 2) / GHOST_SLOPE);
                if (abs(gf - gr) > thr)
                    continue;
                s0[x0] += f0[xa];
                s0[x0 + 1] += f0[xb];
                s1[x0] += f1[xa];
                s1[x0 + 1] += f1[xb];
                int cxs = clampi(cx + csx, 0, cw - 1);
                su[cx] += fu[cxs];
                sv[cx] += fv[cxs];
                count[cx]++;
            }
        }
    });
    mFrames++;
}

int NightMerger::finish(Frame *out, bool night) {
    const int w = mRef.width, h = mRef.height, cw = w / 2, ch = h / 2;
    const int used = mFrames;
    out->width = w;
    out->height = h;
    out->y.resize((size_t)w * h);
    out->u.resize((size_t)cw * ch);
    out->v.resize((size_t)cw * ch);

    parallelFor(ch, [&](int c0, int c1) {
        for (int cy = c0; cy < c1; cy++) {
            const size_t p = (size_t)(2 * cy) * w, j = (size_t)cy * cw;
            averageBlocks<2>(&mSumY[p], &mCount[j], cw, &out->y[p]);
            averageBlocks<2>(&mSumY[p + w], &mCount[j], cw, &out->y[p + w]);
            averageBlocks<1>(&mSumU[j], &mCount[j], cw, &out->u[j]);
            averageBlocks<1>(&mSumV[j], &mCount[j], cw, &out->v[j]);
        }
    });
    mSumY = Buffer<uint16_t>();
    mSumU = Buffer<uint16_t>();
    mSumV = Buffer<uint16_t>();
    mCount = Buffer<uint8_t>();
    mRef = Frame();
    mFrames = 0;

    /* Chroma noise (the red/green blotches of dark areas), then the luma blotches. */
    smoothChroma(out, CHROMA_RADIUS, CHROMA_SIGMA);
    denoiseLuma(out, NIGHT_NR);
    if (night) {
        /* A light white balance, then open up the shadows. */
        neutralizeCast(out, NIGHT_WB, nullptr, nullptr);
        nightToneMap(out, NIGHT_LIFT);
    }
    return used;
}

void smoothChroma(Frame *img, int radius, double sigma) {
    /*
     * Cross-bilateral smoothing of U and V at chroma resolution, guided by the
     * luma of each 2x2 block, so colour doesn't bleed across edges. Separable:
     * along the rows into a copy, then down the columns back into the image.
     */
    const int w = img->width, cw = w / 2, ch = img->height / 2;
    if (cw < 8 || ch < 1)
        return;
    radius = clampi(radius, 1, MAX_RADIUS);
    const int taps = 2 * radius + 1;
    const Range8 range(sigma);
    Buffer<uint8_t> guide((size_t)cw * ch), tu((size_t)cw * ch), tv((size_t)cw * ch);
    parallelFor(ch, [&](int y0, int y1) {
        Buffer<uint8_t> pad(3 * (size_t)(cw + 2 * radius));
        uint8_t *pg = pad.data(), *pu = pg + cw + 2 * radius, *pv = pu + cw + 2 * radius;
        const uint8_t *g[2 * MAX_RADIUS + 1], *u[2 * MAX_RADIUS + 1], *v[2 * MAX_RADIUS + 1];
        for (int k = 0; k < taps; k++) {
            g[k] = pg + k;
            u[k] = pu + k;
            v[k] = pv + k;
        }
        for (int y = y0; y < y1; y++) {
            const size_t j = (size_t)y * cw;
            const uint8_t *r0 = &img->y[(size_t)(2 * y) * w];
            halveRows(r0, r0 + w, &guide[j], cw);
            padRow(&guide[j], cw, radius, pg);
            padRow(&img->u[j], cw, radius, pu);
            padRow(&img->v[j], cw, radius, pv);
            bilateralColour(g, u, v, taps, range, cw, &tu[j], &tv[j]);
        }
    });
    parallelFor(ch, [&](int y0, int y1) {
        Strip<uint8_t> sg, su, sv;
        const uint8_t *g[2 * MAX_RADIUS + 1], *u[2 * MAX_RADIUS + 1], *v[2 * MAX_RADIUS + 1];
        const int n = std::min(STRIP, cw);
        auto load = [&](int x, int y) {
            sg.load(guide.data(), cw, ch, x, n, y);
            su.load(tu.data(), cw, ch, x, n, y);
            sv.load(tv.data(), cw, ch, x, n, y);
        };
        for (int x = 0; x < cw; x += STRIP) {
            x = std::min(x, cw - n);
            for (int y = y0 - radius; y < y0 + radius; y++)
                load(x, y);
            for (int y = y0; y < y1; y++) {
                load(x, y + radius);
                for (int k = 0; k < taps; k++) {
                    g[k] = sg.row(y - radius + k);
                    u[k] = su.row(y - radius + k);
                    v[k] = sv.row(y - radius + k);
                }
                const size_t j = (size_t)y * cw + x;
                bilateralColour(g, u, v, taps, range, n, &img->u[j], &img->v[j]);
            }
        }
    });
}

void neutralizeCast(Frame *img, double strength, int *castU, int *castV) {
    const int w = img->width, cw = w / 2, ch = img->height / 2;
    /* Grey-world estimate: mean chroma of midtone samples (every other one each way). */
    int64_t su = 0, sv = 0, sy = 0, n = 0;
    std::mutex lock;
    parallelFor(ch / 2, [&](int c0, int c1) {
        Buffer<uint8_t> luma(cw);
        int64_t pu = 0, pv = 0, py = 0, pn = 0;
        for (int cy = 2 * c0; cy < 2 * c1; cy += 2) {
            const uint8_t *r0 = &img->y[(size_t)(2 * cy) * w];
            halveRows(r0, r0 + w, luma.data(), cw);
            const uint8_t *u = &img->u[(size_t)cy * cw], *v = &img->v[(size_t)cy * cw];
            for (int cx = 0; cx < cw; cx += 2) {
                const int g = luma[cx];
                if (g < WB_LUMA_MIN || g > WB_LUMA_MAX)
                    continue;
                pu += u[cx] - 128;
                pv += v[cx] - 128;
                py += g;
                pn++;
            }
        }
        std::lock_guard<std::mutex> guard(lock);
        su += pu;
        sv += pv;
        sy += py;
        n += pn;
    });
    if (castU) *castU = n ? (int)lround((double)su / n) : 0;
    if (castV) *castV = n ? (int)lround((double)sv / n) : 0;
    if (n < 1024 || strength <= 0)
        return;
    const double mu = (double)su / n, mv = (double)sv / n, my = (double)sy / n;
    const double du = std::max(-WB_MAX_SHIFT, std::min(WB_MAX_SHIFT, -strength * mu));
    const double dv = std::max(-WB_MAX_SHIFT, std::min(WB_MAX_SHIFT, -strength * mv));

    /*
     * Shift per block luma (8.8 fixed point): a cast scales with brightness, so
     * dark samples move less (no blue blacks), and near-white highlights, which
     * the sensor already clips to white, fade out.
     */
    int32_t shiftU[256], shiftV[256];
    for (int g = 0; g < 256; g++) {
        double f = std::min(g / my, 1.5);
        if (g > 220)
            f *= (255 - g) / 35.0;
        shiftU[g] = (int32_t)lround(256.0 * du * f);
        shiftV[g] = (int32_t)lround(256.0 * dv * f);
    }
    auto apply = [](uint8_t c, int32_t s) {  /* c + s/256, rounded half away from zero */
        int32_t d = s >= 0 ? (s + 128) >> 8 : -((-s + 128) >> 8);
        return (uint8_t)clampi(c + d, 0, 255);
    };
    parallelFor(ch, [&](int c0, int c1) {
        Buffer<uint8_t> luma(cw);
        for (int cy = c0; cy < c1; cy++) {
            const uint8_t *r0 = &img->y[(size_t)(2 * cy) * w];
            halveRows(r0, r0 + w, luma.data(), cw);
            uint8_t *u = &img->u[(size_t)cy * cw], *v = &img->v[(size_t)cy * cw];
            for (int cx = 0; cx < cw; cx++) {
                u[cx] = apply(u[cx], shiftU[luma[cx]]);
                v[cx] = apply(v[cx], shiftV[luma[cx]]);
            }
        }
    });
}

double estimateNoise(const Frame &img) {
    /*
     * Robust luma noise level: the median absolute difference between a pixel
     * and the mean of its 4 neighbours (on a sparse grid of midtone pixels),
     * scaled to the standard deviation of white noise. Texture only adds a
     * minority of large differences, which the median ignores.
     */
    const int w = img.width, h = img.height;
    const uint8_t *Y = img.y.data();
    uint32_t hist[1021] = {0};
    uint32_t n = 0;
    for (int y = 2; y < h - 2; y += 3)
        for (int x = 2; x < w - 2; x += 3) {
            size_t p = (size_t)y * w + x;
            if (Y[p] < 16 || Y[p] > 235)
                continue;
            int d = abs(4 * Y[p] - Y[p - 1] - Y[p + 1] - Y[p - w] - Y[p + w]);
            hist[d]++;
            n++;
        }
    if (n == 0)
        return 0;
    uint32_t half = n / 2, acc = 0;
    int med = 0;
    while (med < 1020 && acc + hist[med] < half)
        acc += hist[med++];
    /* |4Y - sum| / 4 has sd sigma * sqrt(1.25) for white noise; MAD -> sd: 1.4826 */
    return 1.4826 * (med / 4.0) / sqrt(1.25);
}

namespace {

/*
 * Brief: noise level of a plane: median absolute difference between a sample
 *        and the mean of its 4 neighbours (sparse grid), scaled to the standard
 *        deviation of white noise.
 * Params: p - samples; w/h - size; lo/hi - only samples in this range count
 *         (keeps clipped blacks and whites out).
 * Returns: the noise standard deviation in sample units (0 if no samples).
 */
double planeNoise(const uint16_t *p, int w, int h, int lo, int hi) {
    std::vector<uint32_t> hist(4 * 4096 + 1, 0);
    uint32_t n = 0;
    /* A few hundred thousand samples are enough for a median. */
    const int ystep = std::max(2, h / 256);
    for (int y = 1; y < h - 1; y += ystep) {
        const uint16_t *r = p + (size_t)y * w, *up = r - w, *down = r + w;
        for (int x = 1; x < w - 1; x += 2) {
            const int v = r[x];
            if (v < lo || v > hi)
                continue;
            const int d = abs(4 * v - r[x - 1] - r[x + 1] - up[x] - down[x]);
            hist[std::min(d, 4 * 4096)]++;
            n++;
        }
    }
    if (n == 0)
        return 0;
    uint32_t half = n / 2, acc = 0;
    int med = 0;
    while (med < 4 * 4096 && acc + hist[med] < half)
        acc += hist[med++];
    return 1.4826 * (med / 4.0) / sqrt(1.25);
}

/*
 * Brief: halve a plane: each output sample is the sum of a 2x2 block (so the
 *        values grow 4x and no precision is lost).
 * Params: src - samples (w x h, even); w/h - size; dst - receives (w/2 x h/2).
 * Returns: nothing.
 */
template <typename T>
void downsum(const T *src, int w, int h, Buffer<uint16_t> *dst) {
    const int hw = w / 2, hh = h / 2;
    dst->resize((size_t)hw * hh);
    parallelFor(hh, [&](int y0, int y1) {
        for (int y = y0; y < y1; y++) {
            const T *r0 = src + (size_t)(2 * y) * w;
            sumRows(r0, r0 + w, dst->data() + (size_t)y * hw, hw);
        }
    });
}

/*
 * Brief: separable bilateral filter of a plane (rows, then columns): samples
 *        closer in value than about the range average out, edges stay.
 * Params: p - samples (up to 16383); w/h - size (w at least 8); rangeSigma - range in
 *         sample units; dst - receives the filtered plane.
 * Returns: nothing.
 */
void bilateralPlane(const Buffer<uint16_t> &p, int w, int h, double rangeSigma, Buffer<uint16_t> *dst) {
    const int radius = LUMA_NR_RADIUS, taps = 2 * radius + 1;
    static_assert(LUMA_NR_RADIUS <= 3, "bilateralLuma() adds up 7 weights at most");
    int16_t near[2 * LUMA_NR_RADIUS + 1];
    for (int k = -radius; k <= radius; k++)
        near[k + radius] = (int16_t)lround(4096.0 * exp(-(double)k * k / (2.0 * (radius / 1.5) * (radius / 1.5))));
    const Range16 range(rangeSigma);
    Buffer<uint16_t> tmp((size_t)w * h);
    parallelFor(h, [&](int y0, int y1) {
        Buffer<uint16_t> pad((size_t)w + 2 * radius);
        const uint16_t *s[2 * LUMA_NR_RADIUS + 1];
        for (int k = 0; k < taps; k++)
            s[k] = pad.data() + k;
        for (int y = y0; y < y1; y++) {
            padRow(&p[(size_t)y * w], w, radius, pad.data());
            bilateralLuma(s, near, taps, range, w, &tmp[(size_t)y * w]);
        }
    });
    dst->resize((size_t)w * h);
    parallelFor(h, [&](int y0, int y1) {
        Strip<uint16_t> strip;
        const uint16_t *s[2 * LUMA_NR_RADIUS + 1];
        const int n = std::min(STRIP, w);
        for (int x = 0; x < w; x += STRIP) {
            x = std::min(x, w - n);
            for (int y = y0 - radius; y < y0 + radius; y++)
                strip.load(tmp.data(), w, h, x, n, y);
            for (int y = y0; y < y1; y++) {
                strip.load(tmp.data(), w, h, x, n, y + radius);
                for (int k = 0; k < taps; k++)
                    s[k] = strip.row(y - radius + k);
                bilateralLuma(s, near, taps, range, n, &(*dst)[(size_t)y * w + x]);
            }
        }
    });
}

/*
 * Brief: add what a filter changed at half resolution to a plane, smoothly enlarged
 *        (weights 3/4 and 1/4 between half-resolution sample centres).
 * Params: full - the plane (w x h, even); filtered/orig - the half-resolution plane (sums
 *         of 2x2 samples) after and before the filter; dst - receives the plane (may be full).
 * Returns: nothing.
 */
template <typename T>
void addUpsampled(const T *full, int w, int h, const Buffer<uint16_t> &filtered, const Buffer<uint16_t> &orig, T *dst) {
    const int hw = w / 2, hh = h / 2;
    parallelFor(h, [&](int y0, int y1) {
        std::vector<int16_t> col((size_t)hw + 2);
        for (int y = y0; y < y1; y++) {
            /*
             * Full row y lies between half rows: even y = 2i at i - 1/4 (row i weighs
             * 3, row i - 1 weighs 1), odd y = 2i + 1 at i + 1/4 (row i 3, row i + 1 1).
             */
            const int near = std::min(y / 2, hh - 1);
            const int far = (y & 1) ? std::min(near + 1, hh - 1) : std::max(near - 1, 0);
            const size_t a = (size_t)near * hw, b = (size_t)far * hw;
            addUpsampledRow(full + (size_t)y * w, &filtered[a], &orig[a], &filtered[b], &orig[b], hw, col.data(),
                            dst + (size_t)y * w);
        }
    });
}

}  // namespace

void denoiseLuma(Frame *img, double strength) {
    /*
     * Multi-scale luma noise reduction. The noise left after the ISP and the
     * frame averaging is mostly blotches a few pixels wide, which a filter at
     * full resolution can't tell from detail. So the luma is halved twice
     * (2x2 sums, no rounding), each level is smoothed with an edge-preserving
     * bilateral filter whose range is strength x that level's measured noise,
     * and only the changes are added back, upsampled: blotches flatten while
     * fine detail, edges and texture stronger than the noise stay as they were.
     */
    if (strength <= 0 || img->width < 64 || img->height < 64)
        return;
    /* Rows past the last multiple of 4 (e.g. 2322-line pictures) are left as they are. */
    const int w = img->width, h = img->height & ~3;
    const int lw1 = w / 2, h1 = h / 2, lw2 = lw1 / 2, h2 = h1 / 2;
    Buffer<uint16_t> l1, l2, f1, f2;
    downsum(img->y.data(), w, h, &l1);      /* level 1: half resolution, values x4 */
    downsum(l1.data(), lw1, h1, &l2);       /* level 2: quarter resolution, values x16 */
    const double s2 = planeNoise(l2.data(), lw2, h2, 16 * 16, 16 * 235);
    /* Push the level-2 changes into level 1, then smooth level 1 itself. */
    Buffer<uint16_t> m1;
    if (s2 > 0) {
        bilateralPlane(l2, lw2, h2, strength * s2, &f2);
        m1.resize(l1.size());
        addUpsampled(l1.data(), lw1, h1, f2, l2, m1.data());
    }
    const Buffer<uint16_t> &from = s2 > 0 ? m1 : l1;
    const double s1 = planeNoise(from.data(), lw1, h1, 4 * 16, 4 * 235);
    if (s1 > 0)
        bilateralPlane(from, lw1, h1, strength * s1, &f1);
    if (s1 > 0 || s2 > 0)
        addUpsampled(img->y.data(), w, h, s1 > 0 ? f1 : m1, l1, img->y.data());
}

void nightToneMap(Frame *img, double lift) {
    const int w = img->width, h = img->height;
    const int cw = w / 2, ch = h / 2;
    const int lw = (w + LOW - 1) / LOW, lh = (h + LOW - 1) / LOW;
    const size_t ln = (size_t)lw * lh;
    if (lw < 8 || cw < 8)
        return;

    /* Block luma (mean of 16 samples of each LOW x LOW block), as in fuse(). */
    const uint8_t *Y = img->y.data();
    Buffer<uint8_t> guide(ln);
    parallelFor(lh, [&](int b0, int b1) {
        for (int by = b0; by < b1; by++) {
            for (int bx = 0; bx < lw; bx++) {
                int sum = 0;
                for (int k = 0; k < 16; k++) {
                    int px = std::min(bx * LOW + (k & 3) * (LOW / 4) + LOW / 8, w - 1);
                    int py = std::min(by * LOW + (k >> 2) * (LOW / 4) + LOW / 8, h - 1);
                    sum += Y[(size_t)py * w + px];
                }
                guide[(size_t)by * lw + bx] = (uint8_t)(sum / 16);
            }
        }
    });

    /*
     * Surroundings of each block: its luma smoothed edge-aware (cross-bilateral,
     * separable, ranges from the unsmoothed block luma so dark objects don't
     * borrow the brightness of the wall behind them, which would leave them dark
     * with a lit rim). Several passes widen the area.
     */
    const int r = 7, taps = 2 * r + 1;
    uint8_t near[2 * 7 + 1];
    for (int k = -r; k <= r; k++)
        near[k + r] = (uint8_t)lround(255.0 * exp(-(double)(k * k) / (2.0 * (r / 2.0) * (r / 2.0))));
    const Range8 range(RANGE_SIGMA);
    Buffer<uint8_t> base(guide), tmp(ln);
    for (int pass = 0; pass < 2 * NIGHT_BASE_PASSES; pass++) {
        /* even passes: rows, from base into tmp; odd passes: columns, back into base */
        const bool cols = pass & 1;
        const Buffer<uint8_t> &src = cols ? tmp : base;
        Buffer<uint8_t> &dst = cols ? base : tmp;
        parallelFor(lh, [&](int y0, int y1) {
            const int n = lw + 2 * r;
            Buffer<uint8_t> pad(2 * (size_t)n);
            const uint8_t *g[2 * 7 + 1], *s[2 * 7 + 1];
            for (int y = y0; y < y1; y++) {
                if (!cols) {
                    padRow(&guide[(size_t)y * lw], lw, r, pad.data());
                    padRow(&src[(size_t)y * lw], lw, r, pad.data() + n);
                }
                for (int k = 0; k < taps; k++) {
                    const size_t row = (size_t)clampi(y + k - r, 0, lh - 1) * lw;
                    g[k] = cols ? &guide[row] : pad.data() + k;
                    s[k] = cols ? &src[row] : pad.data() + n + k;
                }
                bilateralNear(g, s, near, taps, range, lw, &dst[(size_t)y * lw]);
            }
        });
    }

    /*
     * Apply, 2x2 pixels (one chroma sample) at a time, with the surroundings
     * upsampled like fuse()'s weights (joint bilateral: the four nearest
     * blocks, by bilinear distance and by how close their luma is to these
     * pixels'), so a gain never crosses a strong edge. The gain of
     * surroundings b (0..1) is 1 + lift * (1 - b)^3.
     */
    const ShadowGain gain(std::min(lift, NIGHT_MAX_GAIN - 1.0), NIGHT_CHROMA_MAX);
    parallelFor(ch, [&](int c0, int c1) {
        /* The four nearest blocks' luma and surroundings, for every chroma sample of a row. */
        Buffer<uint8_t> nodes(8 * (size_t)cw), across(cw), luma(cw);
        uint8_t *node[8];
        for (int k = 0; k < 8; k++)
            node[k] = nodes.data() + (size_t)k * cw;
        for (int cx = 0; cx < cw; cx++) {
            const int fx = ((2 * cx + 1) * 256) / LOW - 128;  /* block-grid column, x256 */
            across[cx] = (uint8_t)(fx < 0 ? 0 : (fx & 255));
        }
        int have = -1;  /* the block rows node[] was filled for */
        for (int cy = c0; cy < c1; cy++) {
            const int fy = ((2 * cy + 1) * 256) / LOW - 128;  /* block-grid row, x256 */
            const int by0 = clampi(fy >> 8, 0, lh - 1), by1 = std::min(by0 + 1, lh - 1);
            const int ty = fy < 0 ? 0 : (fy & 255);
            if (by0 != have) {
                have = by0;
                const uint8_t *from[4] = { &guide[(size_t)by0 * lw], &guide[(size_t)by1 * lw],
                                           &base[(size_t)by0 * lw], &base[(size_t)by1 * lw] };
                for (int cx = 0; cx < cw; cx++) {
                    const int bx0 = clampi((((2 * cx + 1) * 256) / LOW - 128) >> 8, 0, lw - 1);
                    const int bx1 = std::min(bx0 + 1, lw - 1);
                    for (int k = 0; k < 4; k++) {
                        node[2 * k][cx] = from[k][bx0];
                        node[2 * k + 1][cx] = from[k][bx1];
                    }
                }
            }
            uint8_t *y0 = &img->y[(size_t)(2 * cy) * w];
            halveRows(y0, y0 + w, luma.data(), cw);
            brightenRow(luma.data(), node, across.data(), (uint8_t)ty, range, gain, cw, y0, y0 + w,
                        &img->u[(size_t)cy * cw], &img->v[(size_t)cy * cw]);
        }
    });
}

namespace {

/*
 * Brief: learn how one bracket frame's luma maps onto the reference frame's
 *        brightness scale, "reference-equivalent luma" in x16 fixed point
 *        (255 x 16 is the reference's white; brighter values are what the
 *        reference could not show). For every luma level of the frame, the
 *        median reference luma at the same places is taken, where the
 *        reference is neither too dark nor near clipping; levels without
 *        enough samples are interpolated, and beyond the measured range the
 *        mapping continues in proportion (a gamma-law extension), so it covers
 *        the reference's clipped highlights (-2 EV frame) and its noise floor
 *        (+2 EV frame). This follows the ISP's real tone curve, which is not a
 *        plain gamma, so the frames agree where they overlap.
 * Params: f - the bracket frame; fdx/fdy - its shift (from align); ref - the
 *         reference frame; expo - nominal exposure ratio to the reference
 *         (4 for -2 EV, 1/4 for +2 EV), used only if nothing can be measured;
 *         map - receives 256 entries, non-decreasing.
 * Returns: nothing.
 */
void learnResponse(const Frame &f, int fdx, int fdy, const Frame &ref, double expo, int32_t *map) {
    const int w = ref.width, h = ref.height;
    std::vector<uint32_t> hist(256 * 256, 0);
    for (int y = 16; y < h - 16; y += 4)
        for (int x = 16; x < w - 16; x += 4) {
            const int r = ref.y[(size_t)y * w + x];
            if (r < RESP_REF_MIN || r > RESP_REF_MAX)
                continue;
            const int u = f.y[(size_t)clampi(y + fdy, 0, h - 1) * w + clampi(x + fdx, 0, w - 1)];
            if (u >= 252)  /* the frame itself is clipped here */
                continue;
            hist[(size_t)u * 256 + r]++;
        }
    /* Median reference luma per frame luma level, where there are enough samples. */
    int med[256];
    bool valid[256];
    int lo = -1, hi = -1;
    for (int u = 0; u < 256; u++) {
        const uint32_t *row = &hist[(size_t)u * 256];
        uint32_t n = 0;
        for (int r = 0; r < 256; r++)
            n += row[r];
        valid[u] = u > 0 && n >= RESP_MIN_SAMPLES;
        med[u] = 0;
        if (!valid[u])
            continue;
        uint32_t acc = 0;
        int r = 0;
        while (r < 255 && acc + row[r] < n / 2)
            acc += row[r++];
        med[u] = r;
        if (lo < 0)
            lo = u;
        hi = u;
    }
    if (lo < 0) {  /* nothing to learn from: gamma-law model of the nominal exposure */
        const double c = pow(expo, 1.0 / 2.2);
        for (int u = 0; u < 256; u++)
            map[u] = (int32_t)lround(16.0 * u * c);
        return;
    }
    /* Non-decreasing over the measured levels, gaps interpolated, ends extended. */
    int prev = lo;
    for (int u = lo; u <= hi; u++) {
        if (!valid[u])
            continue;
        if (med[u] < med[prev])
            med[u] = med[prev];
        for (int k = prev + 1; k < u; k++)  /* interpolate a gap */
            med[k] = med[prev] + (med[u] - med[prev]) * (k - prev) / (u - prev);
        prev = u;
    }
    for (int u = 0; u < 256; u++) {
        double e;
        if (u < lo)
            e = 16.0 * med[lo] * u / lo;
        else if (u > hi)
            e = 16.0 * med[hi] * u / hi;
        else
            e = 16.0 * med[u];
        map[u] = (int32_t)lround(e);
        if (u > 0 && map[u] < map[u - 1])
            map[u] = map[u - 1];
    }
}

}  // namespace

void fuse(const Frame *frames, int count, const int *dx, const int *dy, Frame *out) {
    const int w = frames[0].width, h = frames[0].height;
    const int cw = w / 2, ch = h / 2;
    out->width = w;
    out->height = h;
    out->y.assign((size_t)w * h, 0);
    out->u.assign((size_t)cw * ch, 0);
    out->v.assign((size_t)cw * ch, 0);
    if (count != 3) {
        /* Not a full bracket: keep the first frame as it is. */
        *out = frames[0];
        return;
    }

    /*
     * Reference-guided weights, from the 0 EV frame's luma (index 1): the
     * reference everywhere, the -2 EV frame where the reference nears clipping
     * (and the reference fading out where it is clipped), the +2 EV frame where
     * it nears black. The frames are blended in one brightness scale (see
     * learnResponse), so the blend can't make a brighter area darker (the
     * dark ring that raw -2 EV values drew around lamps); then highlights are
     * compressed with a smooth curve and the shadows lifted locally.
     */
    auto smooth = [](double e0, double e1, double x) {
        double t = (x - e0) / (e1 - e0);
        t = t < 0 ? 0 : (t > 1 ? 1 : t);
        return t * t * (3 - 2 * t);
    };
    int wRef[256], wUnder[256], wOver[256];
    for (int v = 0; v < 256; v++) {
        double l = v / 255.0;
        wRef[v] = (int)(1024 * (1.0 - 0.9 * smooth(0.88, 0.99, l)));
        wUnder[v] = (int)(2048 * smooth(0.70, 0.98, l));
        wOver[v] = (int)(1536 * smooth(0.30, 0.02, l));
    }

    /* Low-resolution guide: mean reference luma of each LOW x LOW block (16 samples). */
    const int lw = (w + LOW - 1) / LOW, lh = (h + LOW - 1) / LOW;
    const size_t ln = (size_t)lw * lh;
    const uint8_t *Y = frames[1].y.data();
    std::vector<uint8_t> guide(ln);
    for (int by = 0; by < lh; by++) {
        for (int bx = 0; bx < lw; bx++) {
            int sum = 0;
            for (int k = 0; k < 16; k++) {
                int px = std::min(bx * LOW + (k & 3) * (LOW / 4) + LOW / 8, w - 1);
                int py = std::min(by * LOW + (k >> 2) * (LOW / 4) + LOW / 8, h - 1);
                sum += Y[(size_t)py * w + px];
            }
            guide[(size_t)by * lw + bx] = (uint8_t)(sum / 16);
        }
    }

    /* Range weight (0..256) of a luma difference: whether two areas belong together. */
    int rangeLut[256];
    for (int d = 0; d < 256; d++)
        rangeLut[d] = (int)(256.0 * exp(-(double)(d * d) / (2.0 * RANGE_SIGMA * RANGE_SIGMA)) + 0.5);

    /* Raw weights of each block, from its luma. */
    std::vector<std::vector<int32_t>> wmap(count, std::vector<int32_t>(ln));
    for (size_t j = 0; j < ln; j++) {
        wmap[0][j] = wUnder[guide[j]];
        wmap[1][j] = wRef[guide[j]];
        wmap[2][j] = wOver[guide[j]];
    }

    /*
     * Edge-aware smoothing of the weight maps (cross-bilateral, separable, guided by
     * the block luma): smooth inside areas of similar brightness so the blend has no
     * seams, but nothing crosses a strong edge. A plain blur let the shadow lift of
     * dark objects (monitor bezel, lamp shade) glow onto the wall around them.
     */
    const int r = clampi(lw / 100, 2, 7);
    std::vector<int> spatial(2 * r + 1);
    for (int k = -r; k <= r; k++)
        spatial[k + r] = (int)(256.0 * exp(-(double)(k * k) / (2.0 * (r / 2.0) * (r / 2.0))) + 0.5);
    std::vector<std::vector<int32_t>> tmp(count, std::vector<int32_t>(ln));
    for (int pass = 0; pass < 2; pass++) {
        /* pass 0: rows, from wmap into tmp; pass 1: columns, from tmp back into wmap */
        std::vector<std::vector<int32_t>> &src = pass ? tmp : wmap;
        std::vector<std::vector<int32_t>> &dst = pass ? wmap : tmp;
        for (int y = 0; y < lh; y++) {
            for (int x = 0; x < lw; x++) {
                size_t j = (size_t)y * lw + x;
                int g0 = guide[j];
                /* 32-bit: taps <= 256*256, weights <= 2048, 2r+1 taps: fits for r <= 7 */
                int32_t norm = 0, acc[3] = {0, 0, 0};
                for (int k = -r; k <= r; k++) {
                    int xx = pass ? x : clampi(x + k, 0, lw - 1);
                    int yy = pass ? clampi(y + k, 0, lh - 1) : y;
                    size_t jj = (size_t)yy * lw + xx;
                    int32_t wk = (spatial[k + r] * rangeLut[abs(g0 - guide[jj])]) >> 4;
                    norm += wk;
                    for (int i = 0; i < count; i++)
                        acc[i] += wk * src[i][jj];
                }
                for (int i = 0; i < count; i++)
                    dst[i][j] = norm > 0 ? acc[i] / norm : src[i][j];
            }
        }
    }

    /* Normalise: the weights of one block sum to WSCALE. */
    for (size_t j = 0; j < ln; j++) {
        int64_t sum = 0;
        for (int i = 0; i < count; i++)
            sum += wmap[i][j];
        if (sum <= 0)
            sum = 1;
        int64_t used = 0;
        for (int i = 1; i < count; i++) {
            wmap[i][j] = (int32_t)(wmap[i][j] * (int64_t)WSCALE / sum);
            used += wmap[i][j];
        }
        wmap[0][j] = (int32_t)(WSCALE - used);
    }

    /*
     * One brightness scale: each frame's luma as reference-equivalent luma
     * (x16, see learnResponse); the reference maps to itself.
     */
    int32_t eFrame[3][256];
    learnResponse(frames[0], dx[0], dy[0], frames[1], 4.0, eFrame[0]);
    for (int v = 0; v < 256; v++)
        eFrame[1][v] = 16 * v;
    learnResponse(frames[2], dx[2], dy[2], frames[1], 0.25, eFrame[2]);

    /*
     * Highlight curve, from reference-equivalent luma to output luma: linear
     * light up to HDR_KNEE unchanged (so midtones stay exactly as the normal
     * shot), above it a Reinhard roll-off towards white (slope 1 at the knee):
     * the reference's white lands near luma 224, twice as bright near 240,
     * four times near 248, so the -2 EV frame's highlight detail keeps room.
     */
    const int32_t emax = std::max(eFrame[0][255], 16 * 255);
    std::vector<uint8_t> tone((size_t)emax + 1);
    for (int32_t e = 0; e <= emax; e++) {
        const double lin = pow(e / (16.0 * 255.0), 2.2);
        const double x = (lin - HDR_KNEE) / (1.0 - HDR_KNEE);
        const double t = lin <= HDR_KNEE ? lin : HDR_KNEE + (1.0 - HDR_KNEE) * x / (1.0 + x);
        tone[e] = (uint8_t)clampi((int)lround(255.0 * pow(t, 1.0 / 2.2)), 0, 255);
    }
    /* Chroma is carried as a share of each frame's own luma (Q12 reciprocals). */
    int32_t recip[256];
    for (int g = 0; g < 256; g++)
        recip[g] = 4096 / std::max(g, 8);

    /*
     * Blend, 2x2 pixels (one chroma sample) at a time, with joint bilateral
     * upsampling: the weights of the four nearest blocks, each counted by its
     * bilinear distance and by how close its luma is to these pixels' own
     * reference luma. At an edge, pixels follow the blocks on their own side.
     */
    parallelFor(ch, [&](int c0, int c1) {
        for (int cy = c0; cy < c1; cy++) {
            int fy = ((2 * cy + 1) * 256) / LOW - 128;  /* block-grid row, x256 */
            int by0 = clampi(fy >> 8, 0, lh - 1), by1 = std::min(by0 + 1, lh - 1);
            int ty = fy < 0 ? 0 : (fy & 255);
            const uint8_t *yr0[3], *yr1[3], *ru[3], *rv[3];
            for (int i = 0; i < count; i++) {
                yr0[i] = &frames[i].y[(size_t)clampi(2 * cy + dy[i], 0, h - 1) * w];
                yr1[i] = &frames[i].y[(size_t)clampi(2 * cy + 1 + dy[i], 0, h - 1) * w];
                size_t crow = (size_t)clampi(cy + dy[i] / 2, 0, ch - 1) * cw;
                ru[i] = &frames[i].u[crow];
                rv[i] = &frames[i].v[crow];
            }
            uint8_t *o0 = &out->y[(size_t)(2 * cy) * w];
            uint8_t *o1 = o0 + w;
            uint8_t *ou = &out->u[(size_t)cy * cw];
            uint8_t *ov = &out->v[(size_t)cy * cw];
            for (int cx = 0; cx < cw; cx++) {
                int fx = ((2 * cx + 1) * 256) / LOW - 128;
                int bx0 = clampi(fx >> 8, 0, lw - 1), bx1 = std::min(bx0 + 1, lw - 1);
                int tx = fx < 0 ? 0 : (fx & 255);
                int x0 = 2 * cx;
                int g = (yr0[1][x0] + yr0[1][x0 + 1] + yr1[1][x0] + yr1[1][x0 + 1] + 2) >> 2;
                const size_t node[4] = { (size_t)by0 * lw + bx0, (size_t)by0 * lw + bx1,
                                         (size_t)by1 * lw + bx0, (size_t)by1 * lw + bx1 };
                /* bilinear factors 0..256 (16 * 16 bits >> 8), range 0..256: wk <= 65536 */
                const int32_t bil[4] = { ((256 - tx) * (256 - ty)) >> 8, (tx * (256 - ty)) >> 8,
                                         ((256 - tx) * ty) >> 8, (tx * ty) >> 8 };
                int32_t wk[4], sumw = 0;
                for (int k = 0; k < 4; k++) {
                    wk[k] = bil[k] * rangeLut[abs(g - guide[node[k]])];
                    sumw += wk[k];
                }
                if (sumw < 64) {  /* no block resembles these pixels: plain bilinear */
                    sumw = 0;
                    for (int k = 0; k < 4; k++)
                        sumw += (wk[k] = bil[k] << 8);
                }
                /* one reciprocal instead of a division per frame (no fast divide on Krait) */
                const uint32_t inv = (1u << 30) / (uint32_t)sumw;
                int pw[3];
                for (int i = 0; i < count; i++) {
                    int32_t a = 0;  /* <= 4 * 65536 * 4096 = 2^30 */
                    for (int k = 0; k < 4; k++)
                        a += wk[k] * wmap[i][node[k]];
                    pw[i] = (int)(((uint64_t)(uint32_t)a * inv) >> 30);
                }
                /* luma: blend in reference-equivalent luma, then the highlight curve */
                int gsum[3] = {0, 0, 0};  /* each frame's own 2x2 luma, for its chroma */
                int osum = 0;
                for (int px = 0; px < 2; px++) {
                    int32_t e0 = 0, e1 = 0;  /* <= 4096 * emax (~10^4): < 2^26 */
                    for (int i = 0; i < count; i++) {
                        int sx = clampi(x0 + px + dx[i], 0, w - 1);
                        const int a = yr0[i][sx], b = yr1[i][sx];
                        gsum[i] += a + b;
                        e0 += pw[i] * eFrame[i][a];
                        e1 += pw[i] * eFrame[i][b];
                    }
                    const uint8_t v0 = tone[std::min((e0 + WSCALE / 2) >> WSHIFT, emax)];
                    const uint8_t v1 = tone[std::min((e1 + WSCALE / 2) >> WSHIFT, emax)];
                    o0[x0 + px] = v0;
                    o1[x0 + px] = v1;
                    osum += v0 + v1;
                }
                /*
                 * chroma: each frame's chroma as a share of its own luma, blended,
                 * then scaled by the output luma, so colour keeps its saturation
                 * whichever exposure it comes from (32-bit: 4096 * 127 * 512 per
                 * frame, 3 frames < 2^31)
                 */
                int32_t su = 0, sv = 0;
                for (int i = 0; i < count; i++) {
                    int sx = clampi(cx + dx[i] / 2, 0, cw - 1);
                    const int32_t rg = recip[(gsum[i] + 2) >> 2];
                    su += pw[i] * (ru[i][sx] - 128) * rg;
                    sv += pw[i] * (rv[i][sx] - 128) * rg;
                }
                const int32_t ob = (osum + 2) >> 2;
                ou[cx] = (uint8_t)clampi(128 + (((su >> 12) * ob) >> 12), 0, 255);
                ov[cx] = (uint8_t)clampi(128 + (((sv >> 12) * ob) >> 12), 0, 255);
            }
        }
    });

    /* The blend keeps the normal shot's shadows (only cleaner): lift them locally. */
    nightToneMap(out, HDR_LIFT);
}

namespace {

/* libjpeg error manager that returns to the caller instead of exiting. */
struct JpegError {
    jpeg_error_mgr pub;
    jmp_buf jump;
};

/*
 * Brief: libjpeg error_exit replacement: jump back to encodeJpeg().
 * Params: cinfo - the failing compressor.
 * Returns: never.
 */
void jpegErrorExit(j_common_ptr cinfo) {
    JpegError *err = (JpegError *)cinfo->err;
    longjmp(err->jump, 1);
}

/*
 * Brief: EXIF orientation value for a clockwise display rotation.
 * Params: rotation - 0, 90, 180 or 270.
 * Returns: the TIFF orientation (1, 6, 3 or 8).
 */
int exifOrientation(int rotation) {
    switch (((rotation % 360) + 360) % 360) {
        case 90: return 6;
        case 180: return 3;
        case 270: return 8;
        default: return 1;
    }
}

/*
 * Brief: encode some rows of a Frame as a baseline 4:2:0 JPEG of their own.
 * Params: img - the image; first/rows - which rows (first a multiple of 16); quality - 1..100;
 *         restart - blocks of 16x16 pixels after which the coder starts afresh, 0 for never;
 *         markers - called once with the compressor after jpeg_start_compress, or
 *         empty; jpeg - receives the file bytes.
 * Returns: true on success.
 */
bool encodeRows(const Frame &img, int first, int rows, int quality, unsigned restart,
                const std::function<void(j_compress_ptr)> &markers, std::vector<uint8_t> *jpeg) {
    jpeg_compress_struct cinfo;
    JpegError jerr;
    unsigned char *buf = nullptr;
    unsigned long len = 0;
    /*
     * The encoder reads whole blocks. Rows whose width isn't a multiple of 16 are copied and
     * filled up with their last pixel, or it would take pixels of the next row for that.
     */
    const int wide = alignUp(img.width, 16);
    std::vector<uint8_t> pad(wide == img.width ? 0 : (size_t)wide * 24);

    cinfo.err = jpeg_std_error(&jerr.pub);
    jerr.pub.error_exit = jpegErrorExit;
    if (setjmp(jerr.jump)) {
        jpeg_destroy_compress(&cinfo);
        free(buf);
        return false;
    }
    jpeg_create_compress(&cinfo);
    jpeg_mem_dest(&cinfo, &buf, &len);
    cinfo.image_width = img.width;
    cinfo.image_height = rows;
    cinfo.input_components = 3;
    cinfo.in_color_space = JCS_YCbCr;
    jpeg_set_defaults(&cinfo);
    jpeg_set_colorspace(&cinfo, JCS_YCbCr);
    jpeg_set_quality(&cinfo, clampi(quality, 1, 100), TRUE);
    cinfo.raw_data_in = TRUE;  /* planes are given already subsampled */
    cinfo.dct_method = JDCT_ISLOW;
    cinfo.write_JFIF_header = FALSE;
    cinfo.restart_interval = restart;
    cinfo.comp_info[0].h_samp_factor = 2;
    cinfo.comp_info[0].v_samp_factor = 2;
    cinfo.comp_info[1].h_samp_factor = 1;
    cinfo.comp_info[1].v_samp_factor = 1;
    cinfo.comp_info[2].h_samp_factor = 1;
    cinfo.comp_info[2].v_samp_factor = 1;
    jpeg_start_compress(&cinfo, TRUE);
    if (markers)
        markers(&cinfo);

    const int cw = img.width / 2;
    JSAMPROW yrows[16], urows[8], vrows[8];
    JSAMPARRAY planes[3] = { yrows, urows, vrows };
    auto row = [&](const uint8_t *src, int n, int slot) {
        if (pad.empty())
            return (JSAMPROW)src;
        uint8_t *d = &pad[(size_t)slot];
        padRow(src, n, 0, d);
        memset(d + n, src[n - 1], (n == cw ? wide / 2 : wide) - n);
        return (JSAMPROW)d;
    };
    while (cinfo.next_scanline < cinfo.image_height) {
        const int y0 = first + cinfo.next_scanline;
        for (int k = 0; k < 16; k++)
            yrows[k] = row(&img.y[(size_t)std::min(y0 + k, img.height - 1) * img.width], img.width, k * wide);
        for (int k = 0; k < 8; k++) {
            const size_t at = (size_t)std::min(y0 / 2 + k, img.height / 2 - 1) * cw;
            urows[k] = row(&img.u[at], cw, 16 * wide + k * (wide / 2));
            vrows[k] = row(&img.v[at], cw, 20 * wide + k * (wide / 2));
        }
        jpeg_write_raw_data(&cinfo, planes, 16);
    }
    jpeg_finish_compress(&cinfo);
    jpeg->assign(buf, buf + len);
    jpeg_destroy_compress(&cinfo);
    free(buf);
    return true;
}

/*
 * Brief: find the parts of a JPEG written by encodeRows().
 * Params: j - the file; height - receives where its height is written; scan - receives
 *         where the coded picture starts.
 * Returns: false if it isn't one.
 */
bool jpegParts(const std::vector<uint8_t> &j, size_t *height, size_t *scan) {
    *height = 0;
    size_t p = 2;
    while (p + 4 <= j.size() && j[p] == 0xFF) {
        const uint8_t m = j[p + 1];
        const size_t len = ((size_t)j[p + 2] << 8) | j[p + 3];
        if (m == 0xC0)
            *height = p + 5;
        p += 2 + len;
        if (m == 0xDA) {
            *scan = p;
            return *height && p + 2 <= j.size() && j[j.size() - 2] == 0xFF && j[j.size() - 1] == 0xD9;
        }
    }
    return false;
}

/*
 * Brief: encode a Frame as a baseline 4:2:0 JPEG; markers() writes the
 *        segments that go right after SOI (EXIF and the like).
 *
 *        Every core encodes a part of the picture as if it were a picture of its own. JPEG
 *        has restart markers, places where a decoder starts afresh, so the coded parts can
 *        be put behind each other with such a marker in between.
 * Params: img - the image; quality - 1..100; markers - called once with the
 *         compressor after jpeg_start_compress; jpeg - receives the file bytes.
 * Returns: true on success.
 */
bool encodeFrame(const Frame &img, int quality, const std::function<void(j_compress_ptr)> &markers,
                 std::vector<uint8_t> *jpeg) {
    const int blockRows = (img.height + 15) / 16, across = (img.width + 15) / 16;
    const int per = (blockRows + WORK_THREADS - 1) / WORK_THREADS;  /* rows of blocks per part */
    const int parts = (blockRows + per - 1) / per;
    if (blockRows < 32 || (int64_t)per * across > 65535)
        return encodeRows(img, 0, img.height, quality, 0, markers, jpeg);

    std::vector<uint8_t> part[WORK_THREADS];
    bool ok[WORK_THREADS] = { false };
    parallelFor(parts, [&](int a, int b) {
        for (int i = a; i < b; i++) {
            const int first = i * per * 16;
            ok[i] = encodeRows(img, first, std::min(per * 16, img.height - first), quality, per * across,
                               i == 0 ? markers : nullptr, &part[i]);
        }
    }, 1);
    size_t total = 0, height[WORK_THREADS], scan[WORK_THREADS];
    for (int i = 0; i < parts; i++) {
        if (!ok[i] || !jpegParts(part[i], &height[i], &scan[i]))
            return false;
        total += part[i].size();
    }
    /* The first part's header is the one of the whole picture, but for the height. */
    part[0][height[0]] = (uint8_t)(img.height >> 8);
    part[0][height[0] + 1] = (uint8_t)img.height;
    jpeg->clear();
    jpeg->reserve(total);
    jpeg->insert(jpeg->end(), part[0].begin(), part[0].end() - 2);
    for (int i = 1; i < parts; i++) {
        jpeg->push_back(0xFF);
        jpeg->push_back((uint8_t)(0xD0 + ((i - 1) & 7)));
        jpeg->insert(jpeg->end(), part[i].begin() + scan[i], part[i].end() - 2);
    }
    jpeg->push_back(0xFF);
    jpeg->push_back(0xD9);
    return true;
}

/* One EXIF (TIFF) directory entry: tag, type (1 BYTE, 2 ASCII, 3 SHORT, 4 LONG, 5 RATIONAL, 7 UNDEFINED, 10 SRATIONAL), count, value bytes. */
struct IfdEntry {
    uint16_t tag;
    uint16_t type;
    uint32_t count;
    std::vector<uint8_t> value;  /* little endian */
};

/*
 * Brief: make IFD entries of the types used here.
 * Params: tag - EXIF tag; s / v / num / den - the value.
 * Returns: the entry.
 */
IfdEntry asciiEntry(uint16_t tag, const std::string &s) {
    std::vector<uint8_t> v(s.begin(), s.end());
    v.push_back(0);
    return { tag, 2, (uint32_t)v.size(), v };
}
IfdEntry shortEntry(uint16_t tag, uint16_t v) {
    return { tag, 3, 1, { (uint8_t)v, (uint8_t)(v >> 8) } };
}
IfdEntry longEntry(uint16_t tag, uint32_t v) {
    return { tag, 4, 1, { (uint8_t)v, (uint8_t)(v >> 8), (uint8_t)(v >> 16), (uint8_t)(v >> 24) } };
}
IfdEntry bytesEntry(uint16_t tag, uint16_t type, const std::vector<uint8_t> &v) {
    return { tag, type, (uint32_t)v.size(), v };
}
IfdEntry rationalEntry(uint16_t tag, const std::vector<std::pair<int32_t, int32_t>> &v, bool sign = false) {
    IfdEntry e = { tag, (uint16_t)(sign ? 10 : 5), (uint32_t)v.size(), {} };
    for (const auto &r : v)
        for (int32_t n : { r.first, r.second })
            for (int i = 0; i < 4; i++)
                e.value.push_back((uint8_t)((uint32_t)n >> (8 * i)));
    return e;
}

/*
 * Brief: write a little-endian 32-bit value into a buffer.
 * Params: b - buffer; at - offset; v - value.
 * Returns: nothing.
 */
void put32(std::vector<uint8_t> &b, size_t at, uint32_t v) {
    for (int i = 0; i < 4; i++)
        b[at + i] = (uint8_t)(v >> (8 * i));
}

/*
 * Brief: append one IFD (entries sorted by tag) and the values that don't fit
 *        in their entry to a TIFF buffer (offsets are from the TIFF header at 0).
 * Params: t - the TIFF buffer; e - the entries; valuePos - receives, per entry,
 *         where its value or value offset is (to patch pointers later).
 * Returns: position of the IFD's next-IFD link (0 = none, patch to chain one).
 */
size_t writeIfd(std::vector<uint8_t> &t, const std::vector<IfdEntry> &e, std::vector<size_t> *valuePos) {
    const size_t start = t.size();
    const size_t dataStart = start + 2 + 12 * e.size() + 4;
    std::vector<uint8_t> data;
    auto add16 = [&t](uint16_t v) { t.push_back((uint8_t)v); t.push_back((uint8_t)(v >> 8)); };
    auto add32 = [&t](uint32_t v) { for (int i = 0; i < 4; i++) t.push_back((uint8_t)(v >> (8 * i))); };
    add16((uint16_t)e.size());
    for (const IfdEntry &x : e) {
        add16(x.tag);
        add16(x.type);
        add32(x.count);
        valuePos->push_back(t.size());
        if (x.value.size() <= 4) {
            for (size_t i = 0; i < 4; i++)
                t.push_back(i < x.value.size() ? x.value[i] : 0);
        } else {
            add32((uint32_t)(dataStart + data.size()));
            data.insert(data.end(), x.value.begin(), x.value.end());
            if (data.size() & 1)
                data.push_back(0);  /* values start on word boundaries */
        }
    }
    const size_t next = t.size();
    add32(0);
    t.insert(t.end(), data.begin(), data.end());
    return next;
}

/*
 * Brief: shrink a Frame by area averaging.
 * Params: img - the image; tw/th - output size (even); out - receives it.
 * Returns: nothing.
 */
void shrinkFrame(const Frame &img, int tw, int th, Frame *out) {
    out->width = tw;
    out->height = th;
    out->y.resize((size_t)tw * th);
    out->u.resize((size_t)(tw / 2) * (th / 2));
    out->v.resize(out->u.size());
    /* plane: average the source rectangle of each output sample */
    auto shrink = [](const uint8_t *src, int sw, int sh, uint8_t *dst, int dw, int dh) {
        for (int y = 0; y < dh; y++) {
            const int y0 = y * sh / dh, y1 = std::max(y0 + 1, (y + 1) * sh / dh);
            for (int x = 0; x < dw; x++) {
                const int x0 = x * sw / dw, x1 = std::max(x0 + 1, (x + 1) * sw / dw);
                uint32_t sum = 0;
                for (int yy = y0; yy < y1; yy++)
                    for (int xx = x0; xx < x1; xx++)
                        sum += src[(size_t)yy * sw + xx];
                const uint32_t n = (uint32_t)((y1 - y0) * (x1 - x0));
                dst[(size_t)y * dw + x] = (uint8_t)((sum + n / 2) / n);
            }
        }
    };
    shrink(img.y.data(), img.width, img.height, out->y.data(), tw, th);
    shrink(img.u.data(), img.width / 2, img.height / 2, out->u.data(), tw / 2, th / 2);
    shrink(img.v.data(), img.width / 2, img.height / 2, out->v.data(), tw / 2, th / 2);
}

/*
 * Brief: build the APP1 EXIF payload of a merged shot: IFD0 (make, model,
 *        orientation, date and time), the EXIF IFD (exposure, lens, original date
 *        and time, pixel size), the GPS IFD and IFD1 with a JPEG thumbnail.
 * Params: img - the image (for its size and the thumbnail); exif - the values.
 * Returns: the payload ("Exif\0\0" + TIFF).
 */
std::vector<uint8_t> buildExif(const Frame &img, const ExifInfo &exif) {
    std::vector<uint8_t> t = { 'I', 'I', 0x2a, 0x00, 0x08, 0x00, 0x00, 0x00 };  /* IFD0 at 8 */
    std::vector<IfdEntry> ifd0;
    if (!exif.make.empty())
        ifd0.push_back(asciiEntry(0x010F, exif.make));
    if (!exif.model.empty())
        ifd0.push_back(asciiEntry(0x0110, exif.model));
    ifd0.push_back(shortEntry(0x0112, (uint16_t)exifOrientation(exif.rotation)));
    if (!exif.dateTime.empty())
        ifd0.push_back(asciiEntry(0x0132, exif.dateTime));
    const size_t exifAt = ifd0.size();
    ifd0.push_back(longEntry(0x8769, 0));  /* EXIF IFD pointer, patched below */
    if (exif.location)
        ifd0.push_back(longEntry(0x8825, 0));  /* GPS IFD pointer, patched below */
    std::vector<size_t> pos0;
    const size_t next0 = writeIfd(t, ifd0, &pos0);

    /* Sorted by tag. Aperture and shutter speed are there twice, as such and in APEX units (powers of 2). */
    put32(t, pos0[exifAt], (uint32_t)t.size());
    std::vector<IfdEntry> ifdExif;
    if (exif.shutter > 0)
        ifdExif.push_back(rationalEntry(0x829A, { { 1, exif.shutter } }));         /* ExposureTime */
    if (exif.fNumber > 0)
        ifdExif.push_back(rationalEntry(0x829D, { { exif.fNumber, 100 } }));       /* FNumber */
    ifdExif.push_back(shortEntry(0x8822, 2));                                      /* ExposureProgram: normal */
    if (exif.iso > 0)
        ifdExif.push_back(shortEntry(0x8827, (uint16_t)std::min(exif.iso, 65535)));  /* ISO */
    ifdExif.push_back(bytesEntry(0x9000, 7, { '0', '2', '2', '0' }));              /* ExifVersion */
    if (!exif.dateTime.empty()) {
        ifdExif.push_back(asciiEntry(0x9003, exif.dateTime));  /* DateTimeOriginal */
        ifdExif.push_back(asciiEntry(0x9004, exif.dateTime));  /* DateTimeDigitized */
    }
    if (exif.shutter > 0)
        ifdExif.push_back(rationalEntry(0x9201, { { (int32_t)lround(100 * log2(exif.shutter)), 100 } }, true));
    if (exif.fNumber > 0)
        ifdExif.push_back(rationalEntry(0x9202, { { (int32_t)lround(200 * log2(exif.fNumber / 100.0)), 100 } }));
    ifdExif.push_back(rationalEntry(0x9204, { { exif.exposureBias, 10 } }, true));  /* ExposureBiasValue */
    ifdExif.push_back(shortEntry(0x9209, exif.flash ? 1 : 0));                     /* Flash */
    if (exif.focalLength > 0)
        ifdExif.push_back(rationalEntry(0x920A, { { exif.focalLength, 100 } }));   /* FocalLength */
    ifdExif.push_back(shortEntry(0xA001, 1));                                      /* ColorSpace: sRGB */
    ifdExif.push_back(longEntry(0xA002, (uint32_t)img.width));   /* PixelXDimension */
    ifdExif.push_back(longEntry(0xA003, (uint32_t)img.height));  /* PixelYDimension */
    ifdExif.push_back(shortEntry(0xA402, 0));                                      /* ExposureMode: automatic */
    ifdExif.push_back(shortEntry(0xA403, (uint16_t)exif.whiteBalance));            /* WhiteBalance */
    if (exif.focalLength35 > 0)
        ifdExif.push_back(shortEntry(0xA405, (uint16_t)exif.focalLength35));
    std::vector<size_t> posE;
    writeIfd(t, ifdExif, &posE);

    if (exif.location) {
        put32(t, pos0[exifAt + 1], (uint32_t)t.size());
        /* degrees, minutes and seconds */
        auto dms = [](double v) {
            const int64_t s = llround(fabs(v) * 3600 * 10000);
            return std::vector<std::pair<int32_t, int32_t>>{ { (int32_t)(s / 36000000), 1 },
                    { (int32_t)(s / 600000 % 60), 1 }, { (int32_t)(s % 600000), 10000 } };
        };
        std::vector<IfdEntry> gps;
        gps.push_back(bytesEntry(0x0000, 1, { 2, 2, 0, 0 }));                      /* GPSVersionID */
        gps.push_back(asciiEntry(0x0001, exif.latitude < 0 ? "S" : "N"));
        gps.push_back(rationalEntry(0x0002, dms(exif.latitude)));
        gps.push_back(asciiEntry(0x0003, exif.longitude < 0 ? "W" : "E"));
        gps.push_back(rationalEntry(0x0004, dms(exif.longitude)));
        gps.push_back(bytesEntry(0x0005, 1, { (uint8_t)(exif.altitude < 0) }));    /* 1: below sea level */
        gps.push_back(rationalEntry(0x0006, { { (int32_t)lround(fabs(exif.altitude) * 100), 100 } }));
        struct tm utc;
        const time_t when = (time_t)exif.gpsTime;
        const bool dated = exif.gpsTime > 0 && gmtime_r(&when, &utc);
        if (dated)
            gps.push_back(rationalEntry(0x0007, { { utc.tm_hour, 1 }, { utc.tm_min, 1 }, { utc.tm_sec, 1 } }));
        if (!exif.gpsMethod.empty()) {
            std::vector<uint8_t> m = { 'A', 'S', 'C', 'I', 'I', 0, 0, 0 };
            m.insert(m.end(), exif.gpsMethod.begin(), exif.gpsMethod.end());
            gps.push_back(bytesEntry(0x001B, 7, m));                               /* GPSProcessingMethod */
        }
        char day[16];
        if (dated && strftime(day, sizeof(day), "%Y:%m:%d", &utc))
            gps.push_back(asciiEntry(0x001D, day));
        std::vector<size_t> posG;
        writeIfd(t, gps, &posG);
    }

    if (exif.thumbnail && img.width >= 16 && img.height >= 16) {
        /* 512 pixels wide, same aspect, even height (the camera's own is 512x384) */
        const int tw = 512, th = std::max(2, (int)lround(512.0 * img.height / img.width) & ~1);
        Frame small;
        shrinkFrame(img, tw, th, &small);
        std::vector<uint8_t> thumb;
        if (encodeFrame(small, 80, [](j_compress_ptr) {}, &thumb) &&
                t.size() + thumb.size() + 64 < 65000) {  /* APP1 holds at most 64 KB */
            put32(t, next0, (uint32_t)t.size());
            std::vector<IfdEntry> ifd1 = {
                shortEntry(0x0103, 6),   /* Compression: JPEG */
                longEntry(0x0201, 0),    /* JPEGInterchangeFormat, patched below */
                longEntry(0x0202, (uint32_t)thumb.size()),
            };
            std::vector<size_t> pos1;
            writeIfd(t, ifd1, &pos1);
            put32(t, pos1[1], (uint32_t)t.size());
            t.insert(t.end(), thumb.begin(), thumb.end());
        }
    }
    std::vector<uint8_t> payload = { 'E', 'x', 'i', 'f', 0, 0 };
    payload.insert(payload.end(), t.begin(), t.end());
    return payload;
}

}  // namespace

bool encodeJpeg(const Frame &img, int quality, const ExifInfo &exif, std::vector<uint8_t> *jpeg) {
    const std::vector<uint8_t> app1 = buildExif(img, exif);
    return encodeFrame(img, quality, [&app1](j_compress_ptr cinfo) {
        jpeg_write_marker(cinfo, JPEG_APP0 + 1, app1.data(), (unsigned int)app1.size());
    }, jpeg);
}

bool recodeJpeg(const Frame &img, int quality, const uint8_t *orig, size_t origSize,
                std::vector<uint8_t> *jpeg) {
    return encodeFrame(img, quality, [orig, origSize](j_compress_ptr cinfo) {
        /*
         * Copy every APPn and COM segment of the original, in order, up to its
         * first frame or scan header: EXIF (with the thumbnail), JFIF, Samsung's
         * own segments. The tables, frame and scans are the new encoder's.
         */
        size_t p = 2;  /* after SOI */
        while (p + 4 <= origSize && orig[p] == 0xFF) {
            const uint8_t m = orig[p + 1];
            if (m == 0xFF) {  /* fill byte */
                p++;
                continue;
            }
            const size_t len = ((size_t)orig[p + 2] << 8) | orig[p + 3];  /* includes itself */
            if (len < 2 || p + 2 + len > origSize)
                break;
            if ((m >= 0xE0 && m <= 0xEF) || m == 0xFE)
                jpeg_write_marker(cinfo, m, orig + p + 4, (unsigned int)(len - 2));
            else if (m == 0xDA || (m >= 0xC0 && m <= 0xCF && m != 0xC4 && m != 0xC8 && m != 0xCC))
                break;  /* SOS or SOFn: the segments that matter are all before */
            p += 2 + len;
        }
    }, jpeg);
}

bool decodeJpeg(const uint8_t *data, size_t size, Frame *out) {
    jpeg_decompress_struct dinfo;
    JpegError jerr;
    dinfo.err = jpeg_std_error(&jerr.pub);
    jerr.pub.error_exit = jpegErrorExit;
    if (setjmp(jerr.jump)) {
        jpeg_destroy_decompress(&dinfo);
        return false;
    }
    jpeg_create_decompress(&dinfo);
    jpeg_mem_src(&dinfo, data, (unsigned long)size);
    jpeg_read_header(&dinfo, TRUE);
    const jpeg_component_info *ci = dinfo.comp_info;
    /* Camera JPEGs: YCbCr, luma 2x horizontally, 1x or 2x vertically (4:2:2 / 4:2:0). */
    const bool ok = dinfo.num_components == 3 && dinfo.jpeg_color_space == JCS_YCbCr &&
                    ci[0].h_samp_factor == 2 && (ci[0].v_samp_factor == 1 || ci[0].v_samp_factor == 2) &&
                    ci[1].h_samp_factor == 1 && ci[1].v_samp_factor == 1 &&
                    ci[2].h_samp_factor == 1 && ci[2].v_samp_factor == 1 &&
                    (dinfo.image_width & 1) == 0 && (dinfo.image_height & 1) == 0;
    if (!ok) {
        jpeg_destroy_decompress(&dinfo);
        return false;
    }
    dinfo.raw_data_out = TRUE;
    dinfo.dct_method = JDCT_ISLOW;
    jpeg_start_decompress(&dinfo);
    const int w = dinfo.output_width, h = dinfo.output_height, cw = w / 2, ch = h / 2;
    const int vs = ci[0].v_samp_factor;      /* 2: 4:2:0, 1: 4:2:2 */
    const int yRows = DCTSIZE * vs;          /* luma rows per jpeg_read_raw_data call */
    /* Scratch rows as wide as the padded components (whole blocks). */
    const int yPad = ci[0].width_in_blocks * DCTSIZE, cPad = ci[1].width_in_blocks * DCTSIZE;
    std::vector<uint8_t> ys((size_t)yPad * yRows), us((size_t)cPad * DCTSIZE), vs8((size_t)cPad * DCTSIZE);
    JSAMPROW yr[16], ur[8], vr[8];
    for (int k = 0; k < yRows; k++)
        yr[k] = &ys[(size_t)k * yPad];
    for (int k = 0; k < DCTSIZE; k++) {
        ur[k] = &us[(size_t)k * cPad];
        vr[k] = &vs8[(size_t)k * cPad];
    }
    JSAMPARRAY planes[3] = { yr, ur, vr };
    out->width = w;
    out->height = h;
    out->y.resize((size_t)w * h);
    out->u.resize((size_t)cw * ch);
    out->v.resize((size_t)cw * ch);
    while (dinfo.output_scanline < dinfo.output_height) {
        const int y0 = dinfo.output_scanline;
        if (jpeg_read_raw_data(&dinfo, planes, yRows) == 0)
            break;
        for (int k = 0; k < yRows && y0 + k < h; k++)
            memcpy(&out->y[(size_t)(y0 + k) * w], yr[k], w);
        if (vs == 2) {  /* 4:2:0: chroma rows are already the I420 rows */
            for (int k = 0; k < DCTSIZE && y0 / 2 + k < ch; k++) {
                memcpy(&out->u[(size_t)(y0 / 2 + k) * cw], ur[k], cw);
                memcpy(&out->v[(size_t)(y0 / 2 + k) * cw], vr[k], cw);
            }
        } else {        /* 4:2:2: one chroma row per luma row, average the pairs */
            for (int k = 0; k + 1 < DCTSIZE && (y0 + k) / 2 < ch; k += 2) {
                uint8_t *ou = &out->u[(size_t)((y0 + k) / 2) * cw];
                uint8_t *ov = &out->v[(size_t)((y0 + k) / 2) * cw];
                for (int x = 0; x < cw; x++) {
                    ou[x] = (uint8_t)((ur[k][x] + ur[k + 1][x] + 1) >> 1);
                    ov[x] = (uint8_t)((vr[k][x] + vr[k + 1][x] + 1) >> 1);
                }
            }
        }
    }
    const bool complete = dinfo.output_scanline >= dinfo.output_height;
    if (complete)
        jpeg_finish_decompress(&dinfo);
    jpeg_destroy_decompress(&dinfo);
    return complete;
}

}  // namespace hdr
