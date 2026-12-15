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

#include <math.h>
#include <setjmp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>

extern "C" {
#include <jpeglib.h>
}

namespace hdr {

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
const double NIGHT_LIFT = 2.4;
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

/*
 * Brief: clamp an int into [lo, hi].
 * Params: v - value; lo/hi - bounds.
 * Returns: the clamped value.
 */
inline int clampi(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

/* A grayscale image used by the alignment pyramid. */
struct Gray {
    int w = 0;
    int h = 0;
    std::vector<uint8_t> p;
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
        const uint8_t *r1 = r0 + src.w;
        uint8_t *d = &dst->p[(size_t)y * dst->w];
        for (int x = 0; x < dst->w; x++)
            d[x] = (r0[2 * x] + r0[2 * x + 1] + r1[2 * x] + r1[2 * x + 1] + 2) >> 2;
    }
}

/*
 * Brief: median threshold bitmap of an image: pixel above the median, and
 *        pixel far enough from the median to be trusted.
 * Params: g - image; tb - receives 1 where above the median; eb - receives 1
 *         where |pixel - median| > 4.
 * Returns: nothing.
 */
void bitmaps(const Gray &g, std::vector<uint8_t> *tb, std::vector<uint8_t> *eb) {
    size_t n = (size_t)g.w * g.h;
    uint32_t hist[256] = {0};
    for (size_t i = 0; i < n; i++)
        hist[g.p[i]]++;
    size_t acc = 0;
    int median = 0;
    for (; median < 255; median++) {
        acc += hist[median];
        if (acc * 2 >= n)
            break;
    }
    tb->resize(n);
    eb->resize(n);
    for (size_t i = 0; i < n; i++) {
        int v = g.p[i];
        (*tb)[i] = v > median;
        (*eb)[i] = abs(v - median) > 4;
    }
}

/*
 * Brief: count mismatching trusted bits between two bitmaps for one shift.
 * Params: w/h - bitmap size; t1/e1 - reference bitmaps; t2/e2 - test bitmaps;
 *         sx/sy - the test bitmap is read at (x + sx, y + sy);
 *         ystep - compare every ystep-th row (2 on the largest level for speed).
 * Returns: the mismatch count over the overlapping area, scaled to the full
 *          area so that different shifts compare fairly.
 */
uint64_t mismatch(int w, int h, const std::vector<uint8_t> &t1, const std::vector<uint8_t> &e1,
                  const std::vector<uint8_t> &t2, const std::vector<uint8_t> &e2, int sx, int sy,
                  int ystep) {
    int x0 = std::max(0, -sx), x1 = std::min(w, w - sx);
    int y0 = std::max(0, -sy), y1 = std::min(h, h - sy);
    if (x1 <= x0 || y1 <= y0)
        return UINT64_MAX;
    uint64_t err = 0;
    for (int y = y0; y < y1; y += ystep) {
        const uint8_t *a = &t1[(size_t)y * w], *ae = &e1[(size_t)y * w];
        const uint8_t *b = &t2[(size_t)(y + sy) * w + sx], *be = &e2[(size_t)(y + sy) * w + sx];
        for (int x = x0; x < x1; x++)
            err += (a[x] ^ b[x]) & ae[x] & be[x];
    }
    uint64_t area = (uint64_t)(x1 - x0) * ((y1 - y0 + ystep - 1) / ystep);
    return err * ((uint64_t)w * h) / area;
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
    for (int y = 0; y < g->h; y++) {
        const uint8_t *r0 = &f.y[(size_t)(2 * y) * f.width];
        const uint8_t *r1 = r0 + f.width;
        uint8_t *d = &g->p[(size_t)y * g->w];
        for (int x = 0; x < g->w; x++)
            d[x] = (r0[2 * x] + r0[2 * x + 1] + r1[2 * x] + r1[2 * x + 1] + 2) >> 2;
    }
}

/*
 * Brief: share of pixels trusted by an exclusion bitmap.
 * Params: eb - exclusion bitmap (1 = trusted).
 * Returns: the trusted fraction, 0..1.
 */
double trustedShare(const std::vector<uint8_t> &eb) {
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
    for (int y = 0; y < height; y++)
        memcpy(&out->y[(size_t)y * width], data + (size_t)y * stride, width);
    const uint8_t *uv = data + (size_t)stride * scan;
    for (int y = 0; y < height / 2; y++) {
        const uint8_t *r0 = uv + (size_t)(2 * y) * stride;
        const uint8_t *r1 = r0 + stride;
        uint8_t *u = &out->u[(size_t)y * (width / 2)];
        uint8_t *v = &out->v[(size_t)y * (width / 2)];
        for (int x = 0; x < width / 2; x++) {
            u[x] = (r0[2 * x] + r1[2 * x] + 1) >> 1;
            v[x] = (r0[2 * x + 1] + r1[2 * x + 1] + 1) >> 1;
        }
    }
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
        std::vector<uint8_t> tt, te;
        bitmaps(pyr[l], &tt, &te);
        sx *= 2;
        sy *= 2;
        if (l == mLevels - 1)
            sx = sy = 0;
        /* The centre goes first and wins ties: no evidence, no move. */
        const int ystep = l == 0 ? 2 : 1;
        int bx = sx, by = sy;
        uint64_t best = mismatch(mW[l], mH[l], mTb[l], mEb[l], tt, te, sx, sy, ystep);
        for (int oy = -1; oy <= 1; oy++) {
            for (int ox = -1; ox <= 1; ox++) {
                if (!ox && !oy)
                    continue;
                uint64_t e = mismatch(mW[l], mH[l], mTb[l], mEb[l], tt, te, sx + ox, sy + oy,
                                      ystep);
                if (e < best) {
                    best = e;
                    bx = sx + ox;
                    by = sy + oy;
                }
            }
        }
        sx = bx;
        sy = by;
    }
    /* Level 0 is half resolution: full-resolution shifts are even. */
    *dx = clampi(sx * 2, -MAX_SHIFT, MAX_SHIFT);
    *dy = clampi(sy * 2, -MAX_SHIFT, MAX_SHIFT);

    /*
     * Refine to the pixel on the full-resolution patch: bitmaps of the frame's
     * patch at the even shift with a one-pixel margin, then the 9 neighbours
     * (the centre first, winning ties).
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
    std::vector<uint8_t> tb, eb;
    bitmaps(patch, &tb, &eb);
    auto cost = [&](int ox, int oy) {
        uint64_t err = 0;
        for (int y = 0; y < mPh; y++) {
            const uint8_t *a = &mPtb[(size_t)y * mPw], *ae = &mPeb[(size_t)y * mPw];
            const uint8_t *b = &tb[(size_t)(y + 1 + oy) * fw + 1 + ox];
            const uint8_t *be = &eb[(size_t)(y + 1 + oy) * fw + 1 + ox];
            for (int x = 0; x < mPw; x++)
                err += (a[x] ^ b[x]) & ae[x] & be[x];
        }
        return err;
    };
    int bx = 0, by = 0;
    uint64_t best = cost(0, 0);
    for (int oy = -1; oy <= 1; oy++) {
        for (int ox = -1; ox <= 1; ox++) {
            if (!ox && !oy)
                continue;
            uint64_t e = cost(ox, oy);
            if (e < best) {
                best = e;
                bx = ox;
                by = oy;
            }
        }
    }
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
    mSumY.assign(mRef.y.begin(), mRef.y.end());
    mSumU.assign(mRef.u.begin(), mRef.u.end());
    mSumV.assign(mRef.v.begin(), mRef.v.end());
    mCount.assign((size_t)(mRef.width / 2) * (mRef.height / 2), 1);
}

void NightMerger::add(const Frame &f, int *dx, int *dy) {
    *dx = *dy = 0;
    if (mFrames == 0 || f.width != mRef.width || f.height != mRef.height)
        return;
    mAligner.shiftOf(f, dx, dy);
    const int w = mRef.width, h = mRef.height, cw = w / 2, ch = h / 2;
    for (int cy = 0; cy < ch; cy++) {
        const uint8_t *r0 = &mRef.y[(size_t)(2 * cy) * w];
        const uint8_t *r1 = r0 + w;
        const uint8_t *f0 = &f.y[(size_t)clampi(2 * cy + *dy, 0, h - 1) * w];
        const uint8_t *f1 = &f.y[(size_t)clampi(2 * cy + 1 + *dy, 0, h - 1) * w];
        const uint8_t *fu = &f.u[(size_t)clampi(cy + *dy / 2, 0, ch - 1) * cw];
        const uint8_t *fv = &f.v[(size_t)clampi(cy + *dy / 2, 0, ch - 1) * cw];
        uint16_t *s0 = &mSumY[(size_t)(2 * cy) * w];
        uint16_t *s1 = s0 + w;
        for (int cx = 0; cx < cw; cx++) {
            int x0 = 2 * cx;
            int xa = clampi(x0 + *dx, 0, w - 1), xb = clampi(x0 + 1 + *dx, 0, w - 1);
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
            int cxs = clampi(cx + *dx / 2, 0, cw - 1);
            size_t c = (size_t)cy * cw + cx;
            mSumU[c] += fu[cxs];
            mSumV[c] += fv[cxs];
            mCount[c]++;
        }
    }
    mFrames++;
}

int NightMerger::finish(Frame *out) {
    const int w = mRef.width, h = mRef.height, cw = w / 2, ch = h / 2;
    const int used = mFrames;
    out->width = w;
    out->height = h;
    out->y.resize((size_t)w * h);
    out->u.resize((size_t)cw * ch);
    out->v.resize((size_t)cw * ch);

    /* Average: multiply by 65536 / count instead of dividing. */
    uint32_t recip[256];
    recip[0] = 65536;
    for (int c = 1; c < 256; c++)
        recip[c] = (65536 + c / 2) / c;
    for (int cy = 0; cy < ch; cy++) {
        for (int cx = 0; cx < cw; cx++) {
            size_t c = (size_t)cy * cw + cx;
            uint32_t r = recip[mCount[c]];
            size_t p = (size_t)(2 * cy) * w + 2 * cx;
            out->y[p] = (uint8_t)((mSumY[p] * r + 32768) >> 16);
            out->y[p + 1] = (uint8_t)((mSumY[p + 1] * r + 32768) >> 16);
            out->y[p + w] = (uint8_t)((mSumY[p + w] * r + 32768) >> 16);
            out->y[p + w + 1] = (uint8_t)((mSumY[p + w + 1] * r + 32768) >> 16);
            out->u[c] = (uint8_t)((mSumU[c] * r + 32768) >> 16);
            out->v[c] = (uint8_t)((mSumV[c] * r + 32768) >> 16);
        }
    }
    mSumY = std::vector<uint16_t>();
    mSumU = std::vector<uint16_t>();
    mSumV = std::vector<uint16_t>();
    mCount = std::vector<uint8_t>();
    mRef = Frame();
    mFrames = 0;

    /*
     * Chroma noise (the red/green blotches of dark areas): cross-bilateral
     * smoothing of U and V at chroma resolution, guided by the luma of each
     * 2x2 block, so colour doesn't bleed across edges. Separable, 32-bit.
     */
    std::vector<uint8_t> guide((size_t)cw * ch);
    for (int cy = 0; cy < ch; cy++)
        for (int cx = 0; cx < cw; cx++) {
            size_t p = (size_t)(2 * cy) * w + 2 * cx;
            guide[(size_t)cy * cw + cx] =
                    (out->y[p] + out->y[p + 1] + out->y[p + w] + out->y[p + w + 1] + 2) >> 2;
        }
    int range[256];
    for (int d = 0; d < 256; d++)
        range[d] = (int)(256.0 * exp(-(double)(d * d) / (2.0 * CHROMA_SIGMA * CHROMA_SIGMA)) + 0.5);
    std::vector<uint8_t> tu((size_t)cw * ch), tv((size_t)cw * ch);
    for (int pass = 0; pass < 2; pass++) {
        const uint8_t *su = pass ? tu.data() : out->u.data();
        const uint8_t *sv = pass ? tv.data() : out->v.data();
        uint8_t *du = pass ? out->u.data() : tu.data();
        uint8_t *dv = pass ? out->v.data() : tv.data();
        for (int y = 0; y < ch; y++) {
            for (int x = 0; x < cw; x++) {
                size_t j = (size_t)y * cw + x;
                int g0 = guide[j];
                int32_t norm = 0, au = 0, av = 0;
                for (int k = -CHROMA_RADIUS; k <= CHROMA_RADIUS; k++) {
                    size_t jj = pass ? (size_t)clampi(y + k, 0, ch - 1) * cw + x
                                     : (size_t)y * cw + clampi(x + k, 0, cw - 1);
                    int32_t wk = range[abs(g0 - guide[jj])];
                    norm += wk;
                    au += wk * su[jj];
                    av += wk * sv[jj];
                }
                du[j] = (uint8_t)((au + norm / 2) / norm);
                dv[j] = (uint8_t)((av + norm / 2) / norm);
            }
        }
    }

    nightToneMap(out, NIGHT_LIFT);
    return used;
}

void nightToneMap(Frame *img, double lift) {
    const int w = img->width, h = img->height;
    const int cw = w / 2, ch = h / 2;
    const int lw = (w + LOW - 1) / LOW, lh = (h + LOW - 1) / LOW;
    const size_t ln = (size_t)lw * lh;

    /* Block luma (mean of 16 samples of each LOW x LOW block), as in fuse(). */
    const uint8_t *Y = img->y.data();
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
    int rangeLut[256];
    for (int d = 0; d < 256; d++)
        rangeLut[d] = (int)(256.0 * exp(-(double)(d * d) / (2.0 * RANGE_SIGMA * RANGE_SIGMA)) + 0.5);

    /*
     * Surroundings of each block: its luma smoothed edge-aware (cross-bilateral,
     * separable, ranges from the unsmoothed block luma so dark objects don't
     * borrow the brightness of the wall behind them, which would leave them dark
     * with a lit rim). Several passes widen the area.
     */
    const int r = 7;
    int spatial[2 * r + 1];
    for (int k = -r; k <= r; k++)
        spatial[k + r] = (int)(256.0 * exp(-(double)(k * k) / (2.0 * (r / 2.0) * (r / 2.0))) + 0.5);
    std::vector<int32_t> base(guide.begin(), guide.end()), tmp(ln);
    for (int pass = 0; pass < 2 * NIGHT_BASE_PASSES; pass++) {
        /* even passes: rows, from base into tmp; odd passes: columns, back into base */
        const bool cols = pass & 1;
        const std::vector<int32_t> &src = cols ? tmp : base;
        std::vector<int32_t> &dst = cols ? base : tmp;
        for (int y = 0; y < lh; y++) {
            for (int x = 0; x < lw; x++) {
                size_t j = (size_t)y * lw + x;
                int g0 = guide[j];
                int32_t norm = 0, acc = 0;  /* taps <= 4096, values <= 255, 15 taps */
                for (int k = -r; k <= r; k++) {
                    int xx = cols ? x : clampi(x + k, 0, lw - 1);
                    int yy = cols ? clampi(y + k, 0, lh - 1) : y;
                    size_t jj = (size_t)yy * lw + xx;
                    int32_t wk = (spatial[k + r] * rangeLut[abs(g0 - guide[jj])]) >> 4;
                    norm += wk;
                    acc += wk * src[jj];
                }
                dst[j] = norm > 0 ? (acc + norm / 2) / norm : src[j];
            }
        }
    }

    /* Luma gain (8.8 fixed point) for each surroundings level, and its chroma gain. */
    int32_t gainLut[256], chromaLut[256];
    for (int b = 0; b < 256; b++) {
        double x = b / 255.0;
        double gain = std::min(1.0 + lift * (1.0 - x) * (1.0 - x) * (1.0 - x), NIGHT_MAX_GAIN);
        gainLut[b] = (int32_t)(256.0 * gain + 0.5);
        chromaLut[b] = (int32_t)(256.0 * std::min(sqrt(gain), NIGHT_CHROMA_MAX) + 0.5);
    }

    /*
     * Apply, 2x2 pixels (one chroma sample) at a time, with the surroundings
     * upsampled like fuse()'s weights (joint bilateral: the four nearest
     * blocks, by bilinear distance and by how close their luma is to these
     * pixels'), so a gain never crosses a strong edge.
     */
    for (int cy = 0; cy < ch; cy++) {
        int fy = ((2 * cy + 1) * 256) / LOW - 128;  /* block-grid row, x256 */
        int by0 = clampi(fy >> 8, 0, lh - 1), by1 = std::min(by0 + 1, lh - 1);
        int ty = fy < 0 ? 0 : (fy & 255);
        uint8_t *y0 = &img->y[(size_t)(2 * cy) * w];
        uint8_t *y1 = y0 + w;
        uint8_t *u = &img->u[(size_t)cy * cw];
        uint8_t *v = &img->v[(size_t)cy * cw];
        for (int cx = 0; cx < cw; cx++) {
            int fx = ((2 * cx + 1) * 256) / LOW - 128;
            int bx0 = clampi(fx >> 8, 0, lw - 1), bx1 = std::min(bx0 + 1, lw - 1);
            int tx = fx < 0 ? 0 : (fx & 255);
            int x0 = 2 * cx;
            int g = (y0[x0] + y0[x0 + 1] + y1[x0] + y1[x0 + 1] + 2) >> 2;
            const size_t node[4] = { (size_t)by0 * lw + bx0, (size_t)by0 * lw + bx1,
                                     (size_t)by1 * lw + bx0, (size_t)by1 * lw + bx1 };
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
            int32_t a = 0;  /* <= 4 * 65536 * 255 < 2^27 */
            for (int k = 0; k < 4; k++)
                a += wk[k] * base[node[k]];
            const int b = clampi((a + sumw / 2) / sumw, 0, 255);
            const int32_t gy = gainLut[b], gc = chromaLut[b];
            y0[x0] = (uint8_t)std::min((y0[x0] * gy + 128) >> 8, 255);
            y0[x0 + 1] = (uint8_t)std::min((y0[x0 + 1] * gy + 128) >> 8, 255);
            y1[x0] = (uint8_t)std::min((y1[x0] * gy + 128) >> 8, 255);
            y1[x0 + 1] = (uint8_t)std::min((y1[x0 + 1] * gy + 128) >> 8, 255);
            u[cx] = (uint8_t)clampi(128 + (((u[cx] - 128) * gc) >> 8), 0, 255);
            v[cx] = (uint8_t)clampi(128 + (((v[cx] - 128) * gc) >> 8), 0, 255);
        }
    }
}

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
     * reference everywhere, the -2 EV frame where the reference nears clipping,
     * the +2 EV frame where it nears black. Midtones stay as the normal shot;
     * highlights get their detail back and shadows are lifted.
     */
    auto smooth = [](double e0, double e1, double x) {
        double t = (x - e0) / (e1 - e0);
        t = t < 0 ? 0 : (t > 1 ? 1 : t);
        return t * t * (3 - 2 * t);
    };
    int wRef[256], wUnder[256], wOver[256];
    for (int v = 0; v < 256; v++) {
        double l = v / 255.0;
        wRef[v] = 1024;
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
     * Blend, 2x2 pixels (one chroma sample) at a time, with joint bilateral
     * upsampling: the weights of the four nearest blocks, each counted by its
     * bilinear distance and by how close its luma is to these pixels' own
     * reference luma. At an edge, pixels follow the blocks on their own side.
     */
    for (int cy = 0; cy < ch; cy++) {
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
            for (int px = 0; px < 2; px++) {
                int acc0 = 0, acc1 = 0;
                for (int i = 0; i < count; i++) {
                    int sx = clampi(x0 + px + dx[i], 0, w - 1);
                    acc0 += pw[i] * yr0[i][sx];
                    acc1 += pw[i] * yr1[i][sx];
                }
                o0[x0 + px] = (uint8_t)clampi((acc0 + WSCALE / 2) >> WSHIFT, 0, 255);
                o1[x0 + px] = (uint8_t)clampi((acc1 + WSCALE / 2) >> WSHIFT, 0, 255);
            }
            int au = 0, av = 0;
            for (int i = 0; i < count; i++) {
                int sx = clampi(cx + dx[i] / 2, 0, cw - 1);
                au += pw[i] * ru[i][sx];
                av += pw[i] * rv[i][sx];
            }
            ou[cx] = (uint8_t)clampi((au + WSCALE / 2) >> WSHIFT, 0, 255);
            ov[cx] = (uint8_t)clampi((av + WSCALE / 2) >> WSHIFT, 0, 255);
        }
    }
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

}  // namespace

bool encodeJpeg(const Frame &img, int quality, int rotation, std::vector<uint8_t> *jpeg) {
    jpeg_compress_struct cinfo;
    JpegError jerr;
    unsigned char *buf = nullptr;
    unsigned long len = 0;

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
    cinfo.image_height = img.height;
    cinfo.input_components = 3;
    cinfo.in_color_space = JCS_YCbCr;
    jpeg_set_defaults(&cinfo);
    jpeg_set_colorspace(&cinfo, JCS_YCbCr);
    jpeg_set_quality(&cinfo, clampi(quality, 1, 100), TRUE);
    cinfo.raw_data_in = TRUE;  /* planes are given already subsampled */
    cinfo.dct_method = JDCT_ISLOW;
    cinfo.write_JFIF_header = FALSE;
    cinfo.comp_info[0].h_samp_factor = 2;
    cinfo.comp_info[0].v_samp_factor = 2;
    cinfo.comp_info[1].h_samp_factor = 1;
    cinfo.comp_info[1].v_samp_factor = 1;
    cinfo.comp_info[2].h_samp_factor = 1;
    cinfo.comp_info[2].v_samp_factor = 1;
    jpeg_start_compress(&cinfo, TRUE);

    /* APP1 EXIF with only the orientation (TIFF little endian, one IFD entry). */
    const uint8_t orient = (uint8_t)exifOrientation(rotation);
    const uint8_t exif[] = {
        'E', 'x', 'i', 'f', 0, 0,
        'I', 'I', 0x2a, 0x00, 0x08, 0x00, 0x00, 0x00,  /* header, IFD0 at 8 */
        0x01, 0x00,                                    /* one entry */
        0x12, 0x01, 0x03, 0x00, 0x01, 0x00, 0x00, 0x00, orient, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00,                        /* no next IFD */
    };
    jpeg_write_marker(&cinfo, JPEG_APP0 + 1, exif, sizeof(exif));

    const int cw = img.width / 2;
    JSAMPROW yrows[16], urows[8], vrows[8];
    JSAMPARRAY planes[3] = { yrows, urows, vrows };
    while (cinfo.next_scanline < cinfo.image_height) {
        int y0 = cinfo.next_scanline;
        for (int k = 0; k < 16; k++)
            yrows[k] = (JSAMPROW)&img.y[(size_t)std::min(y0 + k, img.height - 1) * img.width];
        for (int k = 0; k < 8; k++) {
            size_t row = (size_t)std::min(y0 / 2 + k, img.height / 2 - 1) * cw;
            urows[k] = (JSAMPROW)&img.u[row];
            vrows[k] = (JSAMPROW)&img.v[row];
        }
        jpeg_write_raw_data(&cinfo, planes, 16);
    }
    jpeg_finish_compress(&cinfo);
    jpeg->assign(buf, buf + len);
    jpeg_destroy_compress(&cinfo);
    free(buf);
    return true;
}

}  // namespace hdr
