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

/*
 * Weight maps are computed on blocks of LOW x LOW pixels, then blurred. kernels::Distance and
 * blockRow() count on 8.
 */
const int LOW = 8;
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
/*
 * Before that, whole areas decide (see stillBlocks): the mean of 8x8 pixels may differ by MOVED_NOISE times what is
 * usual in this pair of pictures, plus MOVED_BASE levels, but no more than MOVED_MOST.
 */
const double MOVED_NOISE = 4.0;
const double MOVED_BASE = 1.5;
const double MOVED_MOST = 11.0;
/* A pixel of one frame that is so many levels off the mean of all is left out (see dropStray). */
const int STRAY = 8;
/*
 * Merging a burst: tiles of so many pixels are aligned one by one, up to TILE_REACH + 1 pixels beyond the shift of the
 * whole frame, if that makes them fit clearly better.
 */
const int TILE = 64, TILE_REACH = 4;
const double TILE_BETTER = 0.93;
/*
 * Exposures (see fuse): how much the light of an area may differ from the reference's, as a share of it. From MOVED_LIGHT on it counts
 * less and less, from MOVED_ALL on not at all: with a sharp limit, parts of a face or a wall got visible borders. Close to white the
 * camera's curve hides how bright something is: there, what is brighter in the dark picture may differ by MOVED_WHITE more.
 */
const double MOVED_LIGHT = 0.3, MOVED_ALL = 0.55, MOVED_WHITE = 0.35;
/* The same where the reference is clipped: this share of its light has to be there, else something was in the way. */
const double GAP_LIGHT = 0.6;
/* From this brightness of the reference on, the filling may begin with its light (see fillGaps). */
const int GAP_EDGE = 200;
/*
 * The dark picture is as bright as the reference, or nearly: the camera was late with its exposure. Three stops darker it has about 40 % of
 * the brightness, 60 % if most of the picture is clipped.
 */
const double NOT_DARK = 0.93;
/*
 * Near something that moved (see fuse): within 1/BUSY_REACH of the picture's width, that share of the blocks has to be affected so that the
 * dark picture doesn't count any more, and the light, 1 = white, from which on it counts even there. Only blocks above BUSY_BRIGHT matter.
 */
const int BUSY_REACH = 16, BUSY_BRIGHT = 160;
const double BUSY_NONE = 0.004, BUSY_ALL = 0.08, CLEARLY_FROM = 1.15, CLEARLY_ALL = 1.9;
/* The bright frame is left out if its edges are weaker than this share of the reference's. */
const double BLURRED = 0.8;
/* How much more things stand out from their surroundings, as a share of the difference (see brightenRow). */
const double NIGHT_CLARITY = 0.25;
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
/*
 * Colours as angle and distance from grey in the (U, V) plane, in degrees and levels. Skin lies around SKIN_HUE;
 * towards violet and pink it is looked for down to SKIN_FROM, towards yellow and green up to SKIN_TO. Its colour is
 * at most SKIN_STRONG times as strong as its brightness; red clothes or wood are stronger.
 */
const double SKIN_HUE = 124, SKIN_FROM = 64, SKIN_TO = 152;
const double SKIN_STRONG = 0.27;
/* How far it is moved to that hue: pink and violet skin more, yellowish skin less. */
const double SKIN_FROM_PINK = 0.65, SKIN_FROM_YELLOW = 0.3;
/* Skin that has nearly lost its colour gets some back, a share of what is missing to this strength. */
const double SKIN_PALE = 0.4, SKIN_COLOUR = 20;
const double WB_MAX_SHIFT = 12.0;
const int WB_LUMA_MIN = 24;
const int WB_LUMA_MAX = 235;
/* coolLamps() begins if that share of the midtones is warm, and is at its full strength from the second one on. */
const double WARM_LEAST = 0.15, WARM_ENOUGH = 0.35;
/* Luma noise reduction (see denoiseLuma): filter radius at each (half and quarter) level. */
const int LUMA_NR_RADIUS = 3;
/*
 * Grain of single pixels: two that differ by more than GRAIN_RANGE times the noise are on
 * different sides of an edge; pixels move by GRAIN_SHARE of the way to their neighbours' mean.
 */
const double GRAIN_RANGE = 4.0;
const double GRAIN_SHARE = 0.75;
/*
 * How much of the noise reduction counts: NR_LEAST in a picture with up to NR_CLEAN levels of noise, where nobody sees it,
 * and NR_FULL from NR_NOISY levels on. A little of the grain always stays, without it surfaces look like plastic.
 */
const double NR_LEAST = 0.2, NR_FULL = 0.92, NR_CLEAN = 0.8, NR_NOISY = 2.4;
/*
 * The same by the sensitivity. The camera chip smooths its pictures before we get them, but not evenly: from about ISO 800 on
 * there are calm places next to patches full of dots, and nothing in the picture tells those from fine texture.
 */
const double ISO_CLEAN = 160, ISO_NOISY = 2400;
/*
 * Up to ISO NR_NONE pictures have no noise worth a filter; from there on it fades in until ISO NR_ALL, but only NR_TOP of it
 * ever counts: skin and hair that are filtered completely look like a watercolour, some grain doesn't disturb. NR_UNKNOWN of
 * that if the sensitivity isn't known. A measurement can't tell grass from noise: it isn't believed if it finds more than
 * NOISE_BASE plus NOISE_ISO times the sensitivity.
 */
/* Bright parts, above BRIGHT_FROM and all of them above BRIGHT_ALL, come from pictures with less light: as if it was BRIGHT_ISO times the sensitivity. */
const int BRIGHT_FROM = 140, BRIGHT_ALL = 190, BRIGHT_ISO = 2;
const double NR_NONE = 100, NR_ALL = 3200, NR_TOP = 0.55, NR_UNKNOWN = 0.6, NOISE_BASE = 0.5, NOISE_ISO = 1 / 1600.0;
/* The grain is left alone up to GRAIN_NONE levels of noise, and softened as described from GRAIN_FULL on. */
const double GRAIN_NONE = 0.7, GRAIN_FULL = 2.2;
/* The darkest areas are smoothed as if their noise was that share stronger. */
const double NR_DARK = 0.6;
/*
 * How noise is told from texture, see NoiseScale::measure(): that share of the calmest places counts, in noisy pictures
 * CALM_NOISY, and their differences are that much smaller than those of all places if there is only noise.
 */
const double CALM = 0.15, CALM_BELOW = 0.88, CALM_NOISY = 0.5;
/*
 * Textures, see textureMap(): cells where more than TEXTURE_FROM of the samples differ from their neighbours by more than
 * noise usually does begin to keep what they have, from TEXTURE_TO on they keep TEXTURE_KEEP of it. Noise alone gives 0.32.
 */
const double TEXTURE_FROM = 0.46, TEXTURE_TO = 0.68, TEXTURE_KEEP = 0.9;
/* In noisy pictures: TEXTURE_NOISY of it, and the differences have to be larger by TEXTURE_MORE. */
const double TEXTURE_NOISY = 0.5, TEXTURE_MORE = 0.3;
/*
 * Detail at half resolution, in 1/4 levels: differences to the surroundings grow by CRISP / 256, those under CRISP_NOISE
 * times the noise not at all, and by what CRISP_MOST would at most.
 */
const int CRISP = 44, CRISP_MOST = 40;
const double CRISP_NOISE = 0.8;
/* Dark dots: the ring around one may differ by DOT_EVEN times the noise, see dotsRow(). */
const double DOT_EVEN = 4.5;
/* From this sensitivity on the dots are looked for twice, and bright ones as well. */
const int DOTS_ISO = 1200;
/*
 * Large colour patches (see smoothPatches): chroma samples per side of a block, filter radius in
 * blocks, passes, and the differences in luma and colour at which two areas stop sharing.
 */
const int PATCH_BLOCK = 4;  /* enlargeRow4() counts on 4 */
const int PATCH_RADIUS = 6;
const int PATCH_PASSES = 2;
const double PATCH_LUMA = 14.0;
const double PATCH_COLOUR = 3.0;
/*
 * In dark areas the brightness and the colours of things are only a few levels apart. Below DARK_FROM differences count more,
 * DARK_FROM / (DARK_SOFT + brightness) times, see darkSlope(): else the grey of a towel runs into the shadow next to it, and an HDR photo
 * makes that bright. GUIDE_SCALE lets the brightness fit into 8 bits after that.
 */
const double DARK_SOFT = 16, DARK_FROM = 72, GUIDE_SCALE = 0.8;
/* In pictures without noise only that share of it, and of the range smoothChroma() is told: small differences are real there. */
const double COLOUR_CLEAN = 0.4;
/*
 * Near the sensor's limit (ISO 3200 and more) noise is stronger than these differences and would be taken for
 * real ones. So they are at least that many times the noise of the blocks, but at most PATCH_WIDEST as large.
 */
const double PATCH_NOISE = 3.0;
const double PATCH_WIDEST = 2.5;
/* Colours are smoothed among samples whose luma differs by up to this many times the luma's noise. */
const double CHROMA_NOISE = 3.0;
/* Luma noise reduction gets stronger by NR_MORE for each level of noise above NR_FROM, at most by NR_MOST. */
const double NR_FROM = 1.8, NR_MORE = 0.2, NR_MOST = 0.8;
/* Night shots: luma noise reduction strength (in units of the measured noise). */
const double NIGHT_NR = 1.5;
/*
 * HDR (see fuse). Light is counted in LIGHT steps; that many are the white of the 0 EV frame.
 *
 * Highlights: up to KNEE (as light, 1 = white) everything looks as the camera would show it. From there on each
 * doubling of the light gets its share of what is left up to white, which is reached at the
 * brightness that all but HDR_BLOWN of the picture stay below (small lamps may be plain white), at most
 * HDR_RANGE times the 0 EV frame's white, DEEP_RANGE times with a much darker picture.
 *
 * 16 bits have to hold all of it: from PACK_FROM on the numbers grow by PACK_OCTAVE for each doubling, see pack().
 */
const int LIGHT = 4096;
const double KNEE = 0.2;
/*
 * Every area gets its own exposure (see AreaExposure), as if somebody had held back the sky and given the ground more light
 * in a darkroom. What counts is how bright an area is altogether, in stops (doublings of the light, 0 = white): above
 * AREA_HIGH differences between areas shrink until the brightest lie at AREA_TOP, below AREA_LOW they shrink to
 * AREA_OPEN. Inside an area the differences stay as they are: clouds keep their shape.
 */
const double AREA_HIGH = -1.6, AREA_TOP = -0.55, AREA_LOW = -3.6;
const int AREA_STEPS = 16, AREA_WHITE = 128;    /* areas are counted in 1/AREA_STEPS stops, white is AREA_WHITE */
const int AREA_PASSES = 5;                      /* how far an area reaches, see areaLight() */
/* Where even the darkest picture has more than this, there is nothing left to show: up to GONE_ALL it fades to white. */
const int GONE_FROM = 234, GONE_ALL = 250;
/*
 * That is for daylight. The light of a lamp on a wall has to fade away softly, and a lamp has to shine: they get the curve. The
 * caller knows which of the two it is by the exposure. By lamp light, too, a window by day is held back: it is WINDOW_LEAST stops
 * brighter than white, all of it counts from WINDOW_MOST on. Lamps on walls have two or three.
 */
const double WINDOW_LEAST = 3.7, WINDOW_MOST = 4.8;
/* The much darker picture is used if at least that much of it counts. */
const double DEEP_NEEDED = 0.35;
/* The much darker picture is chance where it is nearly black itself: it counts from PALE_NONE on, fully from PALE_ALL on. */
const int PALE_NONE = 10, PALE_ALL = 40;
const double AREA_BLOWN = 0.004;                /* that share of the areas may be brighter than AREA_TOP */
const double AREA_EDGE = 14;                    /* two places that differ by about that much are not the same area */
const double HDR_BLOWN = 0.004;
const double HDR_RANGE = 15.0, DEEP_RANGE = 100.0;
const int PACK_FROM = 8 * LIGHT, PACK_OCTAVE = 8000;
/*
 * With a much darker picture there is often nothing between a room and what is outside. So the highlights are cut into
 * steps of 1 / CURVE_STEPS doublings: CURVE_EVEN of the levels is spread evenly over them, the rest by how much
 * of the picture they have. No step gets steeper than the camera's own curve.
 */
const int CURVE_STEPS = 4;
const double CURVE_EVEN = 0.35;
/* Where the brightest colour of the dark picture gets from DEEP_FROM to DEEP_TO, the much darker one takes over. */
const int DEEP_FROM = 205, DEEP_TO = 243;
/*
 * Very bright colours turn pale in the camera, because red, green and blue go through its curve one by one.
 * Here they do so by this share at least, and more and more from this output luma on.
 */
const double HDR_PALE = 0.1;
const double HDR_PALE_FROM = 218.0;
/*
 * Overall brightness: the median of the picture should lie between KEY_LOW and KEY_HIGH (luma). It is moved
 * KEY_SHARE of the way there. If more than KEY_OVER of the picture would be brighter than white, it gets a
 * little darker. All of it within GAIN_MIN to GAIN_MAX (in light).
 */
const double KEY_LOW = 72.0;
const double KEY_HIGH = 124.0;
const double KEY_OVER = 0.08;
const double KEY_SHARE = 0.6;
const double GAIN_MIN = 0.2;
const double GAIN_MAX = 2.0;
/*
 * Learning how two exposures belong together (see fitExposure): above RESP_REF_MAX a colour counts as clipped, up to
 * RESP_REF_TRUST leaving those out doesn't pull the median down, and a level needs that many samples.
 */
const int RESP_REF_MAX = 246;
const double RESP_REF_TRUST = 215;
const uint32_t RESP_MIN_SAMPLES = 64;
/* The normal picture has at most that many times the light of a dark one. */
const double FACTOR_MOST = 130;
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

namespace {

/*
 * Brief: mean luma of each LOW x LOW block of a moved frame, from every other pixel of every other row.
 * Params: f - the frame; sx/sy - its shift; low - receives the blocks (width and height divided by LOW,
 *         rounded up).
 * Returns: nothing.
 */
void movedLuma(const Frame &f, int sx, int sy, Buffer<uint8_t> *low) {
    const int w = f.width, h = f.height, lw = (w + LOW - 1) / LOW, lh = (h + LOW - 1) / LOW;
    low->resize((size_t)lw * lh);
    /* blocks that lie inside the frame with their shift, the others are clamped */
    const int from = std::min(lw, std::max(0, (-sx + LOW - 1) / LOW)), to = std::max(from, std::min(lw, (w - std::max(0, sx)) / LOW));
    parallelFor(lh, [&](int y0, int y1) {
        std::vector<uint16_t> sum(lw);
        for (int by = y0; by < y1; by++) {
            std::fill(sum.begin(), sum.end(), 8);
            for (int j = 0; j < LOW; j += 2) {
                const uint8_t *r = &f.y[(size_t)clampi(by * LOW + j + sy, 0, h - 1) * w];
                for (int bx = from; bx < to; bx++) {
                    const uint8x8_t v = vld1_u8(r + bx * LOW + sx);
                    const uint8x8x2_t z = vuzp_u8(v, v);
                    const uint16x4_t p = vpaddl_u8(z.val[0]);
                    sum[bx] += vget_lane_u16(p, 0) + vget_lane_u16(p, 1);
                }
                for (int bx = 0; bx < lw; bx++) {
                    if (bx == from)
                        bx = to;
                    if (bx >= lw)
                        break;
                    for (int i = 0; i < LOW; i += 2)
                        sum[bx] += r[clampi(bx * LOW + i + sx, 0, w - 1)];
                }
            }
            for (int bx = 0; bx < lw; bx++)
                (*low)[(size_t)by * lw + bx] = (uint8_t)(sum[bx] >> 4);
        }
    }, 32);
}

/*
 * Brief: mark every block that has a marked one next to it as well.
 * Params: map - 1 for marked blocks, changed in place; lw/lh - its size.
 * Returns: nothing.
 */
void widen(Buffer<uint8_t> *map, int lw, int lh) {
    const Buffer<uint8_t> from(*map);
    for (int y = 0; y < lh; y++)
        for (int x = 0; x < lw; x++) {
            uint8_t any = 0;
            for (int j = std::max(0, y - 1); j <= std::min(lh - 1, y + 1); j++)
                for (int i = std::max(0, x - 1); i <= std::min(lw - 1, x + 1); i++)
                    any |= from[(size_t)j * lw + i];
            (*map)[(size_t)y * lw + x] = any;
        }
}

/*
 * Brief: find the areas of a burst frame in which something moved. Single pixels can't tell that from noise, and
 *        deciding for each of them leaves speckled ghosts; the mean of a block can.
 * Params: a/b - block means of the reference and of the frame; lw/lh - their size; still - receives 0 for
 *         blocks with motion and those next to them, 1 for the others.
 * Returns: nothing.
 */
void stillBlocks(const Buffer<uint8_t> &a, const Buffer<uint8_t> &b, int lw, int lh, Buffer<uint8_t> *still) {
    uint32_t hist[256] = {}, sum = 0;
    for (size_t i = 0; i < a.size(); i++)
        hist[abs(a[i] - b[i])]++;
    int middle = 0;
    while (middle < 255 && sum + hist[middle] < a.size() / 2)
        sum += hist[middle++];
    const double usual = middle - 0.5 + (a.size() / 2.0 - sum) / std::max(1u, hist[middle]);
    const int most = (int)lround(std::min(MOVED_MOST, MOVED_NOISE * std::max(0.0, usual) + MOVED_BASE));
    still->resize(a.size());
    for (size_t i = 0; i < a.size(); i++)
        (*still)[i] = abs(a[i] - b[i]) > most;
    widen(still, lw, lh);
    for (uint8_t &v : *still)
        v = !v;
}

}  // namespace

void NightMerger::start(Frame &&ref) {
    mRef = std::move(ref);
    movedLuma(mRef, 0, 0, &mLow);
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
    mLeast.resize(mRef.y.size());
    mMost.resize(mRef.y.size());
    parallelFor(ch, [&](int c0, int c1) {
        for (uint8_t *end : { &mLeast[(size_t)(2 * c0) * w], &mMost[(size_t)(2 * c0) * w] })
            memcpy(end, &mRef.y[(size_t)(2 * c0) * w], (size_t)(2 * (c1 - c0)) * w);
        widen(mRef.y, &mSumY, (size_t)(2 * c0) * w, (size_t)(2 * c1) * w);
        widen(mRef.u, &mSumU, (size_t)c0 * cw, (size_t)c1 * cw);
        widen(mRef.v, &mSumV, (size_t)c0 * cw, (size_t)c1 * cw);
        memset(&mCount[(size_t)c0 * cw], 1, (size_t)(c1 - c0) * cw);
    });
}

namespace {

/*
 * Brief: find out how much further a tile has moved than its whole frame.
 * Params: ref - the reference; f - the frame, of the same size; x/y - the tile's place; sx/sy - the frame's shift,
 *         becomes the tile's.
 * Returns: nothing.
 */
void tileShift(const Frame &ref, const Frame &f, int x, int y, int *sx, int *sy) {
    const int w = ref.width, h = ref.height;
    x = std::min(x, w - TILE);
    y = std::min(y, h - TILE);
    if (x < 0 || y < 0)
        return;
    const uint8_t *a = &ref.y[(size_t)y * w + x];
    auto difference = [&](int u, int v) {
        u += x;
        v += y;
        return u < 0 || v < 0 || u > w - TILE || v > h - TILE ? UINT32_MAX : tileDifference(a, &f.y[(size_t)v * w + u], w);
    };
    const uint32_t before = difference(*sx, *sy);
    if (before == UINT32_MAX)
        return;
    /* first in steps of two pixels, then the pixels around the best */
    int bx = 0, by = 0;
    uint32_t best = before;
    for (int step = 2; step > 0; step--) {
        const int cx = bx, cy = by, reach = step == 2 ? TILE_REACH : 1;
        for (int v = cy - reach; v <= cy + reach; v += step)
            for (int u = cx - reach; u <= cx + reach; u += step) {
                const uint32_t d = u == 0 && v == 0 ? before : difference(*sx + u, *sy + v);
                if (d < best) {
                    best = d;
                    bx = u;
                    by = v;
                }
            }
    }
    /* Even areas and noise fit everywhere a little. */
    if (best < before * TILE_BETTER - TILE * TILE / 2 * 0.1) {
        *sx += bx;
        *sy += by;
    }
}

}  // namespace

void NightMerger::addTile(const Frame &f, const Buffer<uint8_t> &still, int sx, int sy, int c0, int c1, int from, int to,
                          uint8_t *rest) {
    const int w = mRef.width, h = mRef.height, cw = w / 2, ch = h / 2;
    const int csx = sx / 2, csy = sy / 2, lw = (w + LOW - 1) / LOW;
    /* The blocks whose pixels all lie inside the moved frame go through the fast loop. */
    int first = from;
    while (first < to && (2 * first + sx < 0 || first + csx < 0))
        first++;
    int last = to;
    while (last > first && (2 * last - 1 + sx > w - 1 || last - 1 + csx > cw - 1))
        last--;
    for (int cy = c0; cy < c1; cy++) {
        if (cy == c0 || cy % (LOW / 2) == 0)
            for (int x = from; x < to; x++)
                rest[x] = still[(size_t)(cy / (LOW / 2)) * lw + x / (LOW / 2)] ? 255 : 0;
        const size_t row = (size_t)(2 * cy) * w;
        const uint8_t *r0 = &mRef.y[row], *r1 = r0 + w;
        const uint8_t *f0 = &f.y[(size_t)clampi(2 * cy + sy, 0, h - 1) * w];
        const uint8_t *f1 = &f.y[(size_t)clampi(2 * cy + 1 + sy, 0, h - 1) * w];
        const uint8_t *fu = &f.u[(size_t)clampi(cy + csy, 0, ch - 1) * cw];
        const uint8_t *fv = &f.v[(size_t)clampi(cy + csy, 0, ch - 1) * cw];
        uint16_t *s0 = &mSumY[row], *s1 = s0 + w;
        uint16_t *su = &mSumU[(size_t)cy * cw], *sv = &mSumV[(size_t)cy * cw];
        uint8_t *count = &mCount[(size_t)cy * cw];
        const int done = first + addBlocks(r0 + 2 * first, r1 + 2 * first, f0 + 2 * first + sx, f1 + 2 * first + sx,
                                           fu + first + csx, fv + first + csx, last - first, GHOST_BASE, rest + first,
                                           s0 + 2 * first, s1 + 2 * first, su + first, sv + first, count + first);
        keepEnds(f0 + 2 * first + sx, rest + first, done - first, &mLeast[row + 2 * first], &mMost[row + 2 * first]);
        keepEnds(f1 + 2 * first + sx, rest + first, done - first, &mLeast[row + w + 2 * first], &mMost[row + w + 2 * first]);
        for (int cx = from; cx < to; cx++) {
            if (cx == first)
                cx = done;
            if (cx >= to)
                break;
            const int x0 = 2 * cx, xa = clampi(x0 + sx, 0, w - 1), xb = clampi(x0 + 1 + sx, 0, w - 1);
            const int gr = r0[x0] + r0[x0 + 1] + r1[x0] + r1[x0 + 1], gf = f0[xa] + f0[xb] + f1[xa] + f1[xb];
            /*
             * Ghost rejection: skip this block of the frame when it differs from the
             * reference by more than noise would explain (the threshold grows with
             * brightness, like shot noise). Moving things stay as in the first frame.
             */
            if (abs(gf - gr) > 4 * (GHOST_BASE + (gr >> 2) / GHOST_SLOPE) || !rest[cx])
                continue;
            s0[x0] += f0[xa];
            s0[x0 + 1] += f0[xb];
            s1[x0] += f1[xa];
            s1[x0 + 1] += f1[xb];
            const int cxs = clampi(cx + csx, 0, cw - 1);
            su[cx] += fu[cxs];
            sv[cx] += fv[cxs];
            count[cx]++;
        }
    }
}

void NightMerger::add(const Frame &f, int *dx, int *dy) {
    *dx = *dy = 0;
    if (mFrames == 0 || mFrames >= MAX_FRAMES || f.width != mRef.width || f.height != mRef.height)
        return;
    mAligner.shiftOf(f, dx, dy);
    const int w = mRef.width, h = mRef.height, cw = w / 2, ch = h / 2;
    const int lw = (w + LOW - 1) / LOW, lh = (h + LOW - 1) / LOW;
    Buffer<uint8_t> low, still;
    movedLuma(f, *dx, *dy, &low);
    stillBlocks(mLow, low, lw, lh, &still);
    const int across = TILE / 2;  /* blocks of 2x2 pixels per tile */
    parallelFor((ch + across - 1) / across, [&](int t0, int t1) {
        Buffer<uint8_t> rest(cw + 8);
        for (int ty = t0; ty < t1; ty++)
            for (int tx = 0; tx * across < cw; tx++) {
                int sx = *dx, sy = *dy;
                tileShift(mRef, f, tx * TILE, ty * TILE, &sx, &sy);
                const int c0 = ty * across, c1 = std::min(ch, c0 + across);
                const int from = tx * across, to = std::min(cw, from + across);
                addTile(f, still, sx, sy, c0, c1, from, to, rest.data());
            }
    }, 1);
    mFrames++;
}

int NightMerger::average(Frame *out) {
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
            for (size_t r : { p, p + w })
                dropStray(&mSumY[r], &mLeast[r], &mMost[r], &mCount[j], cw, STRAY, &out->y[r]);
            averageBlocks<1>(&mSumU[j], &mCount[j], cw, &out->u[j]);
            averageBlocks<1>(&mSumV[j], &mCount[j], cw, &out->v[j]);
        }
    });
    mSumY = Buffer<uint16_t>();
    mSumU = Buffer<uint16_t>();
    mSumV = Buffer<uint16_t>();
    mCount = Buffer<uint8_t>();
    mLow = Buffer<uint8_t>();
    mLeast = Buffer<uint8_t>();
    mMost = Buffer<uint8_t>();
    mRef = Frame();
    mFrames = 0;
    return used;
}

int NightMerger::finish(Frame *out, double lift, bool faces, int iso) {
    const int used = average(out);

    /* Chroma noise (the red/green blotches of dark areas), then the luma blotches. */
    smoothChroma(out, CHROMA_RADIUS, CHROMA_SIGMA, iso);
    denoiseLuma(out, NIGHT_NR, iso);
    if (lift > 0) {
        /* A light white balance, then open up the shadows. */
        neutralizeCast(out, NIGHT_WB, nullptr, nullptr, faces);
        nightToneMap(out, lift);
        naturalSkin(out);
    }
    return used;
}

namespace {

/*
 * Brief: a soft step.
 * Params: e0/e1 - where it begins and ends; x - position.
 * Returns: 0 up to e0, 1 from e1 on, in between a smooth rise.
 */
double smooth(double e0, double e1, double x) {
    double t = (x - e0) / (e1 - e0);
    t = t < 0 ? 0 : (t > 1 ? 1 : t);
    return t * t * (3 - 2 * t);
}

template <typename T> void downsum(const T *src, int w, int h, Buffer<uint16_t> *dst);  /* see below */
template <typename T> double noiseOf(const T *plane, int w, int h, int white, double calm = CALM);  /* see below */

/*
 * Brief: how noisy a picture is taken to be.
 * Params: iso - the sensitivity it was taken with, 0 if not known; noise - its measured noise in levels.
 * Returns: 0 = clean, 1 = as much noise reduction as there is.
 */
double noisiness(int iso, double noise) {
    const double seen = smooth(NR_CLEAN, NR_NOISY, iso > 0 ? std::min(noise, NOISE_BASE + NOISE_ISO * iso) : noise);
    return iso > 0 ? std::max(seen, smooth(0, 1, log(iso / ISO_CLEAN) / log(ISO_NOISY / ISO_CLEAN))) : seen;
}

/*
 * Brief: how much of the noise reduction a picture gets by its sensitivity.
 * Params: iso - the sensitivity, 0 if not known.
 * Returns: 0 = none, at most NR_TOP.
 */
double noiseShare(int iso) {
    return NR_TOP * (iso > 0 ? smooth(0, 1, log(iso / NR_NONE) / log(NR_ALL / NR_NONE)) : NR_UNKNOWN);
}

/*
 * Brief: how much more a difference counts in a dark place, see DARK_FROM.
 * Params: y - brightness of the place, 0 to 255.
 * Returns: 1 in bright and medium places, up to DARK_FROM / DARK_SOFT in black ones.
 */
inline float darkSlope(float y) {
    return std::max(1.0f, (float)DARK_FROM / ((float)DARK_SOFT + y));
}

/*
 * Brief: brightness on a scale where differences count as darkSlope() says.
 * Params: y - brightness, 0 to 255.
 * Returns: 0 to about 308, the slope is darkSlope().
 */
inline float darkCurve(float y) {
    const float from = (float)(DARK_FROM - DARK_SOFT);
    return (float)DARK_FROM * logf(((float)DARK_SOFT + std::min(y, from)) / (float)DARK_SOFT) + std::max(0.0f, y - from);
}

/*
 * Brief: remove large faint colour patches: means of blocks of chroma samples are smoothed among
 *        blocks of similar brightness and colour, and what that changes is added to the
 *        samples, smoothly enlarged. Real differences in colour are stronger, so they stay.
 * Params: img - the image, changed in place; much - how noisy it is, 0 to 1, see noisiness(); night - at night: over
 *         twice the distance, and differences 1.5 times as large.
 * Returns: nothing.
 */
void smoothPatches(Frame *img, double much, bool night) {
    const int w = img->width, cw = w / 2, ch = img->height / 2;
    const int bw = cw / PATCH_BLOCK, bh = ch / PATCH_BLOCK;
    if (bw < 2 * PATCH_RADIUS || bh < 2 * PATCH_RADIUS)
        return;
    /* Brightness and colours of the blocks: sums of 64 and 16 samples. */
    Buffer<uint16_t> sum[3], half, quarter;
    downsum(img->y.data(), w, 2 * ch, &half);
    downsum(half.data(), cw, ch & ~1, &quarter);
    downsum(quarter.data(), cw / 2, (ch / 2) & ~1, &sum[0]);
    downsum(img->u.data(), cw, ch & ~1, &half);
    downsum(half.data(), cw / 2, (ch / 2) & ~1, &sum[1]);
    downsum(img->v.data(), cw, ch & ~1, &half);
    downsum(half.data(), cw / 2, (ch / 2) & ~1, &sum[2]);
    Buffer<float> now[3], tmp[3];
    for (int c = 0; c < 3; c++) {
        now[c].resize((size_t)bw * bh);
        tmp[c].resize((size_t)bw * bh);
        for (size_t i = 0; i < now[c].size(); i++) {
            const float y = sum[0][i] / 64.0f;
            now[c][i] = c ? (sum[c][i] / 16.0f - 128) * darkSlope(y) : darkCurve(y);
        }
    }
    const int taps = 2 * PATCH_RADIUS + 1;
    float near[taps];
    for (int i = 0; i < taps; i++)
        near[i] = (float)exp(-0.5 * (i - PATCH_RADIUS) * (i - PATCH_RADIUS) / (PATCH_RADIUS / 1.8 * PATCH_RADIUS / 1.8));
    const auto wide = [&](double least, double noise) {
        return std::min(PATCH_WIDEST * least, std::max(least, PATCH_NOISE * noise));
    };
    const double least = COLOUR_CLEAN + (1 - COLOUR_CLEAN) * much, calm = CALM + (CALM_NOISY - CALM) * much;
    const double wl = wide(PATCH_LUMA, noiseOf(sum[0].data(), bw, bh, 64 * 255, calm) / 64);
    const double wc = wide(least * (night ? 1.5 * PATCH_COLOUR : PATCH_COLOUR), std::max(noiseOf(sum[1].data(), bw, bh, 16 * 255, calm), noiseOf(sum[2].data(), bw, bh, 16 * 255, calm)) / 16);
    /* Weight by difference: Tukey's biweight, which is 0 at sqrt(5) times the value where a Gaussian's slope is steepest. */
    const float luma = (float)(1 / (5 * wl * wl)), colour = (float)(1 / (5 * wc * wc));
    for (int pass = 0; pass < 2 * (night ? 2 * PATCH_PASSES : PATCH_PASSES); pass++) {
        /* even passes along the rows, odd ones down the columns */
        const bool down = pass & 1;
        const Buffer<float> *src = down ? tmp : now;
        Buffer<float> *dst = down ? now : tmp;
        parallelFor(bh, [&](int y0, int y1) {
            const int pw = bw + 2 * PATCH_RADIUS;
            Buffer<float> pad(3 * (size_t)pw);
            const float *s[3][taps];
            float *d[3];
            for (int y = y0; y < y1; y++) {
                for (int c = 0; c < 3; c++) {
                    if (!down)
                        padRow(&src[c][(size_t)y * bw], bw, PATCH_RADIUS, pad.data() + c * pw);
                    for (int k = 0; k < taps; k++)
                        s[c][k] = down ? &src[c][(size_t)clampi(y + k - PATCH_RADIUS, 0, bh - 1) * bw] : pad.data() + c * pw + k;
                    d[c] = &dst[c][(size_t)y * bw];
                }
                patchRow(s[0], s[1], s[2], near, taps, luma, colour, bw, d[0], d[1], d[2]);
            }
        }, 16);
    }
    /* The change of each block in 1/64 levels, then enlarged between the blocks' centres. */
    Buffer<int16_t> du((size_t)bw * bh), dv((size_t)bw * bh);
    for (size_t i = 0; i < du.size(); i++) {
        const float back = 64 / darkSlope(sum[0][i] / 64.0f);
        du[i] = (int16_t)lroundf(back * now[1][i] + 64 * 128 - 4 * sum[1][i]);
        dv[i] = (int16_t)lroundf(back * now[2][i] + 64 * 128 - 4 * sum[2][i]);
    }
    parallelFor(ch, [&](int y0, int y1) {
        Buffer<int16_t> line((size_t)bw + 2);
        for (int y = y0; y < y1; y++) {
            const int at = clampi(2 * y + 1 - PATCH_BLOCK, 0, 2 * PATCH_BLOCK * (bh - 1));
            const size_t a = (size_t)(at / (2 * PATCH_BLOCK)) * bw, b = std::min(a + bw, (size_t)(bh - 1) * bw);
            const int part = at % (2 * PATCH_BLOCK);
            for (int c = 0; c < 2; c++) {
                const int16_t *from = (c ? dv : du).data();
                for (int x = 0; x < bw; x++)
                    line[x + 1] = (int16_t)((from[a + x] * (2 * PATCH_BLOCK - part) + from[b + x] * part) / (2 * PATCH_BLOCK));
                line[0] = line[1];
                line[bw + 1] = line[bw];
                enlargeRow4(line.data() + 1, bw, y, cw, &(c ? img->v : img->u)[(size_t)y * cw]);
            }
        }
    }, 32);
}

}  // namespace

void smoothChroma(Frame *img, int radius, double sigma, int iso) {
    /*
     * Cross-bilateral smoothing of U and V at chroma resolution, guided by the
     * luma of each 2x2 block, so colour doesn't bleed across edges. Separable:
     * along the rows into a copy, then down the columns back into the image.
     */
    const int w = img->width, cw = w / 2, ch = img->height / 2;
    if (cw < 8 || ch < 1)
        return;
    const double much = noisiness(iso, noiseOf(img->y.data(), w, 2 * ch, 255));
    /* of the guide, means of 4 samples */
    const double grain = noiseOf(img->y.data(), w, 2 * ch, 255, CALM + (CALM_NOISY - CALM) * much) / 2;
    sigma *= COLOUR_CLEAN + (1 - COLOUR_CLEAN) * much;
    if (CHROMA_NOISE * grain > sigma) {
        radius = std::min(2 * radius, (int)lround(radius * CHROMA_NOISE * grain / sigma));
        sigma = std::min(2 * sigma, CHROMA_NOISE * grain);
    }
    radius = clampi(radius, 1, MAX_RADIUS);
    const int taps = 2 * radius + 1;
    const Range8 range(GUIDE_SCALE * sigma);
    uint8_t curve[256];
    for (int i = 0; i < 256; i++)
        curve[i] = (uint8_t)clampi((int)lround(GUIDE_SCALE * darkCurve((float)i)), 0, 255);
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
            for (size_t x = j; x < j + cw; x++)
                guide[x] = curve[guide[x]];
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
    smoothPatches(img, much, radius > 6);
}

namespace {

}  // namespace

void replaceDead(Frame *img, const std::vector<std::pair<int, int>> &at) {
    /* Pixels around (x, y) up to in away get the mean of those out away, in a plane of w x h. */
    auto fill = [](Buffer<uint8_t> *p, int w, int h, int x, int y, int in, int out) {
        if (x < out || y < out || x >= w - out || y >= h - out)
            return;
        uint8_t *c = &(*p)[(size_t)y * w + x];
        int sum = 0, n = 0;
        for (int k = -out; k <= out; k++)
            for (int q : { k * w - out, k * w + out, k - out * w, k + out * w }) {
                sum += c[q];
                n++;
            }
        for (int b = -in; b <= in; b++)
            for (int a = -in; a <= in; a++)
                c[b * w + a] = (uint8_t)((sum + n / 2) / n);
    };
    for (const auto &q : at) {
        fill(&img->y, img->width, img->height, q.first, q.second, 2, 4);
        fill(&img->u, img->width / 2, img->height / 2, q.first / 2, q.second / 2, 1, 2);
        fill(&img->v, img->width / 2, img->height / 2, q.first / 2, q.second / 2, 1, 2);
    }
}

void naturalSkin(Frame *img) {
    const int w = img->width, cw = w / 2, ch = img->height / 2;
    const int HALF = 64;  /* the table covers -64..63 levels from grey */
    struct Move { int16_t u, v, strength; };  /* 1/256 levels, and 1/16 levels of colour */
    std::vector<Move> moves(4 * HALF * HALF);
    for (int v = -HALF; v < HALF; v++)
        for (int u = -HALF; u < HALF; u++) {
            Move &m = moves[(size_t)(v + HALF) * 2 * HALF + u + HALF];
            const double strength = hypot(u, v), hue = atan2(v, u) * 180 / M_PI;
            m = { 0, 0, (int16_t)lround(16 * strength) };
            if (hue < SKIN_FROM || hue > SKIN_TO || strength < 3)
                continue;
            const bool pink = hue < SKIN_HUE;
            const double sure = smooth(3.0, 8.0, strength) * (pink ? smooth(SKIN_FROM, SKIN_FROM + 28, hue)
                                                                   : 1 - smooth(SKIN_HUE + 8, SKIN_TO, hue));
            const double to = (hue + (SKIN_HUE - hue) * sure * (pink ? SKIN_FROM_PINK : SKIN_FROM_YELLOW)) * M_PI / 180;
            const double more = strength + std::max(0.0, SKIN_COLOUR - strength) * sure * SKIN_PALE;
            m.u = (int16_t)lround(256 * (more * cos(to) - u));
            m.v = (int16_t)lround(256 * (more * sin(to) - v));
        }
    /* By brightness: from where on the colour is too strong for skin (1/16 levels), and how much the dark counts. */
    int most[256], light[256];
    for (int g = 0; g < 256; g++) {
        most[g] = (int)lround(16 * SKIN_STRONG * g);
        light[g] = (int)lround(256 * smooth(45.0, 90.0, g));
    }
    parallelFor(ch, [&](int c0, int c1) {
        Buffer<uint8_t> luma(cw);
        for (int cy = c0; cy < c1; cy++) {
            const uint8_t *r0 = &img->y[(size_t)(2 * cy) * w];
            halveRows(r0, r0 + w, luma.data(), cw);
            uint8_t *pu = &img->u[(size_t)cy * cw], *pv = &img->v[(size_t)cy * cw];
            for (int x = 0; x < cw; x++) {
                const int u = pu[x] - 128 + HALF, v = pv[x] - 128 + HALF;
                if ((unsigned)u >= 2 * HALF || (unsigned)v >= 2 * HALF)
                    continue;
                const Move &m = moves[(size_t)v * 2 * HALF + u];
                if (m.u == 0 && m.v == 0)
                    continue;
                /* fades out over the last fifth before the strongest colour of skin */
                const int g = luma[x], room = most[g] - m.strength;
                if (room <= 0 || light[g] == 0)
                    continue;
                const int part = std::min(256, room * 1280 / most[g]) * light[g] >> 8;
                pu[x] = (uint8_t)clampi(pu[x] + ((m.u * part + 32768) >> 16), 0, 255);
                pv[x] = (uint8_t)clampi(pv[x] + ((m.v * part + 32768) >> 16), 0, 255);
            }
        }
    });
}

void neutralizeCast(Frame *img, double strength, int *castU, int *castV, bool faces) {
    const int w = img->width, cw = w / 2, ch = img->height / 2;
    /*
     * Grey-world estimate: mean chroma of midtone samples (every other one each way). With faces, things with
     * a colour of their own don't count: a face or a red chair close to the camera would turn everything else
     * blue. If hardly anything is grey, all samples have to do. Otherwise they do count, as they show what
     * colour a lamp has.
     */
    int64_t su = 0, sv = 0, sy = 0, n = 0;
    int64_t allU = 0, allV = 0, allY = 0, all = 0;
    std::mutex lock;
    parallelFor(ch / 2, [&](int c0, int c1) {
        Buffer<uint8_t> luma(cw);
        int64_t pu = 0, pv = 0, py = 0, pn = 0, qu = 0, qv = 0, qy = 0, qn = 0;
        for (int cy = 2 * c0; cy < 2 * c1; cy += 2) {
            const uint8_t *r0 = &img->y[(size_t)(2 * cy) * w];
            halveRows(r0, r0 + w, luma.data(), cw);
            const uint8_t *u = &img->u[(size_t)cy * cw], *v = &img->v[(size_t)cy * cw];
            for (int cx = 0; cx < cw; cx += 2) {
                const int g = luma[cx];
                if (g < WB_LUMA_MIN || g > WB_LUMA_MAX)
                    continue;
                const int a = u[cx] - 128, b = v[cx] - 128;
                qu += a;
                qv += b;
                qy += g;
                qn++;
                /* skin and other reds, and strong colours */
                if (faces && ((b > 6 && 2 * b > -a && 16 * b > g) || 25 * (a * a + b * b) > g * g))
                    continue;
                pu += a;
                pv += b;
                py += g;
                pn++;
            }
        }
        std::lock_guard<std::mutex> guard(lock);
        su += pu;
        sv += pv;
        sy += py;
        n += pn;
        allU += qu;
        allV += qv;
        allY += qy;
        all += qn;
    });
    if (n < all / 8) {
        su = allU;
        sv = allV;
        sy = allY;
        n = all;
    }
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

double coolLamps(Frame *img, double strength) {
    const int w = img->width, cw = w / 2, ch = img->height / 2;
    /* The mean colour of the warm midtones (more red than blue), from every other sample each way, and how many there are. */
    int64_t su = 0, sv = 0, sy = 0, warm = 0, all = 0;
    std::mutex lock;
    parallelFor(ch / 2, [&](int c0, int c1) {
        Buffer<uint8_t> luma(cw);
        int64_t pu = 0, pv = 0, py = 0, pn = 0, qn = 0;
        for (int cy = 2 * c0; cy < 2 * c1; cy += 2) {
            const uint8_t *r0 = &img->y[(size_t)(2 * cy) * w];
            halveRows(r0, r0 + w, luma.data(), cw);
            const uint8_t *u = &img->u[(size_t)cy * cw], *v = &img->v[(size_t)cy * cw];
            for (int cx = 0; cx < cw; cx += 2) {
                const int g = luma[cx], a = u[cx] - 128, b = v[cx] - 128;
                if (g < WB_LUMA_MIN || g > WB_LUMA_MAX)
                    continue;
                qn++;
                if (16 * (b - a) <= g)
                    continue;
                pu += a;
                pv += b;
                py += g;
                pn++;
            }
        }
        std::lock_guard<std::mutex> guard(lock);
        su += pu;
        sv += pv;
        sy += py;
        warm += pn;
        all += qn;
    });
    if (all < 1024 || warm == 0)
        return 0;
    strength *= smooth(WARM_LEAST, WARM_ENOUGH, (double)warm / all);
    const double mu = (double)su / warm, mv = (double)sv / warm, my = (double)sy / warm, length = sqrt(mu * mu + mv * mv);
    if (strength <= 0.01 || length < 2)
        return 0;
    /*
     * Per luma: the shift, as a cast scales with brightness, and how far a sample has to be on the way to orange to get all of
     * it (as a factor, 16.16). Neutral and blue samples don't move.
     */
    int32_t shiftU[256], shiftV[256], whole[256];
    for (int g = 0; g < 256; g++) {
        const double f = std::min(g / my, 1.5), top = g > WB_LUMA_MAX ? (255 - g) / (255.0 - WB_LUMA_MAX) : 1;
        shiftU[g] = (int32_t)lround(-256 * strength * mu * f * top);
        shiftV[g] = (int32_t)lround(-256 * strength * mv * f * top);
        whole[g] = (int32_t)std::min(65536.0 * 16, 65536 / (length * std::max(f, 0.02)));
    }
    const int cu = (int)lround(256 * mu / length), cv = (int)lround(256 * mv / length);
    parallelFor(ch, [&](int c0, int c1) {
        Buffer<uint8_t> luma(cw);
        for (int cy = c0; cy < c1; cy++) {
            const uint8_t *r0 = &img->y[(size_t)(2 * cy) * w];
            halveRows(r0, r0 + w, luma.data(), cw);
            uint8_t *u = &img->u[(size_t)cy * cw], *v = &img->v[(size_t)cy * cw];
            for (int cx = 0; cx < cw; cx++) {
                const int g = luma[cx], a = u[cx] - 128, b = v[cx] - 128, own = (a * cu + b * cv) >> 8;
                if (own <= 0)
                    continue;
                const int part = (int)std::min<int64_t>(256, ((int64_t)own * whole[g]) >> 8);
                u[cx] = (uint8_t)clampi(u[cx] + ((shiftU[g] * part + 32768) >> 16), 0, 255);
                v[cx] = (uint8_t)clampi(v[cx] + ((shiftV[g] * part + 32768) >> 16), 0, 255);
            }
        }
    });
    return strength;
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
 * How noisy each brightness of a plane is. Dark parts, brightened by the camera's curve, are often three
 * times as noisy as bright ones; one strength for all would smear the ones or leave the others.
 * To the filters the plane is shown on a scale on which the noise is the same everywhere.
 */
struct NoiseScale {
    static const int BINS = 16;        /* steps of brightness the noise is measured in */
    static const int UNIT = 24;        /* the noise on the even scale; every plane then stays below 16384 */
    double sigma[BINS] = {};           /* measured noise, standard deviation in units of the plane */
    double mean = 0;                   /* of all samples */
    int top = 0;                       /* largest value of the plane */
    std::vector<uint16_t> to, back;    /* plane value -> even scale, and the other way in 1/1 */

    /*
     * Brief: measure a plane. Texture looks like noise, so it's measured where the picture is calm: the plane is cut
     *        into cells of 16 x 16 samples, and for each brightness the calm share of the cells with the smallest
     *        differences between a sample and its 4 neighbours counts. Noise is everywhere, grass isn't.
     * Params: p - samples; w/h - size; white - the value of white (a multiple of 255); calm - which share, CALM to
     *         CALM_NOISY; T - sample type.
     * Returns: false if there is nothing to measure.
     */
    template <typename T> bool measure(const T *p, int w, int h, int white, double calm = CALM) {
        top = white;
        const int CELL = 16, bin = (white + BINS) / BINS, cw = (w - 2) / CELL, ch = (h - 2) / CELL;
        if (cw < 1 || ch < 1)
            return false;
        const int step = std::max(1, (int)sqrt(cw * (double)ch / 6000));  /* a few thousand cells are enough */
        std::vector<float> cells[BINS];
        for (int cy = 0; cy < ch; cy += step) {
            for (int cx = (cy / step) % step; cx < cw; cx += step) {
                int sum = 0, all = 0, n = 0;
                bool clipped = false;
                for (int y = 0; y < CELL && !clipped; y += 2) {
                    const T *r = p + (size_t)(1 + cy * CELL + y) * w + 1 + cx * CELL, *up = r - w, *down = r + w;
                    for (int x = (y >> 1) & 1; x < CELL; x += 2) {
                        const int v = r[x];
                        clipped |= v < white / 60 || v > white - white / 13;
                        sum += abs(4 * v - r[x - 1] - r[x + 1] - up[x] - down[x]);
                        all += v;
                        n++;
                    }
                }
                if (!clipped)
                    cells[std::min(BINS - 1, all / n / bin)].push_back(sum / (float)n);
            }
        }
        double total = 0, weight = 0;
        for (int i = 0; i < BINS; i++) {
            std::vector<float> &c = cells[i];
            sigma[i] = -1;
            if (c.size() < 12)
                continue;
            const size_t k = (size_t)(calm * c.size());
            std::nth_element(c.begin(), c.begin() + k, c.end());
            /* white noise of 1 has a mean difference of 3.57; the calm cells are a little below the mean */
            sigma[i] = c[k] / (3.57 * (CALM_BELOW + (1 - CALM_BELOW) * (calm - CALM) / (0.5 - CALM)));
            total += sigma[i] * c.size();
            weight += c.size();
        }
        if (weight <= 0 || total <= 0)
            return false;
        mean = total / weight;
        int last = -1;
        for (int i = 0; i < BINS; i++) {
            if (sigma[i] < 0)
                continue;
            sigma[i] = std::min(3 * mean, std::max(mean / 3, sigma[i]));
            for (int j = last + 1; j < i; j++)  /* brightnesses that don't occur get what is next to them */
                sigma[j] = last < 0 ? sigma[i] : sigma[last] + (sigma[i] - sigma[last]) * (j - last) / (i - last);
            last = i;
        }
        for (int j = last + 1; j < BINS; j++)
            sigma[j] = last < 0 ? mean : sigma[last];
        /* A brightness that only occurs in textures still stands out from the ones next to it; noise changes slowly. */
        double even[BINS];
        for (int i = 0; i < BINS; i++) {
            const double a = sigma[std::max(0, i - 1)], b = sigma[i], d = sigma[std::min(BINS - 1, i + 1)];
            even[i] = std::max(std::min(a, b), std::min(std::max(a, b), d));  /* median of three */
        }
        std::copy(even, even + BINS, sigma);
        return true;
    }

    /*
     * Brief: the noise at a brightness.
     * Params: v - value of the plane.
     * Returns: the standard deviation, between the measured steps.
     */
    double at(double v) const {
        const double bin = (top + BINS) / BINS, p = std::min(std::max(v / bin - 0.5, 0.0), BINS - 1.0);
        const int i = std::min((int)p, BINS - 2);
        return sigma[i] + (sigma[i + 1] - sigma[i]) * (p - i);
    }

    /*
     * Brief: prepare the tables for even() and restore().
     * Params: none.
     * Returns: the noise on the even scale, for a filter's range.
     */
    double prepare() {
        std::vector<double> sum((size_t)top + 1, 0);
        for (int v = 1; v <= top; v++)
            sum[v] = sum[v - 1] + 1 / at(v - 0.5);
        const double unit = std::min((double)UNIT, 16000 / sum[top]);
        to.resize((size_t)top + 1);
        for (int v = 0; v <= top; v++)
            to[v] = (uint16_t)lround(sum[v] * unit);
        back.resize((size_t)to[top] + 1);
        for (int e = 0, v = 0; e <= to[top]; e++) {
            while (v < top && sum[v + 1] * unit < e)
                v++;
            const double part = v < top ? (e / unit - sum[v]) / (sum[v + 1] - sum[v]) : 0;
            back[e] = (uint16_t)std::min(top, (int)lround(v + std::max(0.0, part)));
        }
        return unit;
    }

    /*
     * Brief: put a plane on the even scale, or take it back.
     * Params: table - to or back; p - the plane, changed in place.
     * Returns: nothing.
     */
    static void apply(const std::vector<uint16_t> &table, Buffer<uint16_t> *p) {
        const int most = (int)table.size() - 1;
        parallelFor((int)(p->size() / 4096 + 1), [&](int a, int b) {
            const size_t end = std::min(p->size(), (size_t)b * 4096);
            for (size_t i = (size_t)a * 4096; i < end; i++)
                (*p)[i] = table[std::min<int>((*p)[i], most)];
        }, 16);
    }
};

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
 *         of 2x2 samples) after and before the filter; white - the value of white in the plane; dst -
 *         receives the plane (may be full).
 * Returns: nothing.
 */
template <typename T>
void addUpsampled(const T *full, int w, int h, const Buffer<uint16_t> &filtered, const Buffer<uint16_t> &orig, int white, T *dst) {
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
            addUpsampledRow(full + (size_t)y * w, &filtered[a], &orig[a], &filtered[b], &orig[b], hw, white, col.data(),
                            dst + (size_t)y * w);
        }
    });
}

/*
 * Brief: how strong the noise of a plane is, see NoiseScale::measure().
 * Params: plane - samples; w/h - size; white - the value of white (a multiple of 255); calm - see there.
 * Returns: the standard deviation in units of the plane, 0 if there is nothing to measure.
 */
template <typename T> double noiseOf(const T *plane, int w, int h, int white, double calm) {
    NoiseScale n;
    return n.measure(plane, w, h, white, calm) ? n.mean : 0;
}

/*
 * Brief: find the textures of a picture, places where most samples differ from their neighbours by more than noise does.
 *        A single edge only touches a few samples of a cell, so what is next to it doesn't count as texture.
 * Params: p - the plane at half resolution; w/h - its size; noise - its noise; most - how much of the noise reduction
 *         places without texture get, 1 = all of it; much - how noisy the picture is, 0 to 1, see noisiness(); map - receives how much each cell of TEXTURE_CELL x TEXTURE_CELL samples
 *         gets, 128 = all, with one more cell around.
 * Returns: nothing.
 */
void textureMap(const Buffer<uint16_t> &p, int w, int h, const NoiseScale &noise, double most, double much, Buffer<uint8_t> *map) {
    const double more = 1 + TEXTURE_MORE * much, keep = TEXTURE_KEEP + (TEXTURE_NOISY - TEXTURE_KEEP) * much;
    const int cw = (w + TEXTURE_CELL - 1) / TEXTURE_CELL, ch = (h + TEXTURE_CELL - 1) / TEXTURE_CELL, mw = cw + 2;
    Buffer<uint8_t> raw((size_t)mw * (ch + 2));
    parallelFor(ch, [&](int c0, int c1) {
        Buffer<uint16_t> limit(cw);
        Buffer<uint8_t> count(cw);
        for (int cy = c0; cy < c1; cy++) {
            /* The last cells may be cut off: they look at the last whole one. */
            const int top = clampi(cy * TEXTURE_CELL, 1, h - 1 - TEXTURE_CELL);
            for (int cx = 0; cx < cw; cx++) {
                const int x = std::min(cx * TEXTURE_CELL + 2, w - 4);
                const uint16_t *a = &p[(size_t)(top + 2) * w + x], *b = a + 3 * (size_t)w;
                limit[cx] = (uint16_t)std::max(1L, lround(more * 4 * sqrt(1.25) * noise.at((a[0] + a[3] + b[0] + b[3]) / 4.0)));
            }
            std::fill(count.begin(), count.end(), 0);
            for (int y = top; y < top + TEXTURE_CELL; y++)
                activeRow(&p[(size_t)y * w], w, limit.data(), cw, count.data());
            uint8_t *d = &raw[(size_t)(cy + 1) * mw];
            for (int cx = 0; cx < cw; cx++) {
                const double f = count[cx] / (double)(TEXTURE_CELL * TEXTURE_CELL);
                d[cx + 1] = (uint8_t)lround(128 * most * (1 - keep * smooth(TEXTURE_FROM, TEXTURE_TO, f)));
            }
            d[0] = d[1];
            d[cw + 1] = d[cw];
        }
    }, 4);
    std::copy_n(&raw[mw], mw, &raw[0]);
    std::copy_n(&raw[(size_t)ch * mw], mw, &raw[(size_t)(ch + 1) * mw]);
    /* Neighbouring cells don't differ suddenly. */
    *map = raw;
    for (int y = 1; y <= ch; y++) {
        for (int x = 1; x <= cw; x++) {
            int sum = 0;
            for (int k = -1; k <= 1; k++) {
                const uint8_t *r = &raw[(size_t)(y + k) * mw + x];
                sum += (k ? 1 : 2) * (r[-1] + 2 * r[0] + r[1]);
            }
            (*map)[(size_t)y * mw + x] = (uint8_t)((sum + 8) / 16);
        }
    }
}

/*
 * Brief: one row of the map of textureMap(), smoothly enlarged.
 * Params: map - the map; w/h - size of the picture at half resolution; cell - samples of the row per cell (TEXTURE_CELL, or twice
 *         that for the full picture); y - the row; n - its length; line - workspace; d - receives n values.
 * Returns: nothing.
 */
void textureRow(const Buffer<uint8_t> &map, int w, int h, int cell, int y, int n, std::vector<int> *line, uint8_t *d) {
    const int cw = (w + TEXTURE_CELL - 1) / TEXTURE_CELL, ch = (h + TEXTURE_CELL - 1) / TEXTURE_CELL, mw = cw + 2;
    const int at = 2 * y + 1 + cell, row = std::min(at / (2 * cell), ch), part = at - 2 * cell * row;
    const uint8_t *a = &map[(size_t)row * mw], *b = a + mw;
    line->resize(mw);
    for (int x = 0; x < mw; x++)
        (*line)[x] = a[x] * (2 * cell - part) + b[x] * part;
    const int all = 4 * cell * cell;
    for (int x = 0, c = 0, q = cell + 1; x < n; x++) {
        const int l = (*line)[c], r = (*line)[std::min(c + 1, mw - 1)];
        d[x] = (uint8_t)((l * (2 * cell - q) + r * q + all / 2) / all);
        if ((q += 2) > 2 * cell) {
            q -= 2 * cell;
            c++;
        }
    }
}

}  // namespace

int jpegIso(const uint8_t *jpeg, size_t size) {
    size_t at = 2;
    while (at + 4 <= size && jpeg[at] == 0xff && jpeg[at + 1] != 0xda) {
        const size_t length = jpeg[at + 2] << 8 | jpeg[at + 3];
        if (length < 2 || at + 2 + length > size)
            return 0;
        const uint8_t *t = jpeg + at + 10;
        if (jpeg[at + 1] == 0xe1 && length > 16 && !memcmp(t - 6, "Exif\0", 6)) {
            const size_t n = length - 8;  /* bytes from t on */
            const bool big = t[0] == 'M';
            const auto two = [&](size_t p) -> size_t { return p + 2 > n ? 0 : big ? t[p] << 8 | t[p + 1] : t[p + 1] << 8 | t[p]; };
            const auto four = [&](size_t p) -> size_t { return big ? two(p) << 16 | two(p + 2) : two(p + 2) << 16 | two(p); };
            /* the first directory names the one with the exposure, that one has the value */
            size_t dir = four(4);
            for (const size_t tag : { 0x8769, 0x8827 }) {
                size_t found = 0;
                for (size_t k = 0, all = dir < n ? two(dir) : 0; k < all && dir + 14 + 12 * k <= n; k++)
                    if (two(dir + 2 + 12 * k) == tag)
                        found = tag == 0x8827 ? two(dir + 10 + 12 * k) : four(dir + 10 + 12 * k);
                if (!found || tag == 0x8827)
                    return (int)found;
                dir = found;
            }
        }
        at += 2 + length;
    }
    return 0;
}

/*
 * Brief: bring back a part of a plane as it was.
 * Params: before - the plane as it was, empty: nothing happens; part - how much of it, 0 to 1; bright - the same for bright
 *         samples, see BRIGHT_FROM; now - the plane, changed in place.
 * Returns: nothing.
 */
static void mixIn(const Buffer<uint8_t> &before, double part, double bright, Buffer<uint8_t> *now) {
    if (before.size() != now->size())
        return;
    /* In 1/128, along a straight line from BRIGHT_FROM to BRIGHT_ALL: that way 16 samples go at once. */
    const int least = (int)lround(128 * part), more = (int)lround(128 * (bright - part) * 64 / (BRIGHT_ALL - BRIGHT_FROM));
    const size_t size = now->size() & ~(size_t)15;      /* the last few don't matter */
    parallelFor((int)(size / 4096 + 1), [&](int a, int b) {
        const size_t end = std::min(size, (size_t)b * 4096);
        const uint8x16_t from = vdupq_n_u8(BRIGHT_FROM), range = vdupq_n_u8(BRIGHT_ALL - BRIGHT_FROM);
        const int16x8_t base = vdupq_n_s16((int16_t)least), slope = vdupq_n_s16((int16_t)more);
        for (size_t i = (size_t)a * 4096; i < end; i += 16) {
            const uint8x16_t v = vld1q_u8(&(*now)[i]), was = vld1q_u8(&before[i]), over = vminq_u8(vqsubq_u8(v, from), range);
            auto half = [&](uint8x8_t v, uint8x8_t was, uint8x8_t over) {
                const int16x8_t much = vaddq_s16(base, vshrq_n_s16(vmulq_s16(vreinterpretq_s16_u16(vmovl_u8(over)), slope), 6));
                const int16x8_t change = vmulq_s16(vreinterpretq_s16_u16(vsubl_u8(was, v)), much);
                return vqmovun_s16(vaddq_s16(vreinterpretq_s16_u16(vmovl_u8(v)), vrshrq_n_s16(change, 7)));
            };
            vst1q_u8(&(*now)[i], vcombine_u8(half(vget_low_u8(v), vget_low_u8(was), vget_low_u8(over)), half(vget_high_u8(v), vget_high_u8(was), vget_high_u8(over))));
        }
    }, 64);
}

void denoiseLuma(Frame *img, double strength, int iso) {
    /*
     * Multi-scale luma noise reduction. The noise left after the ISP and the
     * frame averaging is mostly blotches a few pixels wide, which a filter at
     * full resolution can't tell from detail. So the luma is halved twice
     * (2x2 sums, no rounding), each level is smoothed with an edge-preserving
     * bilateral filter whose range is strength x that level's measured noise
     * at that brightness, and only the changes are added back, upsampled:
     * blotches flatten while edges and texture stronger than the noise stay as
     * they were. In the end the grain of single pixels is softened.
     *
     * Faint texture (earth, distant trees, grass on a dull day) isn't stronger than the noise, and a filter leaves
     * a watercolour of it. Nobody sees noise between leaves, but everybody sees when they are gone: where
     * textureMap() finds texture, the picture stays nearly as it was.
     */
    const double all = noiseShare(iso), bright = noiseShare(BRIGHT_ISO * iso);
    if (strength <= 0 || bright < 0.02 || img->width < 64 || img->height < 64)
        return;
    Buffer<uint8_t> untouched;  /* but without the dots */
    /* Rows past the last multiple of 4 (e.g. 2322-line pictures) are left as they are. */
    const int w = img->width, h = img->height & ~3;
    const int lw1 = w / 2, h1 = h / 2, lw2 = lw1 / 2, h2 = h1 / 2;
    Buffer<uint8_t> out((size_t)w * h);
    NoiseScale noise;  /* of the grain; what comes before the grain filter hardly changes that */
    if (!noise.measure(img->y.data(), w, h, 255))
        return;
    const double much = noisiness(iso, noise.mean), calm = CALM + (CALM_NOISY - CALM) * much;
    if (much > 0)
        noise.measure(img->y.data(), w, h, 255, calm);
    strength += std::min(NR_MOST, NR_MORE * std::max(0.0, noise.mean - NR_FROM));
    {
        /* First the dark dots, before anything spreads them. */
        uint8_t even[64];
        for (int i = 0; i < 64; i++)
            even[i] = (uint8_t)clampi((int)lround(DOT_EVEN * std::max(1.0, strength / 1.5) * noise.at(4 * i + 2)), 2, 24);
        /* At night there are so many that they hide each other, and bright ones, too: those are dark in the negative. */
        const int rounds = strength > 2 || iso >= DOTS_ISO ? 4 : 1;
        auto negative = [&] {
            std::reverse(even, even + 64);
            parallelFor((int)(img->y.size() / 4096 + 1), [&](int a, int b) {
                const size_t end = std::min(img->y.size(), (size_t)b * 4096);
                uint8_t *p = img->y.data();
                for (size_t i = (size_t)a * 4096; i < end; i++)
                    p[i] = 255 - p[i];
            }, 64);
        };
        for (int round = 0; round < rounds; round++) {
        parallelFor(h, [&](int y0, int y1) {
            Buffer<uint8_t> pad(7 * (size_t)(w + 6));
            uint8_t *r[7];
            const uint8_t *s[7];
            auto load = [&](int k, int y) { padRow(&img->y[(size_t)clampi(y, 0, h - 1) * w], w, 3, r[k]); };
            for (int k = 0; k < 7; k++) {
                r[k] = pad.data() + k * (size_t)(w + 6);
                if (k < 6)
                    load(k, y0 - 3 + k);
            }
            for (int y = y0; y < y1; y++) {
                load(6, y + 3);
                for (int k = 0; k < 7; k++)
                    s[k] = r[k] + 3;
                dotsRow(s, even, w, &out[(size_t)y * w]);
                std::rotate(r, r + 1, r + 7);
            }
        });
        if (h < img->height) {
            out.resize(img->y.size());
            memcpy(&out[(size_t)w * h], &img->y[(size_t)w * h], (size_t)(img->height - h) * w);
        }
        img->y.swap(out);
        if (rounds > 1)
            negative();     /* an even number of times */
        }
        untouched = img->y;
    }
    Buffer<uint16_t> l1, l2, l3, f1, f2, f3, m1, m2;
    downsum(img->y.data(), w, h, &l1);      /* level 1: half resolution, values x4 */
    downsum(l1.data(), lw1, h1, &l2);       /* level 2: quarter resolution, values x16 */
    const int lw3 = lw2 / 2, h3 = h2 / 2;
    const bool deep = lw2 % 2 == 0 && h2 % 2 == 0 && lw3 >= 64 && h3 >= 64;
    if (deep)
        downsum(l2.data(), lw2, h2, &l3);   /* level 3: an eighth, values x64 */
    auto smoothed = [&](const Buffer<uint16_t> &plane, int pw, int ph, int white, Buffer<uint16_t> *out) {
        NoiseScale noise;
        if (!noise.measure(plane.data(), pw, ph, white, calm))
            return false;
        /* Dark areas get brighter afterwards, and their noise with them. */
        for (int i = 0; i < NoiseScale::BINS; i++) {
            const double dark = 1 - (i + 0.5) / NoiseScale::BINS;
            noise.sigma[i] *= 1 + NR_DARK * dark * dark;
        }
        const double sigma = noise.prepare();
        Buffer<uint16_t> even(plane);
        NoiseScale::apply(noise.to, &even);
        bilateralPlane(even, pw, ph, strength * sigma, out);
        NoiseScale::apply(noise.back, out);
        return true;
    };
    /* Push each level's changes into the next finer one, then smooth that one. */
    if (deep && smoothed(l3, lw3, h3, 64 * 255, &f3)) {
        m2.resize(l2.size());
        addUpsampled(l2.data(), lw2, h2, f3, l3, 16 * 255, m2.data());
    }
    const bool three = !m2.empty();
    const bool two = smoothed(three ? m2 : l2, lw2, h2, 16 * 255, &f2) || three;
    if (two) {
        m1.resize(l1.size());
        addUpsampled(l1.data(), lw1, h1, f2.empty() ? m2 : f2, l2, 4 * 255, m1.data());
    }
    const bool one = smoothed(two ? m1 : l1, lw1, h1, 4 * 255, &f1);
    Buffer<uint8_t> map;
    NoiseScale half;
    if (half.measure(l1.data(), lw1, h1, 4 * 255, calm))
        textureMap(l1, lw1, h1, half, NR_LEAST + (NR_FULL - NR_LEAST) * much, much, &map);
    if (one || two) {
        /*
         * Now that the noise is gone, small things can stand out a little more from what is around them: the
         * difference to the smoothed picture grows, except for what is too small to be sure of.
         */
        Buffer<uint16_t> &clean = one ? f1 : m1;
        Buffer<uint16_t> soft;
        if (!map.empty()) {
            parallelFor(h1, [&](int y0, int y1) {
                Buffer<uint8_t> keep(lw1);
                std::vector<int> line;
                for (int y = y0; y < y1; y++) {
                    if (y == y0 || !(y & 1))
                        textureRow(map, lw1, h1, TEXTURE_CELL, y, lw1, &line, keep.data());
                    blendRow(&l1[(size_t)y * lw1], &clean[(size_t)y * lw1], keep.data(), lw1, &clean[(size_t)y * lw1]);
                }
            });
        }
        const int least = std::max(2, (int)lround(CRISP_NOISE * half.mean));
        bilateralPlane(clean, lw1, h1, 4000, &soft);
        parallelFor(h1, [&](int y0, int y1) {
            for (int y = y0; y < y1; y++)
                crispRow(&clean[(size_t)y * lw1], &soft[(size_t)y * lw1], lw1, least, least + CRISP_MOST, CRISP, &clean[(size_t)y * lw1]);
        });
        addUpsampled(img->y.data(), w, h, clean, l1, 255, img->y.data());
    }

    /* What is left is the grain of single pixels: soften it. */
    GrainLimit limit;
    for (int i = 0; i < 64; i++)
        limit.set(i, clampi((int)lround(GRAIN_RANGE * noise.at(4 * i + 2)), 1, 48));
    const int16_t share = (int16_t)(32767 * std::min(1.0, GRAIN_SHARE * strength / 1.5) * std::max(much, smooth(GRAIN_NONE, GRAIN_FULL, noise.mean)));
    if (share < 300 || all < 0.1) {     /* in daylight only the sky was smoothed a little, that is enough */
        mixIn(untouched, 1 - all, 1 - bright, &img->y);
        return;
    }
    parallelFor(h, [&](int y0, int y1) {
        Buffer<uint8_t> pad(3 * (size_t)(w + 2));
        uint8_t *r[3] = { pad.data(), pad.data() + w + 2, pad.data() + 2 * (w + 2) };
        Buffer<uint8_t> keep(w);
        std::vector<int> line;
        padRow(&img->y[(size_t)std::max(y0 - 1, 0) * w], w, 1, r[0]);
        padRow(&img->y[(size_t)y0 * w], w, 1, r[1]);
        for (int y = y0; y < y1; y++) {
            padRow(&img->y[(size_t)std::min(y + 1, h - 1) * w], w, 1, r[2]);
            grainRow(r[0] + 1, r[1] + 1, r[2] + 1, limit, share, w, &out[(size_t)y * w]);
            if (!map.empty()) {
                if (y == y0 || !(y & 3))
                    textureRow(map, lw1, h1, 2 * TEXTURE_CELL, y, w, &line, keep.data());
                blendRow(r[1] + 1, &out[(size_t)y * w], keep.data(), w, &out[(size_t)y * w]);
            }
            std::rotate(r, r + 1, r + 3);
        }
    });
    if (h < img->height)
        memcpy(&out[(size_t)w * h], &img->y[(size_t)w * h], (size_t)(img->height - h) * w);
    img->y.swap(out);
    mixIn(untouched, 1 - all, 1 - bright, &img->y);
}

namespace {

/*
 * Brief: brightness of each LOW x LOW block of a picture, the mean of 16 of its pixels.
 * Params: y - luma plane; w/h - its size; guide - receives the blocks.
 * Returns: nothing.
 */
void blockLuma(const uint8_t *y, int w, int h, Buffer<uint8_t> *guide) {
    const int lw = (w + LOW - 1) / LOW, lh = (h + LOW - 1) / LOW;
    guide->resize((size_t)lw * lh);
    parallelFor(lh, [&](int b0, int b1) {
        for (int by = b0; by < b1; by++) {
            const uint8_t *row[4];
            for (int k = 0; k < 4; k++)
                row[k] = y + (size_t)std::min(by * LOW + 2 * k + 1, h - 1) * w;
            uint8_t *d = &(*guide)[(size_t)by * lw];
            for (int bx = blockRow(row, w / LOW, d); bx < lw; bx++) {
                int sum = 0;
                for (int k = 0; k < 16; k++)
                    sum += row[k >> 2][std::min(bx * LOW + 2 * (k & 3) + 1, w - 1)];
                d[bx] = (uint8_t)(sum / 16);
            }
        }
    });
}

}  // namespace

void nightToneMap(Frame *img, double lift) {
    const int w = img->width, h = img->height;
    const int cw = w / 2, ch = h / 2;
    const int lw = (w + LOW - 1) / LOW, lh = (h + LOW - 1) / LOW;
    const size_t ln = (size_t)lw * lh;
    if (lw < 8 || cw < 8)
        return;

    Buffer<uint8_t> guide;
    blockLuma(img->y.data(), w, h, &guide);

    /*
     * Surroundings of each block: its luma smoothed edge-aware (cross-bilateral,
     * separable, ranges from the unsmoothed block luma so dark objects don't
     * borrow the brightness of the wall behind them, which would leave them dark
     * with a lit rim). Several passes widen the area.
     */
    const int r = 7, taps = 2 * r + 1;
    const NearTable near(r / 2.0, RANGE_SIGMA, r);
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
                bilateralNear(g, s, near, r, lw, &dst[(size_t)y * lw]);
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
    const int clarity = (int)lround(256 * NIGHT_CLARITY);
    uint8_t range[64];  /* how much a block counts by its luma (0..255) */
    for (int d = 0; d < 64; d++)
        range[d] = (uint8_t)lround(255 * rangeWeight(d, RANGE_SIGMA));
    parallelFor(ch, [&](int c0, int c1) {
        /* The four nearest blocks' luma and surroundings, for every chroma sample of a row. */
        Buffer<uint8_t> nodes(8 * (size_t)cw), luma(cw);
        uint8_t *node[8];
        for (int k = 0; k < 8; k++)
            node[k] = nodes.data() + (size_t)k * cw;
        int have = -1;  /* the block rows node[] was filled for */
        for (int cy = c0; cy < c1; cy++) {
            const int by0 = Distance::before(cy, lh), by1 = Distance::after(cy, lh);
            if (by0 + by1 != have) {
                have = by0 + by1;
                const uint8_t *from[4] = { &guide[(size_t)by0 * lw], &guide[(size_t)by1 * lw],
                                           &base[(size_t)by0 * lw], &base[(size_t)by1 * lw] };
                for (int k = 0; k < 4; k++)
                    spreadRow(from[k], lw, node[2 * k], node[2 * k + 1], cw);
            }
            uint8_t *y0 = &img->y[(size_t)(2 * cy) * w];
            halveRows(y0, y0 + w, luma.data(), cw);
            brightenRow(luma.data(), node, Distance(cy), range, gain, clarity, cw, y0, y0 + w,
                        &img->u[(size_t)cy * cw], &img->v[(size_t)cy * cw]);
        }
    });
}

namespace {

/*
 * The camera's tone curve: what it makes of light in 64 equal steps up to white. It is in the tuning files of all
 * sensors of the Note 3 (vendor/samsung/hlte-common, libchromatix_*.so, 64 bytes each from 0x1a08 on), for
 * photos nearly the same in all of them. Undoing it gives real light: there, two exposures only differ by a factor.
 */
const uint8_t CAMERA_CURVE[65] = {
    0, 14, 30, 48, 66, 79, 91, 102, 114, 123, 131, 139, 146, 152, 159, 164, 169, 172, 177, 180, 185, 188, 192, 194, 197, 200,
    203, 205, 207, 210, 212, 214, 216, 218, 221, 224, 225, 227, 229, 230, 231, 232, 233, 234, 235, 236, 237, 237, 238, 239,
    240, 241, 242, 243, 244, 245, 246, 246, 247, 248, 249, 251, 252, 254, 255
};

/*
 * Brief: what the camera's curve makes of light.
 * Params: light - 1 is white.
 * Returns: the value, 0 to 255.
 */
double toValue(double light) {
    const double p = std::min(std::max(light, 0.0), 1.0) * 64;
    const int i = std::min((int)p, 63);
    return CAMERA_CURVE[i] + (CAMERA_CURVE[i + 1] - CAMERA_CURVE[i]) * (p - i);
}

/*
 * Brief: the light that the camera's curve turns into a value.
 * Params: value - 0 to 255.
 * Returns: the light, 1 is white.
 */
double toLight(double value) {
    if (value >= 255)
        return 1;
    int i = 0;
    while (i < 63 && CAMERA_CURVE[i + 1] <= value)
        i++;
    const int step = CAMERA_CURVE[i + 1] - CAMERA_CURVE[i];
    return (i + (step > 0 ? (value - CAMERA_CURVE[i]) / step : 0)) / 64;
}

/*
 * Brief: light as a 16-bit number, see PACK_FROM.
 * Params: light - 1 is the 0 EV frame's white.
 * Returns: the number, light * LIGHT up to PACK_FROM.
 */
inline uint16_t pack(double light) {
    const double e = std::max(0.0, light * LIGHT);
    return (uint16_t)std::min(65535.0, (e <= PACK_FROM ? e : PACK_FROM + PACK_OCTAVE * log2(e / PACK_FROM)) + 0.5);
}

/*
 * Brief: the way back.
 * Params: e - a number from pack().
 * Returns: the light.
 */
inline double unpack(double e) {
    return e <= PACK_FROM ? e / LIGHT : (double)PACK_FROM / LIGHT * exp2((e - PACK_FROM) / PACK_OCTAVE);
}

/* The way from light to the finished picture, for one picture. */
class Look {
  public:
    /*
     * Brief: set up the curve.
     * Params: gain - how much brighter the whole picture gets, as a factor for light; brightest - the
     *         light of the picture's bright end, before that; punch - 1 to go on from the knee as steeply
     *         as the camera's curve, which makes everything bright nearly white; less keeps it darker; range - the
     *         most that brightest may be, after the gain; crowd - if not null, tells the share of the picture that is darker
     *         than some light before the gain: the curve then follows the content, see CURVE_STEPS.
     */
    Look(double gain, double brightest, double punch, double range = HDR_RANGE, const std::function<double(double)> &crowd = nullptr)
        : mGain(gain), mReach(std::min(range, gain * brightest)), mBase(toValue(KNEE)) {
        /* Continue with the slope the camera's curve has at the knee, in levels per doubling of the light. */
        const double slope = (toValue(KNEE * 1.3) - toValue(KNEE / 1.3)) / (2 * log2(1.3));
        mStops = log2(std::max(mReach, 1.0) / KNEE);
        mBend = punch * std::max(0.0, slope * mStops / (255 - mBase) - 1);
        if (!crowd || mReach < 1.03)
            return;
        const int steps = std::max(1, (int)ceil(mStops * CURVE_STEPS));
        const double most = slope * mStops / steps / (255 - mBase);  /* share of the levels a step may have */
        std::vector<double> part(steps);
        double all = 0;
        for (int i = 0; i < steps; i++) {
            part[i] = crowd(KNEE / gain * exp2((i + 1) * mStops / steps)) - crowd(KNEE / gain * exp2(i * mStops / steps));
            part[i] = sqrt(std::max(0.0, part[i]));  /* a white wall must not get everything */
            all += part[i];
        }
        for (double &p : part)
            p = CURVE_EVEN / steps + (1 - CURVE_EVEN) * (all > 0 ? p / all : 1.0 / steps);
        /* What is over the limit goes to the others. */
        for (int round = 0; round < 8; round++) {
            double over = 0, room = 0;
            for (double p : part) {
                over += std::max(0.0, p - most);
                room += p < most ? p : 0;
            }
            if (over < 1e-4 || room <= 0)
                break;
            for (double &p : part)
                p = p >= most ? most : p * (1 + over / room);
        }
        mCurve.push_back(0);
        for (double p : part)
            mCurve.push_back(mCurve.back() + p);
        /* Without jumps from step to step. */
        for (int round = 0; round < 2; round++) {
            const std::vector<double> c(mCurve);
            for (int i = 1; i < steps; i++)
                mCurve[i] = (c[i - 1] + 2 * c[i] + c[i + 1]) / 4;
        }
    }

    /*
     * Brief: the finished value for some light.
     * Params: light - before the gain, 1 is the 0 EV frame's white.
     * Returns: 0 to 255.
     */
    double value(double light) const {
        light *= mGain;
        if (light <= KNEE || mReach < 1.03)
            return toValue(light);
        const double t = std::min(1.0, log2(light / KNEE) / mStops);
        if (!mCurve.empty()) {
            const double p = t * (mCurve.size() - 1);
            const int i = std::min((int)p, (int)mCurve.size() - 2);
            return mBase + (255 - mBase) * std::min(1.0, mCurve[i] + (mCurve[i + 1] - mCurve[i]) * (p - i));
        }
        return mBase + (255 - mBase) * (1 + mBend) * t / (1 + mBend * t);
    }

  private:
    double mGain, mReach, mBase, mStops, mBend;
    std::vector<double> mCurve;     /* share of the levels reached after each step, or empty */
};

/*
 * Brief: how much brighter a picture should be. The camera sets the exposure without knowing what is in the
 *        picture. If much of it is black, all else comes out far too bright, and too dark next to a
 *        lamp. So the whole picture is moved towards a usual brightness, but only part of the way.
 * Params: middle - the median of the light; crowd - the light that all but KEY_OVER of the picture stay below.
 * Returns: the factor for light.
 */
double keyGain(double middle, double crowd) {
    const double value = toValue(middle);
    double gain = 1;
    if (value > KEY_HIGH)
        gain = toLight(value + (KEY_HIGH - value) * KEY_SHARE) / middle;
    else if (value < KEY_LOW)
        gain = toLight(value + (KEY_LOW - value) * KEY_SHARE) / std::max(middle, 0.002);
    if (crowd * gain > 1)
        gain *= std::max(0.75, pow(crowd * gain, -0.35));
    return std::min(GAIN_MAX, std::max(GAIN_MIN, gain));
}

/*
 * Brief: how the light of one exposure becomes that of the reference: reference = factor * light + offset. The
 *        offset is there because the camera takes a little too much off its darkest pictures. For each level
 *        of the frame, the median of the reference at the same places is taken, where neither is clipped,
 *        and a line is put through them. Red, green and blue each go through the camera's curve, so
 *        each of them is a sample.
 * Params: f - the frame; fdx/fdy - its shift (from align); ref - the reference, not shifted; expo - the
 *         factor if nothing can be measured; light - receives the reference's light for the frame's 256
 *         values, see pack(); base/baseOffset - if the reference isn't the picture whose light counts: its own factor and offset;
 *         shift - if not null, receives the offset.
 * Returns: the factor.
 */
double fitExposure(const Frame &f, int fdx, int fdy, const Frame &ref, double expo, uint16_t *light, double base = 1, double baseOffset = 0,
                   double *shift = nullptr) {
    const int w = ref.width, h = ref.height, cw = w / 2, ch = h / 2;
    std::vector<uint32_t> hist(256 * 256, 0);
    for (int y = 16; y < h - 16; y += 6)
        for (int x = 16; x < w - 16; x += 6) {
            const int fy = clampi(y + fdy, 0, h - 1), fx = clampi(x + fdx, 0, w - 1);
            const size_t rc = (size_t)(y / 2) * cw + x / 2;
            const size_t fc = (size_t)std::min(fy / 2, ch - 1) * cw + std::min(fx / 2, cw - 1);
            const Rgb r = toRgb(ref.y[(size_t)y * w + x], ref.u[rc], ref.v[rc]);
            const Rgb u = toRgb(f.y[(size_t)fy * w + fx], f.u[fc], f.v[fc]);
            /* where one colour is clipped, the others are wrong, too */
            if (std::max(std::max(r.r, r.g), r.b) > RESP_REF_MAX || std::max(std::max(u.r, u.g), u.b) >= 250)
                continue;
            hist[(size_t)u.r * 256 + r.r]++;
            hist[(size_t)u.g * 256 + r.g]++;
            hist[(size_t)u.b * 256 + r.b]++;
        }
    /* A line through the medians, the bright ones count more: they lead to what the reference can't show. */
    double n = 0, sx = 0, sy = 0, sxx = 0, sxy = 0;
    int levels = 0;
    for (int u = 6; u < 250; u++) {
        const uint32_t *row = &hist[(size_t)u * 256];
        uint32_t all = 0, acc = 0;
        for (int r = 0; r < 256; r++)
            all += row[r];
        if (all < RESP_MIN_SAMPLES)
            continue;
        int r = 0;
        while (r < 255 && acc + row[r] < all / 2)
            acc += row[r++];
        const double med = r - 0.5 + (all / 2.0 - acc) / std::max(1u, row[r]);  /* inside the level */
        if (med > RESP_REF_TRUST || med < 12)
            continue;
        const double x = toLight(u), y = toLight(med), k = sqrt((double)all) * (y + 0.02);
        n += k;
        sx += k * x;
        sy += k * y;
        sxx += k * x * x;
        sxy += k * x * y;
        levels++;
    }
    double factor = expo, offset = 0;
    const double spread = n * sxx - sx * sx;
    if (levels >= 12 && spread > 0) {
        factor = (n * sxy - sx * sy) / spread;
        offset = (sy - factor * sx) / n;
        if (offset < -0.03 || offset > 0.1) {
            offset = std::min(0.1, std::max(-0.03, offset));
            factor = (sxy - offset * sx) / sxx;
        }
        /* A dark picture may be anything from Samsung's to one for a window by day, see FACTOR_MOST. */
        if (expo > 1 ? factor < 1.2 || factor > FACTOR_MOST : factor < expo / 4 || factor > expo * 4) {
            factor = expo;
            offset = 0;
        }
    }
    for (int v = 0; v < 256; v++)
        light[v] = pack(base * (factor * toLight(v) + offset) + baseOffset);
    light[0] = 0;
    if (shift)
        *shift = offset;
    return factor;
}

}  // namespace

void evenLight(Frame *img) {
    /*
     * Light to a value: the curve of television (BT.709). It is as dark as the camera's in the deepest shadows, where there is only noise.
     * EVEN_MORE keeps the middle tones about as bright as the camera's curve does; without its steepness colours are paler, EVEN_COLOUR / 256 of them make
     * up for that. Below EVEN_DARK the curve is nearly a line, which makes colours stronger than elsewhere, and the camera's blacks are a
     * little blue: there they fade, down to nothing at EVEN_BLACK.
     */
    const double EVEN_MORE = 0.3;
    const int EVEN_COLOUR = 307;
    const double EVEN_BLACK = 2, EVEN_DARK = 56;
    int colour[256];
    for (int i = 0; i < 256; i++)
        colour[i] = (int)lround(EVEN_COLOUR * smooth(EVEN_BLACK, EVEN_DARK, i));
    uint8_t even[256];
    for (int i = 0; i < 256; i++) {
        const double light = toLight(i), x = light * (1 + EVEN_MORE) / (1 + EVEN_MORE * light);
        even[i] = (uint8_t)clampi((int)lround(255 * (x < 0.018 ? 4.5 * x : 1.099 * pow(x, 0.45) - 0.099)), 0, 255);
    }
    const int w = img->width, cw = w / 2, ch = img->height / 2;
    parallelFor(ch, [&](int c0, int c1) {
        for (int cy = c0; cy < c1; cy++) {
            uint8_t *row[2] = { &img->y[(size_t)(2 * cy) * w], &img->y[(size_t)(2 * cy + 1) * w] };
            uint8_t *pu = &img->u[(size_t)cy * cw], *pv = &img->v[(size_t)cy * cw];
            for (int x = 0; x < cw; x++) {
                /* JPEG colours in 1/65536: red, green and blue are the brightness plus these */
                const int u = pu[x] - 128, v = pv[x] - 128;
                const int dr = (91881 * v + 32768) >> 16, dg = (-22554 * u - 46802 * v + 32768) >> 16, db = (116130 * u + 32768) >> 16;
                int red = 0, green = 0, blue = 0;
                for (uint8_t *line : row)
                    for (int i = 2 * x; i < 2 * x + 2; i++) {
                        const int y = line[i], r = even[clampi(y + dr, 0, 255)], g = even[clampi(y + dg, 0, 255)], b = even[clampi(y + db, 0, 255)];
                        line[i] = (uint8_t)((19595 * r + 38470 * g + 7471 * b + 32768) >> 16);
                        red += r;
                        green += g;
                        blue += b;
                    }
                const int nu = (-11059 * red - 21709 * green + 32768 * blue + (1 << 12)) >> 13, nv = (32768 * red - 27439 * green - 5329 * blue + (1 << 12)) >> 13;
                const int much = colour[clampi((19595 * red + 38470 * green + 7471 * blue) >> 18, 0, 255)];
                pu[x] = (uint8_t)clampi(128 + ((nu * much + (1 << 12)) >> 13), 0, 255);
                pv[x] = (uint8_t)clampi(128 + ((nv * much + (1 << 12)) >> 13), 0, 255);
            }
        }
    });
}

double balance(Frame *img, double exposure) {
    const int w = img->width, h = img->height, cw = w / 2;
    uint32_t hist[256] = {}, samples = 0;
    for (int y = 4; y < h; y += 8)
        for (int x = 4; x < w; x += 8, samples++)
            hist[img->y[(size_t)y * w + x]]++;
    auto below = [&](double share) {
        uint32_t sum = 0;
        int i = 0;
        while (i < 255 && sum + hist[i] < share * samples)
            sum += hist[i++];
        return toLight(i);
    };
    const double gain = exposure * keyGain(below(0.5), below(1 - KEY_OVER));
    if (fabs(gain - 1) < 0.03)
        return 1;
    const Look look(gain, below(1 - HDR_BLOWN), 1);
    uint8_t luma[256];
    int colour[256];  /* how much stronger the colours get, of 256 */
    for (int v = 0; v < 256; v++) {
        luma[v] = (uint8_t)clampi((int)lround(look.value(toLight(v))), 0, 255);
        colour[v] = v ? std::min(256 * luma[v] / v, 512) : 256;
    }
    parallelFor(h / 2, [&](int first, int last) {
        for (int cy = first; cy < last; cy++) {
            uint8_t *y0 = &img->y[(size_t)(2 * cy) * w], *y1 = y0 + w;
            uint8_t *u = &img->u[(size_t)cy * cw], *v = &img->v[(size_t)cy * cw];
            for (int x = 0; x < cw; x++) {
                const int g = colour[(y0[2 * x] + y0[2 * x + 1] + y1[2 * x] + y1[2 * x + 1]) >> 2];
                u[x] = (uint8_t)clampi(128 + (((u[x] - 128) * g + 128) >> 8), 0, 255);
                v[x] = (uint8_t)clampi(128 + (((v[x] - 128) * g + 128) >> 8), 0, 255);
            }
            for (int x = 0; x < 2 * w; x++)
                y0[x] = luma[y0[x]];
        }
    });
    return gain;
}

double brightness(const Frame &img) {
    uint64_t sum = 0;
    size_t all = 0;
    for (int y = 4; y < img.height; y += 8)
        for (int x = 4; x < img.width; x += 8, all++)
            sum += img.y[(size_t)y * img.width + x];
    return all ? (double)sum / all : 0;
}

double clippedShare(const Frame &img) {
    size_t all = 0, clipped = 0;
    for (int y = 4; y < img.height; y += 8)
        for (int x = 4; x < img.width; x += 8, all++)
            clipped += img.y[(size_t)y * img.width + x] >= 250;
    return all ? (double)clipped / all : 0;
}

namespace {

/*
 * Brief: fill parts of a picture from their surroundings: brightness and colours spread from the blocks around
 *        into the gaps. Meant for even, very bright areas.
 * Params: f - the picture, changed in place; sx/sy - its shift; gap - per block of LOW x LOW pixels of the
 *         reference, 1 for those to fill; good - 1 for those the filling may come from, 2 for those where the reference has
 *         to say what is there; lw/lh - size of both; ref - the reference; darker - what a value of it is in f.
 * Returns: nothing.
 */
void fillGaps(Frame *f, int sx, int sy, const Buffer<uint8_t> &gap, const Buffer<uint8_t> &good, int lw, int lh, const Frame &ref, const uint8_t *darker) {
    const int w = f->width, h = f->height, cw = w / 2, ch = h / 2;
    struct Block { float y, u, v, n; };
    std::vector<Block> now((size_t)lw * lh, Block{ 0, 0, 0, 0 });
    std::vector<int> open;
    for (int by = 0; by < lh; by++)
        for (int bx = 0; bx < lw; bx++) {
            const int i = by * lw + bx;
            if (gap[i]) {
                open.push_back(i);
            } else if (good[i]) {
                Block &b = now[i];
                const bool other = good[i] == 2;
                const Frame &from = other ? ref : *f;
                for (int k = 0; k < 16; k++) {
                    const int x = clampi(bx * LOW + 2 * (k & 3) + (other ? 0 : sx), 0, w - 1), y = clampi(by * LOW + 2 * (k >> 2) + (other ? 0 : sy), 0, h - 1);
                    const size_t q = (size_t)std::min(y / 2, ch - 1) * cw + std::min(x / 2, cw - 1);
                    b.y += from.y[(size_t)y * w + x] / 16.0f;
                    b.u += from.u[q] / 16.0f;
                    b.v += from.v[q] / 16.0f;
                }
                if (other) {
                    /* the same light in the other exposure, colour by colour */
                    const Rgb c = toRgb((int)lroundf(b.y), (int)lroundf(b.u), (int)lroundf(b.v));
                    const float red = darker[c.r], green = darker[c.g], blue = darker[c.b];
                    b.y = 0.299f * red + 0.587f * green + 0.114f * blue;
                    b.u = 128 + 0.564f * (blue - b.y);
                    b.v = 128 + 0.713f * (red - b.y);
                }
                b.n = 1;
            }
        }
    /* From the edges inwards, then a few rounds more to even it out. */
    const std::vector<int> all(open);
    for (int round = 0, more = 0; round < 400 && more < 24; round++) {
        std::vector<std::pair<int, Block>> next;
        const std::vector<int> &these = open.empty() ? all : open;
        more += open.empty();
        for (int i : these) {
            const int bx = i % lw, by = i / lw;
            Block s = { 0, 0, 0, 0 };
            for (int j = std::max(0, by - 1); j <= std::min(lh - 1, by + 1); j++)
                for (int k = std::max(0, bx - 1); k <= std::min(lw - 1, bx + 1); k++) {
                    const Block &b = now[(size_t)j * lw + k];
                    s.y += b.y * b.n;
                    s.u += b.u * b.n;
                    s.v += b.v * b.n;
                    s.n += b.n;
                }
            if (s.n > 0)
                next.push_back({ i, { s.y / s.n, s.u / s.n, s.v / s.n, 1 } });
        }
        if (next.empty())
            break;  /* nothing around to fill it from */
        for (const auto &b : next)
            now[b.first] = b.second;
        open.erase(std::remove_if(open.begin(), open.end(), [&](int i) { return now[i].n > 0; }), open.end());
    }
    /* Into the picture, smoothly between the blocks' centres. */
    auto at = [&](float x, float y, int bx, int by) {
        const float px = (x + 0.5f) / LOW - 0.5f, py = (y + 0.5f) / LOW - 0.5f;
        const int x0 = clampi((int)floorf(px), 0, lw - 1), y0 = clampi((int)floorf(py), 0, lh - 1);
        const int x1 = std::min(x0 + 1, lw - 1), y1 = std::min(y0 + 1, lh - 1);
        const float fx = std::min(1.0f, std::max(0.0f, px - x0)), fy = std::min(1.0f, std::max(0.0f, py - y0));
        Block s = { 0, 0, 0, 0 };
        const int from[4] = { y0 * lw + x0, y0 * lw + x1, y1 * lw + x0, y1 * lw + x1 };
        const float part[4] = { (1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy };
        for (int k = 0; k < 4; k++) {
            const Block &b = now[from[k]];
            const float p = part[k] * b.n;
            s.y += p * b.y;
            s.u += p * b.u;
            s.v += p * b.v;
            s.n += p;
        }
        if (s.n < 0.001f)
            return now[(size_t)by * lw + bx];
        return Block{ s.y / s.n, s.u / s.n, s.v / s.n, 1 };
    };
    for (int i : all) {
        const int bx = i % lw, by = i / lw;
        if (now[i].n == 0)
            continue;
        for (int y = 0; y < LOW; y++)
            for (int x = 0; x < LOW; x++) {
                const int px = bx * LOW + x + sx, py = by * LOW + y + sy;
                if (px < 0 || py < 0 || px >= w || py >= h)
                    continue;
                const Block b = at((float)(bx * LOW + x), (float)(by * LOW + y), bx, by);
                f->y[(size_t)py * w + px] = (uint8_t)clampi((int)lroundf(b.y), 0, 255);
                const size_t q = (size_t)(py / 2) * cw + px / 2;
                if (!(px & 1) && !(py & 1) && py / 2 < ch && px / 2 < cw) {
                    f->u[q] = (uint8_t)clampi((int)lroundf(b.u), 0, 255);
                    f->v[q] = (uint8_t)clampi((int)lroundf(b.v), 0, 255);
                }
            }
    }
}

}  // namespace

namespace {

/*
 * Brief: let the places in a map that don't count reach one block further, with a soft border of two more around them.
 * Params: map - lw x lh blocks, 0 = doesn't count, to 255 = counts fully; changed in place.
 * Returns: nothing.
 */
void softBorders(Buffer<uint8_t> *map, int lw, int lh) {
    Buffer<uint8_t> least(map->size()), next(map->size());
    const auto each = [&](const Buffer<uint8_t> &s, Buffer<uint8_t> *d, bool mean) {
        parallelFor(lh, [&](int y0, int y1) {
            for (int y = y0; y < y1; y++)
                for (int x = 0; x < lw; x++) {
                    int low = 255, sum = 0;
                    for (int j = -1; j <= 1; j++)
                        for (int k = -1; k <= 1; k++) {
                            const int v = s[(size_t)clampi(y + j, 0, lh - 1) * lw + clampi(x + k, 0, lw - 1)];
                            low = std::min(low, v);
                            sum += v;
                        }
                    (*d)[(size_t)y * lw + x] = (uint8_t)(mean ? (sum + 4) / 9 : low);
                }
        }, 32);
    };
    each(*map, &least, false);
    each(least, &next, true);
    each(next, map, true);
    for (size_t i = 0; i < map->size(); i++)
        (*map)[i] = std::min((*map)[i], (uint8_t)std::min(255, 2 * least[i] + 40));
}

/*
 * Brief: the mean of what is around each block of a map, whatever is there.
 * Params: map - lw x lh blocks, changed in place; reach - blocks to each side.
 * Returns: nothing.
 */
void around(Buffer<uint8_t> *map, int lw, int lh, int reach) {
    Buffer<uint8_t> line(std::max(lw, lh));
    for (int way = 0; way < 2; way++) {
        const int n = way ? lh : lw, lines = way ? lw : lh, step = way ? lw : 1;
        for (int l = 0; l < lines; l++) {
            uint8_t *const p = map->data() + (size_t)l * (way ? 1 : lw);
            int sum = 0;
            for (int i = 0; i < n; i++)
                line[i] = p[(size_t)i * step];
            for (int i = -reach; i <= reach; i++)
                sum += line[clampi(i, 0, n - 1)];
            for (int i = 0; i < n; i++) {
                p[(size_t)i * step] = (uint8_t)(sum / (2 * reach + 1));
                sum += line[clampi(i + reach + 1, 0, n - 1)] - line[clampi(i - reach, 0, n - 1)];
            }
        }
    }
}

/*
 * Brief: smooth a map of blocks inside areas of similar brightness, over a wide distance: cross-bilateral and separable, the
 *        ranges go by the map as it was, so that nothing crosses an edge.
 * Params: map - lw x lh blocks; passes - how often, each time it reaches further; edge - difference at which two blocks
 *         stop sharing.
 * Returns: the smoothed map.
 */
Buffer<uint8_t> areaLight(const Buffer<uint8_t> &map, int lw, int lh, int passes, double edge) {
    const int r = 7, taps = 2 * r + 1;
    const NearTable near(r / 2.0, edge, r);
    Buffer<uint8_t> base(map), tmp(map.size());
    for (int pass = 0; pass < 2 * passes; pass++) {
        const bool cols = pass & 1;
        const Buffer<uint8_t> &src = cols ? tmp : base;
        Buffer<uint8_t> &dst = cols ? base : tmp;
        parallelFor(lh, [&](int y0, int y1) {
            const int n = lw + 2 * r;
            Buffer<uint8_t> pad(2 * (size_t)n);
            const uint8_t *g[2 * 7 + 1], *s[2 * 7 + 1];
            for (int y = y0; y < y1; y++) {
                if (!cols) {
                    padRow(&map[(size_t)y * lw], lw, r, pad.data());
                    padRow(&src[(size_t)y * lw], lw, r, pad.data() + n);
                }
                for (int k = 0; k < taps; k++) {
                    const size_t row = (size_t)clampi(y + k - r, 0, lh - 1) * lw;
                    g[k] = cols ? &map[row] : pad.data() + k;
                    s[k] = cols ? &src[row] : pad.data() + n + k;
                }
                bilateralNear(g, s, near, r, lw, &dst[(size_t)y * lw]);
            }
        });
    }
    return base;
}

/*
 * The light of a dark picture, row by row. Lamps flicker 100 times a second, LEDs down to nothing. A normal picture takes long
 * enough to even that out, but in one of 1/250 s and less each row of the sensor catches another moment: bright and dark
 * stripes, a few of them over the picture, that would be taken for shadows and things in front of the light.
 */
class RowLight {
  public:
    static const int BAND = 64;                 /* rows that are measured together; a stripe is about 1000 rows wide */
    static const int STEPS = 48, SIDE = 96;     /* factors in 1/STEPS stops, SIDE of them down and up: two stops */

    /*
     * Brief: compare a dark picture with a brighter one, for each band of rows where neither is clipped or black.
     * Params: f - the dark one, light - its light as measured for the whole picture; dx/dy - its shift against ref; ref - the
     *         brighter one, refLight - gives the packed light of a value in a row of it; from/to - values of ref that count;
     *         least - the lowest value of f that does; what is darker, though it should not be, makes the band unsure.
     */
    template <typename R> void measure(const Frame &f, const uint16_t *light, int dx, int dy, const Frame &ref, const R &refLight, int from, int to, int least) {
        const int w = f.width, h = f.height, bands = (h + BAND - 1) / BAND;
        std::vector<float> ratio(bands, 0);
        std::vector<int> count(bands, 0);
        mSure.assign(bands, 1);
        parallelFor(bands, [&](int first, int last) {
            for (int b = first; b < last; b++) {
                uint32_t hist[8 * STEPS] = {}, all = 0, lost = 0;
                for (int y = b * BAND + 2; y < std::min(h, (b + 1) * BAND); y += 5) {
                    const int ry = y - dy;
                    if (ry < 0 || ry >= h)
                        continue;
                    const uint8_t *p = &f.y[(size_t)y * w], *r = &ref.y[(size_t)ry * w];
                    const uint16_t *const own = refLight(ry);
                    for (int x = std::max(8, 8 + dx); x < std::min(w - 8, w - 8 + dx); x += 7) {
                        const int v = r[x - dx];
                        if (v < from || v > to)
                            continue;
                        const double wanted = unpack(own[v]);
                        if (p[x] < least) {
                            lost += wanted > 3 * unpack(light[least]);
                            continue;
                        }
                        const int k = (int)lrint(4 * STEPS + STEPS * log2(wanted / std::max(1e-5, unpack(light[p[x]]))));
                        hist[clampi(k, 0, 8 * STEPS - 1)]++;
                        all++;
                    }
                }
                if (all + lost < 120)
                    continue;
                mSure[b] = std::min(1.0f, std::max(0.0f, (all / (float)(all + lost) - 0.5f) / 0.3f));
                if (all < 60)
                    continue;
                uint32_t sum = 0;
                int k = 0;
                while (k < 8 * STEPS - 1 && sum + hist[k] < all / 2)
                    sum += hist[k++];
                ratio[b] = (float)(k - 4 * STEPS);
                count[b] = 1;
            }
        }, 4);
        /* Bands that show nothing get what is next to them. */
        int last = -1;
        for (int b = 0; b < bands; b++) {
            if (!count[b])
                continue;
            for (int j = last + 1; j < b; j++)
                ratio[j] = last < 0 ? ratio[b] : ratio[last] + (ratio[b] - ratio[last]) * (j - last) / (b - last);
            last = b;
        }
        for (int j = last + 1; j < bands; j++)
            ratio[j] = last < 0 ? 0 : ratio[last];
        std::vector<float> even(ratio);
        for (int b = 0; b < bands; b++)
            even[b] = (ratio[std::max(0, b - 1)] + 2 * ratio[b] + ratio[std::min(bands - 1, b + 1)]) / 4;
        float low = 1e9f, high = -1e9f;
        for (float r : even) {
            low = std::min(low, r);
            high = std::max(high, r);
        }
        mFlickers = high - low > STEPS / 10.0f;     /* less than that is chance */
        mRow.assign(h, SIDE);
        if (mFlickers)
            for (int y = 0; y < h; y++) {
                const float p = std::min(std::max((y - BAND / 2) / (float)BAND, 0.0f), bands - 1.0f);
                const int b = std::min((int)p, std::max(0, bands - 2));
                const float r = even[b] + (even[std::min(b + 1, bands - 1)] - even[b]) * (p - b);
                mRow[y] = (uint8_t)clampi((int)lroundf(r) + SIDE, 0, 2 * SIDE);
            }
        mTable.resize((size_t)(2 * SIDE + 1) * 256);
        for (int k = 0; k <= 2 * SIDE; k++) {
            const double factor = exp2((k - SIDE) / (double)STEPS);
            for (int v = 0; v < 256; v++)
                mTable[(size_t)k * 256 + v] = k == SIDE ? light[v] : pack(unpack(light[v]) * factor);
        }
    }

    /* Brief: the packed light of each value in a row. Params: y - row of the dark picture. Returns: 256 numbers. */
    const uint16_t *row(int y) const { return &mTable[(size_t)mRow[clampi(y, 0, (int)mRow.size() - 1)] * 256]; }
    /* Brief: how far a row can be believed. Params: y - row of the dark picture. Returns: 0 = not at all, to 256. */
    int sure(int y) const { return mFlickers ? (int)(256 * mSure[clampi(y, 0, (int)mRow.size() - 1) / BAND]) : 256; }
    /* Returns whether there are stripes. */
    bool flickers() const { return mFlickers; }

  private:
    bool mFlickers = false;
    std::vector<uint8_t> mRow;      /* factor of each row, SIDE = 1 */
    std::vector<float> mSure;       /* per band */
    std::vector<uint16_t> mTable;   /* for each factor the light of 256 values */
};

/* The exposure each area gets, by its brightness; see AREA_HIGH. */
class AreaExposure {
  public:
    static const int ONE = 4096;    /* factor() for "as it is" */

    /*
     * Brief: work out the factors.
     * Params: gain - how much brighter the whole picture gets afterwards; brightest - the light of the brightest areas, before
     *         that; open - how much the differences between dark areas shrink, 0 = not, 1 = they all become the same; hold -
     *         the same for bright areas: 1 = all that is needed, less leaves a part to the curve.
     */
    AreaExposure(double gain, double brightest, double open, double hold) {
        const double top = log2(std::max(brightest * gain, 1e-3));
        const double share = top > AREA_TOP ? 1 - hold * (1 - (AREA_TOP - AREA_HIGH) / (top - AREA_HIGH)) : 1;
        for (int i = 0; i < 256; i++) {
            const double s = (i - AREA_WHITE) / (double)AREA_STEPS + log2(gain);
            /* a bend instead of a corner, half a stop wide on each side */
            const double over = soft(s - AREA_HIGH), under = soft(AREA_LOW - s);
            mFactor[i] = (uint16_t)std::min(65535.0, ONE * exp2(-(1 - share) * over + open * under) + 0.5);
        }
    }

    /* Brief: the factor for the light of an area. Params: area - its brightness as in areaCode(). Returns: ONE = as it is. */
    int factor(int area) const { return mFactor[area]; }

  private:
    /* Brief: 0 below 0, x above, with a round corner. Params: x - stops. Returns: that. */
    static double soft(double x) { return x <= -0.5 ? 0 : x >= 0.5 ? x : (x + 0.5) * (x + 0.5) / 2; }

    uint16_t mFactor[256];
};

}  // namespace

void fuse(Frame *frames, int count, const int *dx, const int *dy, Frame *out, FuseInfo *info, double lift, double punch, double most,
          const Frame *deepest, int deepX, int deepY, double open, double hold, double exposure, double day) {
    const int w = frames[0].width, h = frames[0].height;
    const int cw = w / 2, ch = h / 2;
    out->width = w;
    out->height = h;
    if (count < 2 || count > 3 || cw < 16) {
        /* Not a full bracket: keep the first frame as it is. */
        *out = frames[0];
        return;
    }
    bool lit = count > 2;  /* there is a +2 EV frame */
    /*
     * Now and then the camera is late with the dark exposure. Such a picture knows no more than the reference, and as nothing can be measured
     * then, its white would count as many times brighter than white: flat white patches with sharp borders.
     */
    int ownX[3] = { 0, dx[1], lit ? dx[2] : 0 }, ownY[3] = { 0, dy[1], lit ? dy[2] : 0 };
    const bool late = brightness(frames[0]) > NOT_DARK * brightness(frames[1]);
    if (late) {
        frames[0] = frames[1];
        dx = ownX;
        dy = ownY;
        deepest = nullptr;
    }
    if (info)
        info->late = late;
    out->y.resize((size_t)w * h);
    out->u.resize((size_t)cw * ch);
    out->v.resize((size_t)cw * ch);

    /*
     * Reference-guided weights, from the 0 EV frame's luma (index 1): the
     * reference everywhere, the -2 EV frame where the reference nears clipping
     * (and the reference fading out where it is clipped), the +2 EV frame where
     * it nears black. The frames are blended in one brightness scale (see
     * learnResponse), so the blend can't make a brighter area darker (the
     * dark ring that raw -2 EV values drew around lamps); then highlights are
     * compressed with a smooth curve and the shadows lifted locally.
     */
    /*
     * -2 EV, reference, +2 EV; twice the reference's usual weight is 255. The first two go by the
     * brightest colour: once red clips, warm light turns pale, long before its luma is at white.
     */
    uint8_t raw[3][256];
    for (int v = 0; v < 256; v++) {
        const double l = v / 255.0;
        raw[0][v] = (uint8_t)lround(255 * smooth(0.80, 0.96, l));
        raw[1][v] = (uint8_t)lround(127.5 * (1.0 - smooth(0.88, 0.97, l)));
        raw[2][v] = lit ? (uint8_t)lround(191 * smooth(0.30, 0.02, l)) : 0;
    }

    /* Low-resolution guide: mean reference luma of each LOW x LOW block. */
    const int lw = (w + LOW - 1) / LOW, lh = (h + LOW - 1) / LOW;
    const size_t ln = (size_t)lw * lh;
    Buffer<uint8_t> guide;
    blockLuma(frames[1].y.data(), w, h, &guide);

    /* One scale: the light of each frame's values, as the reference would have it. */
    uint16_t light[4][256] = {};
    double darkFactor = 1, darkOffset = 0;
    parallelFor(lit ? 2 : 1, [&](int first, int last) {
        for (int i = first; i < last; i++) {
            double offset = 0;
            if (i == 0 && late) {
                for (int v = 0; v < 256; v++)
                    light[0][v] = (uint16_t)lround(LIGHT * toLight(v));
                continue;
            }
            const double factor = fitExposure(frames[2 * i], dx[2 * i], dy[2 * i], frames[1], i ? 0.25 : lit && !deepest ? 4.0 : 8.0,
                                              light[2 * i], 1, 0, &offset);
            if (i == 0) {
                darkFactor = factor;
                darkOffset = offset;
            }
        }
    }, 1);
    /* The much darker picture has nothing in common with the normal one but white, so it is compared with the dark one. */
    if (deepest)
        fitExposure(*deepest, deepX - dx[0], deepY - dy[0], frames[0], 8.0, light[3], darkFactor, darkOffset);
    for (int v = 0; v < 256; v++)
        light[1][v] = (uint16_t)lround(LIGHT * toLight(v));
    RowLight darkLight, deepLight;
    darkLight.measure(frames[0], light[0], dx[0], dy[0], frames[1], [&](int) { return light[1]; }, 60, 225, 14);
    if (deepest)
        deepLight.measure(*deepest, light[3], deepX - dx[0], deepY - dy[0], frames[0], [&](int y) { return darkLight.row(y); }, 60, 225, 8);

    /*
     * The bright frame took longer. If the hand moved meanwhile it is blurred, and must not soften the dark
     * areas: compare how strong the edges are in both, where both are neither clipped nor black.
     */
    double crisp = 1;
    if (lit) {
        double a = 0, b = 0;
        for (int y = 9; y < h - 9; y += 7) {
            const int by = clampi(y + dy[2], 0, h - 1);
            const uint8_t *r = &frames[1].y[(size_t)y * w], *s = &frames[2].y[(size_t)by * w];
            for (int x = 8; x + 11 < w; x += 3) {
                const int p = r[x], q = r[x + 3], bx = x + dx[2];
                if (abs(p - q) < 24 || std::max(p, q) > 150 || std::min(p, q) < 12 || bx < 0 || bx + 3 >= w)
                    continue;
                a += abs(light[1][p] - light[1][q]);
                b += abs(light[2][s[bx]] - light[2][s[bx + 3]]);
            }
        }
        crisp = a > 0 ? b / a : 1;
        if (crisp < BLURRED)
            lit = false;
    }
    if (info)
        info->crisp = crisp;

    /* Raw weights of each block, from its luma. */
    Buffer<uint8_t> wmap[3], tmp[3], peaks(ln);  /* peaks: the brightest colour of each block */
    for (int i = 0; i < 3; i++) {
        wmap[i].resize(ln);
        tmp[i].resize(ln);
        parallelFor(lh, [&, i](int y0, int y1) {
            for (int by = y0; by < y1; by++)
                for (int bx = 0; bx < lw; bx++) {
                    const int g = guide[(size_t)by * lw + bx];
                    int peak = g;
                    if (i < 2 && g > 90) {
                        /* the block's brightest colour, from every other chroma sample */
                        int u = 0, v = 0;
                        for (int n = 0; n < 4; n++) {
                            const size_t p = (size_t)std::min(by * LOW / 2 + 2 * (n >> 1), ch - 1) * cw +
                                             std::min(bx * LOW / 2 + 2 * (n & 1), cw - 1);
                            u += frames[1].u[p];
                            v += frames[1].v[p];
                        }
                        const Rgb c = toRgb(g, (u + 2) >> 2, (v + 2) >> 2);
                        peak = std::max(std::max(c.r, c.g), c.b);
                    }
                    wmap[i][(size_t)by * lw + bx] = raw[i][peak];
                    if (i == 0)
                        peaks[(size_t)by * lw + bx] = (uint8_t)peak;
                }
        }, 32);
    }

    /*
     * Where something moved between the exposures, only the reference counts: its light and that of the
     * others have to agree, or, where it is clipped, theirs has to be at least that bright.
     */
    /* What a picture loses goes to the reference, also where that is clipped: else the smallest rest would still be all there is. */
    const auto counts = [&](int i, size_t j, double part) {
        const int before = wmap[i][j], now = (int)lround(before * part);
        wmap[i][j] = (uint8_t)now;
        wmap[1][j] = (uint8_t)std::min(255, wmap[1][j] + before - now);
    };
    for (int i = 0; i < 3; i += 2) {
        if (i == 2 && !lit)
            break;
        Buffer<uint8_t> low, trust(ln), gap(ln), good(ln);
        movedLuma(frames[i], dx[i], dy[i], &low);
        size_t gaps = 0;
        for (size_t j = 0; j < ln; j++) {
            const int r = light[1][guide[j]], e = i ? light[i][low[j]] : darkLight.row((int)(j / lw) * LOW + LOW / 2 + dy[0])[low[j]];
            const int noise = LIGHT / 100;  /* and rounding, in the dark */
            const bool clipped = peaks[j] >= RESP_REF_MAX;
            gap[j] = clipped && low[j] < 250 && e < GAP_LIGHT * r;
            good[j] = clipped;
            gaps += gap[j];
            trust[j] = 255;
            if (!clipped && low[j] < 245) {
                const double off = (abs(e - r) - noise) / (double)std::max(std::max(e, r), 1), more = i == 0 && e > r ? MOVED_WHITE * smooth(170, 240, peaks[j]) : 0;
                trust[j] = off <= MOVED_LIGHT + more ? 255 : (uint8_t)lround(255 * smooth(MOVED_ALL + more, MOVED_LIGHT + more, off));
            }
            if (!clipped && peaks[j] >= GAP_EDGE)
                good[j] = 2;
        }
        softBorders(&trust, lw, lh);
        for (size_t j = 0; j < ln; j++)
            if (trust[j] < 255)
                counts(i, j, trust[j] / 255.0);
        if (i == 0 && gaps > 0) {
            /* Something was in front of a bright area only in the dark picture: that comes from around it. */
            widen(&gap, lw, lh);
            widen(&gap, lw, lh);
            for (size_t j = 0; j < ln; j++) {
                gap[j] = gap[j] && good[j] == 1;
                if (gap[j])
                    good[j] = 0;
            }
            uint8_t darker[256];
            for (int v = 0; v < 256; v++)
                darker[v] = (uint8_t)clampi((int)lround(toValue((toLight(v) - darkOffset) / darkFactor)), 0, 255);
            fillGaps(&frames[0], dx[0], dy[0], gap, good, lw, lh, frames[1], darker);
            movedLuma(frames[0], dx[0], dy[0], &low);
        }
        if (i == 0) {
            /*
             * Where something moves, the pictures show it at two places, and what fits here doesn't fit next to it: a face gets double lips
             * and patches. So near such places the dark picture only counts where there is clearly more light than white, like in a
             * window or the sky. What is just white, like skin in the sun, is as good in the reference. By the light of a lamp it isn't: there
             * the colours of what is clipped would show on the walls.
             */
            Buffer<uint8_t> busy(ln);
            size_t some = 0;
            for (size_t j = 0; j < ln; j++) {
                /* What is dark itself doesn't matter: a flickering screen looks like something that moves, too. */
                busy[j] = (trust[j] < 128 && peaks[j] > BUSY_BRIGHT) || gap[j] ? 255 : 0;
                some += busy[j] != 0;
            }
            if (some > 0 && day > 0) {
                around(&busy, lw, lh, lw / BUSY_REACH);
                around(&busy, lw, lh, lw / BUSY_REACH);
                for (size_t j = 0; j < ln; j++) {
                    if (!busy[j] || !wmap[0][j])
                        continue;
                    const double much = day * smooth(BUSY_NONE, BUSY_ALL, busy[j] / 255.0);
                    const double e = unpack(darkLight.row((int)(j / lw) * LOW + LOW / 2 + dy[0])[low[j]]);
                    counts(0, j, 1 - much * (1 - smooth(CLEARLY_FROM, CLEARLY_ALL, e)));
                }
            }
        }
    }

    /*
     * Edge-aware smoothing of the weight maps (cross-bilateral, separable, guided by
     * the block luma): smooth inside areas of similar brightness so the blend has no
     * seams, but nothing crosses a strong edge. A plain blur let the shadow lift of
     * dark objects (monitor bezel, lamp shade) glow onto the wall around them.
     */
    const int r = clampi(lw / 100, 2, 7), taps = 2 * r + 1;
    const NearTable near(r / 2.0, RANGE_SIGMA, r);
    for (int pass = 0; pass < 2; pass++) {
        /* pass 0: rows, from wmap into tmp; pass 1: columns, from tmp back into wmap */
        const bool cols = pass == 1;
        parallelFor(lh, [&](int y0, int y1) {
            const int n = lw + 2 * r;
            Buffer<uint8_t> pad(2 * (size_t)n);
            const uint8_t *g[2 * 7 + 1], *s[2 * 7 + 1];
            for (int y = y0; y < y1; y++) {
                if (!cols)
                    padRow(&guide[(size_t)y * lw], lw, r, pad.data());
                for (int i = 0; i < 3; i++) {
                    if (!cols)
                        padRow(&wmap[i][(size_t)y * lw], lw, r, pad.data() + n);
                    for (int k = 0; k < taps; k++) {
                        const size_t row = (size_t)clampi(y + k - r, 0, lh - 1) * lw;
                        g[k] = cols ? &guide[row] : pad.data() + k;
                        s[k] = cols ? &tmp[i][row] : pad.data() + n + k;
                    }
                    bilateralNear(g, s, near, r, lw, &(cols ? wmap : tmp)[i][(size_t)y * lw]);
                }
            }
        });
    }

    /* Normalise: the three weights sum to 255, the reference gets what the others leave. */
    auto share = [](int part, int other1, int other2) {
        const int sum = std::max(1, part + other1 + other2);
        return (uint8_t)((255 * part + sum / 2) / sum);
    };
    for (size_t j = 0; j < ln; j++) {
        const int a = wmap[0][j], b = wmap[1][j], d = wmap[2][j];
        wmap[0][j] = share(a, b, d);
        wmap[2][j] = std::min(share(d, a, b), (uint8_t)lround(255 * most));
    }

    /* The light at a place, packed: from the reference where it isn't clipped, above that from the dark frames. */
    auto lightAt = [&](int x, int y) {
        const int v = frames[1].y[(size_t)y * w + x];
        int e = light[1][v];
        if (v >= 225) {
            const int d = frames[0].y[(size_t)clampi(y + dy[0], 0, h - 1) * w + clampi(x + dx[0], 0, w - 1)];
            e = std::max(e, (int)darkLight.row(y + dy[0])[d]);
            if (deepest && d >= DEEP_TO && deepLight.sure(y + deepY) > 128)
                e = std::max(e, (int)deepLight.row(y + deepY)[deepest->y[(size_t)clampi(y + deepY, 0, h - 1) * w + clampi(x + deepX, 0, w - 1)]]);
        }
        return e;
    };
    /* Packed light as 1/AREA_STEPS stops, in steps of 8. */
    Buffer<uint8_t> areaCode(65536 >> 3);
    for (size_t i = 0; i < areaCode.size(); i++)
        areaCode[i] = (uint8_t)clampi((int)lround(AREA_WHITE + AREA_STEPS * log2(std::max(unpack(8.0 * i + 3), 1e-4))), 0, 255);
    /* How bright each block is, and each area. */
    Buffer<uint8_t> blocks(ln);
    parallelFor(lh, [&](int y0, int y1) {
        for (int by = y0; by < y1; by++)
            for (int bx = 0; bx < lw; bx++) {
                int sum = 0;
                for (int k = 0; k < 8; k++)
                    sum += areaCode[lightAt(std::min(bx * LOW + 1 + 2 * (k & 3), w - 1), std::min(by * LOW + 2 + 4 * (k >> 2) - (k & 1), h - 1)) >> 3];
                blocks[(size_t)by * lw + bx] = (uint8_t)((sum + 4) >> 3);
            }
    }, 32);
    const Buffer<uint8_t> areas = areaLight(blocks, lw, lh, AREA_PASSES, AREA_EDGE);
    /* The light that a share of a map stays below. */
    auto areaBelow = [&](const Buffer<uint8_t> &map, double share) {
        uint32_t count[256] = {}, sum = 0;
        for (size_t j = 0; j < ln; j++)
            count[map[j]]++;
        int i = 0;
        while (i < 255 && sum + count[i] < share * ln)
            sum += count[i++];
        return exp2((i - AREA_WHITE) / (double)AREA_STEPS);
    };
    /* The sky is taken care of area by area, so only what is usual counts for the whole picture. */
    const double gain = exposure * keyGain(areaBelow(blocks, 0.5), 0);
    const double top = areaBelow(areas, 1 - AREA_BLOWN);
    const double held = std::max(day, smooth(WINDOW_LEAST, WINDOW_MOST, log2(std::max(top * gain, 1e-3))));
    const int whiten = (int)lround(256 * held);     /* only what was held back has to be brought back to white */
    /* Lamps don't need the much darker picture, and it catches so little of their light that it would draw coloured rings. */
    if (held < DEEP_NEEDED)
        deepest = nullptr;
    const AreaExposure areaGain(gain, top, open, hold * held);

    /* How bright the picture is then. */
    const int step = 16;
    std::vector<uint32_t> hist(65536 / step, 0);
    std::vector<int> wide(65536 >> 5);  /* unpack() of every 32nd number, in LIGHT steps */
    for (size_t i = 0; i < wide.size(); i++)
        wide[i] = (int)lround(LIGHT * unpack(32.0 * i + 16));
    uint32_t samples = 0, over = 0;
    for (int y = 4; y < h; y += 8)
        for (int x = 4; x < w; x += 8, samples++) {
            const int e = lightAt(x, y);
            over += e > LIGHT;
            hist[std::min<int64_t>((int64_t)(e <= PACK_FROM ? e : wide[e >> 5]) * areaGain.factor(areas[(size_t)(y / LOW) * lw + x / LOW]) >> 12, PACK_FROM) / step]++;
        }
    /* The light that a share of the picture stays below. */
    auto below = [&](double share) {
        uint32_t sum = 0;
        size_t i = 0;
        while (i + 1 < hist.size() && sum + hist[i] < share * samples)
            sum += hist[i++];
        return unpack((i + 0.5) * step);
    };
    /* The share of the picture that is darker than some light. */
    std::vector<uint32_t> sums(hist.size() + 1, 0);
    for (size_t i = 0; i < hist.size(); i++)
        sums[i + 1] = sums[i] + hist[i];
    auto crowd = [&](double value) {
        const double p = std::min((double)hist.size(), pack(value) / (double)step);
        const size_t i = std::min((size_t)p, hist.size() - 1);
        return (sums[i] + hist[i] * (p - i)) / std::max(1u, samples);
    };
    const double brightest = below(1 - HDR_BLOWN);
    const Look look = deepest ? Look(gain, brightest, punch, DEEP_RANGE, crowd) : Look(gain, brightest, punch);
    if (info) {
        info->range = brightest;
        info->bright = (double)over / samples;
        info->gain = gain;
    }

    /* The finished values for all light, and what the camera alone makes of it. */
    const int white = std::min(PACK_FROM, (int)lround(LIGHT * std::max(1.0 / gain, brightest)));     /* what the curve makes white */
    const int emax = PACK_FROM;     /* after its area's exposure, no light is stronger than that */
    Buffer<uint8_t> tone((size_t)emax + 1), plain((size_t)LIGHT + 1);
    parallelFor(emax + 1, [&](int first, int last) {
        for (int e = first; e < last; e++)
            tone[e] = (uint8_t)clampi((int)lround(look.value(unpack(e))), 0, 255);
    }, 1024);
    for (int e = 0; e <= LIGHT; e++)
        plain[e] = (uint8_t)lround(toValue((double)e / LIGHT));
    /* The light that has to be there for each value of the reference, whatever the dark picture says: close to white more and more of its own. */
    uint16_t least[256];
    for (int v = 0; v < 256; v++)
        least[v] = (uint16_t)lround(light[1][v] * smooth(218, 252, v));
    /* For each finished value the light the camera would need for it, and how much the colours turn pale, of 256. */
    int needed[256], palest[256];
    /* 2^20 / v, dividing takes long. */
    int32_t part[256];
    for (int v = 0; v < 256; v++)
        part[v] = (1 << 20) / std::max(v, 1);
    for (int v = 0; v < 256; v++) {
        needed[v] = (int)lround(LIGHT * toLight(v));
        palest[v] = (int)lround(256 * (HDR_PALE + (1 - HDR_PALE) * smooth(HDR_PALE_FROM, 253.0, v)));
    }

    /*
     * Blend, 2x2 pixels (one chroma sample) at a time, with joint bilateral
     * upsampling: the weights of the four nearest blocks, each counted by its
     * bilinear distance and by how close its luma is to these pixels' own
     * reference luma. At an edge, pixels follow the blocks on their own side.
     */
    uint8_t areaRange[256];  /* the same for the areas, by their light */
    for (int d = 0; d < 256; d++)
        areaRange[d] = (uint8_t)lround(250 * exp(-0.5 * d * d / (AREA_EDGE * AREA_EDGE)));
    uint8_t range[256];  /* how much a block counts by its luma: a Gaussian, 0..255 */
    for (int d = 0; d < 256; d++)
        range[d] = (uint8_t)lround(255 * exp(-0.5 * d * d / (RANGE_SIGMA * RANGE_SIGMA)));
    parallelFor(ch, [&](int c0, int c1) {
        /*
         * Per chroma sample of a row: the four nearest blocks' luma, their weights of the -2 EV and
         * their weights of the +2 EV frame.
         */
        Buffer<uint8_t> nodes(20 * (size_t)cw), moved(2 * 6 * (size_t)cw), means(4 * (size_t)cw);
        Buffer<uint8_t> under(deepest ? 3 * (size_t)w : 0);     /* the much darker picture's rows, like row[] */
        Buffer<uint16_t> dark(deepest ? 3 * (size_t)cw : 0);    /* red, green and blue of both dark pictures together */
        Buffer<uint16_t> levels(8 * 2 * (size_t)cw), parts(2 * (size_t)cw);
        uint16_t *wd = parts.data(), *wb = wd + cw;
        uint8_t *node[20], *row[6], *mean[4];
        Buffer<uint16_t> given(cw);     /* the exposure of each 2x2 pixels */
        Buffer<uint16_t> gone(cw);      /* how much of them is clipped in every picture, 0..256 */
        uint16_t *level[8];
        for (int k = 0; k < 20; k++)
            node[k] = nodes.data() + (size_t)k * cw;
        for (int k = 0; k < 6; k++)
            row[k] = moved.data() + (size_t)k * w;  /* a luma row, or the two chroma rows of a frame */
        for (int k = 0; k < 4; k++)
            mean[k] = means.data() + (size_t)k * cw;
        for (int k = 0; k < 8; k++)
            level[k] = levels.data() + (size_t)k * w;
        int have = -1;  /* the block rows node[] was filled for */
        for (int cy = c0; cy < c1; cy++) {
            const int by0 = Distance::before(cy, lh), by1 = Distance::after(cy, lh);
            if (by0 + by1 != have) {
                have = by0 + by1;
                for (int k = 0; k < 6; k++) {
                    const Buffer<uint8_t> &map = k < 2 ? guide : wmap[k < 4 ? 0 : 2];
                    spreadRow(&map[(size_t)(k & 1 ? by1 : by0) * lw], lw, node[2 * k], node[2 * k + 1], cw);
                }
                for (int k = 0; k < 4; k++)
                    spreadRow(&(k < 2 ? blocks : areas)[(size_t)(k & 1 ? by1 : by0) * lw], lw, node[12 + 2 * k], node[13 + 2 * k], cw);
            }
            /* The frames' rows, moved into place, with their luma on the common scale. */
            Exposure ex[3];
            const uint8_t *cu[3], *cv[3];  /* their colours */
            for (int i = 0; i < 3; i++) {
                if (i == 2 && !lit) {
                    ex[2] = ex[1];  /* its weight is 0 */
                    mean[2] = mean[1];
                    cu[2] = cu[1];
                    cv[2] = cv[1];
                    break;
                }
                const uint8_t *y0 = &frames[i].y[(size_t)clampi(2 * cy + dy[i], 0, h - 1) * w];
                const uint8_t *y1 = &frames[i].y[(size_t)clampi(2 * cy + 1 + dy[i], 0, h - 1) * w];
                const size_t crow = (size_t)clampi(cy + dy[i] / 2, 0, ch - 1) * cw;
                const uint8_t *u = &frames[i].u[crow], *v = &frames[i].v[crow];
                if (i != 1) {  /* the reference stays where it is */
                    uint8_t *const *m = row + (i ? 3 : 0);
                    shiftRow(y0, w, dx[i], m[0]);
                    shiftRow(y1, w, dx[i], m[1]);
                    shiftRow(u, cw, dx[i] / 2, m[2]);
                    shiftRow(v, cw, dx[i] / 2, m[2] + cw);
                    y0 = m[0];
                    y1 = m[1];
                    u = m[2];
                    v = m[2] + cw;
                }
                mapRow(y0, i ? light[i] : darkLight.row(2 * cy + dy[0]), w, level[2 * i]);
                mapRow(y1, i ? light[i] : darkLight.row(2 * cy + 1 + dy[0]), w, level[2 * i + 1]);
                halveRows(y0, y1, mean[i], cw);
                ex[i] = { level[2 * i], level[2 * i + 1] };
                cu[i] = u;
                cv[i] = v;
            }
            const uint16_t *const own0 = darkLight.row(2 * cy + dy[0]), *const own3 = deepest ? deepLight.row(2 * cy + deepY) : nullptr;
            if (deepest) {
                const int believed = deepLight.sure(2 * cy + deepY);
                shiftRow(&deepest->y[(size_t)clampi(2 * cy + deepY, 0, h - 1) * w], w, deepX, under.data());
                shiftRow(&deepest->y[(size_t)clampi(2 * cy + 1 + deepY, 0, h - 1) * w], w, deepX, under.data() + w);
                const size_t crow = (size_t)clampi(cy + deepY / 2, 0, ch - 1) * cw;
                shiftRow(&deepest->u[crow], cw, deepX / 2, under.data() + 2 * w);
                shiftRow(&deepest->v[crow], cw, deepX / 2, under.data() + 2 * w + cw);
                for (int x = 0; x < cw; x++) {
                    const Rgb c = toRgb(mean[0][x], cu[0][x], cv[0][x]);
                    const int peak = std::max(std::max(c.r, c.g), c.b);
                    int e[3] = { own0[c.r], own0[c.g], own0[c.b] };
                    if (peak > DEEP_FROM && believed) {
                        const uint8_t *a = under.data() + 2 * x, *b = a + w;
                        const int seen = clampi(((a[0] + a[1] + b[0] + b[1] + 2) / 4 - PALE_NONE) * 256 / (PALE_ALL - PALE_NONE), 0, 256);
                        const int part = (std::min(256, 256 * (peak - DEEP_FROM) / (DEEP_TO - DEEP_FROM)) * believed >> 8) * seen >> 8;
                        const Rgb d = toRgb((a[0] + a[1] + b[0] + b[1] + 2) >> 2, under[2 * w + x], under[2 * w + cw + x]);
                        /* What is clipped has at least the light of the last value that isn't. At the edge of a lamp
                         * the much darker picture is already black, and only pixels that are bright themselves need it. */
                        const auto least = [&](int own) { return (int)own0[std::min(own, DEEP_TO)]; };
                        const int q[3] = { std::max((int)own3[d.r], least(c.r)), std::max((int)own3[d.g], least(c.g)),
                                           std::max((int)own3[d.b], least(c.b)) };
                        for (int k = 0; k < 3; k++)
                            e[k] += (q[k] - e[k]) * part >> 8;
                        for (int k = 0; k < 4; k++) {
                            const int own = row[k >> 1][2 * x + (k & 1)];
                            const int much = std::min(part, clampi(256 * (own - DEEP_FROM + 40) / 60, 0, 256));
                            uint16_t &p = level[k >> 1][2 * x + (k & 1)];
                            p = (uint16_t)(p + ((std::max((int)own3[(k >> 1 ? b : a)[k & 1]], least(own)) - p) * much >> 8));
                        }
                    }
                    for (int k = 0; k < 3; k++)
                        dark[3 * (size_t)x + k] = (uint16_t)e[k];
                }
            }
            if (lit && most < 1) {  /* the reference is merged from several */
                stayNearRow(level[2], LIGHT / 200, w, level[4]);
                stayNearRow(level[3], LIGHT / 200, w, level[5]);
            }
            atLeastRow(&frames[1].y[(size_t)(2 * cy) * w], least, w, level[0]);
            atLeastRow(&frames[1].y[(size_t)(2 * cy + 1) * w], least, w, level[1]);
            blendRow(mean[1], node, Distance(cy), range, ex, cw, level[6], level[7], wd, wb);
            if (deepest) {
                /*
                 * The weights come from blocks, where small lamps or gaps in a shutter get lost. With this much light the
                 * difference would show, so every pixel that is white gets the dark pictures if they are brighter.
                 */
                const uint8_t *const r[2] = { &frames[1].y[(size_t)(2 * cy) * w], &frames[1].y[(size_t)(2 * cy + 1) * w] };
                for (int x = 0; x < cw; x++) {
                    if (mean[1][x] < 140 || wd[x] >= 4090)
                        continue;
                    int most = 0;
                    for (int k = 0; k < 4; k++) {
                        const int at = 2 * x + (k & 1), part = clampi((r[k >> 1][at] - 232) * 16, 0, 256), e = level[k >> 1][at];
                        uint16_t &p = level[6 + (k >> 1)][at];
                        if (part > 0 && e > LIGHT && e > p) {
                            p = (uint16_t)(p + ((e - p) * part >> 8));
                            most += part;
                        }
                    }
                    if (most > 0) {
                        wd[x] = (uint16_t)std::max((int)wd[x], 4 * most);
                        wb[x] = (uint16_t)std::min((int)wb[x], 4096 - wd[x]);
                    }
                }
            }
            /*
             * The exposure of the area: that of the four nearest blocks, each counted by its distance and by how close its own
             * brightness is to these pixels', so that a roof doesn't get the exposure of the sky behind it.
             */
            {
                const uint8_t *const last = deepest ? under.data() : nullptr;
                const int believed = deepest ? deepLight.sure(2 * cy + deepY) : 0;
                /* How much of a colour is clipped, by the second strongest as well: a red lamp is not white. */
                const auto clipped = [late](const Rgb &c) {
                    if (late)   /* nobody knows how bright it is: only what has no colour left is white, bright skin isn't */
                        return clampi((std::min(std::min(c.r, c.g), c.b) - GONE_FROM) * 256 / (GONE_ALL - GONE_FROM), 0, 256);
                    const int second = std::max(std::min(c.r, c.g), std::min(std::max(c.r, c.g), c.b));
                    return clampi(((second + std::max(std::max(c.r, c.g), c.b) + 1) / 2 - GONE_FROM) * 256 / (GONE_ALL - GONE_FROM), 0, 256);
                };
                for (int x = 0; x < cw; x++) {
                    int part = 0;
                    if (mean[0][x] > 150) {
                        part = clipped(toRgb(mean[0][x], cu[0][x], cv[0][x]));
                        if (last && believed && part) {
                            const int own = (last[2 * x] + last[2 * x + 1] + last[w + 2 * x] + last[w + 2 * x + 1] + 2) >> 2;
                            const int seen = clampi((own - PALE_NONE) * 256 / (PALE_ALL - PALE_NONE), 0, 256) * believed >> 8;
                            part += (clipped(toRgb(own, last[2 * w + x], last[2 * w + cw + x])) - part) * seen >> 8;
                        }
                        /* only as far as the dark picture counts here: something else may have been there */
                        part = part * std::min((int)wd[x], 4096) >> 12;
                    }
                    gone[x] = (uint16_t)part;
                }
                const Distance far(cy);
                uint16_t *p0 = level[6], *p1 = level[7];
                const int dist = cy & 3;
                static const int DOWN[4] = { 160, 224, 32, 96 };    /* way from one block to the next, of 256, see Distance */
                for (int x = 0; x < cw; x++) {
                    if ((x & 3) == 2 && x + 4 <= cw) {
                        /* Four of them lie between the same blocks. Mostly those are parts of one area, 6 % apart at most. */
                        const int f0 = areaGain.factor(node[16][x]), f1 = areaGain.factor(node[17][x]), f2 = areaGain.factor(node[18][x]), f3 = areaGain.factor(node[19][x]);
                        const int low = std::min(std::min(f0, f1), std::min(f2, f3)), high = std::max(std::max(f0, f1), std::max(f2, f3));
                        if ((high - low) * 16 < high && !(gone[x] | gone[x + 1] | gone[x + 2] | gone[x + 3])) {
                            const int left = f0 + ((f2 - f0) * DOWN[dist] >> 8), right = f1 + ((f3 - f1) * DOWN[dist] >> 8);
                            uint16_t f[4];
                            for (int k = 0; k < 4; k++)
                                f[k] = given[x + k] = (uint16_t)(left + (((right - left) * (32 + 64 * k)) >> 8));
                            const uint16x4_t g = vld1_u16(f);
                            const uint16x4x2_t twice = vzip_u16(g, g);
                            const uint16x8_t most = vdupq_n_u16(PACK_FROM);
                            for (uint16_t *p : { p0 + 2 * x, p1 + 2 * x }) {
                                uint16x8_t e = vld1q_u16(p);
                                const uint16x4_t top = vpmax_u16(vget_low_u16(e), vget_high_u16(e)), over = vpmax_u16(top, top);
                                if (std::max(vget_lane_u16(over, 0), vget_lane_u16(over, 1)) > PACK_FROM) {
                                    /* very bright: the packed numbers first, they may need more than 16 bits */
                                    for (int k = 0; k < 8; k++)
                                        p[k] = (uint16_t)std::min<int64_t>((int64_t)(p[k] <= PACK_FROM ? p[k] : wide[p[k] >> 5]) * f[k >> 1] >> 12, PACK_FROM);
                                    continue;
                                }
                                e = vcombine_u16(vqshrn_n_u32(vmull_u16(vget_low_u16(e), twice.val[0]), 12), vqshrn_n_u32(vmull_u16(vget_high_u16(e), twice.val[1]), 12));
                                vst1q_u16(p, vminq_u16(e, most));
                            }
                            x += 3;
                            continue;
                        }
                    }
                    const int own = (areaCode[p0[2 * x] >> 3] + areaCode[p0[2 * x + 1] >> 3] + areaCode[p1[2 * x] >> 3] + areaCode[p1[2 * x + 1] >> 3] + 2) >> 2;
                    int sum = 0, weight = 0;
                    for (int k = 0; k < 4; k++) {
                        const int count = far.w[k][x & 3] * (1 + areaRange[abs(node[12 + k][x] - own)]);
                        sum += count * areaGain.factor(node[16 + k][x]) >> 4;
                        weight += count;
                    }
                    const int f = (int)(((int64_t)sum << 4) / std::max(weight, 1));
                    given[x] = (uint16_t)f;
                    for (uint16_t *p : { p0 + 2 * x, p0 + 2 * x + 1, p1 + 2 * x, p1 + 2 * x + 1 }) {
                        const int e = *p <= PACK_FROM ? *p : wide[*p >> 5];
                        const int q = (int)std::min<int64_t>((int64_t)e * f >> 12, PACK_FROM);
                        *p = (uint16_t)(q + ((std::max(q, white) - q) * (gone[x] * whiten >> 8) >> 8));
                    }
                }
            }
            /* the highlight curve */
            uint8_t *o0 = &out->y[(size_t)(2 * cy) * w], *o1 = o0 + w;
            for (int x = 0; x < w; x++) {
                o0[x] = tone[level[6][x]];
                o1[x] = tone[level[7][x]];
            }
            halveRows(o0, o1, mean[3], cw);
            /*
             * Colours: red, green and blue are turned into light, each for itself, and blended there. They mostly
             * become what the camera would show at an exposure at which it had the finished brightness, so
             * they stay strong. The rest goes through the curve like the brightness, which makes them
             * pale; shortly before white they have to be.
             */
            uint8_t *ou = &out->u[(size_t)cy * cw], *ov = &out->v[(size_t)cy * cw];
            for (int x = 0; x < cw; x++) {
                const Rgb r = toRgb(mean[1][x], cu[1][x], cv[1][x]);
                int e[3] = { light[1][r.r], light[1][r.g], light[1][r.b] };
                if (wd[x] | wb[x]) {
                    const int own = 4096 - wd[x] - wb[x];
                    for (int &q : e)
                        q *= own;
                    if (wd[x] && deepest) {
                        for (int q = 0; q < 3; q++)
                            e[q] += dark[3 * (size_t)x + q] * wd[x];
                    } else if (wd[x]) {
                        const Rgb d = toRgb(mean[0][x], cu[0][x], cv[0][x]);
                        e[0] += own0[d.r] * wd[x];
                        e[1] += own0[d.g] * wd[x];
                        e[2] += own0[d.b] * wd[x];
                    }
                    if (wb[x]) {
                        const Rgb b = toRgb(mean[2][x], cu[2][x], cv[2][x]);
                        e[0] += light[2][b.r] * wb[x];
                        e[1] += light[2][b.g] * wb[x];
                        e[2] += light[2][b.b] * wb[x];
                    }
                    for (int &q : e)
                        q >>= 12;
                }
                int t[3] = { e[0], e[1], e[2] };  /* without the packing of what is very bright */
                if (std::max(std::max(e[0], e[1]), e[2]) > PACK_FROM)
                    for (int &q : t)
                        q = wide[q >> 5];
                const float area = given[x] * (1 / 4096.0f);
                for (int q = 0; q < 3; q++)
                    e[q] = t[q] = std::min((int)(t[q] * area), PACK_FROM);
                const int y = mean[3][x], own = std::max((77 * t[0] + 150 * t[1] + 29 * t[2]) >> 8, 8);
                const float same = (float)needed[y] / own;  /* the exposure it would take */
                int su = 0, sv = 0;  /* colours as shares of the brightness, in 1/4096 */
                for (int way = 0; way < 2; way++) {
                    int c[3];
                    for (int q = 0; q < 3; q++)
                        c[q] = way ? tone[std::min(e[q], emax)] : plain[std::min((int)(t[q] * same), LIGHT)];
                    const int g = std::max((77 * c[0] + 150 * c[1] + 29 * c[2]) >> 8, 8), count = way ? palest[y] : 256 - palest[y];
                    su += ((c[2] - g) * part[g] >> 8) * count;
                    sv += ((c[0] - g) * part[g] >> 8) * count;
                }
                if (gone[x]) {
                    su = su / 256 * (256 - gone[x]);
                    sv = sv / 256 * (256 - gone[x]);
                }
                ou[x] = (uint8_t)clampi(128 + ((((su >> 8) * y >> 4) * 144 + 32768) >> 16), 0, 255);
                ov[x] = (uint8_t)clampi(128 + ((((sv >> 8) * y >> 4) * 183 + 32768) >> 16), 0, 255);
            }
        }
    });

    /* The blend keeps the normal shot's shadows (only cleaner): lift them locally. */
    if (lift > 0)
        nightToneMap(out, lift);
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
