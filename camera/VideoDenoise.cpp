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

#define LOG_TAG "VideoDenoise"
#include "VideoDenoise.h"

#include <arm_neon.h>
#include <errno.h>
#include <fcntl.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>

#include <log/log.h>

#include "PhotoKernels.h"

namespace hdr {

namespace {

/* From this noise on (standard deviation in levels) the filter works; it stops again at NOISE_OFF. */
const double NOISE_ON = 1.3;
const double NOISE_OFF = 1.0;
/* While it doesn't work, the noise is measured with every so many pictures. */
const int MEASURE_EVERY = 20;
/*
 * How much of the new picture goes into the result where nothing moves, in 1/16, and up to which difference, in
 * units of the noise. From there on it gets more, and all of it from twice that difference on.
 */
const int SHARE_STILL = 5;
const double STILL_RANGE = 2.4;
/*
 * A block of 16 x 8 pixels whose mean difference is MOVE_FROM times what noise explains begins to count as
 * moving, at MOVE_FULL times it does completely.
 */
const double MOVE_FROM = 1.25;
const double MOVE_FULL = 2.0;

/* The kernel's interface for ION buffers (linux/msm_ion.h): what to do with the caches of one. */
struct IonFlush {
    void *handle;
    int fd;
    void *vaddr;
    unsigned int offset;
    unsigned int length;
};
struct IonCustom {
    unsigned int cmd;
    unsigned long arg;
};
#define ION_CUSTOM _IOWR('I', 6, IonCustom)
#define ION_CLEAN_CACHES _IOWR('M', 0, IonFlush)
#define ION_INV_CACHES _IOWR('M', 1, IonFlush)

/*
 * Brief: sum of the differences of two blocks of 16 x 8 pixels.
 * Params: a/b - the blocks; stride - bytes per row of both.
 * Returns: the sum.
 */
inline unsigned blockDifference(const uint8_t *a, const uint8_t *b, int stride) {
    uint16x8_t s = vdupq_n_u16(0);
    for (int y = 0; y < 8; y++, a += stride, b += stride) {
        const uint8x16_t p = vld1q_u8(a), q = vld1q_u8(b);
        s = vabal_u8(vabal_u8(s, vget_low_u8(p), vget_low_u8(q)), vget_high_u8(p), vget_high_u8(q));
    }
    const uint32x4_t w = vpaddlq_u16(s);
    const uint32x2_t h = vadd_u32(vget_low_u32(w), vget_high_u32(w));
    return vget_lane_u32(vpadd_u32(h, h), 0);
}

/*
 * Brief: mix 16 bytes of a row with the picture before.
 * Params: now - the new picture, changed in place; before - the one before, becomes the result as well;
 *         range - up to this difference only SHARE_STILL / 16 of the new picture count; slope - how fast that
 *         grows beyond, in 1/16 per level and 1/16; n - rows; stride - bytes per row of both.
 * Returns: nothing.
 */
inline void mixBlock(uint8_t *now, uint8_t *before, uint8_t range, uint8_t slope, int n, int stride) {
    const uint8x16_t r = vdupq_n_u8(range), least = vdupq_n_u8(SHARE_STILL), all = vdupq_n_u8(16);
    const uint8x8_t s = vdup_n_u8(slope);
    for (int y = 0; y < n; y++, now += stride, before += stride) {
        const uint8x16_t c = vld1q_u8(now), p = vld1q_u8(before);
        const uint8x16_t over = vqsubq_u8(vabdq_u8(c, p), r);
        const uint8x16_t more = vcombine_u8(vqshrn_n_u16(vmull_u8(vget_low_u8(over), s), 4),
                                            vqshrn_n_u16(vmull_u8(vget_high_u8(over), s), 4));
        const uint8x16_t w = vminq_u8(vqaddq_u8(least, more), all), v = vsubq_u8(all, w);
        const uint16x8_t lo = vmlal_u8(vmull_u8(vget_low_u8(c), vget_low_u8(w)), vget_low_u8(p), vget_low_u8(v));
        const uint16x8_t hi = vmlal_u8(vmull_u8(vget_high_u8(c), vget_high_u8(w)), vget_high_u8(p), vget_high_u8(v));
        const uint8x16_t o = vcombine_u8(vrshrn_n_u16(lo, 4), vrshrn_n_u16(hi, 4));
        vst1q_u8(now, o);
        vst1q_u8(before, o);
    }
}

}  // namespace

VideoDenoiser::~VideoDenoiser() {
    stop();
}

void VideoDenoiser::start(int width, int height) {
    stop();
    if (width < 320 || height < 240 || width * height > 1920 * 1088)
        return;
    /* up to the last block; what lies beyond the picture is still inside the buffer */
    mWidth = (width + 15) & ~15;
    mHeight = (height + 15) & ~15;
    mStride = (width + 127) & ~127;
    mRows = (height + 31) & ~31;
    mIon = open("/dev/ion", O_RDONLY | O_CLOEXEC);
}

void VideoDenoiser::stop() {
    if (mFrames > 0)
        ALOGI("%d pictures, %d cleaned, %.1f ms each, noise at the end %.2f", mFrames, mCleaned,
              mCleaned ? mTime / mCleaned : 0, mNoise);
    for (auto &b : mBuffers)
        munmap(b.second.data, b.second.size);
    mBuffers.clear();
    std::vector<uint8_t>().swap(mBefore);
    if (mIon >= 0)
        close(mIon);
    mIon = -1;
    mWidth = mHeight = mFrames = mCleaned = mCount = 0;
    mHave = mOn = false;
    mNoise = mTime = 0;
}

uint8_t *VideoDenoiser::map(int fd, size_t size) {
    struct stat s;
    if (fstat(fd, &s))
        return NULL;
    /* dma-bufs of old kernels share one inode; then the descriptor has to do */
    const uint64_t key = ((uint64_t)s.st_ino << 32) | (uint32_t)fd;
    auto it = mBuffers.find(key);
    if (it != mBuffers.end() && it->second.size == size)
        return it->second.data;
    void *p = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (p == MAP_FAILED) {
        ALOGE("can't map a picture: %s", strerror(errno));
        return NULL;
    }
    if (it != mBuffers.end())
        munmap(it->second.data, it->second.size);
    mBuffers[key] = { (uint8_t *)p, size };
    return (uint8_t *)p;
}

void VideoDenoiser::sync(int fd, uint8_t *data, size_t size, bool before) {
    IonFlush flush = { NULL, fd, data, 0, (unsigned int)size };
    IonCustom custom = { before ? (unsigned int)ION_INV_CACHES : (unsigned int)ION_CLEAN_CACHES, (unsigned long)&flush };
    if (ioctl(mIon, ION_CUSTOM, &custom))
        ALOGE("can't sync a picture: %s", strerror(errno));
}

void VideoDenoiser::frame(int fd, size_t size) {
    if (mWidth == 0 || mIon < 0)
        return;
    const size_t bytes = (size_t)mStride * mRows * 3 / 2;
    if (size < bytes)
        return;
    mFrames++;
    /* While there is little noise, two pictures in a row are looked at now and then. */
    if (!mOn && ++mCount < MEASURE_EVERY)
        return;
    const auto t0 = std::chrono::steady_clock::now();
    uint8_t *now = map(fd, size);
    if (!now)
        return;
    sync(fd, now, bytes, true);
    if (!mHave) {
        mBefore.resize(bytes);
        memcpy(mBefore.data(), now, bytes);
        mHave = true;
        return;
    }

    /*
     * What the noise does to the difference of two pictures: most blocks of a video don't move or are even, so
     * the fifth of them that differs least tells. The expected mean difference is 1.13 times the standard deviation.
     */
    const int bw = mWidth / 16, bh = mHeight / 8;
    std::vector<uint16_t> moved((size_t)bw * bh);
    uint32_t hist[512] = {};
    kernels::parallelFor(bh, [&](int first, int last) {
        for (int by = first; by < last; by++)
            for (int bx = 0; bx < bw; bx++) {
                const size_t at = (size_t)by * 8 * mStride + bx * 16;
                moved[(size_t)by * bw + bx] = (uint16_t)std::min(blockDifference(now + at, &mBefore[at], mStride), 65535u);
            }
    }, 32);
    uint32_t n = 0;
    for (int by = 1; by < bh - 1; by++)
        for (int bx = 1; bx < bw - 1; bx++) {
            const uint8_t v = now[(size_t)(by * 8 + 4) * mStride + bx * 16 + 8];
            if (v < 20 || v > 235)  /* clipped, there is no noise to see */
                continue;
            hist[std::min(moved[(size_t)by * bw + bx] / 8, 511)]++;
            n++;
        }
    uint32_t sum = 0;
    int k = 0;
    while (k < 511 && sum + hist[k] < n / 5)
        sum += hist[k++];
    const double mean = (k + 0.5) * 8 / 128;  /* levels per pixel */
    const double noise = mean / 1.13 / (mOn ? 1.12 : 1.41);  /* the cleaned picture before has less */
    mNoise = mNoise > 0 && mOn ? 0.9 * mNoise + 0.1 * noise : noise;
    if (n > 200 && mNoise > (mOn ? NOISE_OFF : NOISE_ON)) {
        mOn = true;
    } else {
        mOn = mHave = false;
        mCount = 0;
        return;
    }

    /* Each block gets a range that says up to where a difference is noise: less if the block moves. */
    const double still = 1.13 * 1.12 * mNoise * 128;
    const double range = std::min(24.0, STILL_RANGE * mNoise);
    kernels::parallelFor(bh / 2, [&](int first, int last) {
        for (int pair = first; pair < last; pair++) {
            uint8_t colour[1920 / 16][2];
            for (int row = 0; row < 2; row++) {
                const int by = 2 * pair + row;
                for (int bx = 0; bx < bw; bx++) {
                    /* the neighbours have a say, or the blocks would show */
                    const uint16_t *m = &moved[(size_t)by * bw + bx];
                    const int l = bx > 0 ? m[-1] : m[0], r = bx < bw - 1 ? m[1] : m[0];
                    const int u = by > 0 ? m[-bw] : m[0], d = by < bh - 1 ? m[bw] : m[0];
                    const double most = std::max((2 * m[0] + l + r + u + d) / 6.0, 0.8 * m[0]) / still;
                    const double part = most <= MOVE_FROM ? 1 : most >= MOVE_FULL ? 0 : (MOVE_FULL - most) / (MOVE_FULL - MOVE_FROM);
                    const int limit = std::max(0, (int)lround(range * part));
                    /* from the limit to twice the limit the share grows to 16 */
                    const int slope = std::min(255, 16 * (16 - SHARE_STILL) / std::max(1, limit));
                    const size_t at = (size_t)by * 8 * mStride + bx * 16;
                    mixBlock(now + at, &mBefore[at], (uint8_t)limit, (uint8_t)slope, 8, mStride);
                    if (row == 0 || limit < colour[bx][0]) {
                        colour[bx][0] = (uint8_t)limit;
                        colour[bx][1] = (uint8_t)slope;
                    }
                }
            }
            /* the colours of these 16 rows of pixels */
            const size_t from = (size_t)(mRows + pair * 8) * mStride;
            for (int bx = 0; bx < bw; bx++)
                mixBlock(now + from + bx * 16, &mBefore[from + bx * 16], colour[bx][0], colour[bx][1], 8, mStride);
        }
    }, 16);
    sync(fd, now, bytes, false);
    mCleaned++;
    mTime += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

}  // namespace hdr
