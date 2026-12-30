/*
 * SPDX-FileCopyrightText: 2026 SpinStudios77
 * SPDX-License-Identifier: Apache-2.0
 */

/* Pictures for Camera3Device.cpp: buffers for the old camera driver, and copies of its pictures in other sizes. */

#define LOG_TAG "Camera3"

#include "Camera3Pictures.h"

#include <cutils/properties.h>
#include <errno.h>
#include <fcntl.h>
#include <log/log.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <strings.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <media/hardware/HardwareAPI.h>
#include <system/graphics.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>

#if defined(__ARM_NEON__) || defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace camera3 {

const gralloc_module_t *gralloc() {
    static const gralloc_module_t *module = [] {
        const hw_module_t *m = nullptr;
        if (hw_get_module(GRALLOC_HARDWARE_MODULE_ID, &m)) ALOGE("no graphics memory library");
        return (const gralloc_module_t *)m;
    }();
    return module;
}

bool lock(buffer_handle_t handle, bool write, int width, int height, Picture *picture) {
    const gralloc_module_t *g = gralloc();
    android_ycbcr where = {};
    const int usage = write ? GRALLOC_USAGE_SW_WRITE_OFTEN : GRALLOC_USAGE_SW_READ_OFTEN;
    if (!g || !g->lock_ycbcr || g->lock_ycbcr(g, handle, usage, 0, 0, width, height, &where)) {
        ALOGE("can't access a buffer of %dx%d", width, height);
        return false;
    }
    if (where.chroma_step != 2 || !where.y) {
        ALOGE("a buffer has another layout: step %zu", where.chroma_step);
        g->unlock(g, handle);
        return false;
    }
    picture->y = (uint8_t *)where.y;
    picture->vFirst = where.cr < where.cb;
    picture->uv = (uint8_t *)std::min(where.cr, where.cb);
    picture->yStride = (int)where.ystride;
    picture->uvStride = (int)where.cstride;
    picture->width = width;
    picture->height = height;
    return true;
}

void unlock(buffer_handle_t handle) {
    if (const gralloc_module_t *g = gralloc()) g->unlock(g, handle);
}

/*
 * The graphics memory library keeps the size of a buffer in its handle (private_handle_t in gralloc_priv.h). The buffers for
 * photos are a line of bytes, and the camera service looks for the length of the photo at the end of it.
 */
size_t photoRoom(buffer_handle_t handle) {
    enum { FILES = 2, NUMBERS = 12, MAGIC = FILES, FORMAT = FILES + 8, WIDTH = FILES + 9 };
    if (!handle || handle->numFds != FILES || handle->numInts != NUMBERS || handle->data[MAGIC] != 'gmsm') return 0;
    return handle->data[FORMAT] == HAL_PIXEL_FORMAT_BLOB ? (size_t)handle->data[WIDTH] : 0;
}

void completeExif(std::vector<uint8_t> *jpeg, int64_t time, int iso, bool thumbnail) {
    enum { APP1 = 0xe1, ASCII = 2, MAKE = 0x10f, EXIF_LIST = 0x8769, EXPOSURE_TIME = 0x829a, ISO = 0x8827, SHUTTER_SPEED = 0x9201,
           SUBSEC_TIME = 0x9290, SUBSEC_TIME_DIGITIZED = 0x9292 };
    uint8_t *const d = jpeg->data();
    const size_t size = jpeg->size();
    /* The Exif data is in one of the first parts of the file. */
    size_t at = 2;
    while (at + 10 < size && d[at] == 0xff && !(d[at + 1] == APP1 && !memcmp(d + at + 4, "Exif", 5)))
        at += 2 + (d[at + 2] << 8 | d[at + 3]);
    if (at + 18 >= size || d[at] != 0xff) return;
    const size_t end = std::min(size, at + 2 + (size_t)(d[at + 2] << 8 | d[at + 3])), base = at + 10;
    const bool little = d[base] == 'I';
    const auto read = [&](size_t p, int bytes) {
        uint32_t v = 0;
        for (int i = 0; i < bytes; i++) v |= (uint32_t)d[p + i] << 8 * (little ? i : bytes - 1 - i);
        return v;
    };
    const auto write = [&](uint8_t *p, uint32_t v, int bytes) {
        for (int i = 0; i < bytes; i++) p[i] = (uint8_t)(v >> 8 * (little ? i : bytes - 1 - i));
    };
    /* A list has a number of entries of 12 bytes: name, type, count, value or its place. After them comes the next list's place. */
    const auto length = [&](size_t list) -> uint32_t {
        const uint32_t count = list + 2 <= end ? read(list, 2) : 0;
        return list + 6 + 12 * count <= end ? count : 0;
    };
    const auto entry = [&](size_t list, uint32_t name) -> size_t {
        for (uint32_t i = 0, count = length(list); i < count; i++)
            if (read(list + 2 + 12 * i, 2) == name) return list + 2 + 12 * i;
        return 0;
    };
    const size_t first = base + read(base + 4, 4), link = entry(first, EXIF_LIST);
    if (!link) return;
    const size_t list = base + read(link + 8, 4);
    const uint32_t count = length(list);
    if (!count) return;

    /* The driver doesn't know ISO values above 1600, nor the exposure that an app has set. */
    const auto fraction = [&](uint32_t name, uint32_t above, uint32_t below) {
        const size_t e = entry(list, name);
        if (!e) return;
        const size_t place = base + read(e + 8, 4);
        if (place + 8 > end) return;
        write(d + place, above, 4);
        write(d + place + 4, below, 4);
    };
    if (time > 0) {
        if (time >= 500000000)
            fraction(EXPOSURE_TIME, (uint32_t)(time / 1000000), 1000);
        else
            fraction(EXPOSURE_TIME, 1, (uint32_t)((1000000000 + time / 2) / time));
        fraction(SHUTTER_SPEED, (uint32_t)(int32_t)lround(-100 * log2(time / 1e9)), 100);
    }
    const size_t sensitivity = entry(list, ISO);
    if (iso > 0 && sensitivity) write(d + sensitivity + 8, (uint32_t)std::min(iso, 65535), 2);

    /* The manufacturer's name as Android writes it. */
    char maker[PROPERTY_VALUE_MAX];
    const int letters = property_get("ro.product.manufacturer", maker, "");
    if (const size_t e = entry(first, MAKE); e && letters >= 4) {
        const size_t place = base + read(e + 8, 4);
        if (read(e + 4, 4) >= (uint32_t)letters && place + letters <= end && !strncasecmp((char *)d + place, maker, letters))
            memcpy(d + place, maker, letters);
    }
    if (!thumbnail) write(d + first + 2 + 12 * length(first), 0, 4);

    /* Fractions of the second need more entries: a longer copy of the list at the end. The places in it stay the same. */
    if (entry(list, SUBSEC_TIME)) return;
    const uint32_t name = SUBSEC_TIME, added = SUBSEC_TIME_DIGITIZED - SUBSEC_TIME + 1;
    const size_t gap = (end - base) & 1, more = gap + 6 + 12 * (count + added);
    if (end - at - 2 + more > 65535) return;
    timespec now;
    clock_gettime(CLOCK_REALTIME, &now);
    char text[8];
    snprintf(text, sizeof(text), "%03d", (int)(now.tv_nsec / 1000000));
    std::vector<uint8_t> longer(more);
    uint8_t *out = longer.data() + gap;
    write(out, count + added, 2);
    out += 2;
    uint32_t i = 0;
    for (; i < count && read(list + 2 + 12 * i, 2) < name; i++, out += 12) memcpy(out, d + list + 2 + 12 * i, 12);
    for (uint32_t k = 0; k < added; k++, out += 12) {
        write(out, name + k, 2);
        write(out + 2, ASCII, 2);
        write(out + 4, 4, 4);
        memcpy(out + 8, text, 4);
    }
    for (; i < count; i++, out += 12) memcpy(out, d + list + 2 + 12 * i, 12);
    write(out, read(list + 2 + 12 * count, 4), 4);
    write(d + link + 8, (uint32_t)(end + gap - base), 4);
    const size_t whole = end - at - 2 + more;
    d[at + 2] = (uint8_t)(whole >> 8);
    d[at + 3] = (uint8_t)whole;
    jpeg->insert(jpeg->begin() + end, longer.begin(), longer.end());
}

/*
 * Brief: copies a line of color pairs and swaps the two values of each pair.
 * Params: from/to - the lines; bytes - their length, even.
 * Returns: nothing.
 */
static void copySwapped(const uint8_t *from, uint8_t *to, int bytes) {
    int i = 0;
#if defined(__ARM_NEON__) || defined(__ARM_NEON)
    for (; i + 32 <= bytes; i += 32) {
        uint8x16x2_t v = vld2q_u8(from + i);
        std::swap(v.val[0], v.val[1]);
        vst2q_u8(to + i, v);
    }
#endif
    for (; i + 1 < bytes; i += 2) {
        const uint8_t a = from[i], b = from[i + 1];
        to[i] = b;
        to[i + 1] = a;
    }
}

/*
 * Brief: the largest part in the middle of a picture that has the shape of another one.
 * Params: width/height - size of the picture; toWidth/toHeight - the shape.
 * Returns: the part.
 */
static Crop middle(int width, int height, int toWidth, int toHeight) {
    Crop c{0, 0, width, height};
    if ((int64_t)width * toHeight > (int64_t)height * toWidth)
        c.width = std::min(width, (int)((int64_t)height * toWidth / toHeight + 1) & ~1);
    else
        c.height = std::min(height, (int)((int64_t)width * toHeight / toWidth + 1) & ~1);
    c.x = ((width - c.width) / 2) & ~1;
    c.y = ((height - c.height) / 2) & ~1;
    return c;
}

/*
 * Brief: makes a plane half as wide and high, each new value is the mean of four.
 * Params: from/fromStride - the plane, bytes per line; width/height - its size in values (pairs count as one);
 *         to/toStride - the result; step - 1 for single values, 2 for pairs.
 * Returns: nothing.
 */
static void halve(const uint8_t *from, int fromStride, int width, int height, uint8_t *to, int toStride, int step) {
    for (int y = 0; y < height / 2; y++) {
        const uint8_t *a = from + 2 * y * fromStride, *b = a + fromStride;
        uint8_t *out = to + y * toStride;
        const int n = width / 2 * step;
        int i = 0;
#if defined(__ARM_NEON__) || defined(__ARM_NEON)
        if (step == 1) {
            for (; i + 16 <= n; i += 16) {
                const uint8x16x2_t u = vld2q_u8(a + 2 * i), v = vld2q_u8(b + 2 * i);
                const uint16x8_t lo = vaddq_u16(vaddl_u8(vget_low_u8(u.val[0]), vget_low_u8(u.val[1])),
                                                vaddl_u8(vget_low_u8(v.val[0]), vget_low_u8(v.val[1])));
                const uint16x8_t hi = vaddq_u16(vaddl_u8(vget_high_u8(u.val[0]), vget_high_u8(u.val[1])),
                                                vaddl_u8(vget_high_u8(v.val[0]), vget_high_u8(v.val[1])));
                vst1q_u8(out + i, vcombine_u8(vrshrn_n_u16(lo, 2), vrshrn_n_u16(hi, 2)));
            }
        } else {
            for (; i + 16 <= n; i += 16) {
                const uint16x8x2_t u = vld2q_u16((const uint16_t *)(a + 2 * i)), v = vld2q_u16((const uint16_t *)(b + 2 * i));
                const uint8x16_t p = vreinterpretq_u8_u16(u.val[0]), q = vreinterpretq_u8_u16(u.val[1]);
                const uint8x16_t r = vreinterpretq_u8_u16(v.val[0]), t = vreinterpretq_u8_u16(v.val[1]);
                const uint16x8_t lo = vaddq_u16(vaddl_u8(vget_low_u8(p), vget_low_u8(q)), vaddl_u8(vget_low_u8(r), vget_low_u8(t)));
                const uint16x8_t hi = vaddq_u16(vaddl_u8(vget_high_u8(p), vget_high_u8(q)), vaddl_u8(vget_high_u8(r), vget_high_u8(t)));
                vst1q_u8(out + i, vcombine_u8(vrshrn_n_u16(lo, 2), vrshrn_n_u16(hi, 2)));
            }
        }
#endif
        for (; i < n; i++) {
            const int x = i / step * 2 * step + i % step;
            out[i] = (uint8_t)((a[x] + a[x + step] + b[x] + b[x + step] + 2) >> 2);
        }
    }
}

/*
 * Brief: scales one plane between neighbours, line by line.
 * Params: from/fromStride - first value of the wanted part, bytes per line; width/height - its size in values (pairs count
 *         as one); to/toStride/toWidth/toHeight - the same of the result; step - 1 for single values, 2 for pairs;
 *         swap - swap the values of the pairs; first/end - which lines of the result to make.
 * Returns: nothing.
 */
static void scale(const uint8_t *from, int fromStride, int width, int height, uint8_t *to, int toStride, int toWidth,
                  int toHeight, int step, bool swap, int first, int end) {
    std::vector<int> place(toWidth), share(toWidth);
    for (int x = 0; x < toWidth; x++) {
        const int64_t at = std::max<int64_t>(0, ((2 * x + 1) * (int64_t)width * 128) / toWidth - 128);
        place[x] = std::min((int)(at >> 8), std::max(0, width - 2)) * step;
        share[x] = width < 2 ? 0 : (int)std::min<int64_t>(256, at - ((int64_t)(place[x] / step) << 8));
    }
    /* Two lines, already scaled sideways, are blended for each new one. */
    std::vector<uint16_t> lines[2] = {std::vector<uint16_t>(toWidth * step), std::vector<uint16_t>(toWidth * step)};
    int held[2] = {-1, -1};
    const auto line = [&](int row) -> const uint16_t * {
        const int slot = row & 1;
        if (held[slot] != row) {
            const uint8_t *p = from + row * fromStride;
            uint16_t *out = lines[slot].data();
            for (int x = 0; x < toWidth; x++) {
                const uint8_t *q = p + place[x];
                const int b = share[x], a = 256 - b;
                for (int s = 0; s < step; s++) out[x * step + s] = (uint16_t)(q[s] * a + q[s + (width < 2 ? 0 : step)] * b);
            }
            held[slot] = row;
        }
        return lines[slot].data();
    };
    for (int y = first; y < end; y++) {
        const int64_t at = std::max<int64_t>(0, ((2 * y + 1) * (int64_t)height * 128) / toHeight - 128);
        const int row = std::min((int)(at >> 8), std::max(0, height - 2));
        const int b = height < 2 ? 0 : (int)std::min<int64_t>(256, at - ((int64_t)row << 8)), a = 256 - b;
        const uint16_t *above = line(row), *below = line(height < 2 ? row : row + 1);
        uint8_t *out = to + y * toStride;
        const int n = toWidth * step;
        int i = 0;
#if defined(__ARM_NEON__) || defined(__ARM_NEON)
        for (; i + 8 <= n; i += 8) {
            const uint16x8_t u = vld1q_u16(above + i), v = vld1q_u16(below + i);
            uint32x4_t lo = vmull_n_u16(vget_low_u16(u), a), hi = vmull_n_u16(vget_high_u16(u), a);
            lo = vmlal_n_u16(lo, vget_low_u16(v), b);
            hi = vmlal_n_u16(hi, vget_high_u16(v), b);
            uint8x8_t r = vmovn_u16(vcombine_u16(vshrn_n_u32(lo, 16), vshrn_n_u32(hi, 16)));
            if (swap) r = vrev16_u8(r);
            vst1_u8(out + i, r);
        }
#endif
        for (; i < n; i++) {
            const int s = swap ? i ^ 1 : i;
            out[s] = (uint8_t)(((uint32_t)above[i] * a + (uint32_t)below[i] * b) >> 16);
        }
    }
}

/*
 * Brief: copies a plane.
 * Params: from/fromStride - the plane, bytes per line; bytes/rows - its size; to/toStride - the result; swap - swap the values of pairs.
 * Returns: nothing.
 */
static void copyRows(const uint8_t *from, int fromStride, int bytes, int rows, uint8_t *to, int toStride, bool swap) {
    for (int i = 0; i < rows; i++) {
        if (swap)
            copySwapped(from + i * fromStride, to + i * toStride, bytes);
        else
            memcpy(to + i * toStride, from + i * fromStride, bytes);
    }
}

/*
 * Brief: does a job in several parts, for large pictures on several cores at the same time.
 * Params: large - whether that is worth it; rows - of a picture, even; job - gets the first row of a part and the one after its last,
 *         both even.
 * Returns: when all parts are done.
 */
static void inParts(bool large, int rows, const std::function<void(int, int)> &job) {
    if (!large) return job(0, rows);
    constexpr int kParts = 3;
    std::thread others[kParts - 1];
    const auto edge = [&](int part) { return part == kParts ? rows : (rows * part / kParts) & ~3; };
    for (int i = 1; i < kParts; i++) others[i - 1] = std::thread([&, i] { job(edge(i), edge(i + 1)); });
    job(0, edge(1));
    for (std::thread &t : others) t.join();
}

void copy(const Picture &from, const Picture &to) {
    const Crop c = middle(from.width, from.height, to.width, to.height);
    const bool large = c.width * c.height > 1920 * 1088;
    const uint8_t *y = from.y + c.y * from.yStride + c.x;
    const uint8_t *uv = from.uv + c.y / 2 * from.uvStride + c.x;
    const bool swap = from.vFirst != to.vFirst;
    if (c.width == to.width && c.height == to.height) {
        inParts(large, to.height, [&](int a, int b) {
            copyRows(y + a * from.yStride, from.yStride, to.width, b - a, to.y + a * to.yStride, to.yStride, false);
            copyRows(uv + a / 2 * from.uvStride, from.uvStride, to.width, (b - a) / 2, to.uv + a / 2 * to.uvStride, to.uvStride, swap);
        });
        return;
    }
    if (c.width == 2 * to.width && c.height == 2 * to.height && !swap) {
        inParts(large, to.height, [&](int a, int b) {
            halve(y + 2 * a * from.yStride, from.yStride, c.width, 2 * (b - a), to.y + a * to.yStride, to.yStride, 1);
            halve(uv + a * from.uvStride, from.uvStride, to.width, b - a, to.uv + a / 2 * to.uvStride, to.uvStride, 2);
        });
        return;
    }
    /* Much smaller pictures are halved first: else details would be left out, not averaged. */
    int width = c.width, height = c.height, yStride = from.yStride, uvStride = from.uvStride;
    std::vector<uint8_t> small[2];
    for (int turn = 0; width >= 2 * to.width && height >= 2 * to.height; turn ^= 1) {
        const int w = width / 2 & ~1, h = height / 2 & ~1;
        std::vector<uint8_t> &next = small[turn];
        next.resize(w * h * 3 / 2);
        inParts(w * h * 4 > 1920 * 1088, h, [&](int a, int b) {
            halve(y + 2 * a * yStride, yStride, 2 * w, 2 * (b - a), next.data() + a * w, w, 1);
            halve(uv + a * uvStride, uvStride, w, b - a, next.data() + w * h + a / 2 * w, w, 2);
        });
        y = next.data();
        uv = y + w * h;
        width = yStride = uvStride = w;
        height = h;
    }
    if (width == to.width && height == to.height) {
        copyRows(y, yStride, width, height, to.y, to.yStride, false);
        copyRows(uv, uvStride, width, height / 2, to.uv, to.uvStride, swap);
        return;
    }
    inParts(to.width * to.height > 640 * 480, to.height, [&](int a, int b) {
        scale(y, yStride, width, height, to.y, to.yStride, to.width, to.height, 1, false, a, b);
        scale(uv, uvStride, width / 2, height / 2, to.uv, to.uvStride, to.width / 2, to.height / 2, 2, swap, a / 2, b / 2);
    });
}

/* Buffers that the driver may leave to the window at any time. */
static constexpr int kSpare = 2;
/* GRALLOC_USAGE_PRIVATE_UNCACHED in gralloc_priv.h */
static constexpr int kUncached = 0x02000000;

PreviewWindow::PreviewWindow() {
    memset(&mOps, 0, sizeof(mOps));
    mOps.self = this;
    mOps.base.dequeue_buffer = dequeue;
    mOps.base.enqueue_buffer = enqueue;
    mOps.base.cancel_buffer = cancel;
    mOps.base.set_buffer_count = setCount;
    mOps.base.set_buffers_geometry = setGeometry;
    mOps.base.set_usage = setUsage;
    mOps.base.set_timestamp = setTimestamp;
    mOps.base.set_crop = [](preview_stream_ops_t *, int, int, int, int) { return 0; };
    mOps.base.set_swap_interval = [](preview_stream_ops_t *, int) { return 0; };
    mOps.base.lock_buffer = [](preview_stream_ops_t *, buffer_handle_t *) { return 0; };
    mOps.base.get_min_undequeued_buffer_count = [](const preview_stream_ops_t *, int *count) {
        *count = kSpare;
        return 0;
    };
    if (const gralloc_module_t *g = gralloc()) gralloc_open(&g->common, &mAllocator);
}

PreviewWindow::~PreviewWindow() {
    release();
    if (mAllocator) gralloc_close(mAllocator);
}

void PreviewWindow::freeAll() {
    mNewest.clear();
    for (Buffer &b : mBuffers)
        if (b.handle) mAllocator->free(mAllocator, b.handle);
    mBuffers.clear();
}

void PreviewWindow::release() {
    std::lock_guard<std::mutex> hold(mLock);
    freeAll();
    mCount = 0;
}

bool PreviewWindow::allocate() {
    if (!mBuffers.empty()) return true;
    if (!mAllocator || mCount <= 0 || mWidth <= 0) return false;
    mBuffers.resize(mCount);
    for (Buffer &b : mBuffers) {
        /* The driver wants memory without the processor's cache; copying from that takes five times as long. */
        const int usage = (mUsage & ~(kUncached | GRALLOC_USAGE_SW_READ_MASK | GRALLOC_USAGE_SW_WRITE_MASK)) |
                          GRALLOC_USAGE_HW_CAMERA_WRITE | GRALLOC_USAGE_SW_READ_OFTEN;
        if (mAllocator->alloc(mAllocator, mWidth, mHeight, mFormat, usage, &b.handle, &b.stride)) {
            ALOGE("no memory for a buffer of %dx%d, format 0x%x", mWidth, mHeight, mFormat);
            b.handle = nullptr;
            freeAll();
            return false;
        }
    }
    ALOGI("%d buffers of %dx%d, format 0x%x", mCount, mWidth, mHeight, mFormat);
    return true;
}

int PreviewWindow::dequeue(preview_stream_ops_t *w, buffer_handle_t **buffer, int *stride) {
    PreviewWindow *self = of(w);
    std::lock_guard<std::mutex> hold(self->mLock);
    if (!self->allocate()) return -ENOMEM;
    Buffer *best = nullptr;
    for (Buffer &b : self->mBuffers)
        if (b.state == Buffer::FREE) best = &b;
    if (!best && !self->mNewest.empty()) {
        /* Nobody wanted that picture in time. */
        best = self->mNewest.front();
        self->mNewest.pop_front();
    }
    if (!best) return -EAGAIN;
    best->state = Buffer::DRIVER;
    *buffer = &best->handle;
    *stride = best->stride;
    return 0;
}

int PreviewWindow::enqueue(preview_stream_ops_t *w, buffer_handle_t *buffer) {
    PreviewWindow *self = of(w);
    std::lock_guard<std::mutex> hold(self->mLock);
    Buffer *b = (Buffer *)buffer;
    timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    b->time = self->mTime ? self->mTime : now.tv_sec * 1000000000LL + now.tv_nsec;
    b->state = Buffer::FILLED;
    self->mNewest.push_back(b);
    self->mFilled.notify_all();
    return 0;
}

int PreviewWindow::cancel(preview_stream_ops_t *w, buffer_handle_t *buffer) {
    PreviewWindow *self = of(w);
    std::lock_guard<std::mutex> hold(self->mLock);
    ((Buffer *)buffer)->state = Buffer::FREE;
    return 0;
}

int PreviewWindow::setCount(preview_stream_ops_t *w, int count) {
    PreviewWindow *self = of(w);
    std::lock_guard<std::mutex> hold(self->mLock);
    self->freeAll();
    self->mCount = count;
    return 0;
}

int PreviewWindow::setGeometry(preview_stream_ops_t *w, int width, int height, int format) {
    PreviewWindow *self = of(w);
    std::lock_guard<std::mutex> hold(self->mLock);
    if (width != self->mWidth || height != self->mHeight || format != self->mFormat) self->freeAll();
    self->mWidth = width;
    self->mHeight = height;
    self->mFormat = format;
    return 0;
}

int PreviewWindow::setUsage(preview_stream_ops_t *w, int usage) {
    PreviewWindow *self = of(w);
    std::lock_guard<std::mutex> hold(self->mLock);
    self->mUsage = usage;
    return 0;
}

int PreviewWindow::setTimestamp(preview_stream_ops_t *w, int64_t time) {
    PreviewWindow *self = of(w);
    std::lock_guard<std::mutex> hold(self->mLock);
    self->mTime = time;
    return 0;
}

void PreviewWindow::drop() {
    std::lock_guard<std::mutex> hold(mLock);
    for (Buffer *b : mNewest) b->state = Buffer::FREE;
    mNewest.clear();
}

bool PreviewWindow::next(int ms, const std::function<void(const Picture &, int64_t)> &use) {
    std::unique_lock<std::mutex> hold(mLock);
    if (!mFilled.wait_for(hold, std::chrono::milliseconds(ms), [this] { return !mNewest.empty(); })) return false;
    /* Only the newest one: the others are late already. */
    while (mNewest.size() > 1) {
        mNewest.front()->state = Buffer::FREE;
        mNewest.pop_front();
    }
    Buffer *b = mNewest.front();
    mNewest.pop_front();
    b->state = Buffer::READ;
    const buffer_handle_t handle = b->handle;
    const int width = mWidth, height = mHeight;
    const int64_t time = b->time;
    hold.unlock();

    Picture picture;
    if (lock(handle, false, width, height, &picture)) {
        use(picture, time);
        unlock(handle);
    } else {
        use(picture, time);
    }

    hold.lock();
    /* setCount() may have made other buffers meanwhile. */
    for (Buffer &other : mBuffers)
        if (&other == b && b->state == Buffer::READ) b->state = Buffer::FREE;
    return true;
}

/* ------------------------------------------------ the video stream ------------------------------------------------ */

namespace {

/* The kernel's interface for the caches of ION buffers (linux/msm_ion.h). */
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
constexpr unsigned long kIonCustom = _IOWR('I', 6, IonCustom), kIonInvalidate = _IOWR('M', 1, IonFlush);

}  // namespace

VideoPictures::~VideoPictures() {
    stop();
    if (mIon >= 0) close(mIon);
}

void VideoPictures::start(int width, int height, Release release) {
    stop();
    std::lock_guard<std::mutex> hold(mLock);
    if (mIon < 0) mIon = ::open("/dev/ion", O_RDONLY | O_CLOEXEC);
    mWidth = width;
    mHeight = height;
    mRelease = std::move(release);
    mOn = true;
    mReturner = std::thread(&VideoPictures::returnThem, this);
}

void VideoPictures::stop() {
    {
        std::lock_guard<std::mutex> hold(mLock);
        mOn = false;
        for (const Frame &f : mFrames) mUsed.push_back(f.description);
        mFrames.clear();
        mUsedCame.notify_all();
        mCame.notify_all();
    }
    if (mReturner.joinable()) mReturner.join();
    for (const auto &m : mMappings) munmap(m.second.data, m.second.size);
    mMappings.clear();
}

void VideoPictures::arrive(const camera_memory_t *data, unsigned index) {
    typedef android::VideoNativeHandleMetadata Description;
    if (!data || !data->data || data->size < (index + 1) * sizeof(Description)) return;
    const Description *d = (const Description *)data->data + index;
    const native_handle_t *h = d->pHandle;
    /* the driver's handle: the buffer, where the picture starts in it, its bytes */
    const bool good = h && h->numFds >= 1 && h->numInts >= 2 && h->data[1] == 0;
    std::lock_guard<std::mutex> hold(mLock);
    if (mOn) mFrames.push_back({d, good ? h->data[0] : -1, good ? (size_t)h->data[2] : 0});
    mCame.notify_all();
}

/*
 * Brief: lets the driver have pictures again.
 * Params: used - what came with them.
 * Returns: nothing, that happens later.
 */
void VideoPictures::giveBack(const std::vector<const void *> &used) {
    std::lock_guard<std::mutex> hold(mLock);
    mUsed.insert(mUsed.end(), used.begin(), used.end());
    mUsedCame.notify_all();
}

/* Brief: the life of the thread that gives pictures back. Params: none. Returns: after stop(), when all are back. */
void VideoPictures::returnThem() {
    std::unique_lock<std::mutex> hold(mLock);
    while (true) {
        mUsedCame.wait(hold, [this] { return !mUsed.empty() || !mOn; });
        if (mUsed.empty()) return;
        const void *frame = mUsed.front();
        mUsed.pop_front();
        hold.unlock();
        mRelease(frame);
        hold.lock();
    }
}

void VideoPictures::rest() {
    std::vector<const void *> late;
    {
        std::lock_guard<std::mutex> hold(mLock);
        while (mFrames.size() > 1) {
            late.push_back(mFrames.front().description);
            mFrames.pop_front();
        }
    }
    if (!late.empty()) giveBack(late);
}

/*
 * Brief: finds the buffer of a picture in our memory, or maps it. The driver uses the same few again and again.
 * Params: frame - the picture.
 * Returns: its address, NULL if it can't be mapped.
 */
uint8_t *VideoPictures::map(const Frame &frame) {
    struct stat s;
    if (fstat(frame.fd, &s)) return nullptr;
    /* All buffers have the same inode in old kernels; then only the descriptor tells them apart. */
    Mapping &m = mMappings[(uint64_t)s.st_ino << 32 | (uint32_t)frame.fd];
    if (m.data && m.size == frame.size) return m.data;
    if (m.data) munmap(m.data, m.size);
    void *data = mmap(nullptr, frame.size, PROT_READ, MAP_SHARED, frame.fd, 0);
    m = {data == MAP_FAILED ? nullptr : (uint8_t *)data, frame.size};
    return m.data;
}

bool VideoPictures::next(int ms, const std::function<void(const Picture &)> &use) {
    std::vector<const void *> late;
    Frame frame;
    {
        std::unique_lock<std::mutex> hold(mLock);
        if (!mCame.wait_for(hold, std::chrono::milliseconds(ms), [this] { return !mFrames.empty() || !mOn; }) || mFrames.empty())
            return false;
        frame = mFrames.back();
        mFrames.pop_back();
        for (const Frame &f : mFrames) late.push_back(f.description);
        mFrames.clear();
    }
    if (!late.empty()) giveBack(late);
    /* As the video encoder wants it: rows of a multiple of 128 bytes, the colors after a multiple of 32 rows. */
    const int stride = (mWidth + 127) & ~127, rows = (mHeight + 31) & ~31;
    uint8_t *data = frame.size >= (size_t)stride * rows * 3 / 2 ? map(frame) : nullptr;
    if (data) {
        IonFlush flush = {nullptr, frame.fd, data, 0, (unsigned int)frame.size};
        IonCustom custom = {(unsigned int)kIonInvalidate, (unsigned long)&flush};
        if (ioctl(mIon, kIonCustom, &custom)) ALOGE("can't look at a picture of the video: %s", strerror(errno));
        Picture picture;
        picture.y = data;
        picture.uv = data + stride * rows;
        picture.yStride = picture.uvStride = stride;
        picture.width = mWidth;
        picture.height = mHeight;
        picture.vFirst = false;
        use(picture);
    }
    giveBack({frame.description});
    return data != nullptr;
}

}  // namespace camera3
