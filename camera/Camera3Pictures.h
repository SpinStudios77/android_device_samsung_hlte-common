/*
 * SPDX-FileCopyrightText: 2026 SpinStudios77
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <map>
#include <hardware/camera.h>
#include <hardware/gralloc.h>

#include <condition_variable>
#include <deque>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace camera3 {

/** A picture in memory: brightness values, then pairs of color values with half the width and height. */
struct Picture {
    uint8_t *y = nullptr;
    uint8_t *uv = nullptr;
    int width = 0, height = 0;
    /** bytes from one line to the next, of the brightness and of the color values */
    int yStride = 0, uvStride = 0;
    /** the first of the two color values is V (NV21), not U (NV12) */
    bool vFirst = true;
};

/** The part of a picture that is wanted. All values are even. */
struct Crop {
    int x = 0, y = 0, width = 0, height = 0;
};

/** @return the graphics memory library, which all functions here use; null if there is none */
const gralloc_module_t *gralloc();

/**
 * Makes a buffer of the graphics memory readable or writable for the processor.
 *
 * @param handle the buffer
 * @param write whether it gets written
 * @param width/height its size
 * @param picture receives where everything is
 * @return whether that worked; then unlock() has to follow
 */
bool lock(buffer_handle_t handle, bool write, int width, int height, Picture *picture);

/** Ends the access. @param handle the buffer */
void unlock(buffer_handle_t handle);

/** @param handle a buffer for photos  @return how many bytes fit into it, 0 if it isn't one */
size_t photoRoom(buffer_handle_t handle);

/**
 * Corrects and completes the Exif data of a photo: exposure, manufacturer, fractions of the second.
 *
 * @param jpeg the photo; stays as it is if it has no Exif data
 * @param time exposure time in ns, 0 if not known
 * @param iso ISO value, 0 if not known
 * @param thumbnail whether it may keep its small picture
 */
void completeExif(std::vector<uint8_t> *jpeg, int64_t time, int iso, bool thumbnail);

/**
 * Copies a picture and changes its size and the order of the color values if needed.
 *
 * @param from the picture
 * @param to where to; gets the largest part in the middle of the picture that has its shape
 */
void copy(const Picture &from, const Picture &to);

/**
 * The window into which the old camera driver draws its live picture. The driver asks for buffers, fills them and hands
 * them over. This class owns the buffers and keeps the newest filled one for whoever wants to copy it.
 */
class PreviewWindow {
  public:
    PreviewWindow();
    ~PreviewWindow();

    /** @return what the driver wants to have for set_preview_window() */
    preview_stream_ops_t *ops() { return &mOps.base; }

    /**
     * Waits for a picture that nobody has got yet.
     *
     * @param ms how long at most
     * @param use is called with the picture and its time in ns; it must not keep it
     * @return whether there was one
     */
    bool next(int ms, const std::function<void(const Picture &, int64_t)> &use);

    /** Forgets the pictures that wait. */
    void drop();

    /** Frees the buffers; the driver must not use the window any more. */
    void release();

  private:
    struct Buffer {
        buffer_handle_t handle = nullptr;  /* has to be the first: the driver gets its address */
        enum { FREE, DRIVER, FILLED, READ } state = FREE;
        int stride = 0;
        int64_t time = 0;
    };
    struct Ops {
        preview_stream_ops_t base;
        PreviewWindow *self;
    } mOps;

    static PreviewWindow *of(const preview_stream_ops_t *w) { return ((const Ops *)w)->self; }
    static int dequeue(preview_stream_ops_t *w, buffer_handle_t **buffer, int *stride);
    static int enqueue(preview_stream_ops_t *w, buffer_handle_t *buffer);
    static int cancel(preview_stream_ops_t *w, buffer_handle_t *buffer);
    static int setCount(preview_stream_ops_t *w, int count);
    static int setGeometry(preview_stream_ops_t *w, int width, int height, int format);
    static int setUsage(preview_stream_ops_t *w, int usage);
    static int setTimestamp(preview_stream_ops_t *w, int64_t time);

    /** Makes the buffers, if there are none. mLock has to be held. @return whether there are buffers */
    bool allocate();
    void freeAll();

    std::mutex mLock;
    std::condition_variable mFilled;
    alloc_device_t *mAllocator = nullptr;
    std::vector<Buffer> mBuffers;
    std::deque<Buffer *> mNewest;
    int mCount = 0, mWidth = 0, mHeight = 0, mFormat = 0, mUsage = 0;
    int64_t mTime = 0;
};

/*
 * The pictures of the driver's video stream. The driver only has a few and needs each back soon. They go back from a thread of their
 * own: the driver takes them only when it isn't busy, which takes a quarter of a second at the beginning of a photo.
 */
class VideoPictures {
  public:
    /** Gives a picture back to the driver. @param frame what came with it */
    typedef std::function<void(const void *frame)> Release;

    ~VideoPictures();

    /**
     * Begins with a new video.
     *
     * @param width size of its pictures
     * @param height size of its pictures
     * @param release how to give one back
     */
    void start(int width, int height, Release release);

    /** Gives all pictures back; the driver has to take care of those that still come. */
    void stop();

    /** Gives all pictures but the newest one back, for the time in which nobody wants them. */
    void rest();

    /**
     * Takes a picture from the driver.
     *
     * @param data memory with descriptions of all buffers (VideoNativeHandleMetadata)
     * @param index which one
     */
    void arrive(const camera_memory_t *data, unsigned index);

    /**
     * Waits for a picture and uses the newest one.
     *
     * @param ms how long to wait at most
     * @param use gets the picture, which is only valid during the call
     * @return false if none came
     */
    bool next(int ms, const std::function<void(const Picture &)> &use);

  private:
    struct Frame {
        const void *description;
        int fd;
        size_t size;
    };
    struct Mapping {
        uint8_t *data;
        size_t size;
    };

    uint8_t *map(const Frame &frame);
    void giveBack(const std::vector<const void *> &used);
    void returnThem();

    std::mutex mLock;
    std::condition_variable mCame, mUsedCame;
    std::deque<Frame> mFrames;
    std::deque<const void *> mUsed;         /* on their way back to the driver */
    std::thread mReturner;
    Release mRelease;
    int mWidth = 0, mHeight = 0;
    bool mOn = false;
    int mIon = -1;                          /* for the processor's cache */
    std::map<uint64_t, Mapping> mMappings;  /* only used in next() and after stop() */
};

}  // namespace camera3
