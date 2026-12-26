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
 * Noise reduction for videos while they are recorded. Every picture is compared
 * with the one before (as it was after this filter): what stays the same is
 * averaged over time, which takes the noise away and keeps every detail, what
 * moves is left alone. The pictures are changed in the camera's own buffers, on
 * their way to the encoder, so nothing gets copied.
 *
 * In good light there is next to no noise. The filter then only measures now
 * and then, and does nothing else.
 */

#pragma once

#include <stddef.h>
#include <stdint.h>

#include <map>
#include <vector>

namespace hdr {

class VideoDenoiser {
  public:
    ~VideoDenoiser();

    /*
     * Brief: start with a new recording.
     * Params: width/height - size of the pictures; anything above 1920 x 1088 is left alone, the
     *         processor has no time for more.
     * Returns: nothing.
     */
    void start(int width, int height);

    /*
     * Brief: forget the recording and give all memory back.
     * Params: none.
     * Returns: nothing.
     */
    void stop();

    /*
     * Brief: clean a picture, in place. It lies in memory like the video encoder wants it: brightness, rows
     *        128 bytes aligned, then colours (Cb and Cr alternating) from a multiple of 32 rows on.
     * Params: fd - the ION buffer; size - its bytes.
     * Returns: nothing.
     */
    void frame(int fd, size_t size);

  private:
    /*
     * Brief: find the buffer in our memory, or map it. The camera only uses a few, again and again.
     * Params: fd - the buffer; size - its bytes.
     * Returns: its address, NULL if it can't be mapped.
     */
    uint8_t *map(int fd, size_t size);

    /*
     * Brief: make the processor's cache and the memory agree.
     * Params: fd/data/size - the buffer; before - true before the first look at a new picture, false after the changes.
     * Returns: nothing.
     */
    void sync(int fd, uint8_t *data, size_t size, bool before);

    struct Mapping {
        uint8_t *data;
        size_t size;
    };

    int mWidth = 0, mHeight = 0, mStride = 0, mRows = 0;
    int mIon = -1;
    std::map<uint64_t, Mapping> mBuffers;  /* by the buffer's inode, file descriptors change */
    std::vector<uint8_t> mBefore;          /* the picture before, after the filter */
    bool mHave = false;                    /* there is one */
    bool mOn = false;                      /* the filter works, there is enough noise */
    int mCount = 0;                        /* pictures since the last measurement while it doesn't */
    double mNoise = 0;                     /* standard deviation in levels, slowly following */
    int mFrames = 0, mCleaned = 0;         /* for the log */
    double mTime = 0;                      /* milliseconds spent on the cleaned ones */
};

}  // namespace hdr
