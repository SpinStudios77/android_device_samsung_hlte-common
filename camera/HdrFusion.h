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
 * HDR still capture for the Note 3 camera HAL.
 *
 * In Samsung's HDR shot mode the stock HAL returns an AE bracket (-2, 0, +2 EV)
 * as three uncompressed YUV 4:2:2 frames and leaves the merge to the camera
 * app. These functions do that merge: align the frames, blend them with
 * smooth well-exposedness weights (exposure fusion) and encode one JPEG.
 */

#pragma once

#include <stddef.h>
#include <stdint.h>

#include <vector>

namespace hdr {

/* An image in planar YUV 4:2:0 (I420), even width and height. */
struct Frame {
    int width = 0;
    int height = 0;
    std::vector<uint8_t> y;  /* width * height */
    std::vector<uint8_t> u;  /* (width / 2) * (height / 2) */
    std::vector<uint8_t> v;  /* (width / 2) * (height / 2) */
};

/*
 * Brief: copy one HAL frame (YUV 4:2:2 semi-planar, Cb first: NV16) into a Frame.
 * Params: data/size - the HAL buffer; width/height - picture size (even).
 *         out - receives the I420 copy (chroma rows averaged in pairs).
 * Returns: true on success, false if the buffer is too small for the size.
 */
bool copyNv16(const uint8_t *data, size_t size, int width, int height, Frame *out);

/*
 * Brief: estimate the translation of each frame relative to a reference frame,
 *        with median threshold bitmaps (exposure independent).
 * Params: frames/count - the bracket; ref - index of the reference frame;
 *         dx/dy - out, per frame: offset to add to output coordinates to read
 *         that frame (even numbers; 0 for the reference).
 * Returns: nothing.
 */
void align(const Frame *frames, int count, int ref, int *dx, int *dy);

/*
 * Brief: exposure fusion of an aligned bracket, guided by the 0 EV frame: it is
 *        kept in the midtones, the -2 EV frame replaces it smoothly near
 *        clipping and the +2 EV frame near black.
 * Params: frames/count - the bracket (same size), in the order -2, 0, +2 EV
 *         when count is 3 (any other count copies frames[0]);
 *         dx/dy - offsets from align(); out - receives the fused image.
 * Returns: nothing.
 */
void fuse(const Frame *frames, int count, const int *dx, const int *dy, Frame *out);

/*
 * Brief: encode a Frame as a baseline JPEG (4:2:0) with an EXIF orientation tag.
 * Params: img - the image; quality - 1..100; rotation - clockwise degrees the
 *         image must be turned for display (0, 90, 180, 270);
 *         jpeg - receives the file bytes.
 * Returns: true on success.
 */
bool encodeJpeg(const Frame &img, int quality, int rotation, std::vector<uint8_t> *jpeg);

}  // namespace hdr
