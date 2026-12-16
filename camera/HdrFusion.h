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

#include <string>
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
 * Translation estimator against one reference frame, with median threshold
 * bitmaps (exposure independent) on a luma pyramid. The reference is
 * prepared once and any number of frames can then be measured against it.
 */
class Aligner {
  public:
    /*
     * Brief: prepare a reference frame (its pyramid and bitmaps).
     * Params: ref - the reference (only its luma is read; it may be freed afterwards).
     * Returns: nothing.
     */
    void setReference(const Frame &ref);

    /*
     * Brief: shift of a frame relative to the reference.
     * Params: f - the frame (same size as the reference); dx/dy - out: offset to add
     *         to reference coordinates to read the same scene point in f, to the
     *         pixel (0 when the reference is too flat to measure).
     * Returns: nothing.
     */
    void shiftOf(const Frame &f, int *dx, int *dy) const;

  private:
    int mLevels = 0;
    bool mFlat = true;
    std::vector<int> mW, mH;                       /* per level size */
    std::vector<std::vector<uint8_t>> mTb, mEb;    /* per level threshold/exclusion bitmaps */
    /* Full-resolution patch of the reference for the final one-pixel refinement. */
    int mPx = 0, mPy = 0, mPw = 0, mPh = 0;
    std::vector<uint8_t> mPtb, mPeb;
};

/*
 * Multi-frame noise reduction ("night" shots): frames taken at the same
 * exposure are aligned to the first one and averaged, with areas that moved
 * left out (ghost rejection), then the chroma gets a light edge-aware
 * smoothing and the shadows are opened up (nightToneMap). Frames are added as
 * they arrive, so only the first frame and the running sums are kept.
 */
class NightMerger {
  public:
    /*
     * Brief: start a merge with its reference (first) frame.
     * Params: ref - the reference, moved in.
     * Returns: nothing.
     */
    void start(Frame &&ref);

    /*
     * Brief: align one more frame to the reference and add it to the sums.
     * Params: f - a frame of the same size.
     * Returns: the frame's shift, for logging (dx, dy).
     */
    void add(const Frame &f, int *dx, int *dy);

    /*
     * Brief: average the sums, smooth the chroma noise and hand the result over
     *        (the merger is empty afterwards).
     * Params: out - receives the merged image.
     * Returns: how many frames went into the merge.
     */
    int finish(Frame *out);

  private:
    Frame mRef;
    Aligner mAligner;
    int mFrames = 0;
    std::vector<uint16_t> mSumY, mSumU, mSumV;  /* per pixel / chroma sample */
    std::vector<uint8_t> mCount;                /* frames used, per 2x2 block */
};

/*
 * Brief: local tone mapping of a night shot: each area is brightened by a gain
 *        chosen from its edge-aware surroundings (dark areas up to NIGHT_MAX_GAIN,
 *        bright ones barely), so shadows open up and textures keep their contrast.
 *        NightMerger::finish() runs it; exposed for the host preview tool.
 * Params: img - the image, changed in place; lift - strength of the shadow curve
 *         (the gain of surroundings b on 0..1 is 1 + lift * (1 - b)^3).
 * Returns: nothing.
 */
void nightToneMap(Frame *img, double lift);

/*
 * Brief: chroma noise reduction: cross-bilateral smoothing of U and V guided by
 *        the luma, so colour blotches average out without bleeding across edges.
 * Params: img - the image, changed in place; radius - chroma samples each way
 *         (1..16, one chroma sample = 2 pixels); sigma - luma difference at
 *         which two areas stop sharing colour.
 * Returns: nothing.
 */
void smoothChroma(Frame *img, int radius, double sigma);

/*
 * Brief: light automatic white balance: measures the colour cast of the
 *        midtones (grey world) and removes a share of it, scaled by brightness.
 * Params: img - the image, changed in place; strength - share removed (0..1,
 *         0 only measures); castU/castV - out (may be null): the measured
 *         mean U/V offsets from neutral.
 * Returns: nothing.
 */
void neutralizeCast(Frame *img, double strength, int *castU, int *castV);

/*
 * Brief: estimate the luma noise level of an image (robust to texture).
 * Params: img - the image.
 * Returns: the noise standard deviation in luma levels (0 if unknown).
 */
double estimateNoise(const Frame &img);

/*
 * Brief: multi-scale luma noise reduction: the blotchy noise a few pixels wide
 *        is smoothed at half and quarter resolution (edge-preserving, range set
 *        from each level's measured noise) and only the changes are added back,
 *        so fine detail is untouched.
 * Params: img - the image, changed in place; strength - filter range in units
 *         of the measured noise (0 turns it off; ~1.5-3 is useful).
 * Returns: nothing.
 */
void denoiseLuma(Frame *img, double strength);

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
 *        clipping and the +2 EV frame near black. The frames are blended in
 *        one brightness scale learned from the bracket itself, highlights are
 *        rolled off with a smooth curve and the shadows lifted locally.
 * Params: frames/count - the bracket (same size), in the order -2, 0, +2 EV
 *         when count is 3 (any other count copies frames[0]);
 *         dx/dy - offsets from align(); out - receives the fused image.
 * Returns: nothing.
 */
void fuse(const Frame *frames, int count, const int *dx, const int *dy, Frame *out);

/* What the EXIF of a merged (HDR / night) shot says. */
struct ExifInfo {
    int rotation = 0;        /* clockwise degrees the image must be turned for display */
    std::string make;        /* e.g. "SAMSUNG" (left out when empty) */
    std::string model;       /* e.g. "SM-N9005" (left out when empty) */
    std::string dateTime;    /* "YYYY:MM:DD HH:MM:SS", local time (left out when empty) */
    bool thumbnail = true;   /* embed a 512-pixel-wide JPEG thumbnail, as the camera does */
};

/*
 * Brief: encode a Frame as a baseline JPEG (4:2:0) with an EXIF block like the
 *        camera's own: make, model, date and time, orientation, pixel size and
 *        a thumbnail (gallery apps show that one first).
 * Params: img - the image; quality - 1..100; exif - what the EXIF says;
 *         jpeg - receives the file bytes.
 * Returns: true on success.
 */
bool encodeJpeg(const Frame &img, int quality, const ExifInfo &exif, std::vector<uint8_t> *jpeg);

/*
 * Brief: encode a Frame as a baseline JPEG (4:2:0) carrying over the original
 *        file's APPn and COM segments byte for byte (EXIF with its thumbnail,
 *        maker data), for re-encoding a processed camera JPEG.
 * Params: img - the image; quality - 1..100; orig/origSize - the original JPEG;
 *         jpeg - receives the file bytes.
 * Returns: true on success.
 */
bool recodeJpeg(const Frame &img, int quality, const uint8_t *orig, size_t origSize,
                std::vector<uint8_t> *jpeg);

/*
 * Brief: decode a camera JPEG (YCbCr 4:2:0 or 4:2:2, even size) into a Frame
 *        without colour conversion (4:2:2 chroma rows are averaged in pairs).
 * Params: data/size - the JPEG; out - receives the image.
 * Returns: false for other layouts or a broken file.
 */
bool decodeJpeg(const uint8_t *data, size_t size, Frame *out);

}  // namespace hdr
