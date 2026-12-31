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
 * as uncompressed YUV 4:2:2 frames and leaves the merge to the camera app. These functions do that merge: align the frames, blend them with
 * smooth well-exposedness weights (exposure fusion) and encode one JPEG.
 */

#pragma once

#include <stddef.h>
#include <stdint.h>

#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace hdr {

/*
 * An allocator that leaves plain numbers as they are instead of setting them to 0: the
 * buffers of a photo are always written completely, and clearing them first costs time.
 */
template <typename T>
struct RawAllocator : std::allocator<T> {
    template <typename U> struct rebind { using other = RawAllocator<U>; };
    RawAllocator() = default;
    template <typename U> RawAllocator(const RawAllocator<U> &) {}
    /*
     * Brief: construct one element.
     * Params: p - where; a - what from, if anything.
     * Returns: nothing.
     */
    template <typename U, typename... A> void construct(U *p, A &&...a) {
        if constexpr (sizeof...(A) == 0)
            ::new ((void *)p) U;
        else
            ::new ((void *)p) U(std::forward<A>(a)...);
    }
};
template <typename T> using Buffer = std::vector<T, RawAllocator<T>>;

/* An image in planar YUV 4:2:0 (I420), even width and height. */
struct Frame {
    int width = 0;
    int height = 0;
    Buffer<uint8_t> y;  /* width * height */
    Buffer<uint8_t> u;  /* (width / 2) * (height / 2) */
    Buffer<uint8_t> v;  /* (width / 2) * (height / 2) */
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
    std::vector<Buffer<uint8_t>> mTb, mEb;         /* per level threshold/exclusion bitmaps */
    /* Full-resolution patch of the reference for the final one-pixel refinement. */
    int mPx = 0, mPy = 0, mPw = 0, mPh = 0;
    Buffer<uint8_t> mPtb, mPeb;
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
     * Brief: average the sums, reduce what noise is left and hand the result over
     *        (the merger is empty afterwards).
     * Params: out - receives the merged image; lift - also balance the colours a little and
     *         open up the shadows that much, the look of the night mode. With 0 the result
     *         looks like a single photo, with less noise; faces - see neutralizeCast().
     * Returns: how many frames went into the merge.
     */
    int finish(Frame *out, double lift, bool faces = false, int iso = 0);

    /*
     * Brief: like finish(), but only the average, without any noise reduction or look.
     * Params: out - receives the merged image.
     * Returns: how many frames went into the merge.
     */
    int average(Frame *out);

    /*
     * Brief: shift of a frame that doesn't go into the sums, like one at another exposure.
     * Params: f - the frame; dx/dy - out: see Aligner::shiftOf().
     * Returns: nothing.
     */
    void shiftOf(const Frame &f, int *dx, int *dy) const { mAligner.shiftOf(f, dx, dy); }

  private:
    /*
     * Brief: add one tile of a frame to the sums.
     * Params: f - the frame; still - per LOW x LOW block of the reference, 0 where something moved; sx/sy - the
     *         tile's shift; c0/c1/from/to - its rows and columns, in blocks of 2x2 pixels; rest - room for a
     *         row of such blocks.
     * Returns: nothing.
     */
    void addTile(const Frame &f, const Buffer<uint8_t> &still, int sx, int sy, int c0, int c1, int from, int to,
                 uint8_t *rest);

    Frame mRef;
    Aligner mAligner;
    int mFrames = 0;
    Buffer<uint16_t> mSumY, mSumU, mSumV;       /* per pixel / chroma sample */
    Buffer<uint8_t> mCount;                     /* frames used, per 2x2 block */
    Buffer<uint8_t> mLow;                       /* the reference's luma, a mean per 8x8 pixels */
    Buffer<uint8_t> mLeast, mMost;              /* per pixel, the darkest and the brightest of all frames */
};

/*
 * Brief: local tone mapping of a night shot: each area is brightened by a gain
 *        chosen from its edge-aware surroundings (dark areas up to NIGHT_MAX_GAIN,
 *        bright ones barely), so shadows open up and textures keep their contrast.
 *        NightMerger::finish() and fuse() run it.
 * Params: img - the image, changed in place; lift - strength of the shadow curve
 *         (the gain of surroundings b on 0..1 is 1 + lift * (1 - b)^3).
 * Returns: nothing.
 */
void nightToneMap(Frame *img, double lift);

/*
 * Brief: chroma noise reduction: cross-bilateral smoothing of U and V guided by
 *        the luma, so colour blotches average out without bleeding across edges.
 *        A second pass at an eighth of the size takes care of faint patches that
 *        are a hundred pixels wide.
 * Params: img - the image, changed in place; radius - chroma samples each way
 *         (1..16, one chroma sample = 2 pixels); sigma - luma difference at
 *         which two areas stop sharing colour, less in clean pictures; iso - the sensitivity it was taken with, 0 if not known.
 * Returns: nothing.
 */
void smoothChroma(Frame *img, int radius, double sigma, int iso = 0);

/*
 * Brief: read the sensitivity from a photo's EXIF data.
 * Params: jpeg - the file; size - its bytes.
 * Returns: the ISO value, 0 if there is none.
 */
int jpegIso(const uint8_t *jpeg, size_t size);

/*
 * Brief: light automatic white balance: measures the colour cast of the
 *        midtones (grey world) and removes a share of it, scaled by brightness.
 * Params: img - the image, changed in place; strength - share removed (0..1,
 *         0 only measures); castU/castV - out (may be null): the measured
 *         mean U/V offsets from neutral; faces - the picture probably shows a face from
 *         close by, whose colour isn't a cast.
 * Returns: nothing.
 */
void neutralizeCast(Frame *img, double strength, int *castU, int *castV, bool faces = false);

/*
 * Brief: take a part of the orange away that lamps give a picture. neutralizeCast() goes by the average colour, and that says
 *        little if something blue, like a screen, is in the picture, too. Here only the warm areas count, and only they change.
 *        For dim light only: in daylight, orange things are really orange.
 * Params: img - changed in place; strength - share of the warm areas' cast to take away, 0 to 1.
 * Returns: the share that was taken away in the end, less if only a small part of the picture is warm.
 */
double coolLamps(Frame *img, double strength);

/*
 * Brief: replace dead pixels of the sensor, which are dark in every picture, by what is around them.
 * Params: img - a picture in the sensor's full size, changed in place; at - their places, x and y.
 * Returns: nothing.
 */
void replaceDead(Frame *img, const std::vector<std::pair<int, int>> &at);

/*
 * Brief: bring skin closer to its natural hue. Lamps, screens and the camera turn parts of a face violet,
 *        pink or green; skin of all people only differs in brightness and strength of colour, hardly in hue.
 *        Strong colours and everything that isn't near that hue stay as they are.
 * Params: img - the image, changed in place.
 * Returns: nothing.
 */
void naturalSkin(Frame *img);

/*
 * Brief: exchange the camera's brightness curve for an even one, for photos of a series that an app merges. The camera's own is very
 *        steep in dark areas and flat in bright ones, for red, green and blue one by one: the same wall is orange in one picture of the series
 *        and red in the next darker one, and the merged photo gets red and grey patches. With an even curve, a colour stays
 *        the same whatever the exposure is.
 * Params: img - the image, changed in place.
 * Returns: nothing.
 */
void evenLight(Frame *img);

/*
 * Brief: estimate the luma noise level of an image (robust to texture).
 * Params: img - the image.
 * Returns: the noise standard deviation in luma levels (0 if unknown).
 */
double estimateNoise(const Frame &img);

/*
 * Brief: multi-scale luma noise reduction: the blotchy noise a few pixels wide
 *        is smoothed at half and quarter resolution (edge-preserving, range set
 *        from each level's measured noise, for every brightness) and only the
 *        changes are added back. The grain of single pixels is only softened, so
 *        fine detail stays.
 * Params: img - the image, changed in place; strength - filter range in units
 *         of the measured noise (0 turns it off; ~1.5-3 is useful); iso - the sensitivity it was taken with, 0 if not
 *         known: pictures with a low one are hardly touched.
 * Returns: nothing.
 */
void denoiseLuma(Frame *img, double strength, int iso = 0);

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
 *        clipping and the +2 EV frame near black. The frames are
 *        blended in one light scale learned from the bracket itself, for each
 *        colour. The whole picture gets a brightness that suits all of it (the
 *        camera mostly looks at the middle), the highlights are rolled off with
 *        a smooth curve that ends where the scene's brightest areas are, and the
 *        shadows are lifted locally.
 * Params: frames/count - the bracket (same size; the dark one may be changed), in the order -2, 0, +2 EV
 *         when count is 3, a dark one and the 0 EV one when it is 2 (any other count copies frames[0]); dx/dy -
 *         offsets from align(); out - receives the fused image; info - if not
 *         null, receives what was measured, for the log; lift - how much the
 *         shadows are lifted (see nightToneMap), 0 leaves them alone; punch - how steeply bright areas
 *         rise towards white: 1 like the camera's own curve, 0 keeps them as dark as possible; most - the
 *         largest share of the +2 EV frame in dark areas: less than 1 if the 0 EV one is itself merged from
 *         several, so that all of them help against the noise; deepest - if not null, a much darker picture than
 *         frames[0], for windows and lamps that are white in that one, too; deepX/deepY - its offsets;
 *         open/hold - every area gets its own exposure, as if somebody held back the sky and gave the ground more light:
 *         how much the brightness of dark and of bright areas is evened out, 0 = not at all, 1 = dark ones all alike,
 *         bright ones as much as it takes to show them; exposure - of the whole picture, 1 = the usual; day - 1 by
 *         daylight, 0 by the light of lamps: those keep their soft light, unless there is a window by day.
 * Returns: nothing.
 */
struct FuseInfo {
    double range = 1;        /* the scene's bright end in linear light; 1 is the white of the 0 EV frame */
    double bright = 0;       /* share of the picture that is brighter than that white, 0..1 */
    double gain = 1;         /* how much brighter the whole picture was made, in linear light */
    double crisp = 1;        /* how strong edges are in the +2 EV frame, compared with the 0 EV one */
    bool late = false;       /* the dark frame was as bright as the 0 EV one and didn't count */
};
void fuse(Frame *frames, int count, const int *dx, const int *dy, Frame *out, FuseInfo *info = nullptr,
          double lift = 0,
          double punch = 0.3, double most = 1,
          const Frame *deepest = nullptr, int deepX = 0, int deepY = 0,
          double open = 0, double hold = 1, double exposure = 1, double day = 1);

/*
 * Brief: give a picture that needs no merging the overall brightness that fuse() would give it.
 * Params: img - the image, changed in place; exposure - as for fuse().
 * Returns: how much brighter it was made, in linear light.
 */
double balance(Frame *img, double exposure = 1);

/*
 * Brief: how much of a picture is so bright that a darker one would show more.
 * Params: img - the image.
 * Returns: the share of clipped pixels, 0..1.
 */
double clippedShare(const Frame &img);

/*
 * Brief: how bright a picture is, for comparing two exposures of the same scene.
 * Params: img - the picture.
 * Returns: the mean of its luma, 0 to 255.
 */
double brightness(const Frame &img);

/* What the EXIF of a merged (HDR / night) shot says. */
struct ExifInfo {
    int rotation = 0;        /* clockwise degrees the image must be turned for display */
    std::string make;        /* e.g. "SAMSUNG" (left out when empty) */
    std::string model;       /* e.g. "SM-N9005" (left out when empty) */
    std::string dateTime;    /* "YYYY:MM:DD HH:MM:SS", local time (left out when empty) */
    int shutter = 0;         /* exposure time of each frame, 1/x s (0: not known) */
    int iso = 0;             /* sensitivity (0: not known) */
    int exposureBias = 0;    /* exposure compensation in tenths of an EV */
    int fNumber = 0;         /* aperture in hundredths, e.g. 220 (0: not known) */
    int focalLength = 0;     /* in hundredths of a millimetre (0: not known) */
    int focalLength35 = 0;   /* in millimetres of a 35 mm camera (0: not known) */
    bool flash = false;      /* the lamp was on */
    int whiteBalance = 0;    /* 0 automatic, 1 chosen by hand */
    bool location = false;   /* the next four are known */
    double latitude = 0;     /* degrees, north is positive */
    double longitude = 0;    /* degrees, east is positive */
    double altitude = 0;     /* metres above sea level */
    long gpsTime = 0;        /* seconds since 1970 UTC (0: not known) */
    std::string gpsMethod;   /* how the location was found, e.g. "GPS" (left out when empty) */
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
