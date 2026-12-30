/*
 * SPDX-FileCopyrightText: 2026 SpinStudios77
 * SPDX-License-Identifier: Apache-2.0
 */

/* What the cameras of the Note 3 can do, and the translation between requests of today's apps and the old camera driver. */

#define LOG_TAG "Camera3"

#include "Camera3Device.h"
#include "Camera3Info.h"

#include <hardware/camera3.h>
#include <log/log.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

#include <algorithm>

namespace camera3 {

typedef std::vector<uint8_t> Bytes;
typedef std::vector<int32_t> Ints;
typedef std::vector<int64_t> Longs;
typedef std::vector<float> Floats;

/** Puts values into the metadata. @param m metadata  @param tag which  @param v values */
template <class T>
static void put(CameraMetadata *m, uint32_t tag, const std::vector<T> &v) {
    if (m->update(tag, v.data(), v.size())) ALOGE("can't set 0x%x", tag);
}

/**
 * One value of the metadata.
 *
 * @param m metadata
 * @param tag which
 * @param otherwise what to return if it isn't there
 * @return the value
 */
static int32_t number(const CameraMetadata &m, uint32_t tag, int32_t otherwise) {
    const camera_metadata_ro_entry e = m.find(tag);
    if (!e.count) return otherwise;
    return e.type == TYPE_BYTE ? e.data.u8[0] : e.type == TYPE_INT32 ? e.data.i32[0] : otherwise;
}

/* A new picture every 1/30 s, with the longest time between two in dim light. */
static constexpr int64_t kFrame = 33333333, kLongestFrame = 142857143;
/* How long the live picture stands still for a photo, about. */
static constexpr int64_t kPhotoPause = 800000000;

/* The modes of the old driver and today's numbers for them. */
struct Mode {
    uint8_t number;
    const char *name;
};
static const Mode kWhite[] = {
        {ANDROID_CONTROL_AWB_MODE_AUTO, "auto"},
        {ANDROID_CONTROL_AWB_MODE_INCANDESCENT, "incandescent"},
        {ANDROID_CONTROL_AWB_MODE_FLUORESCENT, "fluorescent"},
        {ANDROID_CONTROL_AWB_MODE_DAYLIGHT, "daylight"},
        {ANDROID_CONTROL_AWB_MODE_CLOUDY_DAYLIGHT, "cloudy-daylight"},
};
static const Mode kFocus[] = {
        {ANDROID_CONTROL_AF_MODE_AUTO, "auto"},
        {ANDROID_CONTROL_AF_MODE_MACRO, "macro"},
        {ANDROID_CONTROL_AF_MODE_CONTINUOUS_VIDEO, "continuous-video"},
        {ANDROID_CONTROL_AF_MODE_CONTINUOUS_PICTURE, "continuous-picture"},
};
static const Mode kEffects[] = {
        {ANDROID_CONTROL_EFFECT_MODE_OFF, "none"},
        {ANDROID_CONTROL_EFFECT_MODE_MONO, "mono"},
        {ANDROID_CONTROL_EFFECT_MODE_NEGATIVE, "negative"},
        {ANDROID_CONTROL_EFFECT_MODE_SOLARIZE, "solarize"},
        {ANDROID_CONTROL_EFFECT_MODE_SEPIA, "sepia"},
        {ANDROID_CONTROL_EFFECT_MODE_POSTERIZE, "posterize"},
        {ANDROID_CONTROL_EFFECT_MODE_WHITEBOARD, "whiteboard"},
        {ANDROID_CONTROL_EFFECT_MODE_BLACKBOARD, "blackboard"},
        {ANDROID_CONTROL_EFFECT_MODE_AQUA, "aqua"},
};
static const Mode kFlicker[] = {
        {ANDROID_CONTROL_AE_ANTIBANDING_MODE_AUTO, "auto"},
        {ANDROID_CONTROL_AE_ANTIBANDING_MODE_50HZ, "50hz"},
        {ANDROID_CONTROL_AE_ANTIBANDING_MODE_60HZ, "60hz"},
        {ANDROID_CONTROL_AE_ANTIBANDING_MODE_OFF, "off"},
};

/* The library for the exposure counts both in 1/256 powers of two: this is the gain for ISO 100. */
static constexpr int kGain100 = 1188;

void shiftExposure(int steps, int *time, int *gain) {
    /* A half step, the usual time (1/30 s), the longest (1/8 s), and the gains for ISO 100 and 6000. */
    static constexpr int kStep = 128, kUsualTime = 1256, kLongestTime = 768, kMostGain = 2700;
    int more = steps * kStep;
    if (more < 0) {
        const int less = std::min(-more, std::max(0, *gain - kGain100));
        *gain -= less;
        *time += -more - less;
        return;
    }
    const auto longer = [&](int limit) {
        const int part = std::min(more, std::max(0, *time - limit));
        *time -= part;
        more -= part;
    };
    longer(kUsualTime);
    const int part = std::min(more, std::max(0, kMostGain - *gain));
    *gain += part;
    more -= part;
    longer(kLongestTime);
}

int64_t exposureTime(int time) {
    return (int64_t)(1e9 * exp2(-time / 256.0));
}

int isoValue(int gain) {
    return (int)lround(100 * exp2((gain - kGain100) / 256.0));
}

/** @param modes a list from above  @return its numbers */
template <size_t N>
static Bytes numbers(const Mode (&modes)[N]) {
    Bytes b;
    for (const Mode &m : modes) b.push_back(m.number);
    return b;
}

/** @param modes a list from above  @param number today's number  @return the old name, the first one if it isn't known */
template <size_t N>
static const char *name(const Mode (&modes)[N], int number) {
    for (const Mode &m : modes)
        if (m.number == number) return m.name;
    return modes[0].name;
}

/* What an app may set, and what it gets back besides that. */
static const int32_t kRequestKeys[] = {
        ANDROID_COLOR_CORRECTION_ABERRATION_MODE, ANDROID_CONTROL_AE_ANTIBANDING_MODE,
        ANDROID_CONTROL_AE_EXPOSURE_COMPENSATION, ANDROID_CONTROL_AE_LOCK, ANDROID_CONTROL_AE_MODE,
        ANDROID_CONTROL_AE_PRECAPTURE_TRIGGER, ANDROID_CONTROL_AE_REGIONS, ANDROID_CONTROL_AE_TARGET_FPS_RANGE,
        ANDROID_CONTROL_AF_MODE, ANDROID_CONTROL_AF_REGIONS, ANDROID_CONTROL_AF_TRIGGER, ANDROID_CONTROL_AWB_LOCK,
        ANDROID_CONTROL_AWB_MODE, ANDROID_CONTROL_CAPTURE_INTENT, ANDROID_CONTROL_EFFECT_MODE, ANDROID_CONTROL_MODE,
        ANDROID_CONTROL_SCENE_MODE, ANDROID_CONTROL_VIDEO_STABILIZATION_MODE, ANDROID_FLASH_MODE,
        ANDROID_JPEG_GPS_COORDINATES, ANDROID_JPEG_GPS_PROCESSING_METHOD, ANDROID_JPEG_GPS_TIMESTAMP,
        ANDROID_JPEG_ORIENTATION, ANDROID_JPEG_QUALITY, ANDROID_JPEG_THUMBNAIL_QUALITY, ANDROID_JPEG_THUMBNAIL_SIZE,
        ANDROID_LENS_APERTURE, ANDROID_LENS_FILTER_DENSITY, ANDROID_LENS_FOCAL_LENGTH, ANDROID_LENS_FOCUS_DISTANCE,
        ANDROID_LENS_OPTICAL_STABILIZATION_MODE, ANDROID_NOISE_REDUCTION_MODE, ANDROID_SCALER_CROP_REGION,
        ANDROID_SENSOR_EXPOSURE_TIME, ANDROID_SENSOR_FRAME_DURATION, ANDROID_SENSOR_SENSITIVITY,
        ANDROID_SENSOR_TEST_PATTERN_MODE, ANDROID_STATISTICS_FACE_DETECT_MODE,
        ANDROID_STATISTICS_LENS_SHADING_MAP_MODE, ANDROID_STATISTICS_HOT_PIXEL_MAP_MODE, ANDROID_BLACK_LEVEL_LOCK,
};
static const int32_t kMoreResultKeys[] = {
        ANDROID_CONTROL_AE_STATE, ANDROID_CONTROL_AF_STATE, ANDROID_CONTROL_AWB_STATE, ANDROID_FLASH_STATE,
        ANDROID_LENS_FOCUS_RANGE, ANDROID_LENS_STATE, ANDROID_REQUEST_PIPELINE_DEPTH, ANDROID_SENSOR_TIMESTAMP,
        ANDROID_SENSOR_ROLLING_SHUTTER_SKEW, ANDROID_STATISTICS_SCENE_FLICKER,
};

/*
 * Brief: writes down everything about a camera for the apps.
 * Params: c - the camera; its "about" is filled.
 * Returns: nothing.
 */
static void describe(Info *c) {
    CameraMetadata *m = &c->about;
    const bool focus = c->closest > 0;

    /* automatic controls */
    put(m, ANDROID_CONTROL_AVAILABLE_MODES,
        Bytes{ANDROID_CONTROL_MODE_OFF, ANDROID_CONTROL_MODE_AUTO, ANDROID_CONTROL_MODE_USE_SCENE_MODE});
    Bytes exposure{ANDROID_CONTROL_AE_MODE_ON};
    if (c->manual) exposure.push_back(ANDROID_CONTROL_AE_MODE_OFF);
    if (c->flash) {
        exposure.push_back(ANDROID_CONTROL_AE_MODE_ON_AUTO_FLASH);
        exposure.push_back(ANDROID_CONTROL_AE_MODE_ON_ALWAYS_FLASH);
    }
    put(m, ANDROID_CONTROL_AE_AVAILABLE_MODES, exposure);
    put(m, ANDROID_CONTROL_AE_AVAILABLE_ANTIBANDING_MODES, numbers(kFlicker));
    put(m, ANDROID_CONTROL_AE_AVAILABLE_TARGET_FPS_RANGES, Ints{7, 30, 15, 15, 15, 30, 30, 30});
    put(m, ANDROID_CONTROL_AE_COMPENSATION_RANGE, Ints{-4, 4});
    const camera_metadata_rational_t half{1, 2};
    m->update(ANDROID_CONTROL_AE_COMPENSATION_STEP, &half, 1);
    put(m, ANDROID_CONTROL_AE_LOCK_AVAILABLE, Bytes{ANDROID_CONTROL_AE_LOCK_AVAILABLE_TRUE});
    Bytes follow{ANDROID_CONTROL_AF_MODE_OFF};
    if (focus)
        for (uint8_t b : numbers(kFocus)) follow.push_back(b);
    put(m, ANDROID_CONTROL_AF_AVAILABLE_MODES, follow);
    Bytes white = numbers(kWhite);
    /* The template for manual settings has to have it. The old driver goes on by itself then. */
    if (c->manual) white.push_back(ANDROID_CONTROL_AWB_MODE_OFF);
    put(m, ANDROID_CONTROL_AWB_AVAILABLE_MODES, white);
    put(m, ANDROID_CONTROL_AWB_LOCK_AVAILABLE, Bytes{ANDROID_CONTROL_AWB_LOCK_AVAILABLE_TRUE});
    put(m, ANDROID_CONTROL_AVAILABLE_EFFECTS, numbers(kEffects));
    if (c->back) {
        put(m, ANDROID_CONTROL_AVAILABLE_SCENE_MODES,
            Bytes{ANDROID_CONTROL_SCENE_MODE_HDR, ANDROID_CONTROL_SCENE_MODE_NIGHT});
        /* exposure, white balance and focus stay automatic in both */
        put(m, ANDROID_CONTROL_SCENE_MODE_OVERRIDES,
            Bytes{ANDROID_CONTROL_AE_MODE_ON, ANDROID_CONTROL_AWB_MODE_AUTO, ANDROID_CONTROL_AF_MODE_CONTINUOUS_PICTURE,
                  ANDROID_CONTROL_AE_MODE_ON, ANDROID_CONTROL_AWB_MODE_AUTO, ANDROID_CONTROL_AF_MODE_CONTINUOUS_PICTURE});
    } else {
        put(m, ANDROID_CONTROL_AVAILABLE_SCENE_MODES, Bytes{ANDROID_CONTROL_SCENE_MODE_DISABLED});
        put(m, ANDROID_CONTROL_SCENE_MODE_OVERRIDES,
            Bytes{ANDROID_CONTROL_AE_MODE_ON, ANDROID_CONTROL_AWB_MODE_AUTO, ANDROID_CONTROL_AF_MODE_OFF});
    }
    put(m, ANDROID_CONTROL_AVAILABLE_VIDEO_STABILIZATION_MODES, Bytes{ANDROID_CONTROL_VIDEO_STABILIZATION_MODE_OFF});
    put(m, ANDROID_CONTROL_MAX_REGIONS, Ints{1, 0, focus ? 1 : 0});

    /* lens, sensor, flash */
    put(m, ANDROID_FLASH_INFO_AVAILABLE, Bytes{(uint8_t)c->flash});
    if (c->flash) {
        put(m, ANDROID_FLASH_INFO_STRENGTH_DEFAULT_LEVEL, Ints{kTorchUsual});
        put(m, ANDROID_FLASH_INFO_STRENGTH_MAXIMUM_LEVEL, Ints{kTorchMost});
    }
    put(m, ANDROID_LENS_FACING, Bytes{(uint8_t)(c->back ? ANDROID_LENS_FACING_BACK : ANDROID_LENS_FACING_FRONT)});
    put(m, ANDROID_LENS_INFO_AVAILABLE_APERTURES, Floats{c->aperture});
    put(m, ANDROID_LENS_INFO_AVAILABLE_FILTER_DENSITIES, Floats{0});
    put(m, ANDROID_LENS_INFO_AVAILABLE_FOCAL_LENGTHS, Floats{c->focal});
    put(m, ANDROID_LENS_INFO_AVAILABLE_OPTICAL_STABILIZATION, Bytes{ANDROID_LENS_OPTICAL_STABILIZATION_MODE_OFF});
    put(m, ANDROID_LENS_INFO_MINIMUM_FOCUS_DISTANCE, Floats{c->closest});
    put(m, ANDROID_LENS_INFO_HYPERFOCAL_DISTANCE, Floats{focus ? 0.3f : 0.0f});
    put(m, ANDROID_LENS_INFO_FOCUS_DISTANCE_CALIBRATION, Bytes{ANDROID_LENS_INFO_FOCUS_DISTANCE_CALIBRATION_APPROXIMATE});
    put(m, ANDROID_SENSOR_ORIENTATION, Ints{c->orientation});
    put(m, ANDROID_SENSOR_INFO_ACTIVE_ARRAY_SIZE, Ints{0, 0, c->sensor.width, c->sensor.height});
    put(m, ANDROID_SENSOR_INFO_PRE_CORRECTION_ACTIVE_ARRAY_SIZE, Ints{0, 0, c->sensor.width, c->sensor.height});
    put(m, ANDROID_SENSOR_INFO_PIXEL_ARRAY_SIZE, Ints{c->sensor.width, c->sensor.height});
    put(m, ANDROID_SENSOR_INFO_PHYSICAL_SIZE, Floats{c->sensorWidth, c->sensorHeight});
    put(m, ANDROID_SENSOR_INFO_EXPOSURE_TIME_RANGE, Longs{c->shortest, c->longest});
    put(m, ANDROID_SENSOR_INFO_SENSITIVITY_RANGE, Ints{c->isoLeast, c->isoMost});
    put(m, ANDROID_SENSOR_INFO_MAX_FRAME_DURATION, Longs{kLongestFrame});
    put(m, ANDROID_SENSOR_INFO_TIMESTAMP_SOURCE, Bytes{ANDROID_SENSOR_INFO_TIMESTAMP_SOURCE_UNKNOWN});
    put(m, ANDROID_SENSOR_MAX_ANALOG_SENSITIVITY, Ints{std::min(800, c->isoMost)});
    put(m, ANDROID_SENSOR_AVAILABLE_TEST_PATTERN_MODES, Ints{ANDROID_SENSOR_TEST_PATTERN_MODE_OFF});

    /* the driver does all of these by itself */
    put(m, ANDROID_COLOR_CORRECTION_AVAILABLE_ABERRATION_MODES, Bytes{ANDROID_COLOR_CORRECTION_ABERRATION_MODE_FAST,
                                                              ANDROID_COLOR_CORRECTION_ABERRATION_MODE_HIGH_QUALITY});
    put(m, ANDROID_NOISE_REDUCTION_AVAILABLE_NOISE_REDUCTION_MODES,
        Bytes{ANDROID_NOISE_REDUCTION_MODE_OFF, ANDROID_NOISE_REDUCTION_MODE_FAST, ANDROID_NOISE_REDUCTION_MODE_HIGH_QUALITY});
    put(m, ANDROID_STATISTICS_INFO_AVAILABLE_FACE_DETECT_MODES, Bytes{ANDROID_STATISTICS_FACE_DETECT_MODE_OFF});
    put(m, ANDROID_STATISTICS_INFO_MAX_FACE_COUNT, Ints{0});
    put(m, ANDROID_STATISTICS_INFO_AVAILABLE_LENS_SHADING_MAP_MODES, Bytes{ANDROID_STATISTICS_LENS_SHADING_MAP_MODE_OFF});
    put(m, ANDROID_STATISTICS_INFO_AVAILABLE_HOT_PIXEL_MAP_MODES, Bytes{ANDROID_STATISTICS_HOT_PIXEL_MAP_MODE_OFF});
    put(m, ANDROID_SHADING_AVAILABLE_MODES, Bytes{ANDROID_SHADING_MODE_FAST});

    /* sizes */
    Ints streams;
    Longs frames, stalls;
    const auto add = [&](int format, const std::vector<Size> &sizes, int64_t frame, int64_t stall) {
        for (const Size &s : sizes) {
            for (int v : {format, s.width, s.height, (int)ANDROID_SCALER_AVAILABLE_STREAM_CONFIGURATIONS_OUTPUT})
                streams.push_back(v);
            for (int64_t v : {(int64_t)format, (int64_t)s.width, (int64_t)s.height, frame}) frames.push_back(v);
            for (int64_t v : {(int64_t)format, (int64_t)s.width, (int64_t)s.height, stall}) stalls.push_back(v);
        }
    };
    add(HAL_PIXEL_FORMAT_IMPLEMENTATION_DEFINED, c->film, kFrame, 0);
    add(HAL_PIXEL_FORMAT_IMPLEMENTATION_DEFINED, c->video, kFrame, 0);
    add(HAL_PIXEL_FORMAT_YCbCr_420_888, c->film, kFrame, 0);
    add(HAL_PIXEL_FORMAT_YCbCr_420_888, c->merge, kFrame, 0);
    add(HAL_PIXEL_FORMAT_YCbCr_420_888, c->video, kFrame, 0);
    add(HAL_PIXEL_FORMAT_BLOB, c->photo, kFrame, kPhotoPause);
    put(m, ANDROID_SCALER_AVAILABLE_STREAM_CONFIGURATIONS, streams);
    put(m, ANDROID_SCALER_AVAILABLE_MIN_FRAME_DURATIONS, frames);
    put(m, ANDROID_SCALER_AVAILABLE_STALL_DURATIONS, stalls);
    put(m, ANDROID_SCALER_AVAILABLE_MAX_DIGITAL_ZOOM, Floats{c->zoom.back() / 100.0f});
    put(m, ANDROID_SCALER_CROPPING_TYPE, Bytes{ANDROID_SCALER_CROPPING_TYPE_CENTER_ONLY});
    put(m, ANDROID_JPEG_AVAILABLE_THUMBNAIL_SIZES, Ints{0, 0, 176, 144, 320, 240, 512, 288, 512, 384});
    put(m, ANDROID_JPEG_MAX_SIZE, Ints{(int)(c->sensor.width * c->sensor.height * 3 / 2 + sizeof(camera3_jpeg_blob_t))});

    /* the whole */
    put(m, ANDROID_INFO_SUPPORTED_HARDWARE_LEVEL, Bytes{ANDROID_INFO_SUPPORTED_HARDWARE_LEVEL_LIMITED});
    put(m, ANDROID_REQUEST_AVAILABLE_CAPABILITIES,
        c->manual ? Bytes{ANDROID_REQUEST_AVAILABLE_CAPABILITIES_BACKWARD_COMPATIBLE,
                          ANDROID_REQUEST_AVAILABLE_CAPABILITIES_MANUAL_SENSOR,
                          ANDROID_REQUEST_AVAILABLE_CAPABILITIES_READ_SENSOR_SETTINGS}
                  : Bytes{ANDROID_REQUEST_AVAILABLE_CAPABILITIES_BACKWARD_COMPATIBLE});
    put(m, ANDROID_REQUEST_MAX_NUM_OUTPUT_STREAMS, Ints{0, 3, 1});
    put(m, ANDROID_REQUEST_MAX_NUM_INPUT_STREAMS, Ints{0});
    put(m, ANDROID_REQUEST_PIPELINE_MAX_DEPTH, Bytes{6});
    put(m, ANDROID_REQUEST_PARTIAL_RESULT_COUNT, Ints{1});
    put(m, ANDROID_SYNC_MAX_LATENCY, Ints{ANDROID_SYNC_MAX_LATENCY_UNKNOWN});
    Ints keys(std::begin(kRequestKeys), std::end(kRequestKeys));
    if (!c->manual)
        keys.erase(std::remove_if(keys.begin(), keys.end(), [](int k) { return k == (int)ANDROID_SENSOR_EXPOSURE_TIME || k == (int)ANDROID_SENSOR_SENSITIVITY; }), keys.end());
    put(m, ANDROID_REQUEST_AVAILABLE_REQUEST_KEYS, keys);
    keys.insert(keys.end(), std::begin(kMoreResultKeys), std::end(kMoreResultKeys));
    put(m, ANDROID_REQUEST_AVAILABLE_RESULT_KEYS, keys);

    keys.clear();
    const camera_metadata_t *all = m->getAndLock();
    for (size_t i = 0; i < get_camera_metadata_entry_count(all); i++) {
        camera_metadata_ro_entry e;
        if (!get_camera_metadata_ro_entry(all, i, &e)) keys.push_back(e.tag);
    }
    m->unlock(all);
    keys.push_back(ANDROID_REQUEST_AVAILABLE_CHARACTERISTICS_KEYS);
    put(m, ANDROID_REQUEST_AVAILABLE_CHARACTERISTICS_KEYS, keys);
}

/*
 * Brief: the two cameras, once they are needed.
 * Params: none.
 * Returns: both.
 */
static const std::vector<Info> &cameras() {
    static const std::vector<Info> *all = [] {
        auto *v = new std::vector<Info>(2);
        Info &back = (*v)[0], &front = (*v)[1];
        std::vector<int> zoom;
        for (int i = 0; i <= 63; i++) zoom.push_back(i == 63 ? 400 : (int)lroundf(100 * powf(4, i / 63.0f)));

        back.id = 0;
        back.back = back.flash = back.manual = true;
        back.orientation = 90;
        back.sensor = {4128, 3096};
        back.focal = 4.13f;
        back.aperture = 2.2f;
        back.sensorWidth = 4.62f;   /* 1.12 micrometers a pixel */
        back.sensorHeight = 3.47f;
        back.closest = 10;
        back.video = {{1920, 1080}, {1440, 1080}, {1280, 720}, {960, 720}, {800, 480}, {720, 480}, {640, 480},
                      {352, 288}, {320, 240}, {176, 144}};
        back.film = {{3840, 2160}};
        /* Not all of the sensor's 13 MP: that much only comes out of the driver as single photos. */
        back.merge = {{2880, 2160}};
        /* Not 2560x1920 and 1280x960: the driver has them, but gives 4128x2322 instead while it's set up for a video. */
    back.photo = {{4128, 3096}, {4128, 2322}, {3264, 2448}, {3264, 1836}, {2048, 1536}, {2048, 1152},
                      {1920, 1080}, {1280, 720}, {640, 480}};
        back.zoom = zoom;
        back.shortest = 100000;
        back.longest = 125000000;
        back.isoLeast = 100;
        back.isoMost = 6000;    /* Samsung's automatic exposure goes that far in the dark */

        front.id = 1;
        front.back = front.flash = front.manual = false;
        front.orientation = 270;
        front.sensor = {1920, 1080};
        front.focal = 1.85f;
        front.aperture = 2.45f;
        front.sensorWidth = 3.36f;  /* 1.75 micrometers a pixel */
        front.sensorHeight = 1.89f;
        front.closest = 0;
        front.video = {{1920, 1080}, {1440, 1080}, {1280, 720}, {960, 720}, {800, 480}, {720, 480}, {640, 480},
                       {352, 288}, {320, 240}, {176, 144}};
        /* Not 1280x960 and 960x720, the driver would give 1920x1080. */
        front.photo = {{1920, 1080}, {1440, 1080}, {1280, 720}, {640, 480}};
        front.zoom = zoom;
        front.shortest = 100000;
        front.longest = 125000000;
        front.isoLeast = 100;
        front.isoMost = 1600;

        for (Info &c : *v) describe(&c);
        return v;
    }();
    return *all;
}

static constexpr int kCameras = 2;

const Info *info(int id) {
    return id >= 0 && id < kCameras ? &cameras()[id] : nullptr;
}

CameraMetadata defaults(const Info &c, int kind) {
    CameraMetadata m;
    if (kind < CAMERA3_TEMPLATE_PREVIEW || kind > CAMERA3_TEMPLATE_MANUAL || (kind == CAMERA3_TEMPLATE_MANUAL && !c.manual)) return m;
    /* The one for photos without delay is like the one for the live picture. We needn't have it, but Google's Camera Go starts videos with it. */
    const bool video = kind == CAMERA3_TEMPLATE_VIDEO_RECORD || kind == CAMERA3_TEMPLATE_VIDEO_SNAPSHOT;
    const bool manual = kind == CAMERA3_TEMPLATE_MANUAL, focus = c.closest > 0;
    static const uint8_t kIntents[] = {
            0, ANDROID_CONTROL_CAPTURE_INTENT_PREVIEW, ANDROID_CONTROL_CAPTURE_INTENT_STILL_CAPTURE,
            ANDROID_CONTROL_CAPTURE_INTENT_VIDEO_RECORD, ANDROID_CONTROL_CAPTURE_INTENT_VIDEO_SNAPSHOT,
            ANDROID_CONTROL_CAPTURE_INTENT_ZERO_SHUTTER_LAG,
            ANDROID_CONTROL_CAPTURE_INTENT_MANUAL};

    put(&m, ANDROID_CONTROL_CAPTURE_INTENT, Bytes{kIntents[kind]});
    put(&m, ANDROID_CONTROL_MODE, Bytes{(uint8_t)(manual ? ANDROID_CONTROL_MODE_OFF : ANDROID_CONTROL_MODE_AUTO)});
    put(&m, ANDROID_CONTROL_AE_MODE, Bytes{(uint8_t)(manual ? ANDROID_CONTROL_AE_MODE_OFF : ANDROID_CONTROL_AE_MODE_ON)});
    put(&m, ANDROID_CONTROL_AE_LOCK, Bytes{ANDROID_CONTROL_AE_LOCK_OFF});
    put(&m, ANDROID_CONTROL_AE_EXPOSURE_COMPENSATION, Ints{0});
    put(&m, ANDROID_CONTROL_AE_ANTIBANDING_MODE, Bytes{ANDROID_CONTROL_AE_ANTIBANDING_MODE_AUTO});
    put(&m, ANDROID_CONTROL_AE_PRECAPTURE_TRIGGER, Bytes{ANDROID_CONTROL_AE_PRECAPTURE_TRIGGER_IDLE});
    put(&m, ANDROID_CONTROL_AE_TARGET_FPS_RANGE, video ? Ints{30, 30} : Ints{7, 30});
    put(&m, ANDROID_CONTROL_AE_REGIONS, Ints{0, 0, 0, 0, 0});
    put(&m, ANDROID_CONTROL_AWB_MODE, Bytes{(uint8_t)(manual ? ANDROID_CONTROL_AWB_MODE_OFF : ANDROID_CONTROL_AWB_MODE_AUTO)});
    put(&m, ANDROID_CONTROL_AWB_LOCK, Bytes{ANDROID_CONTROL_AWB_LOCK_OFF});
    put(&m, ANDROID_CONTROL_AF_MODE,
        Bytes{(uint8_t)(!focus || manual ? ANDROID_CONTROL_AF_MODE_OFF
                                : video  ? ANDROID_CONTROL_AF_MODE_CONTINUOUS_VIDEO
                                         : ANDROID_CONTROL_AF_MODE_CONTINUOUS_PICTURE)});
    put(&m, ANDROID_CONTROL_AF_TRIGGER, Bytes{ANDROID_CONTROL_AF_TRIGGER_IDLE});
    if (focus) put(&m, ANDROID_CONTROL_AF_REGIONS, Ints{0, 0, 0, 0, 0});
    put(&m, ANDROID_CONTROL_EFFECT_MODE, Bytes{ANDROID_CONTROL_EFFECT_MODE_OFF});
    put(&m, ANDROID_CONTROL_SCENE_MODE,
        Bytes{(uint8_t)(c.back ? ANDROID_CONTROL_SCENE_MODE_HDR : ANDROID_CONTROL_SCENE_MODE_DISABLED)});
    put(&m, ANDROID_CONTROL_VIDEO_STABILIZATION_MODE, Bytes{ANDROID_CONTROL_VIDEO_STABILIZATION_MODE_OFF});
    put(&m, ANDROID_FLASH_MODE, Bytes{ANDROID_FLASH_MODE_OFF});
    put(&m, ANDROID_LENS_APERTURE, Floats{c.aperture});
    put(&m, ANDROID_LENS_FILTER_DENSITY, Floats{0});
    put(&m, ANDROID_LENS_FOCAL_LENGTH, Floats{c.focal});
    put(&m, ANDROID_LENS_FOCUS_DISTANCE, Floats{0});
    put(&m, ANDROID_LENS_OPTICAL_STABILIZATION_MODE, Bytes{ANDROID_LENS_OPTICAL_STABILIZATION_MODE_OFF});
    put(&m, ANDROID_SCALER_CROP_REGION, Ints{0, 0, c.sensor.width, c.sensor.height});
    if (c.manual) put(&m, ANDROID_SENSOR_EXPOSURE_TIME, Longs{kFrame / 2});
    put(&m, ANDROID_SENSOR_FRAME_DURATION, Longs{kFrame});
    if (c.manual) put(&m, ANDROID_SENSOR_SENSITIVITY, Ints{200});
    put(&m, ANDROID_SENSOR_TEST_PATTERN_MODE, Ints{ANDROID_SENSOR_TEST_PATTERN_MODE_OFF});
    const bool still = kind == CAMERA3_TEMPLATE_STILL_CAPTURE;
    put(&m, ANDROID_COLOR_CORRECTION_ABERRATION_MODE,
        Bytes{(uint8_t)(still ? ANDROID_COLOR_CORRECTION_ABERRATION_MODE_HIGH_QUALITY : ANDROID_COLOR_CORRECTION_ABERRATION_MODE_FAST)});
    put(&m, ANDROID_NOISE_REDUCTION_MODE,
        Bytes{(uint8_t)(still ? ANDROID_NOISE_REDUCTION_MODE_HIGH_QUALITY : ANDROID_NOISE_REDUCTION_MODE_FAST)});
    put(&m, ANDROID_STATISTICS_FACE_DETECT_MODE, Bytes{ANDROID_STATISTICS_FACE_DETECT_MODE_OFF});
    put(&m, ANDROID_STATISTICS_LENS_SHADING_MAP_MODE, Bytes{ANDROID_STATISTICS_LENS_SHADING_MAP_MODE_OFF});
    put(&m, ANDROID_STATISTICS_HOT_PIXEL_MAP_MODE, Bytes{ANDROID_STATISTICS_HOT_PIXEL_MAP_MODE_OFF});
    put(&m, ANDROID_BLACK_LEVEL_LOCK, Bytes{ANDROID_BLACK_LEVEL_LOCK_OFF});
    put(&m, ANDROID_JPEG_QUALITY, Bytes{95});
    put(&m, ANDROID_JPEG_THUMBNAIL_QUALITY, Bytes{85});
    put(&m, ANDROID_JPEG_THUMBNAIL_SIZE, Ints{320, 240});
    put(&m, ANDROID_JPEG_ORIENTATION, Ints{0});
    return m;
}

/*
 * Brief: the part of the sensor that an app sees, for zooming.
 * Params: c - the camera; request - the request; x/y/width/height - receive the part.
 * Returns: nothing.
 */
static void visible(const Info &c, const CameraMetadata &request, int *x, int *y, int *width, int *height) {
    *x = *y = 0;
    *width = c.sensor.width;
    *height = c.sensor.height;
    const camera_metadata_ro_entry e = request.find(ANDROID_SCALER_CROP_REGION);
    if (e.count != 4 || e.data.i32[2] <= 0 || e.data.i32[3] <= 0) return;
    /* The driver only zooms into the middle: the part keeps the sensor's shape. */
    *width = std::clamp((int)e.data.i32[2], c.sensor.width * 100 / c.zoom.back(), c.sensor.width);
    *height = (int)((int64_t)*width * c.sensor.height / c.sensor.width);
    *x = (c.sensor.width - *width) / 2;
    *y = (c.sensor.height - *height) / 2;
}

/*
 * Brief: a place in the picture in the way of the old driver.
 * Params: c - the camera; request - the request; tag - whose place.
 * Returns: "(left,top,right,bottom,weight)" with values from -1000 to 1000, or five zeros if there is none.
 */
static std::string place(const Info &c, const CameraMetadata &request, uint32_t tag) {
    static const char kNone[] = "(0,0,0,0,0)";
    const camera_metadata_ro_entry e = request.find(tag);
    if (e.count < 5) return kNone;
    const int32_t *r = e.data.i32;
    if (r[4] <= 0 || r[2] <= r[0] || r[3] <= r[1]) return kNone;
    int x, y, width, height;
    visible(c, request, &x, &y, &width, &height);
    const auto across = [&](int v) { return std::clamp((int)(((int64_t)v - x) * 2000 / width) - 1000, -1000, 1000); };
    const auto down = [&](int v) { return std::clamp((int)(((int64_t)v - y) * 2000 / height) - 1000, -1000, 1000); };
    const int left = across(r[0]), top = down(r[1]), right = across(r[2]), bottom = down(r[3]);
    if (right <= left || bottom <= top) return kNone;
    char text[64];
    snprintf(text, sizeof(text), "(%d,%d,%d,%d,%d)", left, top, right, bottom, std::clamp((int)r[4], 1, 1000));
    return text;
}

bool specialScene(const Info &c, const CameraMetadata &request) {
    const int scene = number(request, ANDROID_CONTROL_SCENE_MODE, 0);
    return c.back && number(request, ANDROID_CONTROL_MODE, ANDROID_CONTROL_MODE_AUTO) == ANDROID_CONTROL_MODE_USE_SCENE_MODE &&
           (scene == ANDROID_CONTROL_SCENE_MODE_HDR || scene == ANDROID_CONTROL_SCENE_MODE_NIGHT);
}

Manual manual(const Info &c, const CameraMetadata &request) {
    Manual m;
    if (!c.manual || specialScene(c, request)) return m;
    const bool off = number(request, ANDROID_CONTROL_MODE, ANDROID_CONTROL_MODE_AUTO) == ANDROID_CONTROL_MODE_OFF;
    if (off || number(request, ANDROID_CONTROL_AE_MODE, ANDROID_CONTROL_AE_MODE_ON) == ANDROID_CONTROL_AE_MODE_OFF) {
        const camera_metadata_ro_entry time = request.find(ANDROID_SENSOR_EXPOSURE_TIME);
        const int64_t ns = std::clamp(time.count ? time.data.i64[0] : kFrame / 2, c.shortest, c.longest);
        const int iso = std::clamp(number(request, ANDROID_SENSOR_SENSITIVITY, 200), c.isoLeast, c.isoMost);
        m.time = (int)lround(-256 * log2(ns / 1e9));
        m.gain = (int)lround(kGain100 + 256 * log2(iso / 100.0));
    }
    if (off || number(request, ANDROID_CONTROL_AF_MODE, ANDROID_CONTROL_AF_MODE_AUTO) == ANDROID_CONTROL_AF_MODE_OFF) {
        const camera_metadata_ro_entry distance = request.find(ANDROID_LENS_FOCUS_DISTANCE);
        m.focus = std::clamp((int)lround(1000 * (distance.count ? distance.data.f[0] : 0.0f) / c.closest), 0, 1000);
    }
    return m;
}

void keepPhotoSettings(const CameraParameters &before, CameraParameters *p) {
    for (const char *key : {CameraParameters::KEY_JPEG_QUALITY, CameraParameters::KEY_JPEG_THUMBNAIL_QUALITY,
                            CameraParameters::KEY_JPEG_THUMBNAIL_WIDTH, CameraParameters::KEY_JPEG_THUMBNAIL_HEIGHT,
                            CameraParameters::KEY_ROTATION, CameraParameters::KEY_GPS_LATITUDE, CameraParameters::KEY_GPS_LONGITUDE,
                            CameraParameters::KEY_GPS_ALTITUDE, CameraParameters::KEY_GPS_TIMESTAMP,
                            CameraParameters::KEY_GPS_PROCESSING_METHOD}) {
        const char *value = before.get(key);
        if (value)
            p->set(key, value);
        else
            p->remove(key);
    }
}

bool steadyPace(const CameraMetadata &request) {
    const camera_metadata_ro_entry fps = request.find(ANDROID_CONTROL_AE_TARGET_FPS_RANGE);
    return fps.count == 2 && (fps.data.i32[0] >= 24 || fps.data.i32[0] == fps.data.i32[1]);
}

void translate(const Info &c, const CameraMetadata &request, CameraParameters *p, bool fixed) {
    const int mode = number(request, ANDROID_CONTROL_MODE, ANDROID_CONTROL_MODE_AUTO);
    const bool automatic = mode != ANDROID_CONTROL_MODE_OFF;

    /* zoom */
    int x, y, width, height;
    visible(c, request, &x, &y, &width, &height);
    const int ratio = c.sensor.width * 100 / width;
    int step = 0;
    while (step + 1 < (int)c.zoom.size() && c.zoom[step + 1] <= ratio + 1) step++;
    p->set(CameraParameters::KEY_ZOOM, step);

    /* exposure */
    const int exposure = automatic ? number(request, ANDROID_CONTROL_AE_MODE, ANDROID_CONTROL_AE_MODE_ON)
                                   : (int)ANDROID_CONTROL_AE_MODE_OFF;
    /* Photos are made of several pictures with other exposures, except with an ISO value. */
    p->set("iso", fixed ? "100" : "auto");
    p->set(CameraParameters::KEY_EXPOSURE_COMPENSATION,
           std::clamp(number(request, ANDROID_CONTROL_AE_EXPOSURE_COMPENSATION, 0), -4, 4));
    p->set(CameraParameters::KEY_AUTO_EXPOSURE_LOCK,
           !fixed && number(request, ANDROID_CONTROL_AE_LOCK, 0) == ANDROID_CONTROL_AE_LOCK_ON ? "true" : "false");
    p->set(CameraParameters::KEY_ANTIBANDING, name(kFlicker, number(request, ANDROID_CONTROL_AE_ANTIBANDING_MODE,
                                                                    ANDROID_CONTROL_AE_ANTIBANDING_MODE_AUTO)));
    p->set(CameraParameters::KEY_METERING_AREAS, place(c, request, ANDROID_CONTROL_AE_REGIONS).c_str());
    const camera_metadata_ro_entry fps = request.find(ANDROID_CONTROL_AE_TARGET_FPS_RANGE);
    if (fps.count == 2) {
        char text[32];
        snprintf(text, sizeof(text), "%d,%d", std::max(7, fps.data.i32[0]) * 1000,
                 fps.data.i32[1] < 30 ? 30000 : std::min(30, fps.data.i32[1]) * 1000);     /* for less, see Device::answerPicture() */
        p->set(CameraParameters::KEY_PREVIEW_FPS_RANGE, text);
    }

    /* flash */
    if (c.flash) {
        const int flash = number(request, ANDROID_FLASH_MODE, ANDROID_FLASH_MODE_OFF);
        const char *text = flash == ANDROID_FLASH_MODE_TORCH ? "torch" : flash == ANDROID_FLASH_MODE_SINGLE ? "on" : "off";
        if (exposure == ANDROID_CONTROL_AE_MODE_ON_AUTO_FLASH) text = "auto";
        if (exposure == ANDROID_CONTROL_AE_MODE_ON_ALWAYS_FLASH) text = "on";
        p->set(CameraParameters::KEY_FLASH_MODE, text);
    }

    /* white balance, focus, effects */
    p->set(CameraParameters::KEY_WHITE_BALANCE, name(kWhite, number(request, ANDROID_CONTROL_AWB_MODE, 1)));
    p->set(CameraParameters::KEY_AUTO_WHITEBALANCE_LOCK,
           number(request, ANDROID_CONTROL_AWB_LOCK, 0) == ANDROID_CONTROL_AWB_LOCK_ON ? "true" : "false");
    if (c.closest > 0) {
        const int focus = automatic ? number(request, ANDROID_CONTROL_AF_MODE, ANDROID_CONTROL_AF_MODE_CONTINUOUS_PICTURE)
                                    : (int)ANDROID_CONTROL_AF_MODE_OFF;
        p->set(CameraParameters::KEY_FOCUS_MODE, focus == ANDROID_CONTROL_AF_MODE_OFF ? "continuous-picture" : name(kFocus, focus));
        p->set(CameraParameters::KEY_FOCUS_AREAS, place(c, request, ANDROID_CONTROL_AF_REGIONS).c_str());
    }
    p->set(CameraParameters::KEY_EFFECT, name(kEffects, number(request, ANDROID_CONTROL_EFFECT_MODE, 0)));
    if (c.back) {
        const int scene = mode == ANDROID_CONTROL_MODE_USE_SCENE_MODE ? number(request, ANDROID_CONTROL_SCENE_MODE, 0) : 0;
        p->set(CameraParameters::KEY_SCENE_MODE, scene == ANDROID_CONTROL_SCENE_MODE_HDR     ? "hdr"
                                                 : scene == ANDROID_CONTROL_SCENE_MODE_NIGHT ? "night"
                                                                                             : "auto");
    }

    /* photos */
    p->set(CameraParameters::KEY_JPEG_QUALITY, std::clamp(number(request, ANDROID_JPEG_QUALITY, 95), 1, 100));
    p->set(CameraParameters::KEY_JPEG_THUMBNAIL_QUALITY, std::clamp(number(request, ANDROID_JPEG_THUMBNAIL_QUALITY, 85), 1, 100));
    const camera_metadata_ro_entry thumb = request.find(ANDROID_JPEG_THUMBNAIL_SIZE);
    if (thumb.count == 2) {
        p->set(CameraParameters::KEY_JPEG_THUMBNAIL_WIDTH, thumb.data.i32[0]);
        p->set(CameraParameters::KEY_JPEG_THUMBNAIL_HEIGHT, thumb.data.i32[1]);
    }
    p->set(CameraParameters::KEY_ROTATION, (number(request, ANDROID_JPEG_ORIENTATION, 0) % 360 + 360) % 360);

    const camera_metadata_ro_entry where = request.find(ANDROID_JPEG_GPS_COORDINATES);
    if (where.count == 3) {
        char text[40];
        snprintf(text, sizeof(text), "%.8f", where.data.d[0]);
        p->set(CameraParameters::KEY_GPS_LATITUDE, text);
        snprintf(text, sizeof(text), "%.8f", where.data.d[1]);
        p->set(CameraParameters::KEY_GPS_LONGITUDE, text);
        snprintf(text, sizeof(text), "%.3f", where.data.d[2]);
        p->set(CameraParameters::KEY_GPS_ALTITUDE, text);
        const camera_metadata_ro_entry when = request.find(ANDROID_JPEG_GPS_TIMESTAMP);
        snprintf(text, sizeof(text), "%lld", when.count ? (long long)when.data.i64[0] : 0);
        p->set(CameraParameters::KEY_GPS_TIMESTAMP, text);
        const camera_metadata_ro_entry how = request.find(ANDROID_JPEG_GPS_PROCESSING_METHOD);
        std::string method = how.count ? std::string((const char *)how.data.u8, strnlen((const char *)how.data.u8, how.count)) : "";
        method.erase(std::remove_if(method.begin(), method.end(), [](char ch) { return ch == ';' || ch == '='; }), method.end());
        p->set(CameraParameters::KEY_GPS_PROCESSING_METHOD, method.c_str());
    } else {
        for (const char *key : {CameraParameters::KEY_GPS_LATITUDE, CameraParameters::KEY_GPS_LONGITUDE,
                                CameraParameters::KEY_GPS_ALTITUDE, CameraParameters::KEY_GPS_TIMESTAMP,
                                CameraParameters::KEY_GPS_PROCESSING_METHOD})
            p->remove(key);
    }
}

CameraMetadata result(const Info &c, const CameraMetadata &request, const States &s, int64_t time, int64_t frame) {
    CameraMetadata m(request);
    int x, y, width, height;
    visible(c, request, &x, &y, &width, &height);
    put(&m, ANDROID_SCALER_CROP_REGION, Ints{x, y, width, height});
    /* Only the visible part of a place counts. */
    for (uint32_t tag : {(uint32_t)ANDROID_CONTROL_AE_REGIONS, (uint32_t)ANDROID_CONTROL_AF_REGIONS}) {
        const camera_metadata_ro_entry e = request.find(tag);
        if (e.count < 5 || e.data.i32[4] <= 0) continue;
        const int32_t *r = e.data.i32;
        const int left = std::max(r[0], x), top = std::max(r[1], y), right = std::min(r[2], x + width),
                  bottom = std::min(r[3], y + height);
        put(&m, tag, right > left && bottom > top ? Ints{left, top, right, bottom, r[4]} : Ints{0, 0, 0, 0, 0});
    }
    put(&m, ANDROID_CONTROL_AF_STATE, Bytes{s.focus});
    put(&m, ANDROID_CONTROL_AE_STATE, Bytes{s.exposure});
    put(&m, ANDROID_CONTROL_AWB_STATE, Bytes{s.white});
    const bool torch = c.flash && number(request, ANDROID_FLASH_MODE, 0) == ANDROID_FLASH_MODE_TORCH;
    put(&m, ANDROID_FLASH_STATE, Bytes{(uint8_t)(!c.flash ? ANDROID_FLASH_STATE_UNAVAILABLE
                                                 : torch || s.flashed ? ANDROID_FLASH_STATE_FIRED
                                                          : ANDROID_FLASH_STATE_READY)});
    const bool moves = s.focus == ANDROID_CONTROL_AF_STATE_PASSIVE_SCAN || s.focus == ANDROID_CONTROL_AF_STATE_ACTIVE_SCAN;
    put(&m, ANDROID_LENS_STATE, Bytes{(uint8_t)(moves ? ANDROID_LENS_STATE_MOVING : ANDROID_LENS_STATE_STATIONARY)});
    put(&m, ANDROID_LENS_FOCUS_DISTANCE, Floats{s.distance});
    put(&m, ANDROID_LENS_FOCUS_RANGE, Floats{s.distance, s.distance});
    put(&m, ANDROID_LENS_APERTURE, Floats{c.aperture});
    put(&m, ANDROID_LENS_FOCAL_LENGTH, Floats{c.focal});
    put(&m, ANDROID_LENS_FILTER_DENSITY, Floats{0});
    put(&m, ANDROID_REQUEST_PIPELINE_DEPTH, Bytes{4});
    put(&m, ANDROID_SENSOR_TIMESTAMP, Longs{time});
    put(&m, ANDROID_SENSOR_FRAME_DURATION, Longs{std::max(frame, s.time)});
    put(&m, ANDROID_SENSOR_ROLLING_SHUTTER_SKEW, Longs{kFrame});
    /* The request's own values would look like measured ones. */
    if (s.time)
        put(&m, ANDROID_SENSOR_EXPOSURE_TIME, Longs{s.time});
    else
        m.erase(ANDROID_SENSOR_EXPOSURE_TIME);
    if (s.iso)
        put(&m, ANDROID_SENSOR_SENSITIVITY, Ints{s.iso});
    else
        m.erase(ANDROID_SENSOR_SENSITIVITY);
    put(&m, ANDROID_STATISTICS_SCENE_FLICKER, Bytes{ANDROID_STATISTICS_SCENE_FLICKER_NONE});
    return m;
}

}  // namespace camera3
