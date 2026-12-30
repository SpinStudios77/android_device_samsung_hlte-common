/*
 * SPDX-FileCopyrightText: 2026 SpinStudios77
 * SPDX-License-Identifier: Apache-2.0
 */

/*
 * Sits between the camera program (libmmcamera2_stats_algorithm.so, which loads "D13QS_libTsAe.so" or the one of another
 * camera module) and Samsung's exposure control, and makes tapping on something work for the exposure.
 *
 * Samsung's library can measure the light of the whole picture or of its middle. The place that an app chooses gets as far as
 * the camera program, which has no use for it. So the wrapper (CameraWrapper.cpp) writes the place into a property. Here the
 * brightness values of the whole picture are made darker or brighter by how the place differs from the rest, before the
 * library looks at them: it then exposes for the place, with everything else (its speed, its limits) as ever.
 *
 * It also keeps photos in the dark usable. The library goes up to ISO 5000, where the camera chip's own noise reduction gives
 * up and nothing but colored dots is left. Now exposures get longer first (1/17 s), and then the picture stays a little darker.
 *
 * And it makes the dark pictures of an HDR photo much darker if something is blown out, like a window by day.
 *
 * For apps that set the exposure themselves (Camera3Device.cpp), it replaces what the library has decided on, and it tells
 * them what the exposure is.
 */
#define LOG_TAG "ExposureHelper"

#include <dlfcn.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include <algorithm>

#include <sys/system_properties.h>

#include <log/log.h>

/* Samsung's library for this camera module, from Android.bp. */
#ifndef REAL_LIBRARY
#define REAL_LIBRARY "/system/vendor/lib/libTsAe.so"
#endif

/* Everything the camera program looks up and that goes straight to Samsung's library. */
#define FORWARDED(F) \
    F(TsAE_ConvergenceSpeed_set) F(TsAE_ExpDiagram_set) F(TsAE_ExposureMode_set) F(TsAE_ExposureValue_set) \
    F(TsAE_FaceDetectionMode_set) F(TsAE_FlashMode_set) F(TsAE_FlickerCompensationMode_set) F(TsAE_ISOSpeedValue_set) \
    F(TsAE_ManualSv_set) F(TsAE_ManualTv_set) F(TsAE_MeteringMode_set) F(TsAE_start) F(TsAE_stop) F(TsAeFlashState_Change) \
    F(TsAeFlash_GetState) F(TsAeFlash_SetState) F(TsAeFrameBuffer_Reset) F(TsAeLibGetVersion) F(TsAeResouce_GetCurrentSceneNumber) \
    F(TsAeResource_FlashGetValue) F(TsAeResource_GetAeEntry) F(TsAeResource_GetAeProperty) F(TsAeResource_GetFlashCon_MainFlash) \
    F(TsAeResource_GetSceneQty) F(TsAeResource_Init) F(TsAeResource_SetConfigData) F(TsAeState_Init) \
    F(TsAe_Adb_Print) F(TsAe_Get_DebugInfo)

/* Their places in the table of addresses; the last four are the functions that are changed here. */
enum {
#define PLACE(name) AT_##name,
    FORWARDED(PLACE)
#undef PLACE
    AT_TsAeState_Main,
    AT_TsAE_AntiShake_set,
    AT_TsAe_HDR_Params,
    AT_TsAeResource_GetValue,
    COUNT
};

/* The addresses in Samsung's library. */
extern "C" __attribute__((visibility("hidden"))) void *gExposureCalls[COUNT];
void *gExposureCalls[COUNT];

/*
 * Each function of that name jumps to Samsung's with all its arguments untouched. In ARM code pc is two instructions ahead,
 * which is the word with the distance to the table.
 */
#define JUMP(name) \
    extern "C" __attribute__((naked, target("arm"), visibility("default"))) void name() { \
        __asm__ volatile("ldr ip, 1f\n" \
                         "add ip, pc, ip\n" \
                         "ldr pc, [ip, %0]\n" \
                         "1: .word gExposureCalls - .\n" :: "i"(4 * AT_##name)); \
    }
FORWARDED(JUMP)
#undef JUMP

extern "C" int TsAeResource_GetValue(int kind, int b, int c, int d);

namespace {

/* "1" while an app with the camera2 interface wants to know the present values (set by Camera3Device.cpp). */
const char REPORT_PROP[] = "camera.helper.report";

/*
 * Brief: whether the present values have to be reported.
 * Params: none.
 * Returns: true if so.
 */
bool reports() {
    static const prop_info *info = nullptr;
    static uint32_t serial = ~0u;
    static bool wanted = false;
    if (!info && !(info = __system_property_find(REPORT_PROP)))
        return false;
    const uint32_t now = __system_property_serial(info);
    if (now != serial) {
        serial = now;
        __system_property_read_callback(info, [](void *, const char *, const char *text, uint32_t) {
            wanted = *text == '1';
        }, nullptr);
    }
    return wanted;
}

typedef int (*Function)(int, int, int, int);

const char *const NAMES[COUNT] = {
#define NAME(name) #name,
    FORWARDED(NAME)
#undef NAME
    "TsAeState_Main",
    "TsAE_AntiShake_set",
    "TsAe_HDR_Params",
    "TsAeResource_GetValue",
};

/*
 * Set by CameraWrapper.cpp: "1" if the app is about to take photos, not videos, which may be darker and need no limit, else
 * "0". Then, if the app chose a place, its middle in the picture, "x y", both from -1000 to 1000.
 */
const char PLACE_PROP[] = "camera.meter.place";

/*
 * What the camera program measures for each picture: grids of COLUMNS x ROWS values for the brightness, red, green and
 * blue. Their addresses are in the words from GRIDS_AT on of what TsAeResource_GetAeEntry() returns.
 */
const int COLUMNS = 32, ROWS = 16, GRIDS_AT = 4, GRIDS = 4;
/*
 * The picture gets brighter or darker by PLACE_SHARE of the difference between the place and the whole picture (in powers of
 * two), but at most MOST_DARKER darker and MOST_BRIGHTER brighter. The rest should stay recognizable.
 */
const float PLACE_SHARE = 0.7f, MOST_DARKER = 1.7f, MOST_BRIGHTER = 1.5f;
/*
 * Limits for the gain, in 1/256 powers of two as the library counts it: about ISO 2400 for the whole picture and 3300 for a dark
 * place. What is over the limit is taken back, FASTER of it with each picture, and what is below it is given back SLOWER, so
 * that the brightness doesn't swing. The whole picture gets at most DARKEST darker.
 */
const int GAIN_MOST = 2368, GAIN_PLACE = 2480;
const float FASTER = 0.06f, SLOWER = 0.015f, DARKEST = 1.0f, LEAST_BRIGHTER = 0.3f;
/* Where lamps or screens are already white, the gain grows up to that many times as much as the picture gets brighter. */
const float GAIN_GROWS = 2.0f;
/*
 * "Anti-shake" keeps the library at 1/30 s, SHORT in 1/256 powers of two, and doubles the gain instead. From this gain on
 * longer exposures are better. Below the second value it is switched on again, both for some pictures in a row.
 */
const int SHORT = 1256, LONGER_FROM = 2240, LONGER_UNTIL = 2016, SURE = 5;
/* The bright picture of a series gets four times the light, but is exposed for 1/8 s at most, both in 1/256 powers of two. */
const int TWO_STOPS = 512, SERIES_LONGEST = 768;
/*
 * HDR photos: a field counts as blown out from BLOWN on (of 4093). If that many are, the first picture of the series gets DEEPEST
 * less light than the normal one and the second half of that, but no less than what a bright cloud by day needs
 * (DAYLIGHT, the gain minus the time). Only the time changes: the sensor sometimes takes over a new gain one picture
 * too early, and the second one was then as bright as a normal one.
 */
const char DEEP_PROP[] = "camera.series.deep";  /* "1": the next series is for HDR; set by CameraWrapper.cpp */
const int BLOWN = 3950, BLOWN_LEAST = 2, DEEPEST = 1536, DAYLIGHT = -1300;
/*
 * "time gain", as the library counts them: the exposure an app has chosen, or nothing (set by Camera3Device.cpp), and the
 * current one (set here, when it has changed by TOLD, but at most every TELL_MS).
 */
const char MANUAL_PROP[] = "camera.meter.manual", NOW_PROP[] = "camera.meter.now";
const int TOLD = 8, TELL_MS = 200;
/*
 * Everything in what TsAeResource_GetValue() returns that depends on the exposure, in bytes: time and gain as wished and as
 * used (the last ones), and the light that belongs to them, which counts from ISO_100.
 */
const int APERTURE_AT = 0x1a, TIMES[] = {0x1c, 0x2a}, GAINS[] = {0x1e, 0x28, 0x2c, 0x2e}, LIGHTS[] = {0x20, 0x26}, ISO_100 = 1280;
/* The longest exposure time of the live picture, as the library counts it, or nothing: for apps that want a certain pace in the
 * dark, too. The gain makes up for it, up to MOST_GAIN, which the library uses itself. */
const char LONGEST_PROP[] = "camera.meter.longest";
const int MOST_GAIN = 2702;

/* Places of the exposure time and the gain in what TsAeResource_GetValue() returns, in bytes. */
const int TIME_AT = 0x1c, GAIN_AT = 0x1e;

/* The brightness values of the last picture as the camera program measured them. */
uint16_t seen[COLUMNS * ROWS];
bool any = false;

/* The place that was chosen last. */
struct Place {
    bool chosen = false;
    int column = 0, row = 0;
    const prop_info *info = nullptr;
    uint32_t serial = ~0u;   /* of the property when it was read */
} place;
bool photo = false;          /* the app takes photos */
float brighter = MOST_BRIGHTER;     /* how much brighter the picture may get now, less than 0: it has to get darker */
int steady = 0;              /* what was asked for with TsAE_AntiShake_set() */
bool longer = false;         /* longer exposures all the same */
int sure = 0;                /* pictures in a row that speak for changing that */

/* The exposure that an app has chosen. */
struct Manual {
    bool chosen = false;
    int time = 0, gain = 0;
    const prop_info *info = nullptr;
    uint32_t serial = ~0u;   /* of the property when it was read */
} manual;
/* The longest time of the live picture. */
struct Longest {
    int time = 0;            /* 0 if any will do */
    const prop_info *info = nullptr;
    uint32_t serial = ~0u;   /* of the property when it was read */
} longest;
int toldTime = 0, toldGain = 0;     /* what NOW_PROP says */
int64_t told = 0;                   /* and since when, in ms */

/*
 * Brief: stands in for a function that Samsung's library doesn't have.
 * Params: none.
 * Returns: 0.
 */
int nothing() {
    return 0;
}

/*
 * Brief: load Samsung's library when the camera program loads this one.
 * Params: none.
 * Returns: nothing.
 */
__attribute__((constructor)) void load() {
    void *library = dlopen(REAL_LIBRARY, RTLD_NOW);
    if (!library)
        ALOGE("no exposure control: %s", dlerror());
    for (int i = 0; i < COUNT; i++) {
        gExposureCalls[i] = library ? dlsym(library, NAMES[i]) : nullptr;
        if (!gExposureCalls[i])
            gExposureCalls[i] = (void *)nothing;
    }
}

/*
 * Brief: one of the values the library has decided on for the next pictures.
 * Params: at - TIME_AT (larger is shorter) or GAIN_AT.
 * Returns: in 1/256 powers of two, 0 if it isn't known.
 */
int decided(int at) {
    const int value = ((Function)gExposureCalls[AT_TsAeResource_GetValue])(0, 0, 0, 0);
    return value ? *(const int16_t *)(value + at) : 0;
}

/*
 * Brief: tell the library whether to keep exposures short.
 * Params: none.
 * Returns: nothing.
 */
void setSteady() {
    ((Function)gExposureCalls[AT_TsAE_AntiShake_set])(longer ? 0 : steady, 0, 0, 0);
}

/*
 * Brief: choose between short and longer exposures, and work out how bright the picture may get.
 * Params: none.
 * Returns: nothing.
 */
void watchGain() {
    const int time = decided(TIME_AT), gain = decided(GAIN_AT);
    if (!gain)
        return;
    const int whenShort = gain + std::max(0, SHORT - time);
    const bool change = steady && (longer ? whenShort < LONGER_UNTIL : whenShort > LONGER_FROM);
    sure = change ? sure + 1 : 0;
    if (sure >= SURE) {
        longer = !longer;
        sure = 0;
        setSteady();
    }
    if (!photo && !place.chosen) {
        brighter = MOST_BRIGHTER;
        return;
    }
    const float over = (gain - (place.chosen ? GAIN_PLACE : GAIN_MOST)) / 256.0f;
    brighter = std::clamp(brighter - (over > 0 ? FASTER : SLOWER) * over, photo ? -DARKEST : 0.0f, MOST_BRIGHTER);
}

/*
 * Brief: take over the place from the property, if that has changed.
 * Params: none.
 * Returns: nothing.
 */
void lookForPlace() {
    if (!place.info && !(place.info = __system_property_find(PLACE_PROP)))
        return;
    const uint32_t serial = __system_property_serial(place.info);
    if (serial == place.serial)
        return;
    place.serial = serial;
    const bool before = place.chosen;
    place.chosen = false;
    __system_property_read_callback(place.info, [](void *, const char *, const char *text, uint32_t) {
        int kind = 0, x, y;
        const int count = sscanf(text, "%d %d %d", &kind, &x, &y);
        photo = count >= 1 && kind == 1;
        if (count != 3)
            return;
        place.column = std::clamp((x + 1000) * COLUMNS / 2000, 0, COLUMNS - 1);
        place.row = std::clamp((y + 1000) * ROWS / 2000, 0, ROWS - 1);
        place.chosen = true;
    }, nullptr);
    /* At once only as bright as the gain will probably allow, but a tap on something dark should always do something. */
    if (place.chosen && !before)
        brighter = std::clamp((GAIN_PLACE - decided(GAIN_AT)) / 256.0f / GAIN_GROWS, LEAST_BRIGHTER, MOST_BRIGHTER);
}

/*
 * Brief: take over the exposure that an app has chosen from the property, if that has changed.
 * Params: none.
 * Returns: nothing.
 */
void lookForManual() {
    if (!manual.info && !(manual.info = __system_property_find(MANUAL_PROP)))
        return;
    const uint32_t serial = __system_property_serial(manual.info);
    if (serial == manual.serial)
        return;
    manual.serial = serial;
    __system_property_read_callback(manual.info, [](void *, const char *, const char *text, uint32_t) {
        manual.chosen = sscanf(text, "%d %d", &manual.time, &manual.gain) == 2;
    }, nullptr);
}

/*
 * Brief: take over the longest time of the live picture from the property, if that has changed.
 * Params: none.
 * Returns: nothing.
 */
void lookForLongest() {
    if (!longest.info && !(longest.info = __system_property_find(LONGEST_PROP)))
        return;
    const uint32_t serial = __system_property_serial(longest.info);
    if (serial == longest.serial)
        return;
    longest.serial = serial;
    __system_property_read_callback(longest.info, [](void *, const char *, const char *text, uint32_t) {
        longest.time = atoi(text);
    }, nullptr);
}

/*
 * Brief: make the exposure time no longer than the longest one, with more gain instead.
 * Params: value - what the library's TsAeResource_GetValue() has returned.
 * Returns: nothing.
 */
void shortenExposure(int value) {
    const auto at = [value](int place) -> int16_t & { return *(int16_t *)(value + place); };
    const int time = at(TIMES[1]), gain = at(GAINS[3]), more = longest.time - time;
    if (longest.time <= 0 || more <= 0)
        return;
    const int brighter = std::max(gain, std::min(MOST_GAIN, gain + more));
    for (const int place : TIMES)
        at(place) = (int16_t)longest.time;
    for (const int place : GAINS)
        at(place) = (int16_t)brighter;
    for (const int place : LIGHTS)
        at(place) = (int16_t)(at(APERTURE_AT) + longest.time - brighter + ISO_100);
}

/*
 * Brief: put the chosen exposure in place of the library's.
 * Params: value - what the library's TsAeResource_GetValue() has returned.
 * Returns: nothing.
 */
void replaceExposure(int value) {
    const auto at = [value](int place) -> int16_t & { return *(int16_t *)(value + place); };
    for (const int place : TIMES)
        at(place) = (int16_t)manual.time;
    for (const int place : GAINS)
        at(place) = (int16_t)manual.gain;
    for (const int place : LIGHTS)
        at(place) = (int16_t)(at(APERTURE_AT) + manual.time - manual.gain + ISO_100);
}

/*
 * Brief: tell the apps what the exposure is now.
 * Params: none.
 * Returns: nothing.
 */
void tellExposure() {
    if (!reports())
        return;
    const int value = TsAeResource_GetValue(0, 0, 0, 0);
    if (!value)
        return;
    const int time = *(int16_t *)(value + TIMES[1]), gain = *(int16_t *)(value + GAINS[3]);
    if (abs(time - toldTime) < TOLD && abs(gain - toldGain) < TOLD)
        return;
    timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    const int64_t now = t.tv_sec * 1000LL + t.tv_nsec / 1000000;
    if (now - told < TELL_MS)
        return;
    told = now;
    toldTime = time;
    toldGain = gain;
    char text[PROP_VALUE_MAX];
    snprintf(text, sizeof(text), "%d %d", time, gain);
    __system_property_set(NOW_PROP, text);
}

/*
 * Brief: make the values say how bright the place is, see above.
 * Params: grids - the addresses of the GRIDS grids, whose values are changed.
 * Returns: nothing.
 */
void lookAtPlace(uint16_t *const *grids) {
    const uint16_t *light = grids[0];
    uint32_t all = 0, there = 0, weights = 0;
    for (int i = 0; i < COLUMNS * ROWS; i++)
        all += light[i];
    /* Fields are twice as high as wide. */
    for (int y = std::max(0, place.row - 1); y <= std::min(ROWS - 1, place.row + 1); y++) {
        for (int x = std::max(0, place.column - 2); x <= std::min(COLUMNS - 1, place.column + 2); x++) {
            const uint32_t weight = y == place.row && abs(x - place.column) <= 1 ? 3 : 1;
            there += weight * light[y * COLUMNS + x];
            weights += weight;
        }
    }
    const float whole = std::max(1.0f, all / (float)(COLUMNS * ROWS)), own = std::max(1.0f, there / (float)weights);
    /* Positive: brighter. */
    const float wish = place.chosen ? std::clamp(PLACE_SHARE * log2f(whole / own), -MOST_DARKER, MOST_BRIGHTER) : 0.0f;
    const float change = std::min(wish, brighter);
    const float factor = exp2f(-change);
    if (change == 0)
        return;
    for (int g = 0; g < GRIDS; g++)
        for (int i = 0; i < COLUMNS * ROWS; i++)
            grids[g][i] = (uint16_t)std::clamp(grids[g][i] * factor, 1.0f, 65535.0f);
}

/*
 * Brief: how much there is to see in a part of the last picture, even if it is blurry: how much each field differs from
 *        what its four neighbours let expect. Slow changes, like the light on a wall, don't count.
 * Params: x0/x1/y0/y1 - first and last fields; hx0/hx1/hy0/hy1 - a hole in it to leave out (none if hx1 < hx0); light -
 *         receives the mean brightness.
 * Returns: the mean difference as a share of the brightness.
 */
float texture(int x0, int x1, int y0, int y1, int hx0, int hx1, int hy0, int hy1, float *light) {
    float sum = 0, all = 0;
    int count = 0;
    for (int y = std::max(1, y0); y <= std::min(ROWS - 2, y1); y++) {
        for (int x = std::max(1, x0); x <= std::min(COLUMNS - 2, x1); x++) {
            if (x >= hx0 && x <= hx1 && y >= hy0 && y <= hy1)
                continue;
            const uint16_t *p = &seen[y * COLUMNS + x];
            const float mean = (p[-1] + p[1] + p[-COLUMNS] + p[COLUMNS]) / 4.0f;
            sum += fabsf(p[0] - mean) / (mean + p[0] + 40);
            all += p[0];
            count++;
        }
    }
    *light = count ? all / count : 0;
    return count ? sum / count : 0;
}

}  // namespace

/*
 * Brief: for FocusHelper.cpp: what is to be seen in the last picture.
 * Params: at - true for the chosen place, false for the middle; light - receives the brightness there; there/around -
 *         receive how much there is to see there and around it, see texture().
 * Returns: false if nothing has been measured yet.
 */
extern "C" __attribute__((visibility("default"))) bool ExposureHelperView(bool at, float *light, float *there, float *around) {
    if (!any)
        return false;
    float rest;
    if (at && place.chosen) {
        *there = texture(place.column - 2, place.column + 2, place.row - 1, place.row + 1, 1, 0, 1, 0, light);
        *around = -1;
        return true;
    }
    /* The parts that count for the sharpness, see FocusSearch::measure(). */
    *there = texture(11, 20, 6, 9, 1, 0, 1, 0, light);
    *around = texture(1, COLUMNS - 2, 1, ROWS - 2, 11, 20, 6, 9, &rest);
    *light = (4 * 40 * *light + (22 * 10 - 40) * rest) / (4 * 40 + 22 * 10 - 40);
    return true;
}

/*
 * Brief: the library's work on one picture; the camera program has just handed over its brightness values.
 * Params: a/b/c/d - whatever the camera program passes.
 * Returns: what the library returns.
 */
extern "C" __attribute__((visibility("default"))) int TsAeState_Main(int a, int b, int c, int d) {
    lookForPlace();
    lookForManual();
    lookForLongest();
    uint32_t *entry = (uint32_t *)((Function)gExposureCalls[AT_TsAeResource_GetAeEntry])(0, 0, 0, 0);
    if (entry && entry[GRIDS_AT] && entry[GRIDS_AT + 1] && entry[GRIDS_AT + 2] && entry[GRIDS_AT + 3]) {
        memcpy(seen, (const void *)entry[GRIDS_AT], sizeof(seen));
        any = true;
        watchGain();
        lookAtPlace((uint16_t *const *)&entry[GRIDS_AT]);
    }
    const int result = ((Function)gExposureCalls[AT_TsAeState_Main])(a, b, c, d);
    tellExposure();
    return result;
}

/*
 * Brief: the camera program asks what the library has decided on; it gets the exposure that the app has chosen, if there is one.
 * Params: kind - 0 for the live picture, 1 for photos, 2 and 3 for the flash; b/c/d - whatever else the camera program passes.
 * Returns: the address of the values, like the library.
 */
extern "C" __attribute__((visibility("default"))) int TsAeResource_GetValue(int kind, int b, int c, int d) {
    const int value = ((Function)gExposureCalls[AT_TsAeResource_GetValue])(kind, b, c, d);
    if (value && manual.chosen && kind <= 1)
        replaceExposure(value);
    else if (value && kind == 0)
        shortenExposure(value);
    return value;
}

/*
 * Brief: the camera program passes on the app's "anti-shake" setting.
 * Params: on - 1 to keep exposures short; b/c/d - whatever else the camera program passes.
 * Returns: 0.
 */
extern "C" __attribute__((visibility("default"))) int TsAE_AntiShake_set(int on, int, int, int) {
    steady = on;
    if (!on)
        longer = false;
    setSteady();
    return 0;
}

/*
 * Brief: the camera program asks for the exposures of a series of three pictures: a dark one, a normal one and a bright one.
 * In dim light Samsung's bright one has more gain, up to ISO 5600, and the pictures that follow keep that gain although they
 * should be normal ones. So it only gets a longer exposure here, as far as that goes.
 * For HDR photos with something blown out, the first two become much darker than Samsung's dark one, see DEEPEST. The normal
 * picture comes three times later in the series anyway.
 * Params: set - gets three times what, gain and time, 16 bits each; b/c/d - whatever else the camera program passes.
 * Returns: whatever Samsung's function returns.
 */
extern "C" __attribute__((visibility("default"))) int TsAe_HDR_Params(int set, int b, int c, int d) {
    const int result = ((Function)gExposureCalls[AT_TsAe_HDR_Params])(set, b, c, d);
    int16_t *const v = (int16_t *)set;  /* of each picture: something unknown, the gain, the time */
    const int normalGain = v[4], normalTime = v[5];
    int16_t &brightGain = v[7], &brightTime = v[8];
    if (brightGain != normalGain) {
        brightGain = (int16_t)normalGain;
        brightTime = (int16_t)std::min(normalTime, std::max(normalTime - TWO_STOPS, SERIES_LONGEST));
    }

    char deep[PROP_VALUE_MAX] = "";
    if (!any || __system_property_get(DEEP_PROP, deep) <= 0 || deep[0] != '1')
        return result;
    int blown = 0;
    for (const uint16_t field : seen)
        blown += field >= BLOWN;
    /* Light in 1/256 powers of two. If there is hardly room for two dark pictures, Samsung's one is enough. */
    const int less = std::min(DEEPEST, normalGain - normalTime - DAYLIGHT);
    if (blown < BLOWN_LEAST || less < 2 * TWO_STOPS)
        return result;
    for (int i = 0; i < 2; i++) {
        v[3 * i + 1] = (int16_t)normalGain;
        v[3 * i + 2] = (int16_t)(normalTime + (i ? less / 2 : less));
    }
    return result;
}
