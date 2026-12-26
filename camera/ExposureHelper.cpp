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
 */
#define LOG_TAG "ExposureHelper"

#include <dlfcn.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>

#include <sys/system_properties.h>

#include <log/log.h>

/* Samsung's library for this camera module, from Android.bp. */
#ifndef REAL_LIBRARY
#define REAL_LIBRARY "/system/vendor/lib/libTsAe.so"
#endif

/* Everything the camera program looks up and that goes straight to Samsung's library. */
#define FORWARDED(F) \
    F(TsAE_AntiShake_set) F(TsAE_ConvergenceSpeed_set) F(TsAE_ExpDiagram_set) F(TsAE_ExposureMode_set) F(TsAE_ExposureValue_set) \
    F(TsAE_FaceDetectionMode_set) F(TsAE_FlashMode_set) F(TsAE_FlickerCompensationMode_set) F(TsAE_ISOSpeedValue_set) \
    F(TsAE_ManualSv_set) F(TsAE_ManualTv_set) F(TsAE_MeteringMode_set) F(TsAE_start) F(TsAE_stop) F(TsAeFlashState_Change) \
    F(TsAeFlash_GetState) F(TsAeFlash_SetState) F(TsAeFrameBuffer_Reset) F(TsAeLibGetVersion) F(TsAeResouce_GetCurrentSceneNumber) \
    F(TsAeResource_FlashGetValue) F(TsAeResource_GetAeEntry) F(TsAeResource_GetAeProperty) F(TsAeResource_GetFlashCon_MainFlash) \
    F(TsAeResource_GetSceneQty) F(TsAeResource_GetValue) F(TsAeResource_Init) F(TsAeResource_SetConfigData) F(TsAeState_Init) \
    F(TsAe_Adb_Print) F(TsAe_Get_DebugInfo) F(TsAe_HDR_Params)

/* Their places in the table of addresses; the last one is the function that is changed here. */
enum {
#define PLACE(name) AT_##name,
    FORWARDED(PLACE)
#undef PLACE
    AT_TsAeState_Main,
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

namespace {

typedef int (*Function)(int, int, int, int);

const char *const NAMES[COUNT] = {
#define NAME(name) #name,
    FORWARDED(NAME)
#undef NAME
    "TsAeState_Main",
};

/* "x y", the middle of the place in the picture, both from -1000 to 1000, or empty. Set by CameraWrapper.cpp. */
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
 * Brighter means more gain in the dark, and near the sensor's limit photos are only noise. So the gain, in 1/256 powers of
 * two as the library counts it, may only grow up to GAIN_MOST for that, about ISO 2000; LEAST_BRIGHTER is always possible.
 * Where lamps or screens are already white, the gain grows up to GAIN_GROWS times as much as the picture gets brighter. If it
 * is over the limit all the same, that is taken back while it happens, GIVE_BACK of it with each picture.
 */
const int GAIN_MOST = 2304;
const float LEAST_BRIGHTER = 0.3f, GIVE_BACK = 0.1f, GAIN_GROWS = 2.0f;
/* Place of the gain in what TsAeResource_GetValue() returns, in bytes. */
const int GAIN_AT = 0x1e;

/* The brightness values of the last picture as the camera program measured them. */
uint16_t seen[COLUMNS * ROWS];
bool any = false;

/* The place that was chosen last. */
struct Place {
    bool chosen = false;
    int column = 0, row = 0;
    float brighter = 0;      /* limit for this place, in powers of two */
    const prop_info *info = nullptr;
    uint32_t serial = ~0u;   /* of the property when it was read */
} place;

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
 * Brief: the gain of the current picture.
 * Params: none.
 * Returns: in 1/256 powers of two, 0 if it isn't known.
 */
int gain() {
    const int value = ((Function)gExposureCalls[AT_TsAeResource_GetValue])(0, 0, 0, 0);
    return value ? *(const int16_t *)(value + GAIN_AT) : 0;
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
        int x, y;
        if (sscanf(text, "%d %d", &x, &y) != 2)
            return;
        place.column = std::clamp((x + 1000) * COLUMNS / 2000, 0, COLUMNS - 1);
        place.row = std::clamp((y + 1000) * ROWS / 2000, 0, ROWS - 1);
        place.chosen = true;
    }, nullptr);
    /* The limit belongs to the light without a place, so a second tap keeps it. */
    if (place.chosen && !before)
        place.brighter = std::clamp((GAIN_MOST - gain()) / 256.0f / GAIN_GROWS, LEAST_BRIGHTER, MOST_BRIGHTER);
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
    const float over = (gain() - GAIN_MOST) / 256.0f;
    if (over > 0)
        place.brighter = std::max(LEAST_BRIGHTER, place.brighter - GIVE_BACK * over);
    const float change = std::clamp(PLACE_SHARE * log2f(own / whole), -place.brighter, MOST_DARKER);
    const float factor = exp2f(change);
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
    uint32_t *entry = (uint32_t *)((Function)gExposureCalls[AT_TsAeResource_GetAeEntry])(0, 0, 0, 0);
    if (entry && entry[GRIDS_AT] && entry[GRIDS_AT + 1] && entry[GRIDS_AT + 2] && entry[GRIDS_AT + 3]) {
        memcpy(seen, (const void *)entry[GRIDS_AT], sizeof(seen));
        any = true;
        if (place.chosen)
            lookAtPlace((uint16_t *const *)&entry[GRIDS_AT]);
    }
    return ((Function)gExposureCalls[AT_TsAeState_Main])(a, b, c, d);
}
