/*
 * SPDX-FileCopyrightText: 2026 SpinStudios77
 * SPDX-License-Identifier: Apache-2.0
 */

/*
 * Sits between the camera program (libmmcamera2_stats_algorithm.so, which loads "D13QS_libTsAf.so") and Samsung's
 * autofocus library, and does the continuous autofocus itself (see FocusSearch.h).
 *
 * Samsung's library moves the lens through its whole range each time anything in the picture changes, even if that is
 * only the light: the picture gets blurry for a second, and not always sharp again afterwards. Tapping
 * on something works the same way. Everything else stays with Samsung's library.
 */
#define LOG_TAG "FocusHelper"

#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include <sys/system_properties.h>

#include <log/log.h>

#include "FocusSearch.h"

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

/* The camera program uses a copy named after the camera module, which this library replaces; this one is the same. */
const char REAL_LIBRARY[] = "/system/vendor/lib/libTsAf.so";

/*
 * What the camera program can ask for. The first three focus once: anywhere, on something close, on the place that was
 * tapped. The next three follow the scene, while recording or not.
 */
enum { ONCE = 0, ONCE_CLOSE = 1, ONCE_TAPPED = 2, FOLLOW_PHOTO = 3, FOLLOW_VIDEO = 4, FOLLOW_OTHER = 5 };

/* Places in the table of addresses the camera program gives, in words. */
enum { CONTEXT = 0, STATISTICS = 1, LENS_DATA = 2, MODE = 11, STATUS = 12, LENS = 13 };
/* Place of the function that moves the lens in the table of functions. */
const int MOVE = 1;

/* The sharpness values of a picture (FocusSearch::ROWS x COLUMNS words), that far into the statistics. */
const int GRID_OFFSET = 0x5ea * 4 + 4;

/* Lens positions for infinity and for the closest distance, if the camera module doesn't say. */
const int USUAL_FAR = 163, USUAL_NEAR = 406;
/*
 * "1" while the search follows the scene and hasn't settled. The wrapper (CameraWrapper.cpp) waits for it before a
 * photo: the camera program stops the lens where it is as soon as an app asks to hold the focus.
 */
const char BUSY_PROP[] = "camera.focus.busy";
/* While the wrapper takes a photo, the time in ms (CLOCK_MONOTONIC) until which the lens must not move, else "0". */
const char HOLD_PROP[] = "camera.focus.hold";
/* The place the app chose, also from the wrapper. */
const char PLACE_PROP[] = "camera.meter.place";

/*
 * Where the lens is, in 1/1000 of its way from infinity to the closest distance: where an app wants it, or nothing (set by
 * Camera3Device.cpp), and where it is now (set here, at most every TELL_MS).
 */
const char FIXED_PROP[] = "camera.focus.fixed", NOW_PROP[] = "camera.focus.now";
const int WAY = 1000, TELL_MS = 200;

/* All functions of the library take four words at most. */
typedef int (*Function)(int, int, int, int);

/* The functions the camera program looks up. */
enum { ALGORITHM, ALGORITHM_INIT, DEBUG, GET_POSITION, GET_STATUS, GET_VERSION, MANUAL_MOVE, SET_DEFAULT_POSITION, SOFT_LANDING,
       POWER_ON_INIT, IF_LINK, FUNCTIONS };
const char *const NAMES[FUNCTIONS] = {
    "AF_Lib_Algorithm", "AF_Lib_Algorithm_Init", "AF_Lib_Debug", "AF_Lib_GetPosition", "AF_Lib_GetStatus", "AF_Lib_GetVersion",
    "AF_Lib_Manual_Move", "AF_Lib_SetDefaultPosition", "AF_Lib_SoftLanding", "AF_PowerOn_Init", "AF_If_link",
};

/* The exposure helper of the camera modules this library is for, see ExposureHelper.cpp. */
const char *const EXPOSURE_HELPERS[] = { "D13QS_libTsAe.so", "D13QL_libTsAe.so" };
typedef bool (*ExposureView)(bool place, float *light, float *texture, float *around);

/* What the helper knows about Samsung's library and the search. */
struct State {
    void *library = nullptr;
    Function call[FUNCTIONS] = {};
    uint32_t *functions = nullptr;  /* from the camera program */
    uint32_t *table = nullptr;
    bool ours = false;              /* the search below does the work */
    int mode = -1;                  /* what was asked for last */
    FocusSearch search;
    double last = 0;                /* time of the last picture */
    int busy = -1;                  /* what BUSY_PROP says */
    ExposureView view = nullptr;
    bool looked = false;            /* for the exposure helper */
    char place[PROP_VALUE_MAX] = "";    /* what PLACE_PROP said at the last search */
    const prop_info *fixedInfo = nullptr;
    uint32_t fixedSerial = ~0u;     /* of FIXED_PROP when it was read */
    int fixed = -1;                 /* what it said, -1: nothing */
    int told = -1;                  /* what NOW_PROP says, and since when */
    double toldAt = 0;
} s;

/*
 * Brief: load Samsung's library, once.
 * Params: none.
 * Returns: true if it is there.
 */
bool load() {
    if (s.library)
        return true;
    s.library = dlopen(REAL_LIBRARY, RTLD_NOW);
    if (!s.library) {
        ALOGE("no autofocus: %s", dlerror());
        return false;
    }
    for (int i = 0; i < FUNCTIONS; i++)
        s.call[i] = (Function)dlsym(s.library, NAMES[i]);
    return true;
}

/*
 * Brief: call one of Samsung's functions.
 * Params: f - which; a/b/c/d - its arguments.
 * Returns: what it returns, 0 if it isn't there.
 */
int forward(int f, int a, int b, int c, int d) {
    return load() && s.call[f] ? s.call[f](a, b, c, d) : 0;
}

/*
 * Brief: one of the 16-bit values the camera program's table points to.
 * Params: i - place in the table.
 * Returns: the value.
 */
uint16_t &value(int i) {
    return *(uint16_t *)s.table[i];
}

/*
 * Brief: move the lens and tell the camera program.
 * Params: position - where to.
 * Returns: nothing.
 */
void move(int position) {
    ((void (*)(uint32_t, int))s.functions[MOVE])(s.table[CONTEXT], position);
    value(LENS) = (uint16_t)position;
}
/*
 * Brief: the range of the lens, written into the camera module in the factory. The camera program reads it a
 *        little after it has started; before that there are only zeros or a rough guess.
 * Params: far/near - receive the positions for infinity and for the closest distance.
 * Returns: nothing.
 */
void range(int *far, int *near) {
    const uint16_t *data = (const uint16_t *)s.table[LENS_DATA];
    *far = USUAL_FAR;
    *near = USUAL_NEAR;
    if (data && data[0] >= 60 && data[0] <= 330 && data[5] >= data[0] + 120 && data[5] < 512) {
        *far = data[0];
        *near = data[5];
    }
}

/*
 * Brief: where an app wants the lens.
 * Params: none.
 * Returns: from 0 to WAY, or -1 if the search below decides.
 */
int fixed() {
    if (!s.fixedInfo && !(s.fixedInfo = __system_property_find(FIXED_PROP)))
        return -1;
    const uint32_t serial = __system_property_serial(s.fixedInfo);
    if (serial != s.fixedSerial) {
        s.fixedSerial = serial;
        __system_property_read_callback(s.fixedInfo, [](void *, const char *, const char *text, uint32_t) {
            s.fixed = *text ? atoi(text) : -1;
        }, nullptr);
    }
    return s.fixed > WAY ? WAY : s.fixed;
}

/*
 * Brief: tell the apps where the lens is.
 * Params: far/near - its range; time - in seconds.
 * Returns: nothing.
 */
void tell(int far, int near, double time) {
    if (!reports())
        return;
    int at = (value(LENS) - far) * WAY / (near - far);
    at = at < 0 ? 0 : at > WAY ? WAY : at;
    if (abs(at - s.told) < 5 || time - s.toldAt < TELL_MS / 1000.0)
        return;
    s.told = at;
    s.toldAt = time;
    char text[PROP_VALUE_MAX];
    snprintf(text, sizeof(text), "%d", at);
    __system_property_set(NOW_PROP, text);
}

/*
 * Brief: what the exposure control saw of the current picture.
 * Params: none.
 * Returns: that, or a view that says it isn't known.
 */
FocusSearch::View view() {
    FocusSearch::View v;
    for (const char *name : EXPOSURE_HELPERS) {
        if (s.view || s.looked)
            break;
        void *library = dlopen(name, RTLD_NOW | RTLD_NOLOAD);
        s.view = library ? (ExposureView)dlsym(library, "ExposureHelperView") : nullptr;
    }
    s.looked = true;
    if (s.view && !s.view(s.mode == ONCE_TAPPED, &v.light, &v.texture, &v.around))
        v = FocusSearch::View();
    return v;
}

}  // namespace

extern "C" {

/*
 * Brief: focus, called once per picture.
 * Params: a/b/c/d - passed on.
 * Returns: what Samsung's function returns.
 */
int AF_Lib_Algorithm(int a, int b, int c, int d) {
    if (!s.ours)
        return forward(ALGORITHM, a, b, c, d);
    int far, near;
    range(&far, &near);
    if (s.search.phase() == FocusSearch::WAIT)
        s.search.range(far, near);
    timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    const double now = t.tv_sec + t.tv_nsec / 1e9;
    if (fixed() >= 0) {
        const int there = far + (near - far) * fixed() / WAY;
        if (value(LENS) != there)
            move(there);
        value(STATUS) = FocusSearch::FOCUSED;
        s.last = now;
        tell(far, near, now);
        return 0;
    }
    char until[PROP_VALUE_MAX] = "";
    const bool hold = __system_property_get(HOLD_PROP, until) > 0 && 1000 * now < atof(until);
    const int to = hold ? s.search.hold() :
                          s.search.picture((const uint32_t *)(s.table[STATISTICS] + GRID_OFFSET), (float)(now - s.last), view());
    s.last = now;
    if (to != FocusSearch::KEEP)
        move(to);
    value(STATUS) = s.search.status();
    tell(far, near, now);
    const int busy = s.mode >= FOLLOW_PHOTO && s.search.phase() != FocusSearch::WATCH;
    if (busy != s.busy) {
        s.busy = busy;
        __system_property_set(BUSY_PROP, busy ? "1" : "0");
    }
    return 0;
}

/*
 * Brief: start over, called when the camera starts and when the focus mode changes.
 * Params: a/b/c/d - passed on.
 * Returns: what Samsung's function returns.
 */
int AF_Lib_Algorithm_Init(int a, int b, int c, int d) {
    const int r = forward(ALGORITHM_INIT, a, b, c, d);
    s.ours = false;
    if (!s.functions || !s.table)
        return r;
    const int before = s.mode, mode = *(const int *)s.table[MODE];
    s.mode = mode;
    if (mode < ONCE || mode > FOLLOW_OTHER)
        return r;
    s.ours = true;
    s.looked = false;
    int far, near;
    range(&far, &near);
    const int lens = value(LENS);
    /* If the lens has been somewhere before, that is where to start looking. */
    const bool known = lens >= far / 2 && lens < 512, once = mode < FOLLOW_PHOTO;
    if (known && mode == before && !once && lens == s.search.lens() && s.search.phase() != FocusSearch::WAIT)
        return r;       /* still at it */
    char place[PROP_VALUE_MAX] = "";
    __system_property_get(PLACE_PROP, place);
    const bool same = !strcmp(place, s.place);
    strcpy(s.place, place);
    if (known && mode == before && once && same && lens == s.search.lens() && s.search.again()) {
        value(STATUS) = s.search.status();
        return r;       /* the shutter was pressed after a tap */
    }
    s.search.start(far, near, known ? lens : far, !known, once);
    value(STATUS) = s.search.status();
    return r;
}

/*
 * Brief: connects the camera program and the library.
 * Params: a - table of functions to move the lens and to log; b - table of addresses of values; c/d - passed on.
 * Returns: what Samsung's function returns.
 */
int AF_If_link(int a, int b, int c, int d) {
    s.functions = (uint32_t *)a;
    s.table = (uint32_t *)b;
    return forward(IF_LINK, a, b, c, d);
}
/* These only pass the call on. */
int AF_Lib_Debug(int a, int b, int c, int d) { return forward(DEBUG, a, b, c, d); }
int AF_Lib_GetPosition(int a, int b, int c, int d) { return forward(GET_POSITION, a, b, c, d); }
int AF_Lib_GetStatus(int a, int b, int c, int d) { return forward(GET_STATUS, a, b, c, d); }
int AF_Lib_GetVersion(int a, int b, int c, int d) { return forward(GET_VERSION, a, b, c, d); }
int AF_Lib_Manual_Move(int a, int b, int c, int d) { return forward(MANUAL_MOVE, a, b, c, d); }
int AF_Lib_SetDefaultPosition(int a, int b, int c, int d) { return forward(SET_DEFAULT_POSITION, a, b, c, d); }
int AF_Lib_SoftLanding(int a, int b, int c, int d) { return forward(SOFT_LANDING, a, b, c, d); }
int AF_PowerOn_Init(int a, int b, int c, int d) { return forward(POWER_ON_INIT, a, b, c, d); }

}  // extern "C"
