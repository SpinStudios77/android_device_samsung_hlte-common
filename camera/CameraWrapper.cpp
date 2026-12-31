/*
 * Copyright (C) 2014-2016, The CyanogenMod Project
 * Copyright (C) 2017-2018, The LineageOS Project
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

/**
* @file CameraWrapper.cpp
*
* This file wraps a vendor camera module.
*
*/

// #define LOG_NDEBUG 0
// #define LOG_PARAMETERS

#define LOG_TAG "CameraWrapper"
#include <ctype.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <link.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <math.h>
#include <deque>
#include <map>
#include <mutex>
#include <string>
#include <thread>

#include <cutils/log.h>
#include <cutils/properties.h>
#include <utils/threads.h>
#include <utils/String8.h>
#include <hardware/hardware.h>
#include <hardware/camera.h>
#include <media/hardware/HardwareAPI.h> /* VideoNativeHandleMetadata */
#include <CameraParameters.h>

#include "Camera3Device.h"
#include "Camera3Info.h"
#include "Camera3Pictures.h"
#include "HdrFusion.h"
#include "VideoDenoise.h"

using android::VideoNativeHandleMetadata;
using android::hardware::camera::common::helper::CameraParameters;

static const char DIS_DISABLE[] = "disable";
static const char KEY_DIS[] = "dis";
static const char KEY_SUPPORTED_VIDEO_HIGH_FRAME_RATE_MODES[] = "video-hfr-values";
static const char KEY_ZSL[] = "zsl";
static const char KEY_METERING_HAL[] = "metering";
static const char METERING_ALL[] = "matrix";
static const char METERING_MIDDLE[] = "center";
/* For ExposureHelper.cpp: "1" for photos or "0" for videos, then the place to expose for, if any: "1 x y", -1000 to 1000. */
static const char METER_PLACE_PROP[] = "camera.meter.place";
static const char NO_AREAS[] = "(0,0,0,0,0)";
static const char ZSL_OFF[] = "off";
static const char ZSL_ON[] = "on";

static android::Mutex gCameraWrapperLock;
static camera_module_t *gVendorModule = 0;

static camera_notify_callback gUserNotifyCb = NULL;
static camera_data_callback gUserDataCb = NULL;
static camera_data_timestamp_callback gUserDataCbTimestamp = NULL;
static camera_request_memory gUserGetMemory = NULL;
static void *gUserCameraDevice = NULL;

static char **fixed_set_params = NULL;

static int camera_device_open(const hw_module_t* module, const char* name,
                hw_device_t** device);
static int camera_device_close(hw_device_t* device);
static int camera_get_number_of_cameras(void);
static int camera_get_camera_info(int camera_id, struct camera_info *info);
static int camera_send_command(struct camera_device * device, int32_t cmd,
                int32_t arg1, int32_t arg2);
int camera_set_parameters(struct camera_device * device, const char *params);
static bool set_up_for(struct camera_device *device, bool video);
static int camera_module_set_callbacks(const camera_module_callbacks_t *callbacks);
static int camera_set_torch_mode(const char *camera_id, bool enabled);

/*
 * "1": apps with the camera2 interface get the device of Camera3Device.cpp, and those with the old interface still this one.
 * Else there is only the old one, and Android translates between the two (ro.camera.legacy_camera2_shim).
 */
#define CAMERA2_PROP "persist.vendor.camera.camera2"

/*
 * Brief: whether the camera2 device is used. That can't change while the camera service runs.
 * Params: none.
 * Returns: see CAMERA2_PROP.
 */
static bool camera2_wanted()
{
    static const bool wanted = property_get_bool(CAMERA2_PROP, false);
    return wanted;
}

/*
 * Brief: camera_module_t::common.methods->open - opens a camera with the newest interface.
 * Params: module - this module; name - the camera; device - out.
 * Returns: 0 or an error.
 */
static int camera_open(const hw_module_t *module, const char *name, hw_device_t **device)
{
    if (camera2_wanted() && name && camera3::characteristics(atoi(name)))
        return camera3::open(module, name, device, camera_device_open);
    return camera_device_open(module, name, device);
}

/*
 * Brief: camera_module_t::open_legacy - opens a camera with the old interface.
 * Params: module - this module; name - the camera; version - of the interface; device - out.
 * Returns: 0 or an error.
 */
static int camera_open_legacy(const hw_module_t *module, const char *name, uint32_t version, hw_device_t **device)
{
    return version == CAMERA_DEVICE_API_VERSION_1_0 ? camera_device_open(module, name, device) : -EINVAL;
}

static struct hw_module_methods_t camera_module_methods = {
    .open = camera_open
};

#define KEY_VIDEO_FRAME_FORMAT "video-frame-format"

/*
 * Samsung vendor command of the stock HAL (QCamera2HardwareInterface::sendCommand,
 * 0x5e4). It marks the client as Samsung's own camera app: QCameraParameters::
 * setSamsungApp(true). Without it the HAL rejects every scene mode but "auto"
 * ("support only auto scene mode in 3rd party app"), which hides its HDR mode
 * (AE-bracketed frames merged inside the HAL).
 */
#define CAMERA_CMD_SET_SAMSUNG_CAMERA 1508

/*
 * Samsung HDR ("Rich tone") shot mode (sendCommand 0x3f6, arg1 1 = start,
 * 0 = reset). With it set, the next setParameters makes the HAL capture an
 * AE bracket (-2, 0, +2 EV). The HAL has no "hdr" scene mode of its own, so
 * the wrapper offers one on the back camera and turns it into this command.
 */
#define CAMERA_CMD_SET_HDR_SHOT 1014
/*
 * Samsung low-light shot (sendCommand 0x4f0, arg1 1 = start, 0 = reset). With it
 * set, the next setParameters makes the HAL capture NIGHT_FRAMES frames at the
 * same exposure, also uncompressed; Samsung's app averaged them. The wrapper
 * offers it as the standard "night" scene mode.
 */
#define CAMERA_CMD_SET_LOW_LIGHT_SHOT 1264
/*
 * Samsung's low light detection (sendCommand 0x547, arg1 1 = on, 0 = off). With it the HAL reports for
 * every preview picture whether a photo would need a long exposure. The report comes as preview
 * metadata of LOW_LIGHT_REPORT_SIZE bytes, with the answer at LOW_LIGHT_REPORT_VALUE.
 */
#define CAMERA_CMD_SET_LOW_LIGHT_DETECTION 1351
#define LOW_LIGHT_REPORT_SIZE 60
#define LOW_LIGHT_REPORT_VALUE 5  /* index of an int32_t */
#define LOW_LIGHT_DARK 1          /* a room in the evening and darker */
#define LOW_LIGHT_DIM 3           /* a lit room; 0 is brighter, 2 means that the lamp is on */
/*
 * Normal photos made of several pictures. The HAL's HDR shot takes a dark, a middle and a bright picture. If
 * it is asked for more, the rest gets the normal exposure, the one the preview shows. So the wrapper asks for
 * SMART_FRAMES: number 0 is about 3 EV darker than the photo, and from SMART_FIRST on they are the photo itself
 * (measured; what the HAL's list of exposures says doesn't matter, only how long it is). What is clipped in the
 * photo, like a lamp or the sky, comes from the dark one, so highlights keep their shape and colour without
 * choosing a mode.
 *
 * In dim light the normal ones are put on top of each other (hdr::NightMerger), which takes the noise away.
 * That allows a shorter exposure, like "smart stabilization" of Samsung's camera app: the exposure
 * program SHOT_MODE_SMART, together with "anti-shake", takes 1/33 s at most instead of 1/17 s and a
 * higher sensitivity for it, so a photo blurs half as much.
 *
 * The pictures come uncompressed, which also saves the HAL's JPEG in between.
 * persist.vendor.camera.steady=0 turns all of it off.
 */
#define STEADY_PROP "persist.vendor.camera.steady"
static const char KEY_SHOT_MODE[] = "shot-mode";
static const char KEY_ANTI_SHAKE[] = "anti-shake";
static const char SHOT_MODE_SMART[] = "10";
static const char SHOT_MODE_NONE[] = "0";
/*
 * The series: how many pictures, for normal photos, at night and for HDR. Number 0 is the dark one, 1 is only
 * 1 EV darker and never used, 2 is 1 EV brighter and used for dark areas, from SMART_FIRST on they are normal.
 */
#define SMART_FRAMES 6
/* 8 is the most: with 9 the camera program runs out of numbers for its buffers and hangs. */
#define NIGHT_SERIES 8
#define HDR_SERIES 6
#define SMART_FIRST 3
/* Pictures kept for a photo: the dark one and one of the normal ones, or all but number 1 in dim light. */
#define BRIGHT_FRAMES 2
#define DIM_FRAMES (2 + SMART_FRAMES - SMART_FIRST)
/*
 * The largest share of the bright picture in dark areas. It has the light of two normal ones, and the camera smears
 * less in it: edges were 1.4 times as strong there.
 */
#define BRIGHT_SHARE 0.5
/* The share of clipped pixels from which on the dark one is used. */
#define SMART_CLIPPED 0.0005
/* How much dark areas are brightened (hdr::nightToneMap), and the share of a colour cast that is taken away. */
#define HDR_LIFT 1.4
#define NIGHT_LIFT 1.6
/* The same for the front camera: its photos show faces, and hair has to stay dark. */
#define FRONT_LIFT 0.6
#define PHOTO_WHITE_BALANCE 0.25
/*
 * The share of the orange that is taken away from what lamps light, see hdr::coolLamps(). Only the back camera in dim light: from
 * LAMP_LIGHT_LEAST on, all of it from LAMP_LIGHT_MOST on. That is the ISO times the exposure in seconds: daylight has less than
 * 3, a room by day about 6, a room with a lamp in the evening 15 to 130.
 */
#define PHOTO_LAMPS 0.4
#define LAMP_LIGHT_LEAST 5.0
#define LAMP_LIGHT_MOST 14.0
/* Up to the first it is daylight, from the second on only lamps, see by_daylight(). */
#define DAY_LIGHT_MOST 4.5
#define LAMP_ALONE 9.0
/* How bright lamps and skies get, see hdr::fuse(): the HDR mode is there to hold them back. */
#define HDR_PUNCH 0.0
#define PHOTO_PUNCH 0.3
static const char SCENE_MODE_HDR[] = "hdr";
static const char SCENE_MODE_NIGHT[] = "night";

/* Multi-frame still capture modes, chosen by the app through the scene mode; SHOT_SMART by the wrapper, see STEADY_PROP. */
enum ShotMode { SHOT_NORMAL = 0, SHOT_HDR, SHOT_NIGHT, SHOT_SMART };
static const char *const SHOT_NAME[] = { "Photo", "HDR", "Night", "Smart" };
static ShotMode gShotMode[2] = { SHOT_NORMAL, SHOT_NORMAL };

/*
 * One multi-frame still capture. In HDR or low-light shot mode the HAL answers
 * takePicture with several uncompressed frames (picture format yuv422sp) on
 * the compressed-image callback. The wrapper keeps them, and a worker thread
 * merges them (HdrFusion.cpp) and sends the app one JPEG instead.
 */
/* What HDR photos are made of: a dark, a normal and a bright picture. The normal one is the reference. */
#define HDR_FRAMES 3
#define HDR_REF_FRAME 1
/*
 * The HAL's list of exposures for an HDR shot, a text among its constants, and what follows it. It takes as many
 * pictures as the list has entries. The wrapper puts a longer one there for normal photos, see set_exposures().
 */
static const char HAL_EXPOSURES[] = "-2,0,2\0" "0,0,0,0,0\0" "[PARM_DBG] AE_BRACKET ON";
#define NIGHT_FRAMES 5
/*
 * The front camera's low-light shot: its list is the second one among these texts, at LOW_LIGHT_AT, and gets longer, too. It even takes ten
 * pictures, but then closing the camera hangs.
 */
#define LOW_LIGHT_AT 7
#define FRONT_NIGHT_FRAMES 8
/* Apertures in hundredths, as in the EXIF of the HAL's photos. */
#define BACK_F_NUMBER 220
#define FRONT_F_NUMBER 245
/* How long to wait for the next frame before merging what came. */
#define SHOT_FRAME_WAIT_MS 2000
/*
 * Apps ask for JPEG quality 100. That is twice as large as with 95, and nobody sees a difference. Android's camera library writes
 * each photo several times until it's saved, 1.7 s for 8 MB, and the camera app doesn't react to buttons meanwhile.
 */
#define QUALITY_MOST 95

/*
 * Noise reduction (HdrFusion denoiseLuma + smoothChroma) of regular photos and
 * HDR shots. Night shots get theirs inside NightMerger::finish. Regular photos
 * are the HAL's JPEG, decoded and re-encoded with its own EXIF on a worker
 * thread; persist.vendor.camera.photo_nr=0 turns that off.
 */
#define PHOTO_NR_STRENGTH 1.5
#define PHOTO_CHROMA_RADIUS 4
#define HDR_NR_STRENGTH 1.5
/*
 * "1" tells ExposureHelper.cpp that the next series is for an HDR photo: if something is blown out, its first two pictures are
 * then 6 and 3 EV darker than the normal one. Without that, number 1 is a normal picture; it counts as dark if it
 * has less than DARK_SHARE of the brightness of the normal ones.
 */
#define SERIES_DEEP_PROP "camera.series.deep"
#define DARK_SHARE 0.6
/*
 * Sometimes the camera is late with the first exposure, and number 1 is the dark picture. It is taken instead of number 0 if it has less
 * than that share of its brightness.
 */
#define LATER_DARK 0.8
/* The darkest picture has less than that share of the dark one's brightness. */
#define DEEPEST_SHARE 0.8
#define HDR_CHROMA_RADIUS 4
#define SMART_CHROMA_RADIUS 4
#define NR_CHROMA_SIGMA 12.0
/*
 * What each kind of photo of the back camera looks like, see hdr::fuse(). A normal one is natural: dark places stay darker, and
 * a window by day may be white. HDR shows everything, from the garden in the shade to the clouds. Night is for dark places
 * and makes them brighter. open/hold: how much the exposure of dark and of bright areas is evened out; exposure: of the
 * whole picture; lift: of the last dark spots, see hdr::nightToneMap(); noise/chroma: how strongly the noise is filtered, in the
 * brightness and in the colours.
 */
static const struct { double open, hold, exposure, lift, noise; int chroma; } LOOK[] = {
    { 0.4, 0.6, 0.78, 0.8, PHOTO_NR_STRENGTH, SMART_CHROMA_RADIUS }, { 0.5, 1.0, 0.88, 0.7, PHOTO_NR_STRENGTH, SMART_CHROMA_RADIUS },
    { 0.4, 0.8, 1.15, 1.4, 2.0, 8 }, { 0.4, 0.6, 0.78, 0.8, PHOTO_NR_STRENGTH, SMART_CHROMA_RADIUS },
};
/* With a high sensitivity noise is all there is in the darkest areas: at ISO OPEN_NONE they are opened by OPEN_LEAST of that. */
#define OPEN_ALL 200.0
#define OPEN_NONE 1000.0
#define OPEN_LEAST 0.2
/* Smallest picture that gets it (all front camera photo sizes from 1280x720 up). */
#define PHOTO_NR_MIN_PIXELS (1280 * 720)
#define PHOTO_NR_PROP "persist.vendor.camera.photo_nr"
/* "1" while the autofocus searches (FocusHelper.cpp), and how long a photo waits for it at most. */
#define FOCUS_BUSY_PROP "camera.focus.busy"
/* Dead pixels of the back camera's sensor, if somebody has looked for them: "x,y;x,y;..." in its full size. */
#define DEAD_PIXELS_PROP "persist.camera.dead_pixels"
#define SENSOR_WIDTH 4128
#define SENSOR_HEIGHT 3096
#define FOCUS_WAIT_MS 900
/* While a photo is taken: the time in ms (CLOCK_MONOTONIC) until which the lens must not move, else "0". At most HOLD_MS. */
#define FOCUS_HOLD_PROP "camera.focus.hold"
#define HOLD_MS 2500
/* A focus is not cancelled in its first LATE_CANCEL_MS if a photo was given to the app less than PHOTO_END_MS ago. */
#define LATE_CANCEL_MS 250
/* "1" has init (init.target.rc) restart the camera program. It counts as stuck if no picture of a series came after STUCK_MS. */
#define DAEMON_RESTART_PROP "vendor.camera.daemon.restart"
#define STUCK_MS 4000
/* The HAL gives up on a call after 5 s without an answer. */
#define NO_ANSWER_MS 4500
#define PHOTO_END_MS 1500

struct PhotoNr {
    std::mutex lock;
    bool pending = false;    /* takePicture ran: the next compressed image is a photo */
    bool busy = false;       /* the worker is processing one (later ones pass untouched) */
    int quality = 95;        /* jpeg-quality of the pending photo */
    bool front = false;      /* it is from the front camera */
    bool bare = false;       /* the app wants no thumbnail in it */
    std::thread worker;
    int iso = 0;                /* what the app has set, else 0: see app_iso() */
    bool alike = false;         /* one of several photos with an exposure of the app: they have to stay alike */
};
static PhotoNr gPhotoNr;

struct ShotCapture {
    std::mutex lock;
    std::condition_variable cond;
    ShotMode mode = SHOT_NORMAL; /* mode of the capture in progress */
    bool armed = false;      /* a capture is collecting frames */
    int number = 0;          /* counts the captures, for shot_watch() */
    int expected = 0;        /* frames the HAL will send */
    int owed = 0;            /* HAL frames of this capture not seen yet (swallowed) */
    int series = 0;          /* all frames of a series with a dark one and unused ones, 0 for other captures */
    int received = 0;        /* frames kept so far */
    int width = 0;           /* picture size */
    int height = 0;
    int quality = 95;        /* jpeg-quality */
    int rotation = 0;        /* rotation (EXIF orientation) */
    int camera = 0;          /* camera id */
    camera_device_t *vendor = NULL;  /* the HAL's camera, it knows the exposure afterwards */
    std::string settings;    /* parameters at that moment, for the EXIF */
    std::deque<hdr::Frame> frames;  /* kept frames the worker hasn't taken yet */
    double firstLight = 0;          /* brightness of number 0 of a series */
    hdr::Frame darker;              /* number 1, if that is the dark one, see LATER_DARK */
    std::thread worker;
};
static ShotCapture gShot;

/*
 * Recording without copying the pictures. The HAL then sends a small struct per
 * frame that names the buffer with the picture. It writes it the way Android 5
 * did: type 0, camera source. Today's camera service only passes type 3, native
 * handle source, on to the encoder's process; both look the same otherwise. So
 * the wrapper changes the type on the way out, and puts the HAL's own type and
 * handle back when the frame is returned.
 */
static std::mutex gVideoLock;
static bool gVideoMetadata = false;  /* the HAL sends such structs, not pictures */
static std::map<VideoNativeHandleMetadata *, native_handle_t *> gVideoHandles;  /* frames under way, the HAL's handle */

/*
 * Noise reduction of videos up to 1080p at 30 pictures per second, see VideoDenoise.h.
 * persist.vendor.camera.video_nr=0 turns it off.
 */
#define VIDEO_NR_PROP "persist.vendor.camera.video_nr"
static std::mutex gVideoNrLock;
static hdr::VideoDenoiser gVideoNr;

/*
 * Module API 2.4 (the devices stay HALv1) so that the provider offers
 * set_torch_mode: Android 16's cameraserver has no HALv1 flash control.
 * The wrapper then owns the torch contract of a 2.4 module: torch off and
 * NOT_AVAILABLE while a camera is open, -EBUSY for torch requests meanwhile.
 */
camera_module_t HAL_MODULE_INFO_SYM = {
    .common = {
         .tag = HARDWARE_MODULE_TAG,
         .module_api_version = CAMERA_MODULE_API_VERSION_2_4,
         .hal_api_version = HARDWARE_HAL_API_VERSION,
         .id = CAMERA_HARDWARE_MODULE_ID,
         .name = "HLTE Camera Wrapper",
         .author = "The LineageOS Project",
         .methods = &camera_module_methods,
         .dso = NULL, /* remove compilation warnings */
         .reserved = {0}, /* remove compilation warnings */
    },
    .get_number_of_cameras = camera_get_number_of_cameras,
    .get_camera_info = camera_get_camera_info,
    .set_callbacks = camera_module_set_callbacks,
    .get_vendor_tag_ops = NULL, /* remove compilation warnings */
    .open_legacy = camera_open_legacy,
    .set_torch_mode = camera_set_torch_mode,
    .init = NULL, /* remove compilation warnings */
    .reserved = {0}, /* remove compilation warnings */
};

/*******************************************************************
 * Torch (rear LED through the max77803 "flash" camera class device)
 *******************************************************************/

#define TORCH_CAMERA_ID "0"
#define TORCH_PATH "/sys/class/camera/flash/rear_flash"

static std::mutex gTorchLock;
static const camera_module_callbacks_t *gModuleCallbacks = NULL;
static bool gTorchOn = false;
static int gOpenCameras = 0;

/*
 * Torch status goes to the provider from one worker thread, in order: the
 * provider forwards it under its own callback lock straight into
 * cameraserver, which may be inside a call into this module (open while
 * enumerating, setTorchMode).
 */
static std::mutex gStatusLock;
static std::condition_variable gStatusCond;
static std::deque<int> gStatusQueue;
static bool gStatusThreadStarted = false;

/*
 * Brief: worker loop delivering queued torch status changes to the provider.
 * Params: none.
 * Returns: never.
 */
static void torch_status_thread()
{
    for (;;) {
        int status;
        const camera_module_callbacks_t *callbacks;
        {
            std::unique_lock<std::mutex> lock(gStatusLock);
            gStatusCond.wait(lock, [] { return !gStatusQueue.empty(); });
            status = gStatusQueue.front();
            gStatusQueue.pop_front();
            callbacks = gModuleCallbacks;
        }
        if (callbacks && callbacks->torch_mode_status_change)
            callbacks->torch_mode_status_change(callbacks, TORCH_CAMERA_ID, status);
    }
}

/*
 * Brief: queue a torch status change for the provider (starts the worker once).
 * Params: status - a TORCH_MODE_STATUS_* value for camera TORCH_CAMERA_ID.
 * Returns: nothing.
 */
static void torch_notify(int status)
{
    std::lock_guard<std::mutex> lock(gStatusLock);
    if (!gStatusThreadStarted) {
        std::thread(torch_status_thread).detach();
        gStatusThreadStarted = true;
    }
    gStatusQueue.push_back(status);
    gStatusCond.notify_one();
}

/*
 * Brief: switch the rear LED in torch mode on or off through sysfs, or change its brightness.
 * Params: on - true for the level in camera3::kTorchLevel, or the usual one; false for off.
 * Returns: 0 on success, a negative errno otherwise.
 */
static int torch_write(bool on)
{
    int fd = open(TORCH_PATH, O_WRONLY | O_CLOEXEC);
    if (fd < 0) {
        int err = errno;
        ALOGE("%s: open %s: %s", __FUNCTION__, TORCH_PATH, strerror(err));
        return -err;
    }
    int level = property_get_int32(camera3::kTorchLevel, 0);    /* MAX77803_TORCH_IOUT */
    if (level < 1 || level > camera3::kTorchMost)
        level = camera3::kTorchUsual;
    char value[12];
    snprintf(value, sizeof(value), "%d", on ? level + camera3::kTorchDark : 0);
    ssize_t len = strlen(value);
    int ret = write(fd, value, len) == len ? 0 : -errno;
    if (ret)
        ALOGE("%s: write %s to %s: %s", __FUNCTION__, value, TORCH_PATH, strerror(-ret));
    close(fd);
    return ret;
}

/*
 * Brief: camera_module_t::set_callbacks - remember the provider's callbacks.
 * Params: callbacks - provider callbacks (torch and device status), may be NULL.
 * Returns: 0.
 */
static int camera_module_set_callbacks(const camera_module_callbacks_t *callbacks)
{
    std::lock_guard<std::mutex> lock(gStatusLock);
    gModuleCallbacks = callbacks;
    return 0;
}

/*
 * Brief: camera_module_t::set_torch_mode - drive the rear LED as a torch.
 * Params: camera_id - camera whose torch to set (only TORCH_CAMERA_ID has one);
 *         enabled - torch on or off.
 * Returns: 0 on success, -ENOSYS for a camera without torch, -EBUSY while a
 *          camera is open, or the sysfs write error.
 */
static int camera_set_torch_mode(const char *camera_id, bool enabled)
{
    if (!camera_id || strcmp(camera_id, TORCH_CAMERA_ID))
        return -ENOSYS;

    std::lock_guard<std::mutex> lock(gTorchLock);
    if (gOpenCameras > 0)
        return -EBUSY;

    int ret = torch_write(enabled);
    if (ret)
        return ret;

    gTorchOn = enabled;
    torch_notify(enabled ? TORCH_MODE_STATUS_AVAILABLE_ON : TORCH_MODE_STATUS_AVAILABLE_OFF);
    return 0;
}

/*
 * Brief: a camera is about to open; the HAL owns the flash LED until it closes,
 *        so switch the torch off and report it NOT_AVAILABLE.
 * Params: none.
 * Returns: nothing.
 */
static void torch_camera_opening()
{
    std::lock_guard<std::mutex> lock(gTorchLock);
    if (gOpenCameras++ > 0)
        return;
    if (gTorchOn) {
        torch_write(false);
        gTorchOn = false;
    }
    torch_notify(TORCH_MODE_STATUS_NOT_AVAILABLE);
}

/*
 * Brief: a camera closed (or failed to open); the torch is available again
 *        once no camera is open.
 * Params: none.
 * Returns: nothing.
 */
static void torch_camera_closed()
{
    std::lock_guard<std::mutex> lock(gTorchLock);
    if (gOpenCameras > 0 && --gOpenCameras == 0)
        torch_notify(TORCH_MODE_STATUS_AVAILABLE_OFF);
}

typedef struct wrapper_camera_device {
    camera_device_t base;
    int id;
    camera_device_t *vendor;
} wrapper_camera_device_t;

/*
 * Brief: the time.
 * Params: none.
 * Returns: milliseconds (CLOCK_MONOTONIC).
 */
static int64_t now_ms()
{
    timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1000LL + t.tv_nsec / 1000000;
}

/*
 * The HAL asks the camera program (mm-qcamera-daemon) for nearly everything and waits for the answer, in some places forever. If the
 * program is stuck, the call never comes back: no app gets a picture any more until the phone is restarted. So every call is noted in
 * gHalCalls while it runs, and hal_guard() looks after them.
 */
#define HAL_CALLS 16            /* calls that can be noted at the same time; the service has fewer threads */
#define HAL_STUCK_MS 12000      /* a call that takes longer won't come back; opening a camera may take 5 s on a busy phone */

static struct {
    std::atomic<int64_t> since; /* when it began, see now_ms(); 0 = free */
    std::atomic<const char *> name;
} gHalCalls[HAL_CALLS];

static std::mutex gGuardLock;                   /* for gGuardCond */
static std::condition_variable gGuardCond;      /* wakes hal_guard() */
static std::atomic<bool> gGuardIdle{false};     /* hal_guard() sleeps until the next call */

static void rescue(const char *why);

/*
 * Brief: find the call into the HAL that has been running longest.
 * Params: name - out, its name (NULL: not wanted).
 * Returns: when it began, 0 if none is running.
 */
static int64_t oldest_hal_call(const char **name)
{
    int64_t oldest = 0;
    for (auto &call : gHalCalls) {
        const int64_t since = call.since.load();
        if (since && (!oldest || since < oldest)) {
            oldest = since;
            if (name)
                *name = call.name.load();
        }
    }
    return oldest;
}

/*
 * Brief: thread that looks after the calls into the HAL: rescue() if one takes longer than HAL_STUCK_MS. Sleeps while there are none.
 * Params: none.
 * Returns: never.
 */
static void hal_guard()
{
    std::unique_lock<std::mutex> lock(gGuardLock);
    for (;;) {
        const char *name = "";
        const int64_t since = oldest_hal_call(&name);
        if (!since) {
            gGuardIdle = true;
            gGuardCond.wait(lock, [] { return oldest_hal_call(NULL) != 0; });
            gGuardIdle = false;
            continue;
        }
        const int64_t left = since + HAL_STUCK_MS - now_ms();
        if (left <= 0)
            rescue(name);
        gGuardCond.wait_for(lock, std::chrono::milliseconds(left > 0 ? left : HAL_STUCK_MS));
    }
}

/* Notes a call into the HAL as long as the object exists. */
class HalCall {
public:
    /*
     * Brief: note the call, start hal_guard() with the first one, wake it if it sleeps.
     * Params: name - of the function, for the log; has to stay valid.
     */
    explicit HalCall(const char *name) : mCall(-1)
    {
        static std::once_flag started;
        std::call_once(started, [] { std::thread(hal_guard).detach(); });
        for (int i = 0; i < HAL_CALLS && mCall < 0; i++) {
            int64_t free = 0;
            if (gHalCalls[i].since.compare_exchange_strong(free, now_ms())) {
                gHalCalls[i].name = name;
                mCall = i;
            }
        }
        if (gGuardIdle) {
            std::lock_guard<std::mutex> lock(gGuardLock);
            gGuardCond.notify_one();
        }
    }

    /* Brief: the call has come back. */
    ~HalCall()
    {
        if (mCall >= 0)
            gHalCalls[mCall].since = 0;
    }

    HalCall(const HalCall &) = delete;
    HalCall &operator=(const HalCall &) = delete;

private:
    int mCall;                  /* place in gHalCalls, -1 if there was none */
};

#define VENDOR_CALL(device, func, ...) ({ \
    wrapper_camera_device_t *__wrapper_dev = (wrapper_camera_device_t*) device; \
    HalCall __call(#func); \
    __wrapper_dev->vendor->ops->func(__wrapper_dev->vendor, ##__VA_ARGS__); \
})

#define CAMERA_ID(device) (((wrapper_camera_device_t *)(device))->id)

static void offer_merge_size();

static int check_vendor_module()
{
    int rv = 0;
    ALOGI("%s", __FUNCTION__);

    if(gVendorModule)
        return 0;

    rv = hw_get_module_by_class("camera", "vendor",
            (const hw_module_t **)&gVendorModule);

    if (rv)
        ALOGE("failed to open vendor camera module");
    else
        offer_merge_size();
    return rv;
}

/*
 * Brief: find a text among the constants of the HAL.
 * Params: text - the text; size - its bytes, with what has to follow it.
 * Returns: where it is in memory, or NULL if it isn't there exactly once.
 */
static char *hal_constant(const char *text, size_t size)
{
    struct Search {
        const char *text;
        size_t size;
        const char *hal;     /* where the HAL is loaded */
        char *found;
        int count;
    } search = { text, size, NULL, NULL, 0 };
    Dl_info info;
    if (!gVendorModule || !dladdr(gVendorModule->common.methods, &info))
        return NULL;
    search.hal = (const char *)info.dli_fbase;
    dl_iterate_phdr([](struct dl_phdr_info *lib, size_t, void *data) {
        Search *s = (Search *)data;
        bool ours = false;
        for (int i = 0; i < lib->dlpi_phnum; i++)
            ours = ours || (lib->dlpi_phdr[i].p_type == PT_LOAD &&
                            (const char *)(lib->dlpi_addr + (lib->dlpi_phdr[i].p_vaddr & -(ElfW(Addr))getpagesize())) == s->hal);
        for (int i = 0; ours && i < lib->dlpi_phnum; i++) {
            const ElfW(Phdr) &part = lib->dlpi_phdr[i];
            if (part.p_type != PT_LOAD || !(part.p_flags & PF_R) || part.p_filesz < s->size)
                continue;
            char *from = (char *)(lib->dlpi_addr + part.p_vaddr), *end = from + part.p_filesz;
            while ((from = (char *)memmem(from, end - from, s->text, s->size)) != NULL) {
                s->found = from++;
                s->count++;
            }
        }
        return ours ? 1 : 0;
    }, &search);
    return search.count == 1 ? search.found : NULL;
}

/*
 * Brief: teach the HAL a 4:3 size for videos that is larger than 1440x1080: apps like Camera Go take their HDR and night photos out of such a
 *        stream (see merge in Camera3Info.cpp). It only takes sizes that are in its lists for videos and the live picture, which can be written. 800x450
 *        and 3264x1836 make room, no app gets to see those.
 *        Only this process' copy changes.
 * Params: none.
 * Returns: nothing.
 */
static void offer_merge_size()
{
    static const int VIDEO[] = { 1920, 1080, 1440, 1080, 1280, 720, 800, 450, 720, 480, 640, 480, 352, 288, 320, 240, 176, 144, 3840, 2160 };
    static const int LIVE[] = { 800, 480, 720, 480, 640, 480, 352, 288, 320, 240, 176, 144, 3840, 2160, 3264, 1836 };
    int *video = (int *)hal_constant((const char *)VIDEO, sizeof(VIDEO)), *live = (int *)hal_constant((const char *)LIVE, sizeof(LIVE));
    if (!video || !live) {
        ALOGW("%s: the HAL's sizes are not where they should be", __FUNCTION__);
        return;
    }
    video[6] = live[14] = 2880;
    video[7] = live[15] = 2160;
}

/*
 * Brief: choose how many pictures the HAL takes for an HDR shot. It has that as a fixed text, "-2,0,2", which it
 *        reads each time it gets parameters while HDR is on; its code copes with any list. The longer
 *        text reaches into the one after it, for the low-light shot, so the HAL's own come back before anything
 *        else is chosen. They lie in a part of the library without code; only this process' copy changes.
 * Params: pictures - length of the series (up to 8, see NIGHT_SERIES), 0 for what the HAL has; lowLight - the same for the
 *         low-light shot, only if pictures is 0.
 * Returns: true if it takes that many now.
 */
static bool set_exposures(int pictures, int lowLight = 0)
{
    static_assert(2 * NIGHT_SERIES <= sizeof(HAL_EXPOSURES) && NIGHT_SERIES <= 8, "has to fit over the HAL's texts");
    static_assert(LOW_LIGHT_AT + 2 * FRONT_NIGHT_FRAMES <= sizeof(HAL_EXPOSURES) && FRONT_NIGHT_FRAMES <= 8, "that one, too");
    static char *where = NULL;
    static bool searched = false;
    static int now = 0, nowLowLight = 0;
    if (!searched) {
        searched = true;
        where = hal_constant(HAL_EXPOSURES, sizeof(HAL_EXPOSURES));
        if (where) {
            char *page = (char *)((uintptr_t)where & -(uintptr_t)getpagesize());
            if (mprotect(page, where + sizeof(HAL_EXPOSURES) - page, PROT_READ | PROT_WRITE)) {
                ALOGE("%s: can't change the HAL's exposures: %s", __FUNCTION__, strerror(errno));
                where = NULL;
            }
        } else {
            ALOGW("%s: the HAL's exposures are not where they should be", __FUNCTION__);
        }
    }
    if (where && (pictures != now || lowLight != nowLowLight)) {
        const auto list = [](char *text, int length) {
            for (int i = 0; i < 2 * length; i++)
                text[i] = i & 1 ? ',' : '0';
            if (length > 0)
                text[2 * length - 1] = 0;
        };
        memcpy(where, HAL_EXPOSURES, sizeof(HAL_EXPOSURES));
        list(where, pictures);
        list(where + LOW_LIGHT_AT, lowLight);
        now = pictures;
        nowLowLight = lowLight;
    }
    return now == pictures && nowLowLight == lowLight;
}

/*
 * The sizes an app chose while the back camera works with others, see setup_video(); empty if they
 * are the same. The app has to get its own sizes back, or the media recorder stops.
 */
static std::string gAppPreview, gAppVideo;
static std::string gAppParams;  /* everything the app set for the back camera */
static bool gSteady = false;    /* the app wants the stabilizer, and it's possible */
static bool gSteadyOn = false;  /* the running preview is set up for it, see send_parameters() */
static bool gSmart = false;     /* photos get the exposure program for dim light, see STEADY_PROP */
static bool gHdrSeries = false;    /* the HDR mode takes HDR_SERIES pictures, not the HAL's own three */
static bool gNightSeries = false;  /* the night mode takes a series with a dark picture, too */
static bool gFrontNight = false;   /* the night mode of the front camera takes FRONT_NIGHT_FRAMES pictures */
static bool gBurst = false;     /* the HAL is set up for a burst that the app didn't ask for */
static bool gQuick = false;     /* the next photo of the back camera is one of several, see camera3::kQuick */
static bool gFocusing = false;  /* the app has the back camera focus, or holds the focus */
static bool gVideoUnsaid = false;   /* the back camera records, but the app's parameters don't say so, see set_up_for() */
static bool gStaleSize = false;     /* the driver still has the sizes from before, see other_size() */
/* The exposure of the back camera while the app has locked it, as ExposureHelper.cpp counts it, see hold_exposure(). */
static struct {
    std::mutex lock;
    bool held = false;
    bool waits = false;         /* the app wants it, but there is no exposure yet */
    unsigned number = 0;        /* counts what is waited for, see lock_later() */
    int time = 0, gain = 0, compensation = 0;
} gExposureLock;
static int64_t gPreviewBegan = 0;   /* when the preview of the back camera started, see now_ms() */
static std::string gAppScene;   /* the app's mode, if the HAL takes a normal photo instead, for the flash */

static char *camera_fixup_getparams(int id, const char *settings)
{
    CameraParameters params;
    params.unflatten(android::String8(settings));

#ifdef LOG_PARAMETERS
    ALOGV("%s: original parameters:", __FUNCTION__);
    params.dump();
#endif

	const char *videoSizesStr = params.get(CameraParameters::KEY_SUPPORTED_VIDEO_SIZES);
	char tmpsz[strlen(videoSizesStr) + 10 + 1];
	sprintf(tmpsz, "3840x2160,%s", videoSizesStr);
	params.set(CameraParameters::KEY_SUPPORTED_VIDEO_SIZES, tmpsz);

    /* If the vendor has HFR values but doesn't also expose that
     * this can be turned off, fixup the params to tell the Camera
     * that it really is okay to turn it off.
     */
    params.setPreviewFormat("yuv420sp");
    params.set(KEY_VIDEO_FRAME_FORMAT, "yuv420sp");

    const char* hfrValues = params.get(KEY_SUPPORTED_VIDEO_HIGH_FRAME_RATE_MODES);
    if (hfrValues && *hfrValues && ! strstr(hfrValues, "off")) {
        char tmp[strlen(hfrValues) + 4 + 1];
        sprintf(tmp, "%s,off", hfrValues);
        params.set(KEY_SUPPORTED_VIDEO_HIGH_FRAME_RATE_MODES, tmp);
    }

    /* The HAL says no, but it has one for the back camera, see setup_video(). */
    if (id == 0) {
        params.set(CameraParameters::KEY_VIDEO_STABILIZATION_SUPPORTED, CameraParameters::TRUE);
        params.set(CameraParameters::KEY_VIDEO_STABILIZATION, gSteady ? CameraParameters::TRUE : CameraParameters::FALSE);
        if (!gAppPreview.empty()) {
            params.set(CameraParameters::KEY_PREVIEW_SIZE, gAppPreview.c_str());
            if (!gAppVideo.empty())
                params.set(CameraParameters::KEY_VIDEO_SIZE, gAppVideo.c_str());
        }
    }

    /*
     * The HAL lists "15,30". The media recorder refuses every other rate, although the preview range
     * covers them, on the back camera up to 120, of which 60 works for videos.
     */
    params.set(CameraParameters::KEY_SUPPORTED_PREVIEW_FRAME_RATES, id == 0 ? "15,24,30,60" : "15,24,30");

    /*
     * Offer the HDR and low-light shot modes as the standard "hdr" and "night"
     * scene modes (both cameras; if a camera's HAL answers with a plain JPEG
     * instead of a burst, shot_take_frame passes it on as a regular photo).
     */
    if (id < 2) {
        const char *scenes = params.get(CameraParameters::KEY_SUPPORTED_SCENE_MODES);
        android::String8 list(scenes ? scenes : CameraParameters::SCENE_MODE_AUTO);
        for (const char *mode : { SCENE_MODE_HDR, SCENE_MODE_NIGHT }) {
            if (!strstr(list.c_str(), mode)) {
                list.append(",");
                list.append(mode);
            }
        }
        params.set(CameraParameters::KEY_SUPPORTED_SCENE_MODES, list.c_str());
        if (gShotMode[id] != SHOT_NORMAL) {
            params.set(CameraParameters::KEY_SCENE_MODE,
                       gShotMode[id] == SHOT_HDR ? SCENE_MODE_HDR : SCENE_MODE_NIGHT);
        }
        /* The HAL switches to yuv422sp for a series of pictures; the app still gets a JPEG. */
        params.setPictureFormat(CameraParameters::PIXEL_FORMAT_JPEG);
        if (id == 0 && !gAppScene.empty())
            params.set(CameraParameters::KEY_SCENE_MODE, gAppScene.c_str());
        /* The app's flash mode, see send_parameters(). */
        CameraParameters app;
        app.unflatten(android::String8(id == 0 ? gAppParams.c_str() : ""));
        const char *flash = app.get(CameraParameters::KEY_FLASH_MODE), *flashes = params.get(CameraParameters::KEY_SUPPORTED_FLASH_MODES);
        if (flash && flashes && strstr(("," + std::string(flashes) + ",").c_str(), ("," + std::string(flash) + ",").c_str()))
            params.set(CameraParameters::KEY_FLASH_MODE, flash);
        /* The HAL forgets the places. */
        for (const char *key : { CameraParameters::KEY_FOCUS_AREAS, CameraParameters::KEY_METERING_AREAS, CameraParameters::KEY_AUTO_EXPOSURE_LOCK })
            if (app.get(key))
                params.set(key, app.get(key));
        if (id == 0 && gVideoUnsaid)
            params.set(CameraParameters::KEY_RECORDING_HINT, CameraParameters::FALSE);
    }

    android::String8 strParams = params.flatten();
    char *ret = strdup(strParams.c_str());

#ifdef LOG_PARAMETERS
    ALOGV("%s: fixed parameters:", __FUNCTION__);
    params.dump();
#endif
    return ret;
}

/**
 * Set up the HAL for a video. Samsung's own camera app knew how to get the stabilizer, 60 frames per
 * second and 4K out of it; other apps only set the standard keys.
 *
 * Stabilizer (libvdis, it reads the gyroscope): starts with "video-stabilization" in recording mode,
 * for 1080p (16:9 and 4:3) and 720p. The HAL then works with a larger picture (2304x1296 for 1080p)
 * and cuts the steady part out for the video, see send_parameters(). "dis" would start another one
 * from Qualcomm, whose statistics this HAL can't collect; the preview then fails.
 *
 * 4K and 60 frames per second: the post-processor makes preview and video in one pass only if both
 * have the same size. In two passes (26 ms each in 4K) it isn't fast enough, 19 frames per second are
 * left in 4K. So the preview gets the video's size.
 *
 * An app that looks at the preview pictures itself needs them in the size it chose, so it gets
 * neither the stabilizer nor the 4K preview.
 * @param params the app's parameters, changed as needed
 * @param id camera
 * @param video whether the app records or is about to
 * @param callbacks whether the app gets the preview pictures as data
 */
static void setup_video(CameraParameters &params, int id, bool video, bool callbacks)
{
    int width = 0, height = 0, minFps = 0, maxFps = 0;
    const char *stabilize = params.get(CameraParameters::KEY_VIDEO_STABILIZATION);
    const bool steady = stabilize && !strcmp(stabilize, CameraParameters::TRUE);

    params.set(KEY_ZSL, video ? ZSL_OFF : ZSL_ON);
    params.set(KEY_DIS, DIS_DISABLE);
    params.set(CameraParameters::KEY_VIDEO_STABILIZATION, CameraParameters::FALSE);
    if (id != 0)
        return;

    gAppPreview.clear();
    gAppVideo.clear();
    gSteady = false;
    if (!video || callbacks)
        return;

    params.getPreviewFpsRange(&minFps, &maxFps);
    params.getVideoSize(&width, &height);
    if (width <= 0 || height <= 0)
        params.getPreviewSize(&width, &height);

    const bool uhd = (width == 3840 || width == 2880) && height == 2160;
    const bool fast = minFps == 60000 && maxFps == 60000;
    gSteady = steady && !fast && ((width == 1920 && height == 1080) || (width == 1440 && height == 1080) ||
            (width == 1280 && height == 720));
    if (!uhd && !fast && !gSteady)
        return;

    const char *size = params.get(CameraParameters::KEY_PREVIEW_SIZE);
    gAppPreview = size ? size : "";
    size = params.get(CameraParameters::KEY_VIDEO_SIZE);
    gAppVideo = size ? size : "";
    params.setPreviewSize(width, height);
    params.setVideoSize(width, height);
    if (gSteady)
        params.set(CameraParameters::KEY_VIDEO_STABILIZATION, CameraParameters::TRUE);
}

/*
 * Brief: how often per second lamps flicker here, by the country's power grid. The HAL can find out
 *        itself ("auto"), but begins with exposures for 60 Hz and only changes them once it is sure,
 *        so in most of the world bright bands would run through pictures and videos at first.
 * Params: none.
 * Returns: "50hz" or "60hz", or "auto" if the country isn't known or has both, like Japan.
 */
static const char *grid_frequency()
{
    /* Countries with 60 Hz. Those with both, like Japan, are left to the HAL. */
    static const char SIXTY[] = " ag ai as aw bm br bs bz ca co cr cu do ec gt gu gy hn ht kn kr ky mp ms mx ni pa pe ph pr pw sa sr sv "
                                "tc tt tw um us ve vg vi ";
    static const char BOTH[] = " jp lr ";
    char value[PROPERTY_VALUE_MAX];
    /* The network's country, then the SIM's; for two SIMs they are lists. */
    for (const char *name : { "gsm.operator.iso-country", "gsm.sim.operator.iso-country" }) {
        property_get(name, value, "");
        const char *c = value;
        while (*c == ',')
            c++;
        if (!isalpha(c[0]) || !isalpha(c[1]))
            continue;
        const char country[] = { ' ', (char)tolower(c[0]), (char)tolower(c[1]), ' ', 0 };
        return strstr(BOTH, country) ? CameraParameters::ANTIBANDING_AUTO :
               strstr(SIXTY, country) ? CameraParameters::ANTIBANDING_60HZ : CameraParameters::ANTIBANDING_50HZ;
    }
    /* Without a SIM the time zone tells, except for America and Asia, where neighbours differ. */
    property_get("persist.sys.timezone", value, "");
    for (const char *place : { "Europe/", "Africa/", "Australia/" })
        if (!strncmp(value, place, strlen(place)))
            return CameraParameters::ANTIBANDING_50HZ;
    return CameraParameters::ANTIBANDING_AUTO;
}

/**
 * Did the app choose a place to focus on or to set the exposure by? Android asks for the whole picture if it
 * didn't (apps with the camera2 API), but the HAL then takes a small spot in the middle. For it that has to be
 * "no area".
 * @param params parameters, changed in place
 * @param key KEY_FOCUS_AREAS or KEY_METERING_AREAS
 * @return true if there is a place
 */
static bool place_chosen(CameraParameters &params, const char *key)
{
    const char *areas = params.get(key);
    int left, top, right, bottom, weight;
    if (!areas || !*areas || !strcmp(areas, NO_AREAS))
        return false;
    if (sscanf(areas, "(%d,%d,%d,%d,%d)", &left, &top, &right, &bottom, &weight) != 5 ||
        left > -1000 || top > -1000 || right < 1000 || bottom < 1000)
        return true;
    params.set(key, NO_AREAS);
    return false;
}

/**
 * Tell ExposureHelper.cpp which place of the back camera's picture should be exposed well.
 * @param area the app's metering area, or nullptr for the whole picture
 * @param photo whether the app is about to take photos, not videos
 */
static void expose_for(const char *area, bool photo)
{
    static std::string last = "?";
    int left, top, right, bottom;
    char place[32];
    snprintf(place, sizeof(place), "%d", photo);
    if (area && sscanf(area, "(%d,%d,%d,%d", &left, &top, &right, &bottom) == 4)
        snprintf(place, sizeof(place), "%d %d %d", photo, (left + right) / 2, (top + bottom) / 2);
    if (last == place)
        return;
    last = place;
    property_set(METER_PLACE_PROP, place);
}

/**
 * Which kind of photo the app wants. If it wants the flash in any case, that is one photo with it instead of
 * a series. If only when it's dark, HDR and night mode do without it, that's what they are for; see
 * send_parameters().
 * @param params the app's parameters
 * @param id camera
 * @param scene receives the app's mode if it gets a normal photo because of the flash, or ""
 * @return kind of photo
 */
static ShotMode wanted_mode(const CameraParameters &params, int id, std::string *scene)
{
    const char *mode = params.get(CameraParameters::KEY_SCENE_MODE);
    const char *hint = params.get(CameraParameters::KEY_RECORDING_HINT);
    const char *flash = params.get(CameraParameters::KEY_FLASH_MODE);
    scene->clear();
    if (id >= 2 || !mode || (hint && !strcmp(hint, "true")))
        return SHOT_NORMAL;
    const ShotMode want = !strcmp(mode, SCENE_MODE_HDR) ? SHOT_HDR : !strcmp(mode, SCENE_MODE_NIGHT) ? SHOT_NIGHT : SHOT_NORMAL;
    if (id != 0 || want == SHOT_NORMAL || !flash || strcmp(flash, CameraParameters::FLASH_MODE_ON))
        return want;
    *scene = mode;
    return SHOT_NORMAL;
}

/* The exposure control needs that long after the start of the preview until its values are those of this preview. */
#define EXPOSURE_KNOWN_MS 700

/*
 * Brief: has ExposureHelper.cpp hold the exposure that it has reported last. gExposureLock.lock has to be held.
 * Params: none.
 * Returns: whether there was one.
 */
static bool lock_present_exposure()
{
    char text[PROPERTY_VALUE_MAX];
    int time, gain;
    property_get(camera3::kExposure, text, "");
    if (sscanf(text, "%d %d", &time, &gain) != 2)
        return false;
    gExposureLock.held = true;
    gExposureLock.waits = false;
    gExposureLock.time = time;
    gExposureLock.gain = gain;
    property_set(camera3::kManualExposure, text);
    ALOGI("exposure locked: %s", text);
    return true;
}

/*
 * Brief: locks the exposure in a moment, if the app wants that and the preview has just begun.
 * Params: none.
 * Returns: at once; a thread of its own waits.
 */
static void lock_later()
{
    std::lock_guard<std::mutex> hold(gExposureLock.lock);
    if (!gExposureLock.waits)
        return;
    std::thread([number = ++gExposureLock.number] {
        usleep(EXPOSURE_KNOWN_MS * 1000);
        std::lock_guard<std::mutex> hold(gExposureLock.lock);
        if (gExposureLock.waits && gExposureLock.number == number)
            lock_present_exposure();
    }).detach();
}

/*
 * Brief: locks the exposure of the back camera through ExposureHelper.cpp if the app wants that. The HAL has a lock, too, but then
 *        its autofocus never ends, a photo undoes it, and the compensation has no effect.
 * Params: params - the app's parameters, changed for the HAL; normal - normal photos or videos, not HDR or night photos, which
 *         need their own exposures and the HAL's lock; running - the preview runs.
 * Returns: nothing; see gExposureLock.
 */
static void hold_exposure(CameraParameters &params, bool normal, bool running)
{
    const char *lock = params.get(CameraParameters::KEY_AUTO_EXPOSURE_LOCK);
    const int compensation = params.getInt(CameraParameters::KEY_EXPOSURE_COMPENSATION);
    std::unique_lock<std::mutex> hold(gExposureLock.lock);
    if (!lock || strcmp(lock, CameraParameters::TRUE) || !normal) {
        if (gExposureLock.held)
            property_set(camera3::kManualExposure, "");
        gExposureLock.held = gExposureLock.waits = false;
        gExposureLock.compensation = compensation;
        return;
    }
    params.set(CameraParameters::KEY_AUTO_EXPOSURE_LOCK, CameraParameters::FALSE);
    if (!gExposureLock.held) {
        if (!running || now_ms() - gPreviewBegan < EXPOSURE_KNOWN_MS || !lock_present_exposure()) {
            const bool first = !gExposureLock.waits;
            gExposureLock.waits = true;
            gExposureLock.compensation = compensation;
            hold.unlock();
            if (running && first)
                lock_later();
        }
        return;
    }
    int time = gExposureLock.time, gain = gExposureLock.gain;
    camera3::shiftExposure(compensation - gExposureLock.compensation, &time, &gain);
    char text[PROPERTY_VALUE_MAX];
    snprintf(text, sizeof(text), "%d %d", time, gain);
    property_set(camera3::kManualExposure, text);
}

/**
 * Turn the app's parameters into those for the HAL, and tell the HAL which kind of photo comes next.
 * @param device camera
 * @param settings the app's parameters
 * @param want kind of photo, from wanted_mode()
 * @return parameters for send_parameters(), valid until the next call
 */
char * camera_fixup_setparams(struct camera_device * device, const char * settings, ShotMode want)
{
    int id = CAMERA_ID(device);
    CameraParameters params;
    params.unflatten(android::String8(settings));

#ifdef LOG_PARAMETERS
    ALOGV("%s: original parameters:", __FUNCTION__);
    params.dump();
#endif

    /*
     * The HAL sets the exposure by the middle of the picture, unless told otherwise. If something black is
     * there, or a lamp, the rest comes out far too bright or too dark. Now the whole picture counts. A place
     * that the app chose, like the one that was tapped, never gets to the exposure control; for the back
     * camera ExposureHelper.cpp sees to it.
     */
    const bool place = place_chosen(params, CameraParameters::KEY_METERING_AREAS);
    if (params.get(KEY_METERING_HAL))
        params.set(KEY_METERING_HAL, place && id != 0 ? METERING_MIDDLE : METERING_ALL);
    place_chosen(params, CameraParameters::KEY_FOCUS_AREAS);
    /*
     * When apps let go of a tapped place, the focus follows the scene again, but Android first asks for that together with the old
     * place. The camera program then follows only a tiny part in the middle of the picture until the camera is closed: the
     * lens stayed near although everything had changed.
     */
    const char *focus = params.get(CameraParameters::KEY_FOCUS_MODE);
    if (id == 0 && focus && !strncmp(focus, "continuous", 10) && params.get(CameraParameters::KEY_FOCUS_AREAS))
        params.set(CameraParameters::KEY_FOCUS_AREAS, NO_AREAS);

    const char *flicker = params.get(CameraParameters::KEY_ANTIBANDING);
    if (flicker && !strcmp(flicker, CameraParameters::ANTIBANDING_AUTO))
        params.set(CameraParameters::KEY_ANTIBANDING, grid_frequency());

    const char* recordingHint = params.get(CameraParameters::KEY_RECORDING_HINT);
    bool isVideo = recordingHint && !strcmp(recordingHint, "true");
    if (id == 0)
        expose_for(place ? params.get(CameraParameters::KEY_METERING_AREAS) : nullptr, !isVideo);

    if (id == 0) {
        gAppParams = settings;
        hold_exposure(params, want == SHOT_NORMAL, VENDOR_CALL(device, preview_enabled));
    }
    setup_video(params, id, isVideo, VENDOR_CALL(device, msg_type_enabled, CAMERA_MSG_PREVIEW_FRAME) != 0);

    /*
     * The HAL changes to the format of a series and back by itself. If the settings still name the series' format when
     * there is none, it corrects that every time and starts the preview again with each setting: videos got gaps, and
     * with the stabilizer the new start came in the wrong size, so that every picture of the video was scrambled.
     */
    if (id < 2)
        params.setPictureFormat(CameraParameters::PIXEL_FORMAT_JPEG);

    /*
     * The "hdr" and "night" scene modes are the wrapper's: the HAL gets "auto"
     * plus the HDR or low-light shot command, sent before these parameters so
     * that the HAL's burst setup (done while applying them) sees it. Photos only.
     */
    const char *scene = params.get(CameraParameters::KEY_SCENE_MODE);
    if (scene && (!strcmp(scene, SCENE_MODE_HDR) || !strcmp(scene, SCENE_MODE_NIGHT)))
        params.set(CameraParameters::KEY_SCENE_MODE, CameraParameters::SCENE_MODE_AUTO);
    /* The HAL reads the list while it applies the parameters. */
    const bool series = set_exposures(id != 0 || isVideo ? 0 : want == SHOT_NIGHT ? NIGHT_SERIES :
                                      want == SHOT_HDR ? HDR_SERIES : gBurst ? SMART_FRAMES : 0,
                                      id != 0 && !isVideo && want == SHOT_NIGHT ? FRONT_NIGHT_FRAMES : 0);
    if (id == 0)
        gHdrSeries = want == SHOT_HDR && series;
    else
        gFrontNight = want == SHOT_NIGHT && series;
    if (id < 2 && want != gShotMode[id]) {
        /* The night mode of the back camera is an HDR shot for the HAL, unless that isn't the one we know. */
        const auto command = [&](ShotMode mode) {
            return mode == SHOT_HDR || (mode == SHOT_NIGHT && id == 0 && gNightSeries) ? CAMERA_CMD_SET_HDR_SHOT
                                                                                    : CAMERA_CMD_SET_LOW_LIGHT_SHOT;
        };
        if (gShotMode[id] != SHOT_NORMAL)
            VENDOR_CALL(device, send_command, command(gShotMode[id]), 0, 0);
        if (id == 0)
            gNightSeries = want == SHOT_NIGHT && series;
        int rc = 0;
        if (want != SHOT_NORMAL)
            rc = VENDOR_CALL(device, send_command, command(want), 1, 0);
        ALOGI("%s: shot mode %d -> %d: %d", __FUNCTION__, gShotMode[id], want, rc);
        gShotMode[id] = want;
    }

    /* The series for normal photos ends with the photo mode. It is an HDR shot for the HAL. */
    if (id == 0 && gBurst && (isVideo || want != SHOT_NORMAL)) {
        gBurst = false;
        if (want != SHOT_HDR && !gNightSeries)
            VENDOR_CALL(device, send_command, CAMERA_CMD_SET_HDR_SHOT, 0, 0);
    }
    /* Not for videos and the modes above, not if the app chooses the sensitivity itself, and not for photos in quick succession. */
    const char *quick = params.get(camera3::kQuick);
    const bool single = quick && !strcmp(quick, "1");
    params.remove(camera3::kQuick);
    if (id == 0) {
        gQuick = single;
        const char *iso = params.get("iso");
        gSmart = !isVideo && !single && !gExposureLock.held && !gExposureLock.waits && want == SHOT_NORMAL && (!iso || !strcmp(iso, "auto")) &&
                 property_get_bool(STEADY_PROP, true);
        params.set(KEY_SHOT_MODE, gSmart ? SHOT_MODE_SMART : SHOT_MODE_NONE);
        params.set(KEY_ANTI_SHAKE, gSmart ? "1" : "0");
    }

    android::String8 strParams = params.flatten();

    if (fixed_set_params[id])
        free(fixed_set_params[id]);
    fixed_set_params[id] = strdup(strParams.c_str());
    char *ret = fixed_set_params[id];

#ifdef LOG_PARAMETERS
    ALOGV("%s: fixed parameters:", __FUNCTION__);
    params.dump();
#endif

    return ret;
}

/*******************************************************************
 * Multi-frame still capture (see ShotCapture)
 *******************************************************************/

/*
 * Brief: wait for a running capture worker to finish (it may still deliver a JPEG).
 * Params: none.
 * Returns: nothing.
 */
static void shot_join_worker()
{
    if (gShot.worker.joinable() && gShot.worker.get_id() != std::this_thread::get_id())
        gShot.worker.join();
}

static std::atomic<int64_t> gPhotoGiven{-PHOTO_END_MS}; /* when the app got the last photo, see now_ms() */
static int64_t gFocusBegan = -LATE_CANCEL_MS;           /* when the app asked for the focus last */

/*
 * Brief: the camera program (mm-qcamera-daemon) is stuck. It doesn't recover from that, every later start of the camera would
 *        fail until the phone is restarted. So have it restarted and end this service, too, as the HAL in it only knows the old
 *        program. Android starts the service again, and apps get told that they have to open the camera anew.
 * Params: why - for the log.
 * Returns: nothing, ends the process.
 */
static void rescue(const char *why)
{
    static std::atomic<bool> begun{false};
    if (begun.exchange(true))
        return;
    ALOGE("the camera program is stuck (%s), restarting it", why);
    property_set(DAEMON_RESTART_PROP, "1");
    usleep(300000);
    _exit(1);
}

/*
 * Brief: wait for the first picture of a series, in a thread of its own; if none comes, rescue().
 * Params: number - gShot.number of that series.
 * Returns: nothing.
 */
static void shot_watch(int number)
{
    std::unique_lock<std::mutex> lock(gShot.lock);
    const bool ended = gShot.cond.wait_for(lock, std::chrono::milliseconds(STUCK_MS),
            [number] { return gShot.number != number || gShot.received > 0 || !gShot.armed; });
    lock.unlock();
    if (!ended)
        rescue("no picture came");
}

/*
 * Brief: tell the autofocus (FocusHelper.cpp) whether a photo is being taken. A lens that moves then makes it blurry, and the
 *        different exposures of a series would confuse the search.
 * Params: hold - true to keep the lens where it is.
 * Returns: nothing.
 */
static void hold_focus(bool hold)
{
    char until[PROPERTY_VALUE_MAX];
    snprintf(until, sizeof(until), "%lld", hold ? (long long)now_ms() + HOLD_MS : 0LL);
    property_set(FOCUS_HOLD_PROP, until);
}

/*
 * Brief: take the next kept frame, waiting up to SHOT_FRAME_WAIT_MS for it.
 * Params: f - receives the frame.
 * Returns: false when no more frame came (the capture is then closed).
 */
static bool shot_next_frame(hdr::Frame *f)
{
    std::unique_lock<std::mutex> lock(gShot.lock);
    gShot.cond.wait_for(lock, std::chrono::milliseconds(SHOT_FRAME_WAIT_MS),
            [] { return !gShot.frames.empty(); });
    if (gShot.frames.empty()) {
        gShot.armed = false;  /* late frames are dropped from now on */
        return false;
    }
    *f = std::move(gShot.frames.front());
    gShot.frames.pop_front();
    return true;
}

/*
 * Brief: how much exposure the photo took: the less light, the more. See LAMP_LIGHT_LEAST.
 * Params: vendor - the HAL's camera, still open.
 * Returns: ISO times seconds, 0 if it isn't known.
 */
static double exposure_taken(camera_device_t *vendor)
{
    char *now = vendor ? vendor->ops->get_parameters(vendor) : nullptr;
    if (!now)
        return 0;
    CameraParameters params;
    params.unflatten(android::String8(now));
    vendor->ops->put_parameters(vendor, now);
    const int iso = params.getInt("exif_iso"), shutter = params.getInt("exif_exptime");
    return iso > 0 && shutter > 0 ? (double)iso / shutter : 0;
}

/*
 * Brief: how much of the orange of lamps a photo should lose, by how dark the scene is.
 * Params: vendor - the HAL's camera, still open.
 * Returns: the strength for hdr::coolLamps(), 0 to PHOTO_LAMPS.
 */
static double lamp_strength(camera_device_t *vendor)
{
    return PHOTO_LAMPS * std::max(0.0, std::min(1.0, (exposure_taken(vendor) - LAMP_LIGHT_LEAST) / (LAMP_LIGHT_MOST - LAMP_LIGHT_LEAST)));
}

/*
 * Brief: whether a photo was taken by daylight, for hdr::fuse().
 * Params: vendor - the HAL's camera, still open.
 * Returns: 1 = outside by day, 0 = by the light of lamps.
 */
static double by_daylight(camera_device_t *vendor)
{
    return 1 - std::max(0.0, std::min(1.0, (exposure_taken(vendor) - DAY_LIGHT_MOST) / (LAMP_ALONE - DAY_LIGHT_MOST)));
}

/*
 * Brief: the EXIF of a merged shot, the same information as the HAL puts into a
 *        regular photo: camera and phone, date and time, exposure, lens, orientation,
 *        location (if the app gave one) and a thumbnail.
 * Params: vendor - the HAL's camera; settings - the parameters of the shot; rotation -
 *         clockwise display rotation; captured - capture time.
 * Returns: the EXIF values for hdr::encodeJpeg.
 */
static hdr::ExifInfo shot_exif(camera_device_t *vendor, const std::string &settings, int rotation, time_t captured)
{
    hdr::ExifInfo exif;
    exif.rotation = rotation;
    exif.make = "SAMSUNG";  /* what the HAL writes for regular photos */
    char model[PROPERTY_VALUE_MAX];
    property_get("ro.product.model", model, "");
    exif.model = model;
    struct tm local;
    char when[32];
    if (localtime_r(&captured, &local) && strftime(when, sizeof(when), "%Y:%m:%d %H:%M:%S", &local))
        exif.dateTime = when;

    /* The HAL leaves the exposure of a burst in its parameters, for Samsung's app, which also wrote its own JPEG. */
    if (vendor) {
        if (char *now = vendor->ops->get_parameters(vendor)) {
            CameraParameters params;
            params.unflatten(android::String8(now));
            vendor->ops->put_parameters(vendor, now);
            exif.shutter = std::max(0, params.getInt("exif_exptime"));
            exif.iso = std::max(0, params.getInt("exif_iso"));
            exif.focalLength = std::max(0, params.getInt("focallength-value-numerator"));
            exif.focalLength35 = std::max(0, params.getInt("focallength-35mm-value"));
        }
    }
    CameraParameters params;
    params.unflatten(android::String8(settings.c_str()));
    const char *flash = params.get(CameraParameters::KEY_FLASH_MODE);
    exif.flash = flash && !strcmp(flash, CameraParameters::FLASH_MODE_TORCH);
    const char *white = params.get(CameraParameters::KEY_WHITE_BALANCE);
    exif.whiteBalance = white && strcmp(white, CameraParameters::WHITE_BALANCE_AUTO) ? 1 : 0;
    const float step = params.getFloat(CameraParameters::KEY_EXPOSURE_COMPENSATION_STEP);
    if (step > 0)
        exif.exposureBias = (int)lround(params.getInt(CameraParameters::KEY_EXPOSURE_COMPENSATION) * step * 10);
    const char *lat = params.get(CameraParameters::KEY_GPS_LATITUDE);
    const char *lon = params.get(CameraParameters::KEY_GPS_LONGITUDE);
    const char *alt = params.get(CameraParameters::KEY_GPS_ALTITUDE);
    const char *time = params.get(CameraParameters::KEY_GPS_TIMESTAMP);
    const char *method = params.get(CameraParameters::KEY_GPS_PROCESSING_METHOD);
    if (lat && lon) {
        exif.location = true;
        exif.latitude = atof(lat);
        exif.longitude = atof(lon);
        exif.altitude = alt ? atof(alt) : 0;
        exif.gpsTime = time ? atol(time) : 0;
        exif.gpsMethod = method ? method : "";
    }
    return exif;
}

/**
 * The known dead pixels of the back camera's sensor.
 * @return their places, x and y
 */
static std::vector<std::pair<int, int>> dead_pixels()
{
    char value[PROPERTY_VALUE_MAX];
    std::vector<std::pair<int, int>> list;
    property_get(DEAD_PIXELS_PROP, value, "");
    int x, y, length;
    for (const char *p = value; sscanf(p, "%d,%d%n", &x, &y, &length) == 2; p += length + 1) {
        list.push_back({ x, y });
        if (p[length] != ';')
            break;
    }
    return list;
}

/**
 * The sensitivity of the last photo, once its pictures have come.
 * @param vendor the HAL's camera
 * @return ISO value, 0 if the HAL doesn't tell
 */
static int shot_iso(camera_device_t *vendor)
{
    int iso = 0;
    if (char *now = vendor ? vendor->ops->get_parameters(vendor) : nullptr) {
        CameraParameters params;
        params.unflatten(android::String8(now));
        vendor->ops->put_parameters(vendor, now);
        iso = std::max(0, params.getInt("exif_iso"));
    }
    return iso;
}

/*
 * Brief: whether the app wants no small picture in its photos, that is, one with the size 0x0. The HAL and hdr::encodeJpeg() always
 *        make one, so it has to be taken out then.
 * Params: params - the app's parameters.
 * Returns: true if so.
 */
static bool no_thumbnail(const CameraParameters &params)
{
    return params.getInt(CameraParameters::KEY_JPEG_THUMBNAIL_WIDTH) == 0 && params.getInt(CameraParameters::KEY_JPEG_THUMBNAIL_HEIGHT) == 0;
}

/*
 * Brief: worker of one multi-frame capture: HDR fuses the -2/0/+2 EV bracket,
 *        night averages the same-exposure burst as frames arrive; then encode a
 *        JPEG and send it to the app as the compressed image.
 * Params: none (uses gShot).
 * Returns: nothing.
 */
static void shot_worker()
{
    ShotMode mode;
    int expected, series, quality, rotation, camera;
    camera_device_t *vendor;
    std::string settings;
    {
        std::lock_guard<std::mutex> lock(gShot.lock);
        mode = gShot.mode;
        vendor = gShot.vendor;
        settings = gShot.settings;
        camera = gShot.camera;
        expected = gShot.expected;
        series = gShot.series;
        quality = gShot.quality;
        rotation = gShot.rotation;
    }
    auto ms = [](auto a, auto b) {
        return (long long)std::chrono::duration_cast<std::chrono::milliseconds>(b - a).count();
    };
    auto t0 = std::chrono::steady_clock::now();
    const time_t captured = time(nullptr);  /* the shot's date and time, for its EXIF */
    hdr::Frame result;
    int used = 0;

    if (mode == SHOT_HDR && !series) {
        hdr::Frame bracket[HDR_FRAMES];
        while (used < HDR_FRAMES && shot_next_frame(&bracket[used]))
            used++;
        auto t1 = std::chrono::steady_clock::now();
        int dx[HDR_FRAMES] = {0}, dy[HDR_FRAMES] = {0};
        hdr::FuseInfo info;
        const bool complete = used == HDR_FRAMES;
        if (complete)
            hdr::align(bracket, used, HDR_REF_FRAME, dx, dy);
        auto t2 = std::chrono::steady_clock::now();
        const double lift = camera == 0 ? HDR_LIFT : FRONT_LIFT;
        /*
         * People move, and the front camera's other two pictures only help where the normal one is white. If
         * nothing is, they would only bring noise and holes.
         */
        const bool alone = complete && camera != 0 && hdr::clippedShare(bracket[HDR_REF_FRAME]) < SMART_CLIPPED;
        if (alone) {
            result = std::move(bracket[HDR_REF_FRAME]);
            info.gain = hdr::balance(&result);
        } else if (complete)
            hdr::fuse(bracket, used, dx, dy, &result, &info, lift, HDR_PUNCH);
        else if (used > 0)
            result = std::move(bracket[std::min(used - 1, HDR_REF_FRAME)]);
        for (int i = 0; i < HDR_FRAMES; i++)
            bracket[i] = hdr::Frame();  /* free the frames before the noise reduction */
        auto t3 = std::chrono::steady_clock::now();
        const int iso = shot_iso(vendor);
        hdr::denoiseLuma(&result, HDR_NR_STRENGTH, iso);
        hdr::smoothChroma(&result, HDR_CHROMA_RADIUS, NR_CHROMA_SIGMA, iso);
        hdr::neutralizeCast(&result, PHOTO_WHITE_BALANCE, nullptr, nullptr, camera != 0);
        if (camera == 0)
            hdr::coolLamps(&result, lamp_strength(vendor));
        if (alone)
            hdr::nightToneMap(&result, lift);
        hdr::naturalSkin(&result);
        ALOGI("HDR: %d frames %dx%d, shifts (%d,%d) (%d,%d), capture %lld ms, align %lld ms, "
              "fuse %lld ms, denoise %lld ms", used, result.width, result.height, dx[0], dy[0],
              dx[2], dy[2], ms(t0, t1), ms(t1, t2), ms(t2, t3),
              ms(t3, std::chrono::steady_clock::now()));
        ALOGI("HDR: brightest parts at %.1f x white, %.1f %% brighter than white, made %.2f x as bright%s",
              info.range, 100 * info.bright, info.gain, info.late ? ", NO DARK PICTURE" : "");
    } else if (series) {  /* the back camera */
        auto arrived = t0;  /* of the last frame */
        const bool several = expected > BRIGHT_FRAMES;  /* the normal ones are merged */
        const int second = mode == SHOT_HDR ? 1 : 0;    /* HDR has a second dark one */
        const int first = (several ? 2 : 1) + second;   /* number of the first normal one, here */
        const std::vector<std::pair<int, int>> dead = dead_pixels();
        hdr::NightMerger merger;
        hdr::Frame f, dark, bright, deepest;
        char shifts[160] = "";
        while (used < expected && shot_next_frame(&f)) {
            arrived = std::chrono::steady_clock::now();
            if (f.width == SENSOR_WIDTH && f.height == SENSOR_HEIGHT)
                hdr::replaceDead(&f, dead);
            if (used == 0) {
                dark = std::move(f);
            } else if (used == second) {
                deepest = std::move(dark);  /* the first one was the darkest */
                dark = std::move(f);
            } else if (used < first) {
                bright = std::move(f);
            } else if (used == first) {
                if (several)
                    merger.start(std::move(f));
                else
                    result = std::move(f);
            } else {
                int dx, dy;
                merger.add(f, &dx, &dy);
                size_t n = strlen(shifts);
                snprintf(shifts + n, sizeof(shifts) - n, " (%d,%d)", dx, dy);
            }
            f = hdr::Frame();
            used++;
        }
        {
            std::lock_guard<std::mutex> lock(gShot.lock);
            if (gShot.darker.width > 0 && used > 0) {
                ALOGI("number 1 is the dark picture");
                dark = std::move(gShot.darker);
                gShot.darker = hdr::Frame();
            }
        }
        if (several && used > first)
            merger.average(&result);
        else if (used > 0 && used <= first)
            result = std::move(bright.width > 0 ? bright : dark);  /* better than nothing */
        auto t1 = std::chrono::steady_clock::now();
        hdr::FuseInfo info;
        if (used > first && deepest.width > 0 && hdr::brightness(dark) > DARK_SHARE * hdr::brightness(result)) {
            /* Nothing was blown out, or the exposure helper isn't ours: number 1 was a normal picture. */
            dark = std::move(deepest);
            deepest = hdr::Frame();
        }
        /* Now and then the exposure for the first picture comes too late, and it is a normal one. */
        if (deepest.width > 0 && dark.width > 0 && hdr::brightness(deepest) > DEEPEST_SHARE * hdr::brightness(dark)) {
            ALOGI("the darkest picture isn't dark, left out");
            deepest = hdr::Frame();
        }
        const bool deep = deepest.width > 0;
        const double clipped = used > 0 ? hdr::clippedShare(result) : 0;
        if ((clipped >= SMART_CLIPPED || bright.width > 0) && dark.width > 0 && used > first) {
            int dx[HDR_FRAMES] = {0}, dy[HDR_FRAMES] = {0};
            if (several) {
                merger.shiftOf(dark, &dx[0], &dy[0]);
                if (bright.width > 0)
                    merger.shiftOf(bright, &dx[2], &dy[2]);
            } else {
                hdr::Aligner aligner;
                aligner.setReference(result);
                aligner.shiftOf(dark, &dx[0], &dy[0]);
            }
            const int count = bright.width > 0 ? 3 : 2;
            int deepX = 0, deepY = 0;
            if (deep) {
                /* It is nearly black where the normal picture shows anything, so it is lined up with the dark one. */
                hdr::Aligner aligner;
                aligner.setReference(dark);
                aligner.shiftOf(deepest, &deepX, &deepY);
            }
            hdr::Frame all[HDR_FRAMES] = { std::move(dark), std::move(result), std::move(bright) };
            const double noisy = std::min(1.0, std::max(0.0, log(std::max(shot_iso(vendor), 1) / OPEN_ALL) / log(OPEN_NONE / OPEN_ALL)));
            hdr::fuse(all, count, dx, dy, &result, &info, 0, mode == SHOT_HDR ? HDR_PUNCH : PHOTO_PUNCH, BRIGHT_SHARE,
                      deep ? &deepest : nullptr, dx[0] + deepX, dy[0] + deepY, LOOK[mode].open * (1 - (1 - OPEN_LEAST) * noisy),
                      LOOK[mode].hold, LOOK[mode].exposure, by_daylight(vendor));
        } else if (used > 1) {
            info.gain = hdr::balance(&result, LOOK[mode].exposure);
        }
        dark = hdr::Frame();
        bright = hdr::Frame();
        deepest = hdr::Frame();
        auto t2 = std::chrono::steady_clock::now();
        const double noise = used > 0 ? hdr::estimateNoise(result) : 0;
        const int iso = shot_iso(vendor);
        if (used > 0) {
            hdr::denoiseLuma(&result, LOOK[mode].noise, iso);
            hdr::smoothChroma(&result, LOOK[mode].chroma, NR_CHROMA_SIGMA, iso);
            hdr::neutralizeCast(&result, PHOTO_WHITE_BALANCE, nullptr, nullptr, camera != 0);
            if (camera == 0)
                hdr::coolLamps(&result, lamp_strength(vendor));
            hdr::nightToneMap(&result, LOOK[mode].lift);
            hdr::naturalSkin(&result);
        }
        ALOGI("%s: %d frames %dx%d, shifts%s, last one after %lld ms, merged in %lld ms, highlights %lld ms, noise "
              "(%.1f, ISO %d) %lld ms; %.2f %% clipped, brightest parts at %.1f x white, made %.2f x as bright, bright one %.2f%s", SHOT_NAME[mode], used, result.width, result.height,
              shifts, ms(t0, arrived), ms(arrived, t1), ms(t1, t2), noise, iso, ms(t2, std::chrono::steady_clock::now()),
              100 * clipped, info.range, info.gain, info.crisp, info.late ? ", NO DARK PICTURE" : "");
    } else {
        auto arrived = t0;  /* of the last frame */
        hdr::NightMerger merger;
        hdr::Frame f;
        char shifts[160] = "";
        while (used < expected && shot_next_frame(&f)) {
            arrived = std::chrono::steady_clock::now();
            if (used == 0) {
                merger.start(std::move(f));
            } else {
                int dx, dy;
                merger.add(f, &dx, &dy);
                size_t n = strlen(shifts);
                snprintf(shifts + n, sizeof(shifts) - n, " (%d,%d)", dx, dy);
            }
            f = hdr::Frame();
            used++;
        }
        if (used > 0)
            merger.finish(&result, camera == 0 ? NIGHT_LIFT : FRONT_LIFT, camera != 0, shot_iso(vendor));
        ALOGI("%s: %d frames %dx%d, shifts%s, last one after %lld ms, merged in %lld ms", SHOT_NAME[mode], used,
              result.width, result.height, shifts, ms(t0, arrived), ms(t0, std::chrono::steady_clock::now()));
    }
    {
        /* this capture is done: any frame still to come is dropped */
        std::lock_guard<std::mutex> lock(gShot.lock);
        gShot.armed = false;
        gShot.frames.clear();
    }

    auto t3 = std::chrono::steady_clock::now();
    std::vector<uint8_t> jpeg;
    hdr::ExifInfo exif = shot_exif(vendor, settings, rotation, captured);
    exif.fNumber = camera == 0 ? BACK_F_NUMBER : FRONT_F_NUMBER;
    bool ok = used > 0 && hdr::encodeJpeg(result, quality, exif, &jpeg);
    result = hdr::Frame();
    ALOGI("%s: jpeg %lld ms, %zu bytes, total %lld ms", SHOT_NAME[mode],
          ms(t3, std::chrono::steady_clock::now()), jpeg.size(),
          ms(t0, std::chrono::steady_clock::now()));
    if (!ok || jpeg.empty()) {
        ALOGE("multi-frame capture: no frames or JPEG encoding failed");
        gUserNotifyCb(CAMERA_MSG_ERROR, CAMERA_ERROR_UNKNOWN, 0, gUserCameraDevice);
        return;
    }

    CameraParameters taken;
    taken.unflatten(android::String8(settings.c_str()));
    if (no_thumbnail(taken))
        camera3::completeExif(&jpeg, 0, 0, false);

    camera_memory_t *mem = gUserGetMemory(-1, jpeg.size(), 1, gUserCameraDevice);
    if (!mem || !mem->data) {
        ALOGE("multi-frame capture: no memory for the JPEG");
        if (mem)
            mem->release(mem);
        return;
    }
    memcpy(mem->data, jpeg.data(), jpeg.size());
    gPhotoGiven = now_ms();
    gUserDataCb(CAMERA_MSG_COMPRESSED_IMAGE, mem, 0, NULL, gUserCameraDevice);
    mem->release(mem);
}

/*
 * Brief: prepare a multi-frame capture before takePicture: the frames that
 *        follow are kept for merging instead of going to the app.
 * Params: device - camera (its last parameters give size, quality, rotation);
 *         mode - SHOT_HDR, SHOT_NIGHT or SHOT_SMART; frames - how many to merge (the
 *         HAL may send more).
 * Returns: nothing.
 */
static void shot_arm(struct camera_device *device, ShotMode mode, int frames)
{
    const int id = CAMERA_ID(device);
    shot_join_worker();
    CameraParameters params;
    if (fixed_set_params && fixed_set_params[id])
        params.unflatten(android::String8(fixed_set_params[id]));
    int width = 0, height = 0;
    params.getPictureSize(&width, &height);
    int quality = params.getInt(CameraParameters::KEY_JPEG_QUALITY);
    int rotation = params.getInt(CameraParameters::KEY_ROTATION);

    std::lock_guard<std::mutex> lock(gShot.lock);
    gShot.mode = mode;
    gShot.camera = id;
    gShot.vendor = ((wrapper_camera_device_t *)device)->vendor;
    gShot.settings = fixed_set_params && fixed_set_params[id] ? fixed_set_params[id] : "";
    gShot.expected = frames;
    gShot.armed = true;
    gShot.number++;
    gShot.series = mode == SHOT_SMART ? SMART_FRAMES : id != 0 ? 0 : mode == SHOT_NIGHT && gNightSeries ? NIGHT_SERIES :
                   mode == SHOT_HDR && gHdrSeries ? HDR_SERIES : 0;
    if (mode != SHOT_SMART && gShot.series)
        gShot.expected = 2 + gShot.series - SMART_FIRST + (mode == SHOT_HDR);  /* HDR also uses number 1 */
    gShot.owed = gShot.series ? gShot.series : frames;
    gShot.received = 0;
    gShot.frames.clear();
    gShot.darker = hdr::Frame();
    gShot.width = width;
    gShot.height = height;
    gShot.quality = quality > 0 ? std::min(quality, QUALITY_MOST) : QUALITY_MOST;
    gShot.rotation = rotation > 0 ? rotation : 0;
    ALOGI("%s: capture armed, %d frames, %dx%d, quality %d, rotation %d",
          SHOT_NAME[mode], gShot.expected, width, height,
          gShot.quality, gShot.rotation);
}

/*
 * Brief: cancel an armed capture (takePicture failed, or the camera is closing).
 * Params: none.
 * Returns: nothing.
 */
static void shot_disarm()
{
    std::lock_guard<std::mutex> lock(gShot.lock);
    gShot.armed = false;
    gShot.owed = 0;
    gShot.frames.clear();
    gShot.cond.notify_all();
}

/*
 * Brief: compressed-image callback hook: keep the frames of a multi-frame capture.
 * Params: data - the HAL buffer (an uncompressed frame in HDR/low-light mode).
 * Returns: true if the frame belonged to such a capture (do not forward it).
 */
static bool shot_take_frame(const camera_memory_t *data)
{
    std::lock_guard<std::mutex> lock(gShot.lock);
    if (gShot.owed <= 0)
        return false;
    gShot.owed--;
    if (!gShot.armed || gShot.received >= gShot.expected || !data || !data->data)
        return true;
    if (gShot.series) {
        const int number = gShot.series - 1 - gShot.owed;
        if (number < 2 && gShot.mode != SHOT_HDR && data->size >= (size_t)gShot.width * gShot.height) {
            /* the brightness comes first in the buffer, row by row */
            const uint8_t *const y = (const uint8_t *)data->data;
            uint64_t sum = 0;
            size_t all = 0;
            for (int row = 8; row < gShot.height; row += 24)
                for (int x = 8; x < gShot.width; x += 24, all++)
                    sum += y[(size_t)row * gShot.width + x];
            const double light = all ? (double)sum / all : 0;
            ALOGI("series: number %d has a brightness of %.0f", number, light);
            if (number == 0)
                gShot.firstLight = light;
            else if (light < LATER_DARK * gShot.firstLight)
                hdr::copyNv16(y, data->size, gShot.width, gShot.height, &gShot.darker);
        }
        if ((number == 1 && gShot.mode != SHOT_HDR) || (number == 2 && gShot.expected == BRIGHT_FRAMES))
            return true;  /* one of the exposures in between */
    }
    const uint8_t *p = (const uint8_t *)data->data;
    if (gShot.received == 0 && data->size >= 4 && p[0] == 0xFF && p[1] == 0xD8 &&
            data->size < (size_t)gShot.width * gShot.height * 2) {
        /*
         * A JPEG (SOI, and smaller than one raw frame) instead of the first
         * burst frame: this camera's HAL took a plain picture. Pass it on as a
         * regular photo (with its noise reduction) instead of waiting for a burst.
         */
        ALOGI("multi-frame capture: the HAL sent a JPEG, passing it on as a regular photo");
        gShot.armed = false;
        gShot.owed = 0;
        std::lock_guard<std::mutex> nrLock(gPhotoNr.lock);
        gPhotoNr.pending = property_get_bool(PHOTO_NR_PROP, true);
        gPhotoNr.quality = gShot.quality;
        gPhotoNr.front = gShot.camera != 0;
        gPhotoNr.iso = 0;
        gPhotoNr.alike = false;
        CameraParameters taken;
        taken.unflatten(android::String8(gShot.settings.c_str()));
        gPhotoNr.bare = no_thumbnail(taken);
        return false;
    }
    hdr::Frame f;
    if (!hdr::copyNv16((const uint8_t *)data->data, data->size, gShot.width, gShot.height, &f)) {
        ALOGE("multi-frame capture: frame of %zu bytes does not fit %dx%d", data->size,
              gShot.width, gShot.height);
        return true;
    }
    gShot.frames.push_back(std::move(f));
    if (++gShot.received == 1)
        gShot.worker = std::thread(shot_worker);
    gShot.cond.notify_all();
    return true;
}

/*******************************************************************
 * Regular photo noise reduction (see PhotoNr)
 *******************************************************************/

/*
 * Brief: wait for a running photo worker to finish (it may still deliver a JPEG).
 * Params: none.
 * Returns: nothing.
 */
static void photo_nr_join()
{
    if (gPhotoNr.worker.joinable() && gPhotoNr.worker.get_id() != std::this_thread::get_id())
        gPhotoNr.worker.join();
}

/*
 * Brief: the ISO value that an app has set through the camera2 interface, or that belongs to a locked exposure. The driver
 *        writes 100 into such photos, and the noise filter hardly did anything then.
 * Params: none.
 * Returns: the value, 0 if the exposure is automatic.
 */
static int app_iso()
{
    char text[PROPERTY_VALUE_MAX];
    int time, gain;
    property_get(camera3::kManualExposure, text, "");
    return sscanf(text, "%d %d", &time, &gain) == 2 ? camera3::isoValue(gain) : 0;
}

/*
 * Brief: before a regular takePicture: mark the next compressed image as a
 *        photo to clean up, unless it is a video snapshot or the feature is off.
 * Params: id - camera id (its last parameters give the JPEG quality).
 * Returns: nothing.
 */
static void photo_nr_arm(int id)
{
    CameraParameters params;
    if (fixed_set_params && fixed_set_params[id])
        params.unflatten(android::String8(fixed_set_params[id]));
    const char *hint = params.get(CameraParameters::KEY_RECORDING_HINT);
    const bool video = hint && !strcmp(hint, "true");
    const int quality = params.getInt(CameraParameters::KEY_JPEG_QUALITY);
    std::lock_guard<std::mutex> lock(gPhotoNr.lock);
    gPhotoNr.pending = !video && property_get_bool(PHOTO_NR_PROP, true);
    gPhotoNr.quality = quality > 0 ? std::min(quality, QUALITY_MOST) : QUALITY_MOST;
    gPhotoNr.front = id != 0;
    gPhotoNr.bare = no_thumbnail(params);
    gPhotoNr.iso = id == 0 ? app_iso() : 0;
    gPhotoNr.alike = gPhotoNr.iso > 0 && gQuick;
}

/*
 * Brief: worker for one regular photo: decode the HAL's JPEG, reduce its noise,
 *        re-encode it with the original EXIF and send it to the app. If any step
 *        fails, the original JPEG is sent unchanged.
 * Params: jpeg - the HAL's JPEG (moved in); quality - jpeg-quality to encode with; faces - it is from
 *         the front camera; bare - without a thumbnail; given - the ISO value that the app has set, or 0;
 *         alike - one of several photos with exposures that the app sets: they get the same treatment whatever
 *         their brightness is, and an even curve, or merging them would make coloured spots.
 * Returns: nothing.
 */
static void photo_nr_worker(std::vector<uint8_t> jpeg, int quality, bool faces, bool bare, int given, bool alike)
{
    using clock = std::chrono::steady_clock;
    auto ms = [](clock::time_point a, clock::time_point b) {
        return (long long)std::chrono::duration_cast<std::chrono::milliseconds>(b - a).count();
    };
    auto t0 = clock::now();
    hdr::Frame img;
    std::vector<uint8_t> out;
    bool ok = hdr::decodeJpeg(jpeg.data(), jpeg.size(), &img) &&
              (int64_t)img.width * img.height >= PHOTO_NR_MIN_PIXELS;
    auto t1 = clock::now();
    if (ok) {
        const int iso = given > 0 ? given : hdr::jpegIso(jpeg.data(), jpeg.size());
        ALOGI("Photo NR: ISO %d%s", iso, given > 0 ? " (app)" : "");
        hdr::denoiseLuma(&img, PHOTO_NR_STRENGTH, iso);
        hdr::smoothChroma(&img, PHOTO_CHROMA_RADIUS, NR_CHROMA_SIGMA, iso);
        if (alike) {
            hdr::evenLight(&img);
        } else {
            hdr::neutralizeCast(&img, PHOTO_WHITE_BALANCE, nullptr, nullptr, faces);
            hdr::naturalSkin(&img);
        }
    }
    auto t2 = clock::now();
    ok = ok && hdr::recodeJpeg(img, quality, jpeg.data(), jpeg.size(), &out) && !out.empty();
    auto t3 = clock::now();
    const int width = img.width, height = img.height;
    img = hdr::Frame();
    std::vector<uint8_t> &send = ok ? out : jpeg;
    if (bare)
        camera3::completeExif(&send, 0, 0, false);
    ALOGI("Photo NR: %dx%d, decode %lld ms, denoise %lld ms, encode %lld ms, %zu -> %zu bytes%s",
          width, height, ms(t0, t1), ms(t1, t2), ms(t2, t3), jpeg.size(), send.size(),
          ok ? "" : " (original sent)");

    camera_memory_t *mem = gUserGetMemory(-1, send.size(), 1, gUserCameraDevice);
    if (mem && mem->data) {
        memcpy(mem->data, send.data(), send.size());
        gPhotoGiven = now_ms();
        gUserDataCb(CAMERA_MSG_COMPRESSED_IMAGE, mem, 0, NULL, gUserCameraDevice);
    } else {
        ALOGE("Photo NR: no memory for the JPEG");
        gUserNotifyCb(CAMERA_MSG_ERROR, CAMERA_ERROR_UNKNOWN, 0, gUserCameraDevice);
    }
    if (mem)
        mem->release(mem);
    std::lock_guard<std::mutex> lock(gPhotoNr.lock);
    gPhotoNr.busy = false;
}

/*
 * Brief: compressed-image callback hook for regular photos: take the HAL's
 *        JPEG for the noise reduction worker.
 * Params: data - the HAL's JPEG buffer.
 * Returns: true if the worker took it (do not forward it); false to forward
 *          it as is (not a pending photo, the worker is busy, not a JPEG).
 */
static bool photo_nr_take(const camera_memory_t *data)
{
    std::lock_guard<std::mutex> lock(gPhotoNr.lock);
    const bool pending = gPhotoNr.pending;
    gPhotoNr.pending = false;
    if (!pending || gPhotoNr.busy || !data || !data->data || data->size < 4)
        return false;
    const uint8_t *p = (const uint8_t *)data->data;
    if (p[0] != 0xFF || p[1] != 0xD8)  /* not a JPEG (SOI) */
        return false;
    if (gPhotoNr.worker.joinable())
        gPhotoNr.worker.join();  /* not busy: the previous one has finished */
    gPhotoNr.busy = true;
    gPhotoNr.worker = std::thread(photo_nr_worker, std::vector<uint8_t>(p, p + data->size),
                                  gPhotoNr.quality, gPhotoNr.front, gPhotoNr.bare, gPhotoNr.iso, gPhotoNr.alike);
    return true;
}

/*******************************************************************
 * implementation of camera_device_ops functions
 *******************************************************************/

int camera_set_preview_window(struct camera_device * device,
        struct preview_stream_ops *window)
{
    ALOGI("%s->%08X->%08X", __FUNCTION__, (uintptr_t)device, (uintptr_t)(((wrapper_camera_device_t*)device)->vendor));

    if(!device)
        return -EINVAL;

    return VENDOR_CALL(device, set_preview_window, window);
}

static std::atomic<int> gLowLight{0};       /* the last report of the low light detection */
static std::atomic<bool> gDetecting{false}; /* the detection is on */
static bool gAppMetadata = false;           /* the app asked for preview metadata (faces) itself */

/*
 * Restarting the preview while the app waits for one of its calls. The camera service holds a lock
 * during such a call, the HAL waits for its callback threads when it stops the preview, and a callback
 * may be waiting for that lock: nobody would ever go on. So for that time callbacks end in the
 * wrapper. What gets lost is a preview picture or two and "the focus is moving".
 */
static std::atomic<bool> gQuiet{false};
static std::atomic<int> gCallbacks{0};  /* callbacks that are with the camera service right now */

/* One callback of the HAL. */
class Callback {
  public:
    /** Enter, unless callbacks shall end here. */
    Callback() {
        gCallbacks++;
        mGo = !gQuiet;
        if (!mGo)
            gCallbacks--;
    }
    /** Leave. */
    ~Callback() {
        if (mGo)
            gCallbacks--;
    }
    /** @return whether to call the camera service */
    explicit operator bool() const { return mGo; }

  private:
    bool mGo;
};

/* As long as one exists, no callback is with the camera service, if ok() says so. */
class Quiet {
  public:
    /** Keep callbacks away from the camera service, and wait a moment for one that is there. */
    Quiet() {
        gQuiet = true;
        for (int i = 0; i < 20 && gCallbacks > 0; i++)
            usleep(1000);
        mOk = gCallbacks == 0;
    }
    /** Let them through again. */
    ~Quiet() { gQuiet = false; }
    /** @return false if one is still there. It waits for the call we are in, so the preview must go on. */
    bool ok() const { return mOk; }

  private:
    bool mOk;
};

void camera_notify_cb(int32_t msg_type, int32_t ext1, int32_t ext2, void __attribute__((unused)) *user) {
    Callback callback;
    if (!callback)
        return;
    gUserNotifyCb(msg_type, ext1, ext2, gUserCameraDevice);
}


/**
 * Take a report of the low light detection out of the preview metadata.
 * @param data the callback's memory
 * @return true if it was one, the app doesn't get it then
 */
static bool low_light_report(const camera_memory_t *data)
{
    if (!data || !data->data || data->size != LOW_LIGHT_REPORT_SIZE)
        return false;
    const int32_t *v = (const int32_t *)data->data;
    if (v[0] != 0)  /* faces */
        return false;
    const int value = v[LOW_LIGHT_REPORT_VALUE];
    if (gLowLight.exchange(value) != value)
        ALOGI("low light detection: %d", value);
    return true;
}

/**
 * Switch the low light detection on while the back camera shows a preview for photos.
 * @param device camera
 * @param on on or off
 */
static void detect_low_light(struct camera_device *device, bool on)
{
    if (CAMERA_ID(device) != 0 || on == gDetecting)
        return;
    gDetecting = on;
    if (!on)
        gLowLight = 0;
    VENDOR_CALL(device, send_command, CAMERA_CMD_SET_LOW_LIGHT_DETECTION, on, 0);
    if (on)
        VENDOR_CALL(device, enable_msg_type, CAMERA_MSG_PREVIEW_METADATA);
    else if (!gAppMetadata)
        VENDOR_CALL(device, disable_msg_type, CAMERA_MSG_PREVIEW_METADATA);
}

void camera_data_cb(int32_t msg_type, const camera_memory_t *data, unsigned int index,
        camera_frame_metadata_t *metadata, void __attribute__((unused)) *user) {
    /* HDR / night burst frames go to the merge, regular photos to the noise reduction. */
    if (msg_type & CAMERA_MSG_COMPRESSED_IMAGE) {
        const bool kept = shot_take_frame(data) || photo_nr_take(data);
        bool last;
        {
            std::lock_guard<std::mutex> lock(gShot.lock);
            last = gShot.owed <= 0;
        }
        if (last)
            hold_focus(false);  /* all pictures are taken, the lens may move again */
        if (kept)
            return;
        gPhotoGiven = now_ms();
    }
    if ((msg_type & CAMERA_MSG_PREVIEW_METADATA) && low_light_report(data))
        return;
    Callback callback;
    if (!callback)
        return;
    gUserDataCb(msg_type, data, index, metadata, gUserCameraDevice);
}

/**
 * Clean a recorded frame, see gVideoNr.
 * @param data memory with the structs of all buffers
 * @param index buffer with the frame
 */
static void video_frame_clean(const camera_memory_t *data, unsigned index)
{
    int fd = -1;
    size_t size = 0;
    {
        std::lock_guard<std::mutex> lock(gVideoLock);
        if (!gVideoMetadata || !data || !data->data || data->size < (index + 1) * sizeof(VideoNativeHandleMetadata))
            return;
        const VideoNativeHandleMetadata *frame = (VideoNativeHandleMetadata *)data->data + index;
        const native_handle_t *h = frame->pHandle;
        /* the HAL's handle: the buffer, where the picture starts in it, its bytes */
        if (frame->eType != android::kMetadataBufferTypeCameraSource || !h || h->numFds < 1 || h->numInts < 2 || h->data[1] != 0)
            return;
        fd = h->data[0];
        size = h->data[2];
    }
    std::lock_guard<std::mutex> lock(gVideoNrLock);
    gVideoNr.frame(fd, size);
}

/**
 * Prepare the struct of a recorded frame for the camera service, see gVideoHandles.
 * @param data memory with the structs of all buffers
 * @param index buffer with the frame
 */
static void video_frame_out(const camera_memory_t *data, unsigned index)
{
    std::lock_guard<std::mutex> lock(gVideoLock);
    if (!gVideoMetadata || !data || !data->data || data->size < (index + 1) * sizeof(VideoNativeHandleMetadata))
        return;
    VideoNativeHandleMetadata *frame = (VideoNativeHandleMetadata *)data->data + index;
    if (frame->eType != android::kMetadataBufferTypeCameraSource || !frame->pHandle)
        return;
    gVideoHandles[frame] = frame->pHandle;
    frame->eType = android::kMetadataBufferTypeNativeHandleSource;
}

/**
 * Put the HAL's values back into the struct of a returned frame, see gVideoHandles.
 * @param opaque the struct; for a frame that came as a picture nothing happens
 */
static void video_frame_back(const void *opaque)
{
    std::lock_guard<std::mutex> lock(gVideoLock);
    auto it = gVideoHandles.find((VideoNativeHandleMetadata *)opaque);
    if (it == gVideoHandles.end())
        return;
    VideoNativeHandleMetadata *frame = it->first;
    if (frame->pHandle != it->second) {
        /* The service returned a copy, which belongs to us now. */
        native_handle_close(frame->pHandle);
        native_handle_delete(frame->pHandle);
        frame->pHandle = it->second;
    }
    frame->eType = android::kMetadataBufferTypeCameraSource;
    gVideoHandles.erase(it);
}

void camera_data_cb_timestamp(nsecs_t timestamp, int32_t msg_type,
        const camera_memory_t *data, unsigned index, __attribute__((unused)) void *user) {
    video_frame_clean(data, index);
    video_frame_out(data, index);
    gUserDataCbTimestamp(timestamp, msg_type, data, index, gUserCameraDevice);
}

camera_memory_t* camera_get_memory(int fd, size_t buf_size,
        uint_t num_bufs, void __attribute__((unused)) *user) {
    return gUserGetMemory(fd, buf_size, num_bufs, gUserCameraDevice);
}


void camera_set_callbacks(struct camera_device * device,
        camera_notify_callback notify_cb,
        camera_data_callback __attribute__((unused)) data_cb,
        camera_data_timestamp_callback data_cb_timestamp,
        camera_request_memory get_memory,
        void *user)
{
    ALOGI("%s->%08X->%08X", __FUNCTION__, (uintptr_t)device, (uintptr_t)(((wrapper_camera_device_t*)device)->vendor));
    ALOGI("%s", __FUNCTION__);

    if(!device)
        return;

    gUserNotifyCb = notify_cb;
    gUserDataCb = data_cb;
    gUserDataCbTimestamp = data_cb_timestamp;
    gUserGetMemory = get_memory;
    gUserCameraDevice = user;

    VENDOR_CALL(device, set_callbacks, camera_notify_cb, camera_data_cb,
            camera_data_cb_timestamp, camera_get_memory, user);
}

void camera_enable_msg_type(struct camera_device * device, int32_t msg_type)
{
    ALOGI("%s->%08X->%08X", __FUNCTION__, (uintptr_t)device, (uintptr_t)(((wrapper_camera_device_t*)device)->vendor));
    ALOGI("%s", __FUNCTION__);

    if(!device)
        return;

    if (msg_type & CAMERA_MSG_PREVIEW_METADATA)
        gAppMetadata = true;
    VENDOR_CALL(device, enable_msg_type, msg_type);
    if (CAMERA_ID(device) == 0 && (msg_type & CAMERA_MSG_PREVIEW_FRAME) && !gAppPreview.empty() &&
            !VENDOR_CALL(device, recording_enabled)) {
        /* The app wants to see the pictures, so they must have the size it chose. */
        const std::string settings = gAppParams;
        Quiet quiet;
        camera_set_parameters(device, settings.c_str());
    }
}

void camera_disable_msg_type(struct camera_device * device, int32_t msg_type)
{
    ALOGI("%s->%08X->%08X", __FUNCTION__, (uintptr_t)device, (uintptr_t)(((wrapper_camera_device_t*)device)->vendor));
    ALOGI("%s", __FUNCTION__);

    if(!device)
        return;

    if (msg_type & CAMERA_MSG_PREVIEW_METADATA) {
        gAppMetadata = false;
        if (gDetecting)  /* the wrapper still needs it */
            msg_type &= ~CAMERA_MSG_PREVIEW_METADATA;
    }
    VENDOR_CALL(device, disable_msg_type, msg_type);
}

int camera_msg_type_enabled(struct camera_device * device, int32_t msg_type)
{
    ALOGI("%s", __FUNCTION__);
    ALOGI("%s->%08X->%08X", __FUNCTION__, (uintptr_t)device, (uintptr_t)(((wrapper_camera_device_t*)device)->vendor));

    if(!device)
        return 0;

    return VENDOR_CALL(device, msg_type_enabled, msg_type);
}

/*
 * Brief: pass settings on to the HAL. If the camera program doesn't answer, rescue().
 * Params: device - camera; settings - all of them, flattened.
 * Returns: what the HAL returns.
 */
static int apply(struct camera_device *device, const char *settings)
{
    const int64_t begun = now_ms();
    const int ret = VENDOR_CALL(device, set_parameters, settings);
    if (ret != 0 && now_ms() - begun >= NO_ANSWER_MS)
        rescue("no answer to settings");
    return ret;
}

/**
 * Send parameters to the HAL.
 *
 * A series of pictures and the flash don't go together: the HAL then sometimes delivers a picture less than
 * it should, refuses the next photo, and the app hangs. So there is no flash while it is set up for a series.
 *
 * For the stabilizer they come twice, the way Samsung's app and media
 * recorder did it: before the preview starts, "video-stabilization" makes the HAL enlarge the
 * preview's and the video's picture. Once it runs, the key must be missing: "video-size" then
 * means the finished picture, which the HAL needs to know when the recording starts.
 * @param device camera
 * @param settings parameters from camera_fixup_setparams()
 * @param begin whether the preview is about to start
 * @return 0, or an error of the HAL
 */
static int send_parameters(struct camera_device *device, const char *settings, bool begin)
{
    if (CAMERA_ID(device) != 0)
        return apply(device, settings);

    CameraParameters params;
    params.unflatten(android::String8(settings));
    const char *flash = params.get(CameraParameters::KEY_FLASH_MODE);
    const bool dark = (gBurst || gShotMode[0] != SHOT_NORMAL) && flash &&
            strcmp(flash, CameraParameters::FLASH_MODE_OFF) && strcmp(flash, CameraParameters::FLASH_MODE_TORCH);
    const bool steady = gSteadyOn && !begin;
    if (!dark && !steady)
        return apply(device, settings);
    if (dark)
        params.set(CameraParameters::KEY_FLASH_MODE, CameraParameters::FLASH_MODE_OFF);
    if (steady)
        params.remove(CameraParameters::KEY_VIDEO_STABILIZATION);
    return apply(device, params.flatten().c_str());
}

/**
 * Whether the photo about to be taken should be made of several pictures: not if the app wants the
 * flash, or may want it because it's dark.
 * @param frames receives how many
 * @return true if so
 */
static bool smart_wanted(int *frames)
{
    const int light = gLowLight;
    if (!gSmart || !fixed_set_params || !fixed_set_params[0])
        return false;
    const bool dim = light == LOW_LIGHT_DARK || light == LOW_LIGHT_DIM;
    CameraParameters params;
    params.unflatten(android::String8(fixed_set_params[0]));
    const char *flash = params.get(CameraParameters::KEY_FLASH_MODE);
    if (flash && strcmp(flash, CameraParameters::FLASH_MODE_OFF) &&
            (dim || strcmp(flash, CameraParameters::FLASH_MODE_AUTO)))
        return false;
    *frames = dim ? DIM_FRAMES : BRIGHT_FRAMES;
    return true;
}

/**
 * Let the HAL take several pictures for the next photo, or one again, see STEADY_PROP. The preview starts
 * again for that. Left to itself, the HAL does it too fast and then hangs.
 * @param device the back camera
 * @param on several pictures
 * @return what it does now; not always what was wanted, see Quiet
 */
static bool set_burst(struct camera_device *device, bool on)
{
    if (on == gBurst)
        return on;
    Quiet quiet;
    if (!quiet.ok())
        return gBurst;
    if (!set_exposures(on ? SMART_FRAMES : 0))
        return gBurst;  /* not the HAL we know */
    const bool running = VENDOR_CALL(device, preview_enabled);
    if (running)
        VENDOR_CALL(device, stop_preview);
    gBurst = on;
    VENDOR_CALL(device, send_command, CAMERA_CMD_SET_HDR_SHOT, on, 0);
    /* The HAL works out the number of pictures while it applies parameters. */
    if (fixed_set_params && fixed_set_params[0])
        send_parameters(device, fixed_set_params[0], false);
    if (running) {
        const int rv = VENDOR_CALL(device, start_preview);
        ALOGI("%s for the next photo, preview: %d", on ? "a series" : "one picture", rv);
        gDetecting = false;
        detect_low_light(device, rv == 0 && gSmart);
    }
    return on;
}

/*
 * A focus the app asked for while the search was running. The camera program would stop the lens in the middle of it, so the
 * call has to wait, but not the app's thread: the preview comes through the same one with Android's camera2 layer, and stood
 * still for up to FOCUS_WAIT_MS. A tap also begins like that. Its real call only comes after the first one has returned,
 * and was dropped if that took longer than 0.5 s: the lens stayed where it was.
 */
static struct {
    std::mutex lock;                /* also held during the call, so that nothing overtakes it */
    std::condition_variable cond;
    unsigned number = 0;            /* counts them, an old thread must not make a newer one's call */
    bool pending = false;
} gLateFocus;

/**
 * Thread for one late focus: waits until the search has settled, then makes the call unless it's not wanted any more.
 * @param device the back camera; only used while the focus is pending
 * @param number of this focus
 */
static void late_focus(struct camera_device *device, unsigned number)
{
    std::unique_lock<std::mutex> lock(gLateFocus.lock);
    const int64_t began = now_ms();
    while (gLateFocus.pending && gLateFocus.number == number && now_ms() - began < FOCUS_WAIT_MS &&
            property_get_bool(FOCUS_BUSY_PROP, false))
        gLateFocus.cond.wait_for(lock, std::chrono::milliseconds(15));
    if (!gLateFocus.pending || gLateFocus.number != number)
        return;
    ALOGI("focus after %d ms", (int)(now_ms() - began));
    VENDOR_CALL(device, auto_focus);
    gLateFocus.pending = false;
    gLateFocus.cond.notify_all();
}

/**
 * Forget a late focus. When this returns, its call has been made or never will be.
 */
static void drop_late_focus()
{
    std::lock_guard<std::mutex> lock(gLateFocus.lock);
    if (gLateFocus.pending)
        ALOGI("the waiting focus isn't needed any more");
    gLateFocus.pending = false;
    gLateFocus.cond.notify_all();
}

/**
 * Before a photo: wait until a late focus has been called, if there is one.
 */
static void finish_late_focus()
{
    std::unique_lock<std::mutex> lock(gLateFocus.lock);
    gLateFocus.cond.wait_for(lock, std::chrono::milliseconds(2 * FOCUS_WAIT_MS), [] { return !gLateFocus.pending; });
}

/**
 * If the app has switched the flash on or off, change between a series and one picture for the next photo at once. Else
 * that would hold up the first tap or photo after it.
 * @param device the back camera
 */
static void follow_flash(struct camera_device *device)
{
    static std::string last;
    CameraParameters params;
    params.unflatten(android::String8(fixed_set_params[0]));
    const char *flash = params.get(CameraParameters::KEY_FLASH_MODE);
    if (!flash || last == flash)
        return;
    last = flash;
    int frames;
    if (gSmart && !gFocusing && VENDOR_CALL(device, preview_enabled) && !VENDOR_CALL(device, recording_enabled))
        set_burst(device, smart_wanted(&frames));
}

/* How long the driver may need after a photo until it lets the preview start again. Usually it's at most 0.4 s. */
#define PREVIEW_BUSY_MS 3000

/*
 * Brief: starts the preview. For some time after a photo was delivered, the driver still tidies up and refuses that (-ENOSYS,
 *        Android's "invalid operation"); then this waits for it.
 * Params: device - camera.
 * Returns: 0 or the driver's error.
 */
static int start_vendor_preview(struct camera_device * device)
{
    int rv = VENDOR_CALL(device, start_preview);
    const int64_t begun = now_ms();
    while (rv == -ENOSYS && now_ms() - begun < PREVIEW_BUSY_MS) {
        usleep(30000);
        rv = VENDOR_CALL(device, start_preview);
    }
    if (now_ms() - begun >= 30)
        ALOGI("the driver was still busy, the preview started after %d ms: %d", (int)(now_ms() - begun), rv);
    return rv;
}

int camera_start_preview(struct camera_device * device)
{
    ALOGI("%s", __FUNCTION__);
    ALOGI("%s->%08X->%08X", __FUNCTION__, (uintptr_t)device, (uintptr_t)(((wrapper_camera_device_t*)device)->vendor));

    if(!device)
        return -EINVAL;

    if (CAMERA_ID(device) != 0)
        return start_vendor_preview(device);

    int frames;
    set_burst(device, smart_wanted(&frames));  /* before the start it costs nothing */
    if (gSteady)
        send_parameters(device, fixed_set_params[0], true);
    int rv = start_vendor_preview(device);
    gStaleSize = false;
    gPreviewBegan = now_ms();
    lock_later();
    if (rv != 0) {
        usleep(200000);
        rv = VENDOR_CALL(device, start_preview);
        if (rv != 0)
            rescue("the preview doesn't start");
    }
    gSteadyOn = gSteady && rv == 0;
    detect_low_light(device, rv == 0 && gSmart);
    if (gSteadyOn)
        send_parameters(device, fixed_set_params[0], false);
    return rv;
}

void camera_stop_preview(struct camera_device * device)
{
    ALOGI("%s", __FUNCTION__);
    ALOGI("%s->%08X->%08X", __FUNCTION__, (uintptr_t)device, (uintptr_t)(((wrapper_camera_device_t*)device)->vendor));

    if(!device)
        return;

    if (CAMERA_ID(device) == 0)
        drop_late_focus();
    VENDOR_CALL(device, stop_preview);
    if (CAMERA_ID(device) == 0)
        gSteadyOn = gFocusing = false;
}

int camera_preview_enabled(struct camera_device * device)
{
    ALOGI("%s", __FUNCTION__);
    ALOGI("%s->%08X->%08X", __FUNCTION__, (uintptr_t)device, (uintptr_t)(((wrapper_camera_device_t*)device)->vendor));

    if(!device)
        return -EINVAL;

    return VENDOR_CALL(device, preview_enabled);
}

int camera_store_meta_data_in_buffers(struct camera_device * device, int enable)
{
    ALOGI("%s", __FUNCTION__);
    ALOGI("%s->%08X->%08X", __FUNCTION__, (uintptr_t)device, (uintptr_t)(((wrapper_camera_device_t*)device)->vendor));

    if(!device)
        return -EINVAL;

    int rv = VENDOR_CALL(device, store_meta_data_in_buffers, enable);
    std::lock_guard<std::mutex> lock(gVideoLock);
    gVideoMetadata = enable && rv == 0;
    gVideoHandles.clear();
    return rv;
}

int camera_start_recording(struct camera_device * device)
{
    ALOGI("%s", __FUNCTION__);
    ALOGI("%s->%08X->%08X", __FUNCTION__, (uintptr_t)device, (uintptr_t)(((wrapper_camera_device_t*)device)->vendor));

    if(!device)
        return EINVAL;

    if (CAMERA_ID(device) == 0 && !gAppParams.empty() && !VENDOR_CALL(device, recording_enabled)) {
        CameraParameters app;
        app.unflatten(android::String8(gAppParams.c_str()));
        const char *hint = app.get(CameraParameters::KEY_RECORDING_HINT);
        if (!hint || strcmp(hint, CameraParameters::TRUE))
            gVideoUnsaid = set_up_for(device, true);
    }

    {
        /* The noise reduction needs to know the size, and has no time for 60 pictures per second. */
        CameraParameters params;
        const int id = CAMERA_ID(device);
        if (fixed_set_params && fixed_set_params[id])
            params.unflatten(android::String8(fixed_set_params[id]));
        int width = 0, height = 0, least = 0, most = 0;
        params.getVideoSize(&width, &height);
        params.getPreviewFpsRange(&least, &most);
        std::lock_guard<std::mutex> lock(gVideoNrLock);
        gVideoNr.stop();
        if (least <= 30000 && property_get_bool(VIDEO_NR_PROP, true))
            gVideoNr.start(width, height);
    }
    const int rv = VENDOR_CALL(device, start_recording);
    if (rv != 0 && gVideoUnsaid) {
        gVideoUnsaid = false;
        set_up_for(device, false);
    }
    return rv;
}

void camera_stop_recording(struct camera_device * device)
{
    ALOGI("%s", __FUNCTION__);
    ALOGI("%s->%08X->%08X", __FUNCTION__, (uintptr_t)device, (uintptr_t)(((wrapper_camera_device_t*)device)->vendor));

    if(!device)
        return;

    VENDOR_CALL(device, stop_recording);
    {
        std::lock_guard<std::mutex> lock(gVideoNrLock);
        gVideoNr.stop();
    }
    if (CAMERA_ID(device) == 0 && gVideoUnsaid) {
        gVideoUnsaid = false;
        set_up_for(device, false);
    }
}

int camera_recording_enabled(struct camera_device * device)
{
    ALOGI("%s", __FUNCTION__);
    ALOGI("%s->%08X->%08X", __FUNCTION__, (uintptr_t)device, (uintptr_t)(((wrapper_camera_device_t*)device)->vendor));

    if(!device)
        return -EINVAL;

    return VENDOR_CALL(device, recording_enabled);
}

void camera_release_recording_frame(struct camera_device * device,
                const void *opaque)
{
    if(!device)
        return;

    video_frame_back(opaque);
    VENDOR_CALL(device, release_recording_frame, opaque);
}

/**
 * Is the autofocus, while it follows the scene for photos, just looking for the sharpest place?
 * @param device camera
 * @return true if so; no if an app holds the focus through the camera2 interface
 */
static bool focus_searches(struct camera_device *device)
{
    char fixed[PROPERTY_VALUE_MAX];
    return property_get(camera3::kManualFocus, fixed, "") == 0 &&
            CAMERA_ID(device) == 0 && fixed_set_params && fixed_set_params[0] &&
            strstr(fixed_set_params[0], "focus-mode=continuous") && !strstr(fixed_set_params[0], "recording-hint=true") &&
            property_get_bool(FOCUS_BUSY_PROP, false);
}

/**
 * Before a photo: if the autofocus is just looking for the sharpest place, give it the time to get there. The
 * camera program would stop the lens in the middle of it.
 * @param device camera
 */
static void let_focus_settle(struct camera_device *device)
{
    if (!focus_searches(device))
        return;
    int waited = 0;
    while (waited < FOCUS_WAIT_MS && property_get_bool(FOCUS_BUSY_PROP, false)) {
        usleep(15000);
        waited += 15;
    }
    if (waited > 0)
        ALOGI("waited %d ms for the focus", waited);
}

int camera_auto_focus(struct camera_device * device)
{
    ALOGI("%s", __FUNCTION__);
    ALOGI("%s->%08X->%08X", __FUNCTION__, (uintptr_t)device, (uintptr_t)(((wrapper_camera_device_t*)device)->vendor));

    if(!device)
        return -EINVAL;


    if (CAMERA_ID(device) == 0) {
        /*
         * Apps focus before a photo with the flash. Decide now whether it is one picture or a series: once
         * the HAL focuses, the preview can't start again, and the camera would hang.
         */
        int frames;
        if (gSmart && !gFocusing && VENDOR_CALL(device, preview_enabled))
            set_burst(device, smart_wanted(&frames));
        gFocusing = true;
        gFocusBegan = now_ms();
        drop_late_focus();
        if (focus_searches(device)) {
            std::lock_guard<std::mutex> lock(gLateFocus.lock);
            gLateFocus.pending = true;
            std::thread(late_focus, device, ++gLateFocus.number).detach();
            return 0;
        }
    }
    return VENDOR_CALL(device, auto_focus);
}

int camera_cancel_auto_focus(struct camera_device * device)
{
    ALOGI("%s", __FUNCTION__);
    ALOGI("%s->%08X->%08X", __FUNCTION__, (uintptr_t)device, (uintptr_t)(((wrapper_camera_device_t*)device)->vendor));

    if(!device)
        return -EINVAL;

    if (CAMERA_ID(device) == 0) {
        /*
         * After each photo the camera app lets go of the focus. If somebody taps on something right after a photo, that comes
         * just after the new focus has begun, and nothing would happen on the tap.
         */
        const int64_t now = now_ms();
        if (gFocusing && now - gFocusBegan < LATE_CANCEL_MS && now - gPhotoGiven < PHOTO_END_MS) {
            ALOGI("the end of the photo doesn't cancel the new focus");
            return 0;
        }
        gFocusing = false;
        drop_late_focus();
    }
    return VENDOR_CALL(device, cancel_auto_focus);
}

/*
 * If a photo comes less than a second after the last one, the driver starts a burst mode of its own: it goes on taking pictures that
 * nobody wants, and refuses the preview for 0.8 s after this photo. So it is quicker to wait for the rest of the second.
 */
#define PHOTO_PACE_MS 1010

/*
 * Brief: waits until the driver takes a photo as a single one, see above.
 * Params: none.
 * Returns: nothing.
 */
static void keep_photo_pace()
{
    static int64_t last = -PHOTO_PACE_MS;
    const int64_t wait = last + PHOTO_PACE_MS - now_ms();
    if (wait > 0 && wait <= PHOTO_PACE_MS)
        usleep(wait * 1000);
    last = now_ms();
}

int camera_take_picture(struct camera_device * device)
{
    ALOGI("%s", __FUNCTION__);
    ALOGI("%s->%08X->%08X", __FUNCTION__, (uintptr_t)device, (uintptr_t)(((wrapper_camera_device_t*)device)->vendor));

    if(!device)
        return -EINVAL;

    /* Not while a video runs, it would stand still. And if the app has the focus held, the search has ended, and there was a wait before that. */
    const bool filming = VENDOR_CALL(device, recording_enabled);
    if (filming)
        ;
    else if (!gFocusing)
        let_focus_settle(device);
    else if (CAMERA_ID(device) == 0)
        finish_late_focus();
    int id = CAMERA_ID(device);
    if (id == 0 && gStaleSize && VENDOR_CALL(device, preview_enabled) && !VENDOR_CALL(device, recording_enabled))
        set_up_for(device, false);
    ShotMode mode = id < 2 ? gShotMode[id] : SHOT_NORMAL;
    int frames = mode == SHOT_HDR ? HDR_FRAMES : id != 0 && gFrontNight ? FRONT_NIGHT_FRAMES : NIGHT_FRAMES;
    if (id == 0 && mode == SHOT_NORMAL) {
        /* The HAL is set up for a series since the preview started; changing that takes a third of a second. */
        bool series = smart_wanted(&frames);
        if (gFocusing && series != gBurst) {  /* too late, see camera_auto_focus() */
            series = gBurst;
            frames = DIM_FRAMES;
        }
        if (set_burst(device, series))
            mode = SHOT_SMART;
    }
    if (id == 0 && mode != SHOT_NORMAL)
        property_set(SERIES_DEEP_PROP, mode == SHOT_HDR ? "1" : "0");
    if (mode != SHOT_NORMAL)
        shot_arm(device, mode, frames);
    else
        photo_nr_arm(id);
    if (id == 0)
        hold_focus(true);
    if (!filming)
        keep_photo_pace();
    int ret = VENDOR_CALL(device, take_picture);
    if (id == 0 && ret)
        hold_focus(false);
    if (mode != SHOT_NORMAL && ret)
        shot_disarm();
    if (mode != SHOT_NORMAL && !ret) {
        std::lock_guard<std::mutex> lock(gShot.lock);
        std::thread(shot_watch, gShot.number).detach();
    }
    if (mode == SHOT_SMART && ret)
        set_burst(device, false);
    if (mode == SHOT_NORMAL && ret) {
        std::lock_guard<std::mutex> lock(gPhotoNr.lock);
        gPhotoNr.pending = false;
    }
    return ret;
}

int camera_cancel_picture(struct camera_device * device)
{
    ALOGI("%s", __FUNCTION__);
    ALOGI("%s->%08X->%08X", __FUNCTION__, (uintptr_t)device, (uintptr_t)(((wrapper_camera_device_t*)device)->vendor));

    if(!device)
        return -EINVAL;

    return VENDOR_CALL(device, cancel_picture);
}

/*
 * Brief: starts the preview of the back camera again with the app's parameters, set up for a video or for photos. For apps that
 *        begin to record without KEY_RECORDING_HINT: the HAL would do that itself, but fails while it is set up for photos made of
 *        several pictures, and hangs then.
 * Params: device - the back camera; video - for a video.
 * Returns: whether that was possible; not while a callback is under way, see Quiet.
 */
static bool set_up_for(struct camera_device *device, bool video)
{
    CameraParameters app;
    app.unflatten(android::String8(gAppParams.c_str()));
    app.set(CameraParameters::KEY_RECORDING_HINT, video ? CameraParameters::TRUE : CameraParameters::FALSE);
    const android::String8 settings = app.flatten();
    std::string scene;
    const ShotMode want = wanted_mode(app, 0, &scene);
    Quiet quiet;
    if (!quiet.ok())
        return false;
    drop_late_focus();
    VENDOR_CALL(device, stop_preview);
    gSteadyOn = gFocusing = false;
    gAppScene = scene;
    send_parameters(device, camera_fixup_setparams(device, settings.c_str(), want), true);
    camera_start_preview(device);
    ALOGI("the preview is set up for %s now", video ? "a video" : "photos");
    return true;
}

/*
 * Brief: whether the app wants photos or a preview of another size while the driver is set up for photos made of several pictures.
 *        The driver only takes over the size of those when the preview starts. It would go on delivering the old one, which nobody
 *        can use. And the preview goes on after such a photo, although apps think that it has stopped and give it another size.
 * Params: wish - the app's new parameters for the back camera.
 * Returns: true if so.
 */
static bool other_size(const CameraParameters &wish)
{
    if ((!gBurst && gShotMode[0] == SHOT_NORMAL) || !fixed_set_params || !fixed_set_params[0])
        return false;
    CameraParameters present;
    present.unflatten(android::String8(fixed_set_params[0]));
    for (const char *key : { CameraParameters::KEY_PICTURE_SIZE, CameraParameters::KEY_PREVIEW_SIZE }) {
        const char *before = present.get(key), *now = wish.get(key);
        if (before && now && strcmp(before, now))
            return true;
    }
    return false;
}

/*
 * Brief: whether a list of places for focus or exposure makes sense: "(left,top,right,bottom,weight),..." from -1000 to 1000 with
 *        weights from 1 to 1000, or five zeros. Android's interface wants an error for others, the HAL just ignores them.
 * Params: places - the list, may be NULL; most - how many places the camera can have.
 * Returns: true if so.
 */
static bool places_valid(const char *places, int most)
{
    int left, top, right, bottom, weight, length, count = 0;
    for (const char *at = places; at && *at == '('; at += length) {
        length = 0;
        if (++count > most)
            return false;
        if (sscanf(at, "(%d,%d,%d,%d,%d)%n", &left, &top, &right, &bottom, &weight, &length) != 5 || !length)
            return false;
        if (left || top || right || bottom || weight) {
            if (left < -1000 || top < -1000 || right > 1000 || bottom > 1000 || left >= right || top >= bottom || weight < 1 || weight > 1000)
                return false;
        } else if (at != places || at[length])
            return false;   /* "none" stands alone */
        if (at[length] == ',')
            length++;
    }
    return true;
}

int camera_set_parameters(struct camera_device * device, const char *params)
{
    ALOGI("%s", __FUNCTION__);
    ALOGI("%s->%08X->%08X", __FUNCTION__, (uintptr_t)device, (uintptr_t)(((wrapper_camera_device_t*)device)->vendor));

    if(!device)
        return -EINVAL;

    CameraParameters wish;
    wish.unflatten(android::String8(params));
    if (!places_valid(wish.get(CameraParameters::KEY_FOCUS_AREAS), std::max(1, wish.getInt(CameraParameters::KEY_MAX_NUM_FOCUS_AREAS))) ||
            !places_valid(wish.get(CameraParameters::KEY_METERING_AREAS), std::max(1, wish.getInt(CameraParameters::KEY_MAX_NUM_METERING_AREAS))))
        return -EINVAL;
    android::String8 withHint;
    if (CAMERA_ID(device) == 0 && gVideoUnsaid) {
        wish.set(CameraParameters::KEY_RECORDING_HINT, CameraParameters::TRUE);
        withHint = wish.flatten();
        params = withHint.c_str();
    }
    std::string scene;
    ShotMode want = wanted_mode(wish, CAMERA_ID(device), &scene);
    if (CAMERA_ID(device) == 0) {
        gAppScene = scene;
        if (other_size(wish))
            gStaleSize = true;
        const char *hint = wish.get(CameraParameters::KEY_RECORDING_HINT);
        const bool film = gBurst && hint && !strcmp(hint, CameraParameters::TRUE);
        if ((want != gShotMode[0] || gStaleSize || film) && VENDOR_CALL(device, preview_enabled) &&
                !VENDOR_CALL(device, recording_enabled)) {
            /*
             * The HAL would start the preview again by itself, but too fast: the photo then has the wrong
             * format or never comes. If it can't be stopped now, the kind of photo stays for the moment.
             */
            Quiet quiet;
            if (quiet.ok()) {
                drop_late_focus();
                VENDOR_CALL(device, stop_preview);
                gSteadyOn = gFocusing = false;
                int ret = send_parameters(device, camera_fixup_setparams(device, params, want), true);
                camera_start_preview(device);
                return ret;
            }
            want = gShotMode[0];
        }
    }
    const char *tmp = camera_fixup_setparams(device, params, want);
    if (CAMERA_ID(device) != 0 || gSteady == gSteadyOn || !VENDOR_CALL(device, preview_enabled) ||
            VENDOR_CALL(device, recording_enabled)) {
        int ret = send_parameters(device, tmp, false);
        if (CAMERA_ID(device) == 0 && gSmart != gDetecting && VENDOR_CALL(device, preview_enabled))
            detect_low_light(device, gSmart);
        if (CAMERA_ID(device) == 0)
            follow_flash(device);
        return ret;
    }

    /* The stabilizer comes and goes with a new start of the preview; if that can't be now, with the next one. */
    Quiet quiet;
    if (!quiet.ok())
        return send_parameters(device, tmp, false);
    VENDOR_CALL(device, stop_preview);
    gSteadyOn = false;
    int ret = send_parameters(device, tmp, true);
    camera_start_preview(device);
    return ret;
}

char* camera_get_parameters(struct camera_device * device)
{
    ALOGI("%s", __FUNCTION__);
    ALOGI("%s->%08X->%08X", __FUNCTION__, (uintptr_t)device, (uintptr_t)(((wrapper_camera_device_t*)device)->vendor));

    if(!device)
        return NULL;

    char* params = VENDOR_CALL(device, get_parameters);

    char * tmp = camera_fixup_getparams(CAMERA_ID(device), params);
    VENDOR_CALL(device, put_parameters, params);
    params = tmp;

    return params;
}

static void camera_put_parameters(struct camera_device *device, char *params)
{
    ALOGI("%s", __FUNCTION__);
    ALOGI("%s->%08X->%08X", __FUNCTION__, (uintptr_t)device, (uintptr_t)(((wrapper_camera_device_t*)device)->vendor));

    if(params)
        free(params);
}

/**
 * Changes the driver between a series and one picture now, if the next photo needs that. Else it would happen while the photo is
 * taken, and the live picture that starts again for it has an old exposure at first.
 * @param device camera
 * @return 1 if the live picture has started again, else 0
 */
static int ready_for_photo(struct camera_device *device)
{
    int frames;
    if (CAMERA_ID(device) != 0 || gShotMode[0] != SHOT_NORMAL || gFocusing || VENDOR_CALL(device, recording_enabled))
        return 0;
    const bool series = smart_wanted(&frames);
    return series != gBurst && set_burst(device, series) == series;
}

int camera_send_command(struct camera_device * device,
            int32_t cmd, int32_t arg1, int32_t arg2)
{
    ALOGI("%s", __FUNCTION__);
    ALOGI("%s->%08X->%08X", __FUNCTION__, (uintptr_t)device, (uintptr_t)(((wrapper_camera_device_t*)device)->vendor));

    if(!device)
        return -EINVAL;

    if (cmd == camera3::kReadyForPhoto)
        return ready_for_photo(device);
    return VENDOR_CALL(device, send_command, cmd, arg1, arg2);
}

void camera_release(struct camera_device * device)
{
    ALOGI("%s", __FUNCTION__);
    ALOGI("%s->%08X->%08X", __FUNCTION__, (uintptr_t)device, (uintptr_t)(((wrapper_camera_device_t*)device)->vendor));

    if(!device)
        return;

    /* A capture still being merged or cleaned up must finish before the app goes away. */
    shot_disarm();
    shot_join_worker();
    photo_nr_join();
    if (CAMERA_ID(device) == 0)
        drop_late_focus();
    VENDOR_CALL(device, release);
}

int camera_dump(struct camera_device * device, int fd)
{
    if(!device)
        return -EINVAL;

    return VENDOR_CALL(device, dump, fd);
}

extern "C" void heaptracker_free_leaked_memory(void);

static int camera_device_close(hw_device_t* device)
{
    int ret = 0;
    wrapper_camera_device_t *wrapper_dev = NULL;

    ALOGI("%s", __FUNCTION__);

    android::Mutex::Autolock lock(gCameraWrapperLock);

    if (!device) {
        ret = -EINVAL;
        goto done;
    }

    shot_disarm();
    shot_join_worker();
    {
        std::lock_guard<std::mutex> nrLock(gPhotoNr.lock);
        gPhotoNr.pending = false;
    }
    photo_nr_join();

    for (int i = 0; i < camera_get_number_of_cameras(); i++) {
        if (fixed_set_params[i])
            free(fixed_set_params[i]);
    }
    free(fixed_set_params);
    fixed_set_params = NULL;

    wrapper_dev = (wrapper_camera_device_t*) device;

    {
        HalCall call("close");
        wrapper_dev->vendor->common.close((hw_device_t*)wrapper_dev->vendor);
    }
    if (wrapper_dev->base.ops)
        free(wrapper_dev->base.ops);
    free(wrapper_dev);
    torch_camera_closed();
done:
#ifdef HEAPTRACKER
    heaptracker_free_leaked_memory();
#endif
    return ret;
}

/*******************************************************************
 * implementation of camera_module functions
 *******************************************************************/

/* open device handle to one of the cameras
 *
 * assume camera service will keep singleton of each camera
 * so this function will always only be called once per camera instance
 */

static int camera_device_open(const hw_module_t* module, const char* name,
                hw_device_t** device)
{
    int rv = 0;
    int num_cameras = 0;
    int cameraid;
    bool torch_released = false;
    bool vendor_opened = false;
    wrapper_camera_device_t* camera_device = NULL;
    camera_device_ops_t* camera_ops = NULL;

    android::Mutex::Autolock lock(gCameraWrapperLock);

    ALOGI("camera_device open");

    if (name != NULL) {
        if (check_vendor_module())
            return -EINVAL;

        cameraid = atoi(name);
        num_cameras = gVendorModule->get_number_of_cameras();

        fixed_set_params = (char **) malloc(sizeof(char *) * num_cameras);
        if (!fixed_set_params) {
            ALOGE("parameter memory allocation fail");
            rv = -ENOMEM;
            goto fail;
        }
        memset(fixed_set_params, 0, sizeof(char *) * num_cameras);

        if(cameraid > num_cameras)
        {
            ALOGE("camera service provided cameraid out of bounds, "
                    "cameraid = %d, num supported = %d",
                    cameraid, num_cameras);
            rv = -EINVAL;
            goto fail;
        }

        camera_device = (wrapper_camera_device_t*)malloc(sizeof(*camera_device));
        if(!camera_device)
        {
            ALOGE("camera_device allocation fail");
            rv = -ENOMEM;
            goto fail;
        }
        memset(camera_device, 0, sizeof(*camera_device));
        camera_device->id = cameraid;

        torch_camera_opening();
        torch_released = true;

        {
            HalCall call("open");
            rv = gVendorModule->common.methods->open(
                    (const hw_module_t*)gVendorModule, name,
                    (hw_device_t**)&(camera_device->vendor));
        }
        if (rv) {
            ALOGE("vendor camera open fail");
            goto fail;
        }
        vendor_opened = true;
        ALOGI("%s: got vendor camera device 0x%08X",
                __FUNCTION__, (uintptr_t)(camera_device->vendor));

        /* Unlock the scene modes (HDR); see CAMERA_CMD_SET_SAMSUNG_CAMERA. */
        rv = camera_device->vendor->ops->send_command(camera_device->vendor,
                CAMERA_CMD_SET_SAMSUNG_CAMERA, 1, 0);
        ALOGI("%s: CAMERA_CMD_SET_SAMSUNG_CAMERA: %d", __FUNCTION__, rv);
        rv = 0;
        /*
         * mm-qcamera-daemon keeps the exposure limit of videos (1/30 s) after a recording, and the HAL
         * only tells it about changes, so photos would stay at half the light until the next restart
         * of the phone. "Recording" on and off again resets it.
         */
        if (char *settings = camera_device->vendor->ops->get_parameters(camera_device->vendor)) {
            CameraParameters params;
            params.unflatten(android::String8(settings));
            camera_device->vendor->ops->put_parameters(camera_device->vendor, settings);
            for (const char *hint : { CameraParameters::TRUE, CameraParameters::FALSE }) {
                params.set(CameraParameters::KEY_RECORDING_HINT, hint);
                camera_device->vendor->ops->set_parameters(camera_device->vendor, params.flatten().c_str());
            }
        }
        /* A freshly opened HAL starts with the HDR / low-light shot modes off. */
        if (cameraid < 2)
            gShotMode[cameraid] = SHOT_NORMAL;
        if (cameraid == 0) {
            gAppPreview.clear();
            gAppVideo.clear();
            gSteady = gSteadyOn = gSmart = gBurst = gAppMetadata = false;
            gFocusing = gVideoUnsaid = gStaleSize = gExposureLock.held = gExposureLock.waits = false;
            gAppScene.clear();
            gAppParams.clear();
            gDetecting = false;
            gLowLight = 0;
            /* If this service had to start again, orders of an app with the camera2 interface may be left. */
            for (const char *order : { camera3::kManualExposure, camera3::kLongestExposure, camera3::kManualFocus }) {
                char value[PROPERTY_VALUE_MAX];
                if (property_get(order, value, "") > 0)
                    property_set(order, "");
            }
        }

        camera_ops = (camera_device_ops_t*)malloc(sizeof(*camera_ops));
        if(!camera_ops)
        {
            ALOGE("camera_ops allocation fail");
            rv = -ENOMEM;
            goto fail;
        }

        memset(camera_ops, 0, sizeof(*camera_ops));

        camera_device->base.common.tag = HARDWARE_DEVICE_TAG;
        camera_device->base.common.version = CAMERA_DEVICE_API_VERSION_1_0;
        camera_device->base.common.module = (hw_module_t *)(module);
        camera_device->base.common.close = camera_device_close;
        camera_device->base.ops = camera_ops;

        camera_ops->set_preview_window = camera_set_preview_window;
        camera_ops->set_callbacks = camera_set_callbacks;
        camera_ops->enable_msg_type = camera_enable_msg_type;
        camera_ops->disable_msg_type = camera_disable_msg_type;
        camera_ops->msg_type_enabled = camera_msg_type_enabled;
        camera_ops->start_preview = camera_start_preview;
        camera_ops->stop_preview = camera_stop_preview;
        camera_ops->preview_enabled = camera_preview_enabled;
        camera_ops->store_meta_data_in_buffers = camera_store_meta_data_in_buffers;
        camera_ops->start_recording = camera_start_recording;
        camera_ops->stop_recording = camera_stop_recording;
        camera_ops->recording_enabled = camera_recording_enabled;
        camera_ops->release_recording_frame = camera_release_recording_frame;
        camera_ops->auto_focus = camera_auto_focus;
        camera_ops->cancel_auto_focus = camera_cancel_auto_focus;
        camera_ops->take_picture = camera_take_picture;
        camera_ops->cancel_picture = camera_cancel_picture;
        camera_ops->set_parameters = camera_set_parameters;
        camera_ops->get_parameters = camera_get_parameters;
        camera_ops->put_parameters = camera_put_parameters;
        camera_ops->send_command = camera_send_command;
        camera_ops->release = camera_release;
        camera_ops->dump = camera_dump;

        *device = &camera_device->base.common;
    }

    return rv;

fail:
    if(camera_device) {
        if (vendor_opened)
            camera_device->vendor->common.close(
                    (hw_device_t*)camera_device->vendor);
        free(camera_device);
        camera_device = NULL;
    }
    if(camera_ops) {
        free(camera_ops);
        camera_ops = NULL;
    }
    if (torch_released)
        torch_camera_closed();
    *device = NULL;
    return rv;
}

int camera_get_number_of_cameras(void)
{
    ALOGI("%s", __FUNCTION__);
    if (check_vendor_module())
        return 0;
    return gVendorModule->get_number_of_cameras();
}

#define INFO_TRIES 4            /* how often the HAL is asked about a camera; it waits 5 s for the camera program each time */
#define INFO_PAUSE_US 300000    /* pause between two tries */

/*
 * Brief: camera_module_t::get_camera_info - the vendor info plus the fields a
 *        module API 2.x must fill (the 1.0 blob leaves them unset).
 * Params: camera_id - camera to describe; info - out, filled on success.
 * Returns: the vendor module's result, -EINVAL for a NULL info, or 0 when the
 *          vendor module cannot be loaded.
 */
int camera_get_camera_info(int camera_id, struct camera_info *info)
{
    ALOGI("%s", __FUNCTION__);
    if (check_vendor_module())
        return 0;
    if (!info)
        return -EINVAL;

    /* The vendor module is API 1.0: it fills facing and orientation only. */
    memset(info, 0, sizeof(*info));
    int rv = gVendorModule->get_camera_info(camera_id, info);

    /*
     * After rescue(), the camera program and this service start at the same time. If the program isn't ready for the first
     * question, the HAL gets no answer, and Android would believe that the phone has no cameras until the next restart.
     */
    for (int i = 1; rv && i < INFO_TRIES; i++) {
        ALOGW("camera %d doesn't answer yet (%d), try %d", camera_id, rv, i + 1);
        if (i == 2) {
            /* It had more than 10 seconds: it isn't busy, it is stuck. */
            property_set(DAEMON_RESTART_PROP, "1");
            sleep(2);
        }
        usleep(INFO_PAUSE_US);
        rv = gVendorModule->get_camera_info(camera_id, info);
    }

    /* Fields that a 2.x module must provide */
    info->device_version = CAMERA_DEVICE_API_VERSION_1_0;
    info->static_camera_characteristics = NULL;
    if (camera2_wanted() && camera3::characteristics(camera_id)) {
        info->device_version = CAMERA_DEVICE_API_VERSION_3_4;
        info->static_camera_characteristics = camera3::characteristics(camera_id);
    }
    /* One ISP pipeline: each camera takes the whole budget, no explicit conflicts. */
    info->resource_cost = 100;
    info->conflicting_devices = NULL;
    info->conflicting_devices_length = 0;
    return rv;
}
