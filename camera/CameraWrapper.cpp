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
#include <errno.h>
#include <fcntl.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include <chrono>
#include <condition_variable>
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

#include "HdrFusion.h"

using android::VideoNativeHandleMetadata;
using android::hardware::camera::common::helper::CameraParameters;

static const char DIS_DISABLE[] = "disable";
static const char KEY_DIS[] = "dis";
static const char KEY_SUPPORTED_VIDEO_HIGH_FRAME_RATE_MODES[] = "video-hfr-values";
static const char KEY_ZSL[] = "zsl";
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
static int camera_module_set_callbacks(const camera_module_callbacks_t *callbacks);
static int camera_set_torch_mode(const char *camera_id, bool enabled);

static struct hw_module_methods_t camera_module_methods = {
    .open = camera_device_open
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
static const char SCENE_MODE_HDR[] = "hdr";
static const char SCENE_MODE_NIGHT[] = "night";

/* Multi-frame still capture modes, chosen by the app through the scene mode. */
enum ShotMode { SHOT_NORMAL = 0, SHOT_HDR, SHOT_NIGHT };
static ShotMode gShotMode[2] = { SHOT_NORMAL, SHOT_NORMAL };

/*
 * One multi-frame still capture. In HDR or low-light shot mode the HAL answers
 * takePicture with several uncompressed frames (picture format yuv422sp) on
 * the compressed-image callback. The wrapper keeps them, and a worker thread
 * merges them (HdrFusion.cpp) and sends the app one JPEG instead.
 */
#define HDR_FRAMES 3
/* Reference (0 EV) frame of the -2, 0, +2 EV bracket. */
#define HDR_REF_FRAME 1
#define NIGHT_FRAMES 5
/* How long to wait for the next frame before merging what came. */
#define SHOT_FRAME_WAIT_MS 4000

/*
 * Noise reduction (HdrFusion denoiseLuma + smoothChroma) of regular photos and
 * HDR shots. Night shots get theirs inside NightMerger::finish. Regular photos
 * are the HAL's JPEG, decoded and re-encoded with its own EXIF on a worker
 * thread; persist.vendor.camera.photo_nr=0 turns that off.
 */
#define PHOTO_NR_STRENGTH 1.5
#define PHOTO_CHROMA_RADIUS 8
#define HDR_NR_STRENGTH 1.5
#define HDR_CHROMA_RADIUS 6
#define NR_CHROMA_SIGMA 12.0
/* Smallest picture that gets it (all front camera photo sizes from 1280x720 up). */
#define PHOTO_NR_MIN_PIXELS (1280 * 720)
#define PHOTO_NR_PROP "persist.vendor.camera.photo_nr"

struct PhotoNr {
    std::mutex lock;
    bool pending = false;    /* takePicture ran: the next compressed image is a photo */
    bool busy = false;       /* the worker is processing one (later ones pass untouched) */
    int quality = 95;        /* jpeg-quality of the pending photo */
    std::thread worker;
};
static PhotoNr gPhotoNr;

struct ShotCapture {
    std::mutex lock;
    std::condition_variable cond;
    ShotMode mode = SHOT_NORMAL; /* mode of the capture in progress */
    bool armed = false;      /* a capture is collecting frames */
    int expected = 0;        /* frames the HAL will send */
    int owed = 0;            /* HAL frames of this capture not seen yet (swallowed) */
    int received = 0;        /* frames kept so far */
    int width = 0;           /* picture size */
    int height = 0;
    int quality = 95;        /* jpeg-quality */
    int rotation = 0;        /* rotation (EXIF orientation) */
    std::deque<hdr::Frame> frames;  /* kept frames the worker hasn't taken yet */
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
    .open_legacy = NULL, /* remove compilation warnings */
    .set_torch_mode = camera_set_torch_mode,
    .init = NULL, /* remove compilation warnings */
    .reserved = {0}, /* remove compilation warnings */
};

/*******************************************************************
 * Torch (rear LED through the max77803 "flash" camera class device)
 *******************************************************************/

#define TORCH_CAMERA_ID "0"
#define TORCH_PATH "/sys/class/camera/flash/rear_flash"
/* Torch current code (MAX77803_TORCH_IOUT); 6 = board-8974.c default */
#define TORCH_ON_LEVEL "6"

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
 * Brief: switch the rear LED in torch mode on or off through sysfs.
 * Params: on - true for TORCH_ON_LEVEL, false for off.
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
    const char *value = on ? TORCH_ON_LEVEL : "0";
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

#define VENDOR_CALL(device, func, ...) ({ \
    wrapper_camera_device_t *__wrapper_dev = (wrapper_camera_device_t*) device; \
    __wrapper_dev->vendor->ops->func(__wrapper_dev->vendor, ##__VA_ARGS__); \
})

#define CAMERA_ID(device) (((wrapper_camera_device_t *)(device))->id)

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
    return rv;
}

/*
 * The sizes an app chose while the back camera works with others, see setup_video(); empty if they
 * are the same. The app has to get its own sizes back, or the media recorder stops.
 */
static std::string gAppPreview, gAppVideo;
static std::string gAppParams;  /* everything the app set for the back camera */
static bool gSteady = false;    /* the app wants the stabilizer, and it's possible */
static bool gSteadyOn = false;  /* the running preview is set up for it, see send_parameters() */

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
            /* The HAL switches to yuv422sp for the burst; the app still gets a JPEG. */
            params.setPictureFormat(CameraParameters::PIXEL_FORMAT_JPEG);
        }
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

    const bool uhd = width == 3840 && height == 2160;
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

char * camera_fixup_setparams(struct camera_device * device, const char * settings)
{
    int id = CAMERA_ID(device);
    CameraParameters params;
    params.unflatten(android::String8(settings));

#ifdef LOG_PARAMETERS
    ALOGV("%s: original parameters:", __FUNCTION__);
    params.dump();
#endif

    const char* recordingHint = params.get(CameraParameters::KEY_RECORDING_HINT);
    bool isVideo = recordingHint && !strcmp(recordingHint, "true");

    if (id == 0)
        gAppParams = settings;
    setup_video(params, id, isVideo, VENDOR_CALL(device, msg_type_enabled, CAMERA_MSG_PREVIEW_FRAME) != 0);

    /*
     * The "hdr" and "night" scene modes are the wrapper's: the HAL gets "auto"
     * plus the HDR or low-light shot command, sent before these parameters so
     * that the HAL's burst setup (done while applying them) sees it. Photos only.
     */
    const char *scene = params.get(CameraParameters::KEY_SCENE_MODE);
    ShotMode want = SHOT_NORMAL;
    if (scene && !strcmp(scene, SCENE_MODE_HDR))
        want = SHOT_HDR;
    else if (scene && !strcmp(scene, SCENE_MODE_NIGHT))
        want = SHOT_NIGHT;
    if (want != SHOT_NORMAL)
        params.set(CameraParameters::KEY_SCENE_MODE, CameraParameters::SCENE_MODE_AUTO);
    if (isVideo || id >= 2)
        want = SHOT_NORMAL;
    if (id < 2 && want != gShotMode[id]) {
        if (gShotMode[id] == SHOT_HDR)
            VENDOR_CALL(device, send_command, CAMERA_CMD_SET_HDR_SHOT, 0, 0);
        else if (gShotMode[id] == SHOT_NIGHT)
            VENDOR_CALL(device, send_command, CAMERA_CMD_SET_LOW_LIGHT_SHOT, 0, 0);
        int rc = 0;
        if (want == SHOT_HDR)
            rc = VENDOR_CALL(device, send_command, CAMERA_CMD_SET_HDR_SHOT, 1, 0);
        else if (want == SHOT_NIGHT)
            rc = VENDOR_CALL(device, send_command, CAMERA_CMD_SET_LOW_LIGHT_SHOT, 1, 0);
        ALOGI("%s: shot mode %d -> %d: %d", __FUNCTION__, gShotMode[id], want, rc);
        gShotMode[id] = want;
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
 * Brief: the EXIF of a merged shot: the camera's make, this phone's model, the
 *        capture date and time, the orientation and a thumbnail.
 * Params: rotation - clockwise display rotation; captured - capture time.
 * Returns: the EXIF values for hdr::encodeJpeg.
 */
static hdr::ExifInfo shot_exif(int rotation, time_t captured)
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
    return exif;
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
    int expected, quality, rotation;
    {
        std::lock_guard<std::mutex> lock(gShot.lock);
        mode = gShot.mode;
        expected = gShot.expected;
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

    if (mode == SHOT_HDR) {
        hdr::Frame bracket[HDR_FRAMES];
        while (used < HDR_FRAMES && shot_next_frame(&bracket[used]))
            used++;
        auto t1 = std::chrono::steady_clock::now();
        int dx[HDR_FRAMES] = {0}, dy[HDR_FRAMES] = {0};
        hdr::align(bracket, used, used == HDR_FRAMES ? HDR_REF_FRAME : 0, dx, dy);
        auto t2 = std::chrono::steady_clock::now();
        hdr::fuse(bracket, used, dx, dy, &result);
        for (int i = 0; i < HDR_FRAMES; i++)
            bracket[i] = hdr::Frame();  /* free the frames before the noise reduction */
        auto t3 = std::chrono::steady_clock::now();
        hdr::denoiseLuma(&result, HDR_NR_STRENGTH);
        hdr::smoothChroma(&result, HDR_CHROMA_RADIUS, NR_CHROMA_SIGMA);
        ALOGI("HDR: %d frames %dx%d, shifts (%d,%d) (%d,%d), capture %lld ms, align %lld ms, "
              "fuse %lld ms, denoise %lld ms", used, result.width, result.height, dx[0], dy[0],
              used > 2 ? dx[2] : 0, used > 2 ? dy[2] : 0, ms(t0, t1), ms(t1, t2), ms(t2, t3),
              ms(t3, std::chrono::steady_clock::now()));
    } else {
        hdr::NightMerger merger;
        hdr::Frame f;
        char shifts[64] = "";
        while (used < expected && shot_next_frame(&f)) {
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
            merger.finish(&result, true);
        ALOGI("Night: %d frames %dx%d, shifts%s, merged in %lld ms", used, result.width,
              result.height, shifts, ms(t0, std::chrono::steady_clock::now()));
    }
    {
        /* this capture is done: any frame still to come is dropped */
        std::lock_guard<std::mutex> lock(gShot.lock);
        gShot.armed = false;
        gShot.frames.clear();
    }

    auto t3 = std::chrono::steady_clock::now();
    std::vector<uint8_t> jpeg;
    bool ok = used > 0 && hdr::encodeJpeg(result, quality, shot_exif(rotation, captured), &jpeg);
    result = hdr::Frame();
    ALOGI("%s: jpeg %lld ms, %zu bytes, total %lld ms", mode == SHOT_HDR ? "HDR" : "Night",
          ms(t3, std::chrono::steady_clock::now()), jpeg.size(),
          ms(t0, std::chrono::steady_clock::now()));
    if (!ok || jpeg.empty()) {
        ALOGE("multi-frame capture: no frames or JPEG encoding failed");
        gUserNotifyCb(CAMERA_MSG_ERROR, CAMERA_ERROR_UNKNOWN, 0, gUserCameraDevice);
        return;
    }

    camera_memory_t *mem = gUserGetMemory(-1, jpeg.size(), 1, gUserCameraDevice);
    if (!mem || !mem->data) {
        ALOGE("multi-frame capture: no memory for the JPEG");
        if (mem)
            mem->release(mem);
        return;
    }
    memcpy(mem->data, jpeg.data(), jpeg.size());
    gUserDataCb(CAMERA_MSG_COMPRESSED_IMAGE, mem, 0, NULL, gUserCameraDevice);
    mem->release(mem);
}

/*
 * Brief: prepare a multi-frame capture before takePicture: the frames that
 *        follow are kept for merging instead of going to the app.
 * Params: id - camera id (its last parameters give size, quality, rotation);
 *         mode - SHOT_HDR or SHOT_NIGHT.
 * Returns: nothing.
 */
static void shot_arm(int id, ShotMode mode)
{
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
    gShot.expected = mode == SHOT_HDR ? HDR_FRAMES : NIGHT_FRAMES;
    gShot.armed = true;
    gShot.owed = gShot.expected;
    gShot.received = 0;
    gShot.frames.clear();
    gShot.width = width;
    gShot.height = height;
    gShot.quality = quality > 0 ? quality : 95;
    gShot.rotation = rotation > 0 ? rotation : 0;
    ALOGI("%s: capture armed, %d frames, %dx%d, quality %d, rotation %d",
          mode == SHOT_HDR ? "HDR" : "Night", gShot.expected, width, height,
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
    gPhotoNr.quality = quality > 0 ? quality : 95;
}

/*
 * Brief: worker for one regular photo: decode the HAL's JPEG, reduce its noise,
 *        re-encode it with the original EXIF and send it to the app. If any step
 *        fails, the original JPEG is sent unchanged.
 * Params: jpeg - the HAL's JPEG (moved in); quality - jpeg-quality to encode with.
 * Returns: nothing.
 */
static void photo_nr_worker(std::vector<uint8_t> jpeg, int quality)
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
        hdr::denoiseLuma(&img, PHOTO_NR_STRENGTH);
        hdr::smoothChroma(&img, PHOTO_CHROMA_RADIUS, NR_CHROMA_SIGMA);
    }
    auto t2 = clock::now();
    ok = ok && hdr::recodeJpeg(img, quality, jpeg.data(), jpeg.size(), &out) && !out.empty();
    auto t3 = clock::now();
    const int width = img.width, height = img.height;
    img = hdr::Frame();
    const std::vector<uint8_t> &send = ok ? out : jpeg;
    ALOGI("Photo NR: %dx%d, decode %lld ms, denoise %lld ms, encode %lld ms, %zu -> %zu bytes%s",
          width, height, ms(t0, t1), ms(t1, t2), ms(t2, t3), jpeg.size(), send.size(),
          ok ? "" : " (original sent)");

    camera_memory_t *mem = gUserGetMemory(-1, send.size(), 1, gUserCameraDevice);
    if (mem && mem->data) {
        memcpy(mem->data, send.data(), send.size());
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
                                  gPhotoNr.quality);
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

void camera_notify_cb(int32_t msg_type, int32_t ext1, int32_t ext2, void __attribute__((unused)) *user) {
    gUserNotifyCb(msg_type, ext1, ext2, gUserCameraDevice);
}

void camera_data_cb(int32_t msg_type, const camera_memory_t *data, unsigned int index,
        camera_frame_metadata_t *metadata, void __attribute__((unused)) *user) {
    /* HDR / night burst frames go to the merge, regular photos to the noise reduction. */
    if ((msg_type & CAMERA_MSG_COMPRESSED_IMAGE) && (shot_take_frame(data) || photo_nr_take(data)))
        return;
    gUserDataCb(msg_type, data, index, metadata, gUserCameraDevice);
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

    VENDOR_CALL(device, enable_msg_type, msg_type);
    if (CAMERA_ID(device) == 0 && (msg_type & CAMERA_MSG_PREVIEW_FRAME) && !gAppPreview.empty() &&
            !VENDOR_CALL(device, recording_enabled)) {
        /* The app wants to see the pictures, so they must have the size it chose. */
        const std::string settings = gAppParams;
        camera_set_parameters(device, settings.c_str());
    }
}

void camera_disable_msg_type(struct camera_device * device, int32_t msg_type)
{
    ALOGI("%s->%08X->%08X", __FUNCTION__, (uintptr_t)device, (uintptr_t)(((wrapper_camera_device_t*)device)->vendor));
    ALOGI("%s", __FUNCTION__);

    if(!device)
        return;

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

/**
 * Send parameters to the HAL. For the stabilizer they come twice, the way Samsung's app and media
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
    if (begin || CAMERA_ID(device) != 0 || !gSteadyOn)
        return VENDOR_CALL(device, set_parameters, settings);

    CameraParameters params;
    params.unflatten(android::String8(settings));
    params.remove(CameraParameters::KEY_VIDEO_STABILIZATION);
    return VENDOR_CALL(device, set_parameters, params.flatten().c_str());
}

int camera_start_preview(struct camera_device * device)
{
    ALOGI("%s", __FUNCTION__);
    ALOGI("%s->%08X->%08X", __FUNCTION__, (uintptr_t)device, (uintptr_t)(((wrapper_camera_device_t*)device)->vendor));

    if(!device)
        return -EINVAL;

    if (CAMERA_ID(device) != 0)
        return VENDOR_CALL(device, start_preview);

    if (gSteady)
        send_parameters(device, fixed_set_params[0], true);
    int rv = VENDOR_CALL(device, start_preview);
    gSteadyOn = gSteady && rv == 0;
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

    VENDOR_CALL(device, stop_preview);
    if (CAMERA_ID(device) == 0)
        gSteadyOn = false;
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

    return VENDOR_CALL(device, start_recording);
}

void camera_stop_recording(struct camera_device * device)
{
    ALOGI("%s", __FUNCTION__);
    ALOGI("%s->%08X->%08X", __FUNCTION__, (uintptr_t)device, (uintptr_t)(((wrapper_camera_device_t*)device)->vendor));

    if(!device)
        return;


    VENDOR_CALL(device, stop_recording);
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

int camera_auto_focus(struct camera_device * device)
{
    ALOGI("%s", __FUNCTION__);
    ALOGI("%s->%08X->%08X", __FUNCTION__, (uintptr_t)device, (uintptr_t)(((wrapper_camera_device_t*)device)->vendor));

    if(!device)
        return -EINVAL;


    return VENDOR_CALL(device, auto_focus);
}

int camera_cancel_auto_focus(struct camera_device * device)
{
    ALOGI("%s", __FUNCTION__);
    ALOGI("%s->%08X->%08X", __FUNCTION__, (uintptr_t)device, (uintptr_t)(((wrapper_camera_device_t*)device)->vendor));

    if(!device)
        return -EINVAL;

    return VENDOR_CALL(device, cancel_auto_focus);
}

int camera_take_picture(struct camera_device * device)
{
    ALOGI("%s", __FUNCTION__);
    ALOGI("%s->%08X->%08X", __FUNCTION__, (uintptr_t)device, (uintptr_t)(((wrapper_camera_device_t*)device)->vendor));

    if(!device)
        return -EINVAL;

    int id = CAMERA_ID(device);
    ShotMode mode = id < 2 ? gShotMode[id] : SHOT_NORMAL;
    if (mode != SHOT_NORMAL)
        shot_arm(id, mode);
    else
        photo_nr_arm(id);
    int ret = VENDOR_CALL(device, take_picture);
    if (mode != SHOT_NORMAL && ret)
        shot_disarm();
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

int camera_set_parameters(struct camera_device * device, const char *params)
{
    ALOGI("%s", __FUNCTION__);
    ALOGI("%s->%08X->%08X", __FUNCTION__, (uintptr_t)device, (uintptr_t)(((wrapper_camera_device_t*)device)->vendor));

    if(!device)
        return -EINVAL;

    const char *tmp = camera_fixup_setparams(device, params);
    if (CAMERA_ID(device) != 0 || gSteady == gSteadyOn || !VENDOR_CALL(device, preview_enabled) ||
            VENDOR_CALL(device, recording_enabled))
        return send_parameters(device, tmp, false);

    /* The stabilizer comes and goes with a new start of the preview. */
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

int camera_send_command(struct camera_device * device,
            int32_t cmd, int32_t arg1, int32_t arg2)
{
    ALOGI("%s", __FUNCTION__);
    ALOGI("%s->%08X->%08X", __FUNCTION__, (uintptr_t)device, (uintptr_t)(((wrapper_camera_device_t*)device)->vendor));

    if(!device)
        return -EINVAL;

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

    wrapper_dev->vendor->common.close((hw_device_t*)wrapper_dev->vendor);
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

        rv = gVendorModule->common.methods->open(
                (const hw_module_t*)gVendorModule, name,
                (hw_device_t**)&(camera_device->vendor));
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
        /* A freshly opened HAL starts with the HDR / low-light shot modes off. */
        if (cameraid < 2)
            gShotMode[cameraid] = SHOT_NORMAL;
        if (cameraid == 0) {
            gAppPreview.clear();
            gAppVideo.clear();
            gSteady = gSteadyOn = false;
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

    /* Fields that a 2.x module must provide */
    info->device_version = CAMERA_DEVICE_API_VERSION_1_0;
    info->static_camera_characteristics = NULL;
    /* One ISP pipeline: each camera takes the whole budget, no explicit conflicts. */
    info->resource_cost = 100;
    info->conflicting_devices = NULL;
    info->conflicting_devices_length = 0;
    return rv;
}
