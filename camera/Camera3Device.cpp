/*
 * SPDX-FileCopyrightText: 2026 SpinStudios77
 * SPDX-License-Identifier: Apache-2.0
 */

/*
 * The camera2 interface on top of Samsung's driver of 2013.
 *
 * Today's apps send a request for every single picture: with these settings, into these buffers. The old driver knows
 * only a live picture that runs, settings that hold until they are changed, and photos in between. Here, each picture of
 * the running live picture answers the next request. Its settings are given to the driver if they have changed, and the
 * picture is copied into the buffers of the app in the sizes it wants. A request for a photo stops that for a moment.
 *
 * It uses the driver through CameraWrapper.cpp, so photos get the same treatment as those of apps with the old interface.
 */

#define LOG_TAG "Camera3"

#include "Camera3Device.h"

#include <cutils/properties.h>
#include <errno.h>
#include <hardware/camera.h>
#include <hardware/camera3.h>
#include <log/log.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <sync/sync.h>
#include <sys/mman.h>
#include <sys/system_properties.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "Camera3Info.h"
#include "Camera3Pictures.h"

namespace camera3 {

/* Requests that may wait for their picture; then the camera service has to wait. */
static constexpr size_t kMostWaiting = 4;
/* The same for photos: they take long, and closing the camera has to wait for all of them. */
/* Whether the focus helper is searching, and how long a series of photos waits for that, in ns. */
static constexpr char kFocusBusy[] = "camera.focus.busy";
static constexpr int64_t kFocusWait = 1500000000;
static constexpr size_t kMostPhotos = 1;
/* How long to look whether another photo follows, in ms. */
static constexpr int kFollows = 20;
/* Buffers of a stream that may be on their way at the same time. */
static constexpr uint32_t kMostBuffers = 6;
/*
 * The live picture takes that long to start at most, and a photo until it is there, in ms. The shutter comes after 0.1 to 0.3 s;
 * with several photos in a row, the driver sometimes forgets to say so.
 */
static constexpr int64_t kSlowPace = 45000000;    /* for 15 pictures per second, ns after the last picture */
static constexpr int kVideoWait = 45, kLateWait = 8000;     /* for the video's picture, and a photo during a video */
static constexpr int kPictureWait = 4000, kShutterWait = 500, kPhotoWait = 15000;
/*
 * Pictures after the start, or after a change by the app, until the exposure is right: that many if the helper says nothing. Else
 * it is right when it stays the same for some pictures, at the earliest after kEarliest and at the latest after kLatest.
 * The same means less than an eighth of an exposure step; the helper counts in 1/256. In the dark, Samsung's control only takes
 * a new step every five pictures.
 */
static constexpr int kSettled = 12, kEarliest = 10, kSame = 8, kLatest = 40, kSameExposure = 32;
/* Pictures that the preparation of a photo takes, for apps that wait for its end. */
static constexpr int kPrepare = 3;
/* Pictures after a new exposure was set that still have the old one, measured, and how long to wait for the helper at most. */
static constexpr int kExposureLate = 3, kExposureFresh = 6, kExposureWait = 14;

/** @return the time in ns as the pictures count it */
static int64_t now() {
    timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1000000000LL + t.tv_nsec;
}

/* Where the lens is, in 1/1000 of its way, reported by FocusHelper.cpp. */
static constexpr char kFocusAt[] = "camera.focus.now";

/* A property that is read for each picture: only looks at its text when it has changed. */
class Property {
  public:
    explicit Property(const char *name) : mName(name) {}

    /** @return the text, empty if there is none */
    const char *get() {
        if (!mInfo && !(mInfo = __system_property_find(mName))) return "";
        const uint32_t serial = __system_property_serial(mInfo);
        if (serial != mSerial) {
            mSerial = serial;
            __system_property_read_callback(
                    mInfo, [](void *to, const char *, const char *text, uint32_t) { *(std::string *)to = text; }, &mText);
        }
        return mText.c_str();
    }

  private:
    const char *const mName;
    const prop_info *mInfo = nullptr;
    uint32_t mSerial = ~0u;
    std::string mText;
};

/**
 * The exposure time that the driver means, if it fits the flicker of lamps: the helper's steps are 0.27 % wide.
 *
 * @param settings the app's settings
 * @param time from the helper, in ns
 * @return a multiple of the flicker's period if one is as near as a half step, else the same time
 */
static int64_t flickerFree(const CameraMetadata &settings, int64_t time) {
    const camera_metadata_ro_entry e = settings.find(ANDROID_CONTROL_AE_ANTIBANDING_MODE);
    const uint8_t mode = e.count ? e.data.u8[0] : (uint8_t)ANDROID_CONTROL_AE_ANTIBANDING_MODE_AUTO;
    for (const int64_t period : {10000000LL, 8333333LL}) {
        if (mode == (period == 10000000 ? ANDROID_CONTROL_AE_ANTIBANDING_MODE_60HZ : ANDROID_CONTROL_AE_ANTIBANDING_MODE_50HZ)) continue;
        const int64_t whole = std::max<int64_t>(1, (time + period / 2) / period) * period;
        if (mode != ANDROID_CONTROL_AE_ANTIBANDING_MODE_OFF && std::abs(time - whole) <= time * 16 / 10000) return whole;
    }
    return time;
}

/**
 * The duration of a picture without the jitter of its time stamps.
 *
 * @param measured from one picture to the next, in ns
 * @return a multiple of the sensor's 1/30 s if that is at most 3 % away, else the same
 */
static int64_t frameDuration(int64_t measured) {
    static constexpr int64_t kSensor = 33333333;
    const int64_t whole = std::max<int64_t>(1, (measured + kSensor / 2) / kSensor) * kSensor;
    return std::abs(measured - whole) <= whole * 3 / 100 ? whole : measured;
}

/* One camera that is open. */
class Device {
  public:
    Device(const hw_module_t *module, const Info *info, camera_device_t *old);
    ~Device();
    hw_device_t *base() { return &mBase.common; }

  private:
    /* A request of an app. */
    struct Request {
        uint32_t number = 0;
        std::shared_ptr<const CameraMetadata> settings;
        std::vector<camera3_stream_buffer_t> buffers;
        bool photo = false;
    };

    static Device *of(const camera3_device_t *d) { return (Device *)d->priv; }
    static const camera3_device_ops_t kOps;

    int configure(camera3_stream_configuration_t *list);
    const camera_metadata_t *templateFor(int kind);
    int request(camera3_capture_request_t *r);
    int flush();

    void work();
    bool startPreview(const Request &r);
    void stopPreview();
    void send(bool always);
    void apply(const Request &r);
    void setManual(const Manual &m, bool always);
    Manual wished(const CameraMetadata &settings);
    void setPace(const CameraMetadata *settings);
    bool otherPace(const Request &r);
    void waitForFocus(const Request &r);
    void waitForExposure(const Request &r);
    void answerPicture(Request *r);
    void answerPhoto(Request *r);
    void holdFocus();
    void startRecording();
    void stopRecording();
    bool forVideo(const camera3_stream_buffer_t &buffer) const;
    void answerLive(Request *r);
    int64_t onBeat(int64_t time);
    bool finishLate(const std::vector<uint8_t> &jpeg, bool stale);
    void waitForLate(int ms);
    void refuse(Request *r);
    void lost(uint32_t number, const std::vector<camera3_stream_buffer_t> &buffers);
    bool dead();

    States states();
    void watchExposure();
    bool settled() const;
    void exposureChanges(const CameraMetadata &settings);
    void tell(uint32_t number, int64_t time);
    void answer(uint32_t number, const CameraMetadata *metadata, const std::vector<camera3_stream_buffer_t> &buffers);
    static void waitForBuffer(camera3_stream_buffer_t *buffer);
    static bool fill(camera3_stream_buffer_t *buffer, const Picture &picture);
    static bool fillPhoto(camera3_stream_buffer_t *buffer, const std::vector<uint8_t> &jpeg);

    static void notifyFromOld(int32_t what, int32_t a, int32_t b, void *user);
    static void dataFromOld(int32_t what, const camera_memory_t *data, unsigned index, camera_frame_metadata_t *, void *user);
    static void videoFromOld(int64_t time, int32_t what, const camera_memory_t *data, unsigned index, void *user);
    static camera_memory_t *memoryForOld(int fd, size_t size, unsigned count, void *user);

    camera3_device_t mBase;     /* has to be the first */
    const Info *const mInfo;
    camera_device_t *const mOld;
    const camera3_callback_ops_t *mCallbacks = nullptr;
    CameraMetadata mTemplates[CAMERA3_TEMPLATE_COUNT];

    /* between the camera service and the worker */
    std::mutex mLock;
    std::condition_variable mWork, mDone;
    std::deque<Request> mRequests;
    std::shared_ptr<const CameraMetadata> mSettings;    /* of the last request */
    bool mBusy = false;         /* the worker has a request */
    std::atomic<bool> mFlushing{false};     /* also looked at while waiting for the driver */
    bool mEnd = false;
    Size mLive{0, 0}, mPhoto{0, 0};     /* of the live picture and of photos; no photos if 0 */
    Size mFilm{0, 0};           /* of the largest video */
    bool mVideo = false;        /* one of the streams is a video */
    std::vector<const camera3_stream_t *> mVideoStreams;     /* these */

    /* only for the worker, and for configure() while it has nothing to do */
    PreviewWindow mWindow;
    VideoPictures mVideoPictures;
    bool mRecording = false;    /* the driver delivers pictures for the video, too */
    CameraParameters mParams;
    std::string mSent;          /* the settings that the driver has */
    std::shared_ptr<const CameraMetadata> mApplied;     /* kept, or another one could get the same address */
    bool mPreview = false;
    bool mQuick = false;        /* the last request was one of several photos in quick succession */
    int mPictures = 0;          /* since the start of the live picture */
    int mFresh = 0;             /* the same, but also counted anew after each photo */
    int mSince = 0, mSame = 0;  /* pictures since the app has changed the exposure, and of these the last ones with the same */
    int mBrightness = 0;        /* time and gain of the last picture together */
    std::vector<int32_t> mExposureWish;     /* what the app wants from the automatic exposure */
    int mPreparing = 0;         /* pictures until a photo is prepared */
    int64_t mLastTime = 0, mFrame = 33333333;
    int64_t mBeat = 33333333;   /* time between two pictures of the sensor while a video runs */
    bool mSteady = false;       /* the driver is set up for videos, to keep the pace in the dark */
    int mFocusMode = -1;        /* of the last request */
    bool mLocked = false, mLockWaits = false;   /* the exposure is locked, or will be when there is one */
    int mLockTime = 0, mLockGain = 0, mLockCompensation = 0;    /* what it was then */
    int mCompensation = 0;      /* the one that the present exposure has */
    Manual mManual;             /* what the helpers were told last */
    std::string mExposureSeen;  /* the exposure set by the app that pictures have for sure */
    std::vector<const camera3_stream_t *> mPlaces;  /* the streams of the last request */
    int mHeldFocus = -1;        /* where the helper holds the focus that the app has locked, -1 if the driver does */
    bool mHeldForSeries = false;    /* the app hasn't locked it, it only stays for a series of photos */
    std::string mLongestSet;    /* the longest exposure time that the helper was told */
    std::string mExposureSet, mFocusSet;    /* what the helpers were told last */
    Property mExposureNow{kExposure}, mFocusNow{kFocusAt};

    /* from the driver's threads */
    std::mutex mOldLock;
    std::condition_variable mOldSaid;
    bool mShutter = false, mHavePhoto = false;
    bool mBroken = false;       /* the driver has lost the camera program */
    bool mToldBroken = false;   /* and the app knows */
    std::vector<uint8_t> mJpeg;
    /* A photo during a video, which the driver delivers while the video goes on. */
    struct Late {
        bool pending = false, delivering = false;
        uint32_t number = 0;
        std::vector<camera3_stream_buffer_t> photos;
        std::shared_ptr<const CameraMetadata> settings;
        States states;
        int64_t since = 0;
    } mLate;
    std::atomic<uint8_t> mFocus{ANDROID_CONTROL_AF_STATE_INACTIVE};
    std::atomic<bool> mSearching{false};    /* the app has asked for a search that isn't over */

    std::thread mWorker;
};

/* ------------------------------------------------ the old driver's side ------------------------------------------------ */

/*
 * Brief: news of the driver: shutter, focus, errors.
 * Params: what - CAMERA_MSG_...; a/b - depend on that; user - the device.
 * Returns: nothing.
 */
void Device::notifyFromOld(int32_t what, int32_t a, int32_t b, void *user) {
    Device *d = (Device *)user;
    switch (what) {
        case CAMERA_MSG_SHUTTER: {
            std::lock_guard<std::mutex> hold(d->mOldLock);
            d->mShutter = true;
            d->mOldSaid.notify_all();
            break;
        }
        case CAMERA_MSG_FOCUS: {
            /* Only the answer to a search that is still wanted. */
            if (d->mSearching.exchange(false))
                d->mFocus = a ? ANDROID_CONTROL_AF_STATE_FOCUSED_LOCKED : ANDROID_CONTROL_AF_STATE_NOT_FOCUSED_LOCKED;
            break;
        }
        case CAMERA_MSG_FOCUS_MOVE: {
            uint8_t s = d->mFocus;
            if (!d->mSearching && (s == ANDROID_CONTROL_AF_STATE_PASSIVE_SCAN || s == ANDROID_CONTROL_AF_STATE_PASSIVE_FOCUSED))
                d->mFocus.compare_exchange_strong(s, a ? ANDROID_CONTROL_AF_STATE_PASSIVE_SCAN
                                                       : ANDROID_CONTROL_AF_STATE_PASSIVE_FOCUSED);
            break;
        }
        case CAMERA_MSG_ERROR: {
            ALOGE("the driver reports an error: %d %d", a, b);
            std::lock_guard<std::mutex> hold(d->mOldLock);
            d->mBroken = true;
            d->mOldSaid.notify_all();
            break;
        }
        default:
            break;
    }
}

/*
 * Brief: data of the driver, here only finished photos.
 * Params: what - CAMERA_MSG_...; data/index - the memory; user - the device.
 * Returns: nothing.
 */
void Device::dataFromOld(int32_t what, const camera_memory_t *data, unsigned, camera_frame_metadata_t *, void *user) {
    if (what != CAMERA_MSG_COMPRESSED_IMAGE) return;
    Device *d = (Device *)user;
    const uint8_t *photo = data ? (const uint8_t *)data->data : nullptr;
    if (d->finishLate(photo ? std::vector<uint8_t>(photo, photo + data->size) : std::vector<uint8_t>(), false)) return;
    std::lock_guard<std::mutex> hold(d->mOldLock);
    if (photo) d->mJpeg.assign(photo, photo + data->size);
    d->mHavePhoto = true;
    d->mOldSaid.notify_all();
}

/*
 * Brief: a picture of the driver's video stream.
 * Params: time - ns; what - CAMERA_MSG_...; data/index - where it is described; user - the device.
 * Returns: nothing.
 */
void Device::videoFromOld(int64_t, int32_t what, const camera_memory_t *data, unsigned index, void *user) {
    if (what == CAMERA_MSG_VIDEO_FRAME) ((Device *)user)->mVideoPictures.arrive(data, index);
}

/*
 * Brief: gives the driver memory for its data.
 * Params: fd - memory that it already has, or -1; size/count - of the parts.
 * Returns: the memory, NULL if there is none.
 */
camera_memory_t *Device::memoryForOld(int fd, size_t size, unsigned count, void *) {
    struct Memory {
        camera_memory_t base;
        size_t length;
        bool mapped;
    };
    Memory *m = new Memory{};
    m->length = size * count;
    m->mapped = fd >= 0;
    m->base.size = m->length;
    if (m->mapped) {
        m->length = (m->length + 4095) & ~4095u;
        m->base.data = mmap(nullptr, m->length, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        if (m->base.data == MAP_FAILED) m->base.data = nullptr;
    } else {
        m->base.data = malloc(m->length);
    }
    if (!m->base.data) {
        ALOGE("no memory for the driver: %zu bytes", m->length);
        delete m;
        return nullptr;
    }
    m->base.handle = m;
    m->base.release = [](camera_memory_t *base) {
        Memory *self = (Memory *)base->handle;
        if (self->mapped)
            munmap(base->data, self->length);
        else
            free(base->data);
        delete self;
    };
    return &m->base;
}

/* ------------------------------------------------ the camera service's side ------------------------------------------------ */

const camera3_device_ops_t Device::kOps = {
        .initialize =
                [](const camera3_device_t *d, const camera3_callback_ops_t *callbacks) {
                    of(d)->mCallbacks = callbacks;
                    return 0;
                },
        .configure_streams = [](const camera3_device_t *d, camera3_stream_configuration_t *l) { return of(d)->configure(l); },
        .register_stream_buffers = nullptr,
        .construct_default_request_settings = [](const camera3_device_t *d, int kind) { return of(d)->templateFor(kind); },
        .process_capture_request = [](const camera3_device_t *d, camera3_capture_request_t *r) { return of(d)->request(r); },
        .get_metadata_vendor_tag_ops = nullptr,
        .dump = [](const camera3_device_t *d, int fd) {
            dprintf(fd, "camera2 on the old driver: %d requests waiting, live picture %dx%d, %d pictures\n",
                    (int)of(d)->mRequests.size(), of(d)->mLive.width, of(d)->mLive.height, of(d)->mPictures);
        },
        .flush = [](const camera3_device_t *d) { return of(d)->flush(); },
        .reserved = {},
};

Device::Device(const hw_module_t *module, const Info *info, camera_device_t *old) : mBase(), mInfo(info), mOld(old) {
    mBase.common.tag = HARDWARE_DEVICE_TAG;
    mBase.common.version = CAMERA_DEVICE_API_VERSION_3_4;
    mBase.common.module = const_cast<hw_module_t *>(module);
    mBase.common.close = [](hw_device_t *d) {
        delete of((const camera3_device_t *)d);
        return 0;
    };
    mBase.ops = const_cast<camera3_device_ops_t *>(&kOps);
    mBase.priv = this;
    mOld->ops->set_callbacks(mOld, notifyFromOld, dataFromOld, videoFromOld, memoryForOld, this);
    setManual(Manual(), true);
    setPace(nullptr);
    mWorker = std::thread(&Device::work, this);
}

Device::~Device() {
    flush();
    {
        std::lock_guard<std::mutex> hold(mLock);
        mEnd = true;
        mWork.notify_all();
    }
    mWorker.join();
    stopPreview();
    setManual(Manual(), true);
    setPace(nullptr);
    mOld->ops->disable_msg_type(mOld, CAMERA_MSG_ALL_MSGS);
    mOld->ops->set_preview_window(mOld, nullptr);
    mOld->ops->release(mOld);
    mOld->common.close(&mOld->common);
    mWindow.release();
}

/*
 * Brief: the app says which streams of pictures it wants; no request is waiting then.
 * Params: list - the streams, gets the number of buffers for each and what they are used for.
 * Returns: 0, or -EINVAL if that isn't possible.
 */
int Device::configure(camera3_stream_configuration_t *list) {
    if (!list || !list->num_streams || list->operation_mode != CAMERA3_STREAM_CONFIGURATION_NORMAL_MODE) return -EINVAL;
    Size live{0, 0}, photo{0, 0}, film{0, 0};
    bool video = false;
    std::vector<const camera3_stream_t *> videos;
    for (uint32_t i = 0; i < list->num_streams; i++) {
        camera3_stream_t *s = list->streams[i];
        const int width = (int)s->width, height = (int)s->height;
        const auto among = [&](const std::vector<Size> &sizes) {
            return std::any_of(sizes.begin(), sizes.end(), [&](const Size &z) { return z.width == width && z.height == height; });
        };
        if (s->stream_type != CAMERA3_STREAM_OUTPUT) return -EINVAL;
        ALOGI("stream %u: %dx%d, format 0x%x, usage 0x%x", i, width, height, s->format, s->usage);
        if (s->format == HAL_PIXEL_FORMAT_BLOB) {
            if (photo.width || !among(mInfo->photo)) return -EINVAL;
            photo = {width, height};
            s->usage = GRALLOC_USAGE_HW_CAMERA_WRITE | GRALLOC_USAGE_SW_WRITE_OFTEN;
            s->max_buffers = 2;
        } else if (s->format == HAL_PIXEL_FORMAT_IMPLEMENTATION_DEFINED || s->format == HAL_PIXEL_FORMAT_YCbCr_420_888) {
            const bool four = s->format == HAL_PIXEL_FORMAT_YCbCr_420_888 && among(mInfo->merge);
            const bool large = four || among(mInfo->film);
            if (!large && !among(mInfo->video)) return -EINVAL;
            if (large || (s->usage & GRALLOC_USAGE_HW_VIDEO_ENCODER)) {
                video = true;
                videos.push_back(s);
                if (width * height > film.width * film.height) film = {width, height};
            }
            if (large)
                live = four ? Size{1440, 1080} : Size{1920, 1080};
            else if (width * height > live.width * live.height)
                live = {width, height};
            s->usage = GRALLOC_USAGE_HW_CAMERA_WRITE | GRALLOC_USAGE_SW_WRITE_OFTEN;
            s->max_buffers = kMostBuffers;
        } else {
            return -EINVAL;
        }
    }
    if (!live.width) {
        /* Only photos: the live picture is needed all the same, for exposure and focus. */
        const bool wide = photo.width * 3 > photo.height * 4 + 16;
        live = wide ? Size{1280, 720} : Size{960, 720};
    }

    std::unique_lock<std::mutex> hold(mLock);
    mDone.wait(hold, [this] { return mRequests.empty() && !mBusy; });
    stopPreview();
    mLive = live;
    mPhoto = photo;
    mFilm = film;
    mVideo = video;
    mVideoStreams = videos;
    mSettings.reset();
    mApplied.reset();
    mLocked = false;
    mHeldFocus = -1;
    mHeldForSeries = false;
    mPlaces.clear();
    ALOGI("live picture %dx%d, photos %dx%d, video %dx%d", live.width, live.height, photo.width, photo.height, film.width, film.height);
    return 0;
}

/*
 * Brief: the settings an app starts with.
 * Params: kind - CAMERA3_TEMPLATE_...
 * Returns: the settings, they stay with this device; NULL if the kind isn't supported.
 */
const camera_metadata_t *Device::templateFor(int kind) {
    if (kind < 1 || kind >= CAMERA3_TEMPLATE_COUNT) return nullptr;
    CameraMetadata &m = mTemplates[kind];
    if (m.isEmpty()) m = defaults(*mInfo, kind);
    if (m.isEmpty()) return nullptr;
    const camera_metadata_t *raw = m.getAndLock();
    m.unlock(raw);
    return raw;
}

/*
 * Brief: takes a request of the app; its picture comes later.
 * Params: r - the request.
 * Returns: 0, or -EINVAL if it makes no sense.
 */
int Device::request(camera3_capture_request_t *r) {
    if (!r || !r->num_output_buffers || r->input_buffer) return -EINVAL;
    std::unique_lock<std::mutex> hold(mLock);
    if (r->settings) {
        auto settings = std::make_shared<CameraMetadata>();
        *settings = r->settings;
        mSettings = settings;
    }
    if (!mSettings) return -EINVAL;
    Request q;
    q.number = r->frame_number;
    q.settings = mSettings;
    q.buffers.assign(r->output_buffers, r->output_buffers + r->num_output_buffers);
    q.photo = std::any_of(q.buffers.begin(), q.buffers.end(),
                          [](const camera3_stream_buffer_t &b) { return b.stream->format == HAL_PIXEL_FORMAT_BLOB; });
    mRequests.push_back(std::move(q));
    mWork.notify_all();
    mDone.wait(hold, [this] {
        const bool photos = std::any_of(mRequests.begin(), mRequests.end(), [](const Request &w) { return w.photo; });
        return mRequests.size() < (photos ? kMostPhotos : kMostWaiting) || mFlushing;
    });
    return 0;
}

/*
 * Brief: the app wants to be done at once: everything that waits is given back without a picture.
 * Params: none.
 * Returns: 0.
 */
int Device::flush() {
    std::unique_lock<std::mutex> hold(mLock);
    mFlushing = true;
    mWork.notify_all();
    mDone.notify_all();
    {
        std::lock_guard<std::mutex> old(mOldLock);
        mOldSaid.notify_all();
    }
    mDone.wait(hold, [this] { return mRequests.empty() && !mBusy; });
    hold.unlock();
    waitForLate(kLateWait / 4);
    hold.lock();
    mFlushing = false;
    return 0;
}

/*
 * Brief: tells the app when a picture was taken.
 * Params: number - of its request; time - ns.
 * Returns: nothing.
 */
void Device::tell(uint32_t number, int64_t time) {
    camera3_notify_msg_t m = {};
    m.type = CAMERA3_MSG_SHUTTER;
    m.message.shutter.frame_number = number;
    m.message.shutter.timestamp = (uint64_t)time;
    mCallbacks->notify(mCallbacks, &m);
}

/*
 * Brief: gives an app the answer to its request, or a part of it.
 * Params: number - of the request; metadata - about the picture, NULL if it had that already; buffers - finished ones.
 * Returns: nothing.
 */
void Device::answer(uint32_t number, const CameraMetadata *metadata, const std::vector<camera3_stream_buffer_t> &buffers) {
    camera3_capture_result_t r = {};
    r.frame_number = number;
    r.num_output_buffers = (uint32_t)buffers.size();
    r.output_buffers = buffers.empty() ? nullptr : buffers.data();
    const camera_metadata_t *raw = metadata ? metadata->getAndLock() : nullptr;
    r.result = raw;
    r.partial_result = metadata ? 1 : 0;
    mCallbacks->process_capture_result(mCallbacks, &r);
    if (metadata) metadata->unlock(raw);
}

/*
 * Brief: gives a request back without a picture.
 * Params: r - the request.
 * Returns: nothing.
 */
void Device::refuse(Request *r) {
    camera3_notify_msg_t m = {};
    m.type = CAMERA3_MSG_ERROR;
    m.message.error.frame_number = r->number;
    m.message.error.error_code = CAMERA3_MSG_ERROR_REQUEST;
    mCallbacks->notify(mCallbacks, &m);
    for (camera3_stream_buffer_t &b : r->buffers) {
        waitForBuffer(&b);
        b.status = CAMERA3_BUFFER_STATUS_ERROR;
    }
    answer(r->number, nullptr, r->buffers);
}

/*
 * Brief: tells the app which buffers of a request will come back without a picture.
 * Params: number - of the request; buffers - finished ones, only those with an error count.
 * Returns: nothing.
 */
void Device::lost(uint32_t number, const std::vector<camera3_stream_buffer_t> &buffers) {
    for (const camera3_stream_buffer_t &b : buffers) {
        if (b.status == CAMERA3_BUFFER_STATUS_OK) continue;
        camera3_notify_msg_t m = {};
        m.type = CAMERA3_MSG_ERROR;
        m.message.error.frame_number = number;
        m.message.error.error_stream = b.stream;
        m.message.error.error_code = CAMERA3_MSG_ERROR_BUFFER;
        mCallbacks->notify(mCallbacks, &m);
    }
}

/*
 * Brief: whether the driver can't go on. Tells the app once; it has to open the camera again then.
 * Params: none.
 * Returns: true if so.
 */
bool Device::dead() {
    {
        std::lock_guard<std::mutex> hold(mOldLock);
        if (!mBroken || mToldBroken) return mBroken;
        mToldBroken = true;
    }
    camera3_notify_msg_t m = {};
    m.type = CAMERA3_MSG_ERROR;
    m.message.error.error_code = CAMERA3_MSG_ERROR_DEVICE;
    mCallbacks->notify(mCallbacks, &m);
    return true;
}

/* ------------------------------------------------ the work ------------------------------------------------ */

/*
 * Brief: the worker's life: one request after the other.
 * Params: none.
 * Returns: when the camera is closed.
 */
void Device::work() {
    std::unique_lock<std::mutex> hold(mLock);
    while (true) {
        mWork.wait(hold, [this] { return !mRequests.empty() || mEnd; });
        if (mRequests.empty()) return;
        Request r = std::move(mRequests.front());
        mRequests.pop_front();
        mBusy = true;   /* already now: others may look while this waits */
        mDone.notify_all();
        if (r.photo && !mQuick)
            mWork.wait_for(hold, std::chrono::milliseconds(kFollows), [this] { return !mRequests.empty() || mFlushing || mEnd; });
        /* One of several photos: they can't take the time for a series of pictures each. */
        const bool quick = r.photo && (mQuick || (!mRequests.empty() && mRequests.front().photo));
        const bool drop = mFlushing;
        hold.unlock();
        mDone.notify_all();
        if (quick != mQuick) {
            mQuick = quick;
            mApplied.reset();
        }

        if (dead()) {
            refuse(&r);
        } else if (drop || (!mPreview && !startPreview(r))) {
            refuse(&r);
        } else {
            waitForFocus(r);
            apply(r);
            if (!mPreview) {
                refuse(&r);
                hold.lock();
                mBusy = false;
                mDone.notify_all();
                continue;
            }
            if (r.photo && (mQuick || mManual.time >= 0)) holdFocus();
            if (r.photo && !mRecording && mManual.time >= 0 && mOld->ops->send_command(mOld, kReadyForPhoto, 0, 0) == 1) {
                mWindow.drop();
                mFresh = 0;
                mExposureSeen.clear();
            }
            waitForExposure(r);
            if (r.photo && mRecording)
                answerLive(&r);
            else if (r.photo)
                answerPhoto(&r);
            else
                answerPicture(&r);
        }

        hold.lock();
        mBusy = false;
        mDone.notify_all();
    }
}

/*
 * Brief: gives the driver the settings, if they have changed.
 * Params: always - even if they haven't.
 * Returns: nothing.
 */
void Device::send(bool always) {
    mParams.set(kQuick, mQuick ? "1" : "0");
    const std::string text = mParams.flatten().c_str();
    if (!always && text == mSent) return;
    if (mOld->ops->set_parameters(mOld, text.c_str())) ALOGW("the driver doesn't like the settings");
    mSent = text;
}

/*
 * Brief: starts the live picture in the size the app needs.
 * Params: r - the first request, its settings hold from the start.
 * Returns: whether it runs.
 */
bool Device::startPreview(const Request &r) {
    char *settings = mOld->ops->get_parameters(mOld);
    if (!settings) return false;
    mParams.unflatten(::android::String8(settings));
    mOld->ops->put_parameters(mOld, settings);
    mParams.setPreviewSize(mLive.width, mLive.height);
    /* It refuses all settings if it doesn't know the size for videos. */
    const char *known = mParams.get(CameraParameters::KEY_SUPPORTED_VIDEO_SIZES);
    const Size wanted = mVideo ? mFilm : mLive;
    const std::string size = "," + std::to_string(wanted.width) + "x" + std::to_string(wanted.height) + ",";
    if (known && ("," + std::string(known) + ",").find(size) != std::string::npos) mParams.setVideoSize(wanted.width, wanted.height);
    if (mPhoto.width) mParams.setPictureSize(mPhoto.width, mPhoto.height);
    mSteady = mVideo || (!mPhoto.width && steadyPace(*r.settings));
    mParams.set(CameraParameters::KEY_RECORDING_HINT, mSteady ? CameraParameters::TRUE : CameraParameters::FALSE);
    const Manual m = wished(*r.settings);
    translate(*mInfo, *r.settings, &mParams, m.time >= 0);
    setManual(m, false);
    setPace(r.settings.get());
    mApplied = r.settings;
    exposureChanges(*r.settings);
    send(true);

    mOld->ops->enable_msg_type(mOld, CAMERA_MSG_ERROR | CAMERA_MSG_FOCUS | CAMERA_MSG_FOCUS_MOVE | CAMERA_MSG_SHUTTER |
                                             CAMERA_MSG_COMPRESSED_IMAGE);
    if (mOld->ops->set_preview_window(mOld, mWindow.ops()) || mOld->ops->start_preview(mOld)) {
        ALOGE("the live picture doesn't start");
        return false;
    }
    mPreview = true;
    if (mVideo) startRecording();
    mPictures = mFresh = mSince = mSame = 0;
    mFocusMode = -1;
    mExposureSeen.clear();
    return true;
}

/* Brief: ends the live picture. Params: none. Returns: nothing. */
void Device::stopPreview() {
    if (!mPreview) return;
    stopRecording();
    mPreview = false;
    mOld->ops->stop_preview(mOld);
    mOld->ops->set_preview_window(mOld, nullptr);
    mWindow.drop();
}

/*
 * Brief: starts the driver's video stream next to the live picture. Its pictures have less noise in dim light (VideoDenoise.cpp), and
 *        only while it runs, a photo doesn't stop the live picture. Without it, the video is made of the live picture.
 * Params: none.
 * Returns: nothing, see mRecording.
 */
void Device::startRecording() {
    int width = 0, height = 0;
    mParams.getVideoSize(&width, &height);
    if (width != mFilm.width || height != mFilm.height) return;
    mVideoPictures.start(width, height, [this](const void *frame) { mOld->ops->release_recording_frame(mOld, frame); });
    if (mOld->ops->store_meta_data_in_buffers(mOld, 1) == 0) {
        mOld->ops->enable_msg_type(mOld, CAMERA_MSG_VIDEO_FRAME);
        mRecording = mOld->ops->start_recording(mOld) == 0;
    }
    if (mRecording) return;
    ALOGW("no video stream, the video is made of the live picture");
    mOld->ops->disable_msg_type(mOld, CAMERA_MSG_VIDEO_FRAME);
    mVideoPictures.stop();
}

/* Brief: ends the video stream if there is one, after a photo that is still on its way. Params: none. Returns: nothing. */
void Device::stopRecording() {
    if (!mRecording) return;
    waitForLate(kLateWait / 4);
    mRecording = false;
    mVideoPictures.stop();
    mOld->ops->disable_msg_type(mOld, CAMERA_MSG_VIDEO_FRAME);
    mOld->ops->stop_recording(mOld);
}

/** @param buffer of the app  @return whether it belongs to a video */
bool Device::forVideo(const camera3_stream_buffer_t &buffer) const {
    return std::find(mVideoStreams.begin(), mVideoStreams.end(), buffer.stream) != mVideoStreams.end();
}

/*
 * Brief: gives the app a photo that was taken during a video.
 * Params: jpeg - the photo, empty if there is none; stale - only if it is overdue.
 * Returns: whether one was expected.
 */
bool Device::finishLate(const std::vector<uint8_t> &jpeg, bool stale) {
    Late late;
    {
        std::lock_guard<std::mutex> hold(mOldLock);
        if (!mLate.pending || mLate.delivering || (stale && now() - mLate.since < kLateWait * 1000000LL)) return false;
        mLate.delivering = true;
        late = mLate;
    }
    std::vector<uint8_t> photo = jpeg;
    const camera_metadata_ro_entry small = late.settings->find(ANDROID_JPEG_THUMBNAIL_SIZE);
    if (!photo.empty()) completeExif(&photo, late.states.time, late.states.iso, small.count != 2 || (small.data.i32[0] > 0 && small.data.i32[1] > 0));
    for (camera3_stream_buffer_t &b : late.photos) fillPhoto(&b, photo);
    lost(late.number, late.photos);
    answer(late.number, nullptr, late.photos);
    ALOGI("photo during the video: %d ms, %zu bytes", (int)((now() - late.since) / 1000000), photo.size());
    std::lock_guard<std::mutex> hold(mOldLock);
    mLate.pending = mLate.delivering = false;
    mLate.photos.clear();
    mOldSaid.notify_all();
    return true;
}

/*
 * Brief: waits for a photo that was taken during the video, and gives it up if it takes too long.
 * Params: ms - how long to wait at most.
 * Returns: nothing; none is on its way any more.
 */
void Device::waitForLate(int ms) {
    {
        std::unique_lock<std::mutex> hold(mOldLock);
        if (mOldSaid.wait_for(hold, std::chrono::milliseconds(ms), [this] { return !mLate.pending || mBroken; }) && !mLate.pending) return;
        if (mLate.delivering) {
            mOldSaid.wait(hold, [this] { return !mLate.pending; });
            return;
        }
    }
    ALOGW("the photo during the video didn't come");
    mOld->ops->cancel_picture(mOld);
    finishLate({}, false);
}

/*
 * Brief: answers a request for a photo while a video runs: the driver takes it without stopping, and delivers it later.
 * Params: r - the request; its other buffers get the next picture, as always.
 * Returns: nothing.
 */
void Device::answerLive(Request *r) {
    waitForLate(kLateWait);
    std::vector<camera3_stream_buffer_t> photos, others;
    for (const camera3_stream_buffer_t &b : r->buffers) (b.stream->format == HAL_PIXEL_FORMAT_BLOB ? photos : others).push_back(b);
    {
        const States present = states();
        std::lock_guard<std::mutex> hold(mOldLock);
        mLate.pending = true;
        mLate.delivering = false;
        mLate.number = r->number;
        mLate.photos = photos;
        mLate.settings = r->settings;
        mLate.states = present;
        mLate.since = now();
    }
    const bool taken = mOld->ops->take_picture(mOld) == 0;
    r->buffers = others;
    answerPicture(r);
    if (!taken) {
        ALOGE("the driver doesn't take a photo during the video");
        finishLate({}, false);
    }
}

/*
 * Brief: gives the driver what is new in a request: settings, and orders to focus or to prepare a photo.
 * Params: r - the request.
 * Returns: nothing.
 */
void Device::apply(const Request &r) {
    const CameraMetadata &s = *r.settings;
    if (mApplied != r.settings || mLockWaits) {
        if (otherPace(r)) {
            stopPreview();
            if (!startPreview(r)) return;
        }
        mApplied = r.settings;
        exposureChanges(s);
        const Manual m = wished(s);
        const CameraParameters before = mParams;
        translate(*mInfo, s, &mParams, m.time >= 0);
        /* During a video, the driver still needs them for the last photo, and is busy with it. */
        if (mRecording && !r.photo) keepPhotoSettings(before, &mParams);
        if (mRecording && r.photo) {
            /* The video goes on, so its pace stays, and so does the way in which the focus follows. */
            const char *pace = before.get(CameraParameters::KEY_PREVIEW_FPS_RANGE), *old = before.get(CameraParameters::KEY_FOCUS_MODE),
                       *focus = mParams.get(CameraParameters::KEY_FOCUS_MODE);
            if (pace) mParams.set(CameraParameters::KEY_PREVIEW_FPS_RANGE, pace);
            if (old && focus && !strncmp(old, "continuous", 10) && !strncmp(focus, "continuous", 10)) mParams.set(CameraParameters::KEY_FOCUS_MODE, old);
        }
        send(false);
        setManual(m, false);
        setPace(&s);
    }
    camera_metadata_ro_entry e = s.find(ANDROID_CONTROL_AE_PRECAPTURE_TRIGGER);
    if (e.count && e.data.u8[0] == ANDROID_CONTROL_AE_PRECAPTURE_TRIGGER_START) mPreparing = kPrepare;
    if (mInfo->closest <= 0) return;

    const auto letGo = [&] {
        if (mHeldFocus < 0) return;
        mHeldFocus = -1;
        mHeldForSeries = false;
        setManual(wished(s), false);
    };
    if (mHeldForSeries && !r.photo) letGo();
    e = s.find(ANDROID_CONTROL_AF_MODE);
    const uint8_t mode = e.count ? e.data.u8[0] : (uint8_t)ANDROID_CONTROL_AF_MODE_OFF;
    const bool follows = mode == ANDROID_CONTROL_AF_MODE_CONTINUOUS_PICTURE || mode == ANDROID_CONTROL_AF_MODE_CONTINUOUS_VIDEO;
    if (mode != mFocusMode) {
        /* Another way to focus starts from the beginning. */
        if (mSearching.exchange(false)) mOld->ops->cancel_auto_focus(mOld);
        letGo();
        mFocus = follows ? ANDROID_CONTROL_AF_STATE_PASSIVE_FOCUSED : ANDROID_CONTROL_AF_STATE_INACTIVE;
        mFocusMode = mode;
    }
    e = s.find(ANDROID_CONTROL_AF_TRIGGER);
    const uint8_t trigger = e.count && mode != ANDROID_CONTROL_AF_MODE_OFF ? e.data.u8[0] : 0;
    if (trigger == ANDROID_CONTROL_AF_TRIGGER_START) {
        /* A camera that follows by itself goes on doing that until it has found something, then it stays there. */
        letGo();
        mFocus = follows ? ANDROID_CONTROL_AF_STATE_PASSIVE_SCAN : ANDROID_CONTROL_AF_STATE_ACTIVE_SCAN;
        mSearching = true;
        if (mOld->ops->auto_focus(mOld) && mSearching.exchange(false)) mFocus = ANDROID_CONTROL_AF_STATE_NOT_FOCUSED_LOCKED;
    } else if (trigger == ANDROID_CONTROL_AF_TRIGGER_CANCEL) {
        mSearching = false;
        letGo();
        mOld->ops->cancel_auto_focus(mOld);
        mFocus = follows ? ANDROID_CONTROL_AF_STATE_PASSIVE_SCAN : ANDROID_CONTROL_AF_STATE_INACTIVE;
    }
}

/*
 * Brief: whether the live picture has to start again, because the app wants another pace from now on: only with the setup for
 *        videos, the driver keeps 30 pictures per second in the dark.
 * Params: r - the present request.
 * Returns: true if so; not for a single request among others, and not for a photo.
 */
bool Device::otherPace(const Request &r) {
    if (mVideo || mPhoto.width || r.photo || steadyPace(*r.settings) == mSteady) return false;
    std::lock_guard<std::mutex> hold(mLock);
    return mRequests.empty() || steadyPace(*mRequests.front().settings) != mSteady;
}

/*
 * Brief: tells the helper the longest exposure time, if an app wants more pictures per second in the dark than Samsung's control
 *        would make. For 30 per second the driver is set up for a video instead, see steadyPace().
 * Params: settings - of the request, NULL to leave it to the camera.
 * Returns: nothing.
 */
void Device::setPace(const CameraMetadata *settings) {
    if (!mInfo->manual) return;
    std::string longest;
    if (settings) {
        const camera_metadata_ro_entry e = settings->find(ANDROID_CONTROL_AE_TARGET_FPS_RANGE);
        /* A picture takes a little longer than its exposure. */
        if (e.count == 2 && e.data.i32[0] > 7 && e.data.i32[0] < 24) longest = std::to_string((int)lround(256 * log2(e.data.i32[0])) + 16);
    }
    if (settings && longest == mLongestSet) return;
    property_set(kLongestExposure, longest.c_str());
    mLongestSet = longest;
}

/*
 * Brief: which exposure and focus the helpers of the camera program have to hold for a request: those that the app has set, or the
 *        exposure that it has locked. The old driver has a lock, too, but that ignores the compensation, and a photo undoes it.
 * Params: settings - of the request.
 * Returns: both, -1 for what stays automatic.
 */
Manual Device::wished(const CameraMetadata &settings) {
    Manual m = manual(*mInfo, settings);
    if (m.focus < 0) m.focus = mHeldFocus;
    camera_metadata_ro_entry e = settings.find(ANDROID_CONTROL_AE_EXPOSURE_COMPENSATION);
    const int compensation = e.count ? e.data.i32[0] : 0;
    e = settings.find(ANDROID_CONTROL_AE_LOCK);
    const bool lock = e.count && e.data.u8[0] == ANDROID_CONTROL_AE_LOCK_ON;
    mLockWaits = false;
    if (!lock || m.time >= 0 || !mInfo->manual || specialScene(*mInfo, settings)) {
        mLocked = false;
        mCompensation = compensation;
        return m;
    }
    if (!mLocked) {
        int time, gain;
        if (mPictures <= kExposureLate || sscanf(mExposureNow.get(), "%d %d", &time, &gain) != 2) {
            mLockWaits = true;
            mCompensation = compensation;
            return m;
        }
        mLocked = true;
        mLockTime = time;
        mLockGain = gain;
        mLockCompensation = mCompensation;
    }
    m.time = mLockTime;
    m.gain = mLockGain;
    shiftExposure(compensation - mLockCompensation, &m.time, &m.gain);
    return m;
}

/*
 * Brief: tells the helpers of the camera program which exposure and focus they have to hold, if that is new.
 * Params: m - both, -1 to leave it to the camera; always - also if it isn't new.
 * Returns: nothing.
 */
void Device::setManual(const Manual &m, bool always) {
    if (!mInfo->manual) return;
    const std::string exposure = m.time < 0 ? "" : std::to_string(m.time) + " " + std::to_string(m.gain);
    const std::string focus = m.focus < 0 ? "" : std::to_string(m.focus);
    if (always || exposure != mExposureSet) property_set(kManualExposure, exposure.c_str());
    if (always || focus != mFocusSet) property_set(kManualFocus, focus.c_str());
    /* A lock keeps what the pictures have already. */
    if (exposure != mExposureSet) mExposureSeen = exposure == mExposureNow.get() ? exposure : "";
    mManual = m;
    mExposureSet = exposure;
    mFocusSet = focus;
}

/*
 * Brief: before a photo with an exposure that the app has set: lets the focus end a search that is going on. With the new exposure
 *        the picture may be too dark for it, and the photo wasn't sharp then.
 * Params: r - the request, not applied yet.
 * Returns: nothing.
 */
void Device::waitForFocus(const Request &r) {
    if (!r.photo || mRecording || mManual.focus >= 0 || manual(*mInfo, *r.settings).time < 0) return;
    const int64_t begun = now();
    while (!mFlushing && property_get_bool(kFocusBusy, false) && now() - begun < kFocusWait &&
           mWindow.next(kPictureWait, [](const Picture &, int64_t) {})) watchExposure();
    if (now() - begun > 100000000) ALOGI("waited %d ms for the focus before the exposure changes", (int)((now() - begun) / 1000000));
}

/*
 * Brief: waits until the pictures have the exposure that the app has chosen. It takes the sensor some pictures to change.
 * Only for a single picture: if the next request wants the same, the live picture goes on, and each says what it really has. But if
 * the pictures go to other places than those before, the app wants to do something with them: Camera Go makes night photos of ten, and those have
 * to be alike.
 * Params: r - the request.
 * Returns: nothing.
 */
void Device::waitForExposure(const Request &r) {
    std::vector<const camera3_stream_t *> places;
    for (const camera3_stream_buffer_t &b : r.buffers) places.push_back(b.stream);
    std::sort(places.begin(), places.end());
    const bool elsewhere = places != mPlaces;
    mPlaces = places;
    if (mExposureSet.empty() || mExposureSet == mExposureSeen) return;
    if (!r.photo && !elsewhere) {
        std::lock_guard<std::mutex> hold(mLock);
        if (!mRequests.empty()) {
            const Manual a = manual(*mInfo, *r.settings), b = manual(*mInfo, *mRequests.front().settings);
            if (a.time == b.time && a.gain == b.gain) return;
        }
    }
    const auto skip = [&] { return !mFlushing && mWindow.next(kPictureWait, [](const Picture &, int64_t) {}); };
    int waited = 0;
    /* The live picture says itself what it has, but a photo has to be right. The helper reports a new exposure at once, so that proves nothing. */
    const int late = r.photo || elsewhere ? kExposureFresh : kExposureLate;
    while (waited < kExposureWait && (waited < late || mFresh < kExposureFresh || mExposureSet != mExposureNow.get()) && skip()) {
        waited++;
        watchExposure();
    }
    if (elsewhere && waited) ALOGI("waited %d pictures for the exposure", waited);
    if (!mFlushing) mExposureSeen = mExposureSet;
}

/*
 * Brief: has to be called for each picture that comes: sees whether the exposure still changes. It also gives back the pictures of the
 *        video stream that nobody took: the driver only has a few, and without them the live picture stands still, too.
 * Params: none.
 * Returns: nothing.
 */
void Device::watchExposure() {
    if (mRecording) mVideoPictures.rest();
    mPictures++;
    mFresh++;
    mSince++;
    int time, gain;
    if (!mInfo->manual || sscanf(mExposureNow.get(), "%d %d", &time, &gain) != 2) return;
    const int brightness = gain - time;
    mSame = std::abs(brightness - mBrightness) < kSameExposure ? mSame + 1 : 0;
    mBrightness = brightness;
}

/* Brief: whether the automatic exposure has found what it was looking for. Params: none. Returns: true if so. */
bool Device::settled() const {
    return mInfo->manual ? mSince >= kLatest || (mSince >= kEarliest && mSame >= kSame) : mSince >= kSettled;
}

/*
 * Brief: sees whether the app wants something else from the automatic exposure, which then has to look for it first.
 * Params: settings - of the request.
 * Returns: nothing.
 */
void Device::exposureChanges(const CameraMetadata &settings) {
    std::vector<int32_t> wish;
    for (uint32_t tag : {(uint32_t)ANDROID_CONTROL_AE_EXPOSURE_COMPENSATION, (uint32_t)ANDROID_CONTROL_AE_REGIONS}) {
        const camera_metadata_ro_entry e = settings.find(tag);
        wish.insert(wish.end(), e.data.i32, e.data.i32 + e.count);
    }
    for (uint32_t tag : {(uint32_t)ANDROID_CONTROL_AE_MODE, (uint32_t)ANDROID_CONTROL_MODE, (uint32_t)ANDROID_CONTROL_AE_LOCK}) {
        const camera_metadata_ro_entry e = settings.find(tag);
        wish.push_back(e.count ? e.data.u8[0] : -1);
    }
    if (wish == mExposureWish) return;
    mExposureWish = wish;
    mSince = mSame = 0;
}

/* Brief: what the automatic controls are doing right now. Params: none. Returns: their states. */
States Device::states() {
    const CameraMetadata &m = *mApplied;
    const auto is = [&](uint32_t tag, uint8_t value) {
        const camera_metadata_ro_entry e = m.find(tag);
        return e.count && e.data.u8[0] == value;
    };
    const bool off = is(ANDROID_CONTROL_MODE, ANDROID_CONTROL_MODE_OFF), right = settled();
    /* The locked exposure is there at once, or, with another compensation, when the helper says so. */
    const bool held = mLocked && ((mManual.time == mLockTime && mManual.gain == mLockGain) || mExposureSet == mExposureNow.get());
    States s;
    s.focus = mFocus;
    if (off || is(ANDROID_CONTROL_AE_MODE, ANDROID_CONTROL_AE_MODE_OFF))
        s.exposure = ANDROID_CONTROL_AE_STATE_INACTIVE;
    else if (mLockWaits || (mLocked && !held))
        s.exposure = ANDROID_CONTROL_AE_STATE_SEARCHING;
    else if (is(ANDROID_CONTROL_AE_LOCK, ANDROID_CONTROL_AE_LOCK_ON))
        s.exposure = ANDROID_CONTROL_AE_STATE_LOCKED;
    else if (mPreparing > 0)
        s.exposure = ANDROID_CONTROL_AE_STATE_PRECAPTURE;
    else
        s.exposure = right ? ANDROID_CONTROL_AE_STATE_CONVERGED : ANDROID_CONTROL_AE_STATE_SEARCHING;
    if (off || is(ANDROID_CONTROL_AWB_MODE, ANDROID_CONTROL_AWB_MODE_OFF))
        s.white = ANDROID_CONTROL_AWB_STATE_INACTIVE;
    else if (is(ANDROID_CONTROL_AWB_LOCK, ANDROID_CONTROL_AWB_LOCK_ON))
        s.white = ANDROID_CONTROL_AWB_STATE_LOCKED;
    else
        s.white = right ? ANDROID_CONTROL_AWB_STATE_CONVERGED : ANDROID_CONTROL_AWB_STATE_SEARCHING;
    if (mPreparing > 0) mPreparing--;
    if (mInfo->manual) {
        int time, gain;
        if (sscanf(mExposureNow.get(), "%d %d", &time, &gain) == 2) {
            s.time = flickerFree(m, exposureTime(time));
            s.iso = std::clamp(isoValue(gain), mInfo->isoLeast, mInfo->isoMost);
            if (held) {
                s.time = exposureTime(mManual.time);
                s.iso = isoValue(mManual.gain);
            }
            /* The helper counts in steps; the app gets the very values that it has set. */
            if (!mLocked && !mExposureSet.empty() && mExposureSet == mExposureNow.get()) {
                const camera_metadata_ro_entry t = m.find(ANDROID_SENSOR_EXPOSURE_TIME), g = m.find(ANDROID_SENSOR_SENSITIVITY);
                if (t.count) s.time = std::clamp(t.data.i64[0], mInfo->shortest, mInfo->longest);
                if (g.count) s.iso = std::clamp((int)g.data.i32[0], mInfo->isoLeast, mInfo->isoMost);
            }
        }
        s.distance = atoi(mFocusNow.get()) / 1000.0f * mInfo->closest;
    }
    return s;
}

/*
 * Brief: waits until the app has finished with a buffer that it gives for the next picture.
 * Params: buffer - the buffer; its fences are closed afterwards.
 * Returns: nothing.
 */
void Device::waitForBuffer(camera3_stream_buffer_t *buffer) {
    if (buffer->acquire_fence >= 0) {
        sync_wait(buffer->acquire_fence, 1000);
        close(buffer->acquire_fence);
    }
    buffer->acquire_fence = buffer->release_fence = -1;
}

/*
 * Brief: copies a picture into a buffer of the app.
 * Params: buffer - the buffer, gets its state; picture - the picture.
 * Returns: whether that worked.
 */
bool Device::fill(camera3_stream_buffer_t *buffer, const Picture &picture) {
    waitForBuffer(buffer);
    Picture to;
    const bool ok = picture.y && lock(*buffer->buffer, true, (int)buffer->stream->width, (int)buffer->stream->height, &to);
    if (ok) {
        copy(picture, to);
        unlock(*buffer->buffer);
    }
    buffer->status = ok ? CAMERA3_BUFFER_STATUS_OK : CAMERA3_BUFFER_STATUS_ERROR;
    return ok;
}

/*
 * Brief: writes a photo into a buffer of the app, with its length at the end, where the camera service looks for it.
 * Params: buffer - the buffer, gets its state; jpeg - the photo, empty if there is none.
 * Returns: whether that worked.
 */
bool Device::fillPhoto(camera3_stream_buffer_t *buffer, const std::vector<uint8_t> &jpeg) {
    waitForBuffer(buffer);
    buffer->status = CAMERA3_BUFFER_STATUS_ERROR;
    const gralloc_module_t *g = gralloc();
    const size_t room = photoRoom(*buffer->buffer);
    void *to = nullptr;
    if (jpeg.empty() || jpeg.size() + sizeof(camera3_jpeg_blob_t) > room) {
        ALOGE("no photo, or too large: %zu bytes, room for %zu", jpeg.size(), room);
        return false;
    }
    if (!g || g->lock(g, *buffer->buffer, GRALLOC_USAGE_SW_WRITE_OFTEN, 0, 0, (int)room, 1, &to) || !to) return false;
    memcpy(to, jpeg.data(), jpeg.size());
    camera3_jpeg_blob_t end = {};
    end.jpeg_blob_id = CAMERA3_JPEG_BLOB_ID;
    end.jpeg_size = (uint32_t)jpeg.size();
    memcpy((uint8_t *)to + room - sizeof(end), &end, sizeof(end));
    g->unlock(g, *buffer->buffer);
    buffer->status = CAMERA3_BUFFER_STATUS_OK;
    return true;
}

/*
 * Brief: the time of a picture on the beat of the sensor. While a video runs, the sensor takes a picture every 33 ms, but the driver says
 *        when it was done with it, up to 10 ms earlier or later; the video would judder.
 * Params: time - what the driver says, ns.
 * Returns: the time for the app, ns.
 */
int64_t Device::onBeat(int64_t time) {
    if (!mSteady || !mLastTime || time <= mLastTime) return time;
    /* Pictures may be missing in between. */
    const int64_t count = std::max<int64_t>(1, (time - mLastTime + mBeat / 2) / mBeat), expected = mLastTime + count * mBeat;
    const int64_t late = time - expected;
    if (count > 8 || std::abs(late) > mBeat / 2) return time;
    mBeat = std::clamp<int64_t>(mBeat + late / count / 64, 32800000, 33900000);
    return expected + late / 8;
}

/*
 * Brief: answers a request with the next picture of the live picture.
 * Params: r - the request.
 * Returns: nothing.
 */
void Device::answerPicture(Request *r) {
    int64_t taken = 0;
    /* The driver can't make 15 per second in good light, but every second picture does. */
    const camera_metadata_ro_entry pace = r->settings->find(ANDROID_CONTROL_AE_TARGET_FPS_RANGE);
    const bool slow = pace.count == 2 && pace.data.i32[1] < 24;
    bool early = false;
    const auto fillAll = [&](bool videos, const Picture &picture) {
        for (camera3_stream_buffer_t &b : r->buffers)
            if ((mRecording && forVideo(b)) == videos) fill(&b, picture);
    };
    const bool films = mRecording && std::any_of(r->buffers.begin(), r->buffers.end(), [this](const camera3_stream_buffer_t &b) { return forVideo(b); });
    const auto answerWith = [&](const Picture &picture, int64_t time) {
        early = slow && time > mLastTime && time - mLastTime < kSlowPace;
        if (early) return;
        taken = std::max(onBeat(time), mLastTime + 1);
        if (mLastTime && taken - mLastTime < 500000000) mFrame = frameDuration(std::clamp<int64_t>(taken - mLastTime, 16000000, 200000000));
        mLastTime = taken;
        tell(r->number, taken);
        fillAll(false, picture);
        /* A picture of the video stream if there is one in time, else the live picture. */
        if (films && !mVideoPictures.next(kVideoWait, [&](const Picture &video) { fillAll(true, video); })) fillAll(true, picture);
    };
    bool any = mWindow.next(kPictureWait, answerWith);
    while (any && early) {
        watchExposure();
        any = mWindow.next(kPictureWait, answerWith);
    }
    if (mRecording) {
        mVideoPictures.rest();
        finishLate({}, true);
    }
    if (!any) {
        ALOGE("no picture for %d ms, starting the live picture again", kPictureWait);
        refuse(r);
        stopPreview();
        return;
    }
    watchExposure();
    lost(r->number, r->buffers);
    const CameraMetadata m = result(*mInfo, *r->settings, states(), taken, mFrame);
    answer(r->number, &m, r->buffers);
}

/*
 * Brief: lets the helper hold the focus that the app has locked, instead of the driver. While that does it, it can't change between
 *        a photo made of several pictures and a single one, so a photo with a fixed exposure would be made of several.
 *        In a series of photos, and with an exposure of the app, also a focus that isn't locked: it would search anew after each photo,
 *        and the photos of a series that apps merge would differ. If it searches right now, that may end first.
 * Params: none.
 * Returns: nothing.
 */
void Device::holdFocus() {
    const uint8_t state = mFocus;
    const bool locked = state == ANDROID_CONTROL_AF_STATE_FOCUSED_LOCKED || state == ANDROID_CONTROL_AF_STATE_NOT_FOCUSED_LOCKED;
    if (!mInfo->manual || mManual.focus >= 0 || !*mFocusNow.get()) return;
    const int64_t begun = now();
    while (!locked && !mFlushing && property_get_bool(kFocusBusy, false) && now() - begun < kFocusWait &&
           mWindow.next(kPictureWait, [](const Picture &, int64_t) {})) watchExposure();
    mHeldFocus = std::clamp(atoi(mFocusNow.get()), 0, 1000);
    mHeldForSeries = !locked;
    Manual m = mManual;
    m.focus = mHeldFocus;
    setManual(m, false);
    for (int i = 0; i < 2 && !mFlushing && mWindow.next(kPictureWait, [](const Picture &, int64_t) {}); i++) watchExposure();
    mOld->ops->cancel_auto_focus(mOld);
}

/*
 * Brief: answers a request for a photo.
 * Params: r - the request; its other buffers get the live picture from right before.
 * Returns: nothing.
 */
void Device::answerPhoto(Request *r) {
    const int64_t begun = now();
    std::vector<camera3_stream_buffer_t> photos, others;
    for (const camera3_stream_buffer_t &b : r->buffers)
        (b.stream->format == HAL_PIXEL_FORMAT_BLOB ? photos : others).push_back(b);

    /* Without a live picture before, exposure and focus need some time first. */
    while (mExposureSet.empty() && !settled() && !mFlushing && mWindow.next(kPictureWait, [](const Picture &, int64_t) {})) watchExposure();
    if (mFlushing) {
        refuse(r);
        return;
    }
    const bool any = mWindow.next(kPictureWait, [&](const Picture &picture, int64_t time) {
        mLastTime = std::max(time, mLastTime + 1);
        for (camera3_stream_buffer_t &b : others) fill(&b, picture);
    });
    if (!any)
        for (camera3_stream_buffer_t &b : others) fill(&b, Picture());

    std::vector<uint8_t> jpeg;
    States s;
    {
        std::lock_guard<std::mutex> hold(mOldLock);
        mShutter = mHavePhoto = false;
        mJpeg.clear();
    }
    const int64_t ready = now();
    int64_t opened = 0;
    if (mOld->ops->take_picture(mOld) == 0) {
        std::unique_lock<std::mutex> hold(mOldLock);
        const auto until = [&](int ms, const bool &what) {
            return mOldSaid.wait_for(hold, std::chrono::milliseconds(ms), [&] { return what || mBroken || mFlushing; }) && what;
        };
        until(kShutterWait, mShutter);
        hold.unlock();
        opened = now();
        mLastTime = std::max(opened, mLastTime + 1);
        tell(r->number, mLastTime);
        lost(r->number, others);
        s = states();
        const char *flash = mParams.get(CameraParameters::KEY_FLASH_MODE);
        s.flashed = flash && !strcmp(flash, CameraParameters::FLASH_MODE_ON);
        const CameraMetadata m = result(*mInfo, *r->settings, s, mLastTime, mFrame);
        answer(r->number, &m, others);
        hold.lock();
        if (until(kPhotoWait, mHavePhoto)) jpeg.swap(mJpeg);
    } else {
        ALOGE("the driver doesn't take a photo");
        r->buffers = others;    /* their fences are closed already */
        r->buffers.insert(r->buffers.end(), photos.begin(), photos.end());
        refuse(r);
        stopPreview();
        return;
    }
    if (jpeg.empty()) {
        ALOGW("the photo didn't come");
        mOld->ops->cancel_picture(mOld);
    }
    const camera_metadata_ro_entry small = r->settings->find(ANDROID_JPEG_THUMBNAIL_SIZE);
    if (!jpeg.empty()) completeExif(&jpeg, s.time, s.iso, small.count != 2 || (small.data.i32[0] > 0 && small.data.i32[1] > 0));
    for (camera3_stream_buffer_t &b : photos) fillPhoto(&b, jpeg);
    lost(r->number, photos);
    answer(r->number, nullptr, photos);
    const int64_t given = now();

    /*
     * The driver ends the live picture for a photo. After a photo that was called off, it needs a complete stop; starting
     * right away makes it hang. The next request starts it again.
     */
    if (jpeg.empty()) {
        stopPreview();
        return;
    }
    mWindow.drop();
    mFresh = 0;
    if (mOld->ops->start_preview(mOld)) {
        ALOGE("the live picture doesn't go on after the photo");
        stopPreview();
    }
    ALOGI("photo%s: %d ms until it could begin, %d until the shutter, %d until it was there, %d until the live picture went on",
          mQuick ? ", one of several" : "", (int)((ready - begun) / 1000000), (int)((opened - ready) / 1000000),
          (int)((given - opened) / 1000000), (int)((now() - given) / 1000000));
}

/* ------------------------------------------------ opening ------------------------------------------------ */

int open(const hw_module_t *module, const char *name, hw_device_t **device, OpenOld openOld) {
    const Info *i = info(name ? atoi(name) : -1);
    if (!i || !device) return -EINVAL;
    hw_device_t *old = nullptr;
    const int error = openOld(module, name, &old);
    if (error) return error;
    *device = (new Device(module, i, (camera_device_t *)old))->base();
    return 0;
}

const camera_metadata_t *characteristics(int id) {
    const Info *i = info(id);
    if (!i) return nullptr;
    const camera_metadata_t *raw = i->about.getAndLock();
    i->about.unlock(raw);
    return raw;
}

}  // namespace camera3
