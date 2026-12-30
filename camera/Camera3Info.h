/*
 * SPDX-FileCopyrightText: 2026 SpinStudios77
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <CameraMetadata.h>
#include <CameraParameters.h>

#include <string>
#include <vector>

namespace camera3 {

using ::android::hardware::camera::common::helper::CameraMetadata;
using ::android::hardware::camera::common::helper::CameraParameters;

struct Size {
    int width, height;
};

/** What is known about one of the two cameras. */
struct Info {
    int id;
    bool back;
    int orientation;        /* degrees the picture has to be turned */
    Size sensor;            /* the largest photo, all places in the picture refer to it */
    float focal, aperture;  /* mm, f number */
    float sensorWidth, sensorHeight;    /* mm */
    float closest;          /* 1 / meters, 0 without autofocus */
    bool flash;
    bool manual;            /* exposure and focus can be set by the app, see ExposureHelper.cpp and FocusHelper.cpp */
    std::vector<Size> video;    /* live picture, videos and pictures for analysis */
    std::vector<Size> merge;    /* the same, only for apps that read the pictures: to make photos of several */
    std::vector<Size> film;     /* the same, but larger than the driver's live picture can be: from its video stream */
    std::vector<Size> photo;
    std::vector<int> zoom;      /* steps in 1/100 */
    /* limits for manual photos */
    int64_t shortest, longest;  /* ns */
    int isoLeast, isoMost;
    CameraMetadata about;       /* for the apps */
};

/** @param id number of the camera, 0 on the back  @return what is known about it, nullptr if there is no such camera */
const Info *info(int id);

/**
 * The settings an app starts with.
 *
 * @param camera the camera
 * @param kind CAMERA3_TEMPLATE_...
 * @return the settings, empty if the kind isn't supported
 */
CameraMetadata defaults(const Info &camera, int kind);

/**
 * Puts the settings of a request into the old driver's parameters.
 *
 * @param c the camera
 * @param request the request
 * @param p the parameters, everything else in them stays
 * @param fixed whether the helper library holds the exposure, because the app has set or locked it
 */
void translate(const Info &c, const CameraMetadata &request, CameraParameters *p, bool fixed);

/** @param c the camera  @param request a request  @return whether it asks for an HDR or night photo; those need their own exposures */
bool specialScene(const Info &c, const CameraMetadata &request);

/** What an app sets itself, in the units of the helper libraries; -1 for what the camera decides. */
struct Manual {
    int time = -1, gain = -1;   /* in 1/256 powers of two */
    int focus = -1;             /* 0 (infinity) to 1000 (closest) */
};

/**
 * @param camera the camera
 * @param request the request
 * @return what the app sets itself
 */
Manual manual(const Info &camera, const CameraMetadata &request);

/** @param time as in Manual  @return ns */
int64_t exposureTime(int time);

/** @param gain as in Manual  @return ISO value */
int isoValue(int gain);

/**
 * Leaves the settings that only matter for photos as they were before.
 *
 * @param before settings with the values to keep
 * @param p gets them
 */
void keepPhotoSettings(const CameraParameters &before, CameraParameters *p);

/** @return whether a request wants pictures at the pace of a video, even in the dark.  @param request the request */
bool steadyPace(const CameraMetadata &request);

/** States of the automatic controls, for the results. */
struct States {
    uint8_t focus, exposure, white;
    /** exposure of the picture; 0 if it isn't known */
    int64_t time = 0;
    int iso = 0;
    float distance = 0;     /* 1 / meters */
    bool flashed = false;       /* the flash was on for this photo */
};

/**
 * What an app gets to know about a picture: its own request and what the camera did.
 *
 * @param camera the camera
 * @param request the request
 * @param states see above
 * @param time when the picture was taken, ns
 * @param frame ns until the next picture
 * @return the result
 */
CameraMetadata result(const Info &camera, const CameraMetadata &request, const States &states, int64_t time, int64_t frame);

}  // namespace camera3
