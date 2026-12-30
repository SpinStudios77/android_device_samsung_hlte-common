/*
 * SPDX-FileCopyrightText: 2026 SpinStudios77
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <hardware/hardware.h>
#include <system/camera_metadata.h>

namespace camera3 {

/* A parameter for CameraWrapper.cpp: "1" for one of several photos in quick succession. */
static constexpr char kQuick[] = "camera2-quick";

/*
 * Orders for ExposureHelper.cpp and FocusHelper.cpp in the camera program: "time gain" of a fixed exposure, the longest exposure
 * time, and the place of the focus. Empty: everything is automatic. ExposureHelper.cpp reports the present "time gain".
 */
/*
 * For the wrapper's send_command(): does already what the next photo needs from the old driver. Returns 1 if the live picture had to
 * start again for that; then the exposure has to settle once more.
 */
static constexpr int kReadyForPhoto = 0x43330001;

static constexpr char kManualExposure[] = "camera.meter.manual", kLongestExposure[] = "camera.meter.longest";
static constexpr char kManualFocus[] = "camera.focus.fixed", kExposure[] = "camera.meter.now";

/*
 * The flashlight: the level that Android's camera service wants (HidlProviderInfo.cpp), empty for the usual one. The flash chip gets the level
 * and kTorchDark: with its 1 the LED stays dark. Each step is 15.6 mA. It could do 15, but the last ones are too much for hours.
 */
static constexpr char kTorchLevel[] = "camera.torch.level";
static constexpr int kTorchDark = 1, kTorchUsual = 5, kTorchMost = 10;

/** Opens a camera the old way. @param name its number  @param device receives a camera_device_t  @return 0 or an error */
typedef int (*OpenOld)(const hw_module_t *module, const char *name, hw_device_t **device);

/**
 * Opens a camera for apps that use the camera2 interface.
 *
 * @param module this library's module
 * @param name number of the camera
 * @param device receives a camera3_device_t
 * @param openOld opens the same camera for the driver interface of 2012, which does the real work
 * @return 0 or an error
 */
int open(const hw_module_t *module, const char *name, hw_device_t **device, OpenOld openOld);

/** @param id number of the camera  @return what it tells the apps about itself, nullptr if there is no such camera */
const camera_metadata_t *characteristics(int id);

/**
 * Another exposure compensation for a locked exposure. Darker: less gain first, then a shorter time. Brighter: time up to the
 * usual 1/30 s, gain, and only then a longer time.
 *
 * @param steps how many half exposure steps brighter, negative for darker
 * @param time the exposure time as the helper counts it, changed
 * @param gain the gain, changed
 */
void shiftExposure(int steps, int *time, int *gain);

}  // namespace camera3
