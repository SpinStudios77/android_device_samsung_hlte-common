#
# Copyright (C) 2017-2018, The LineageOS Project
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

LOCAL_PATH := $(call my-dir)

# Samsung CameraParameters extensions for camera.vendor.msm8974, plus AOSP's
# CameraParameters (camera/, from frameworks/av/camera): the blob used to get
# those from libcamera_client.so, which the sphal namespace can no longer load.
include $(CLEAR_VARS)
LOCAL_SRC_FILES := \
    camera_shim.c \
    camera/CameraParameters.cpp
LOCAL_C_INCLUDES := $(LOCAL_PATH)/camera/include
LOCAL_SHARED_LIBRARIES := libcutils liblog libutils
LOCAL_HEADER_LIBRARIES := libsystem_headers
LOCAL_MODULE := libshim_camera
LOCAL_MODULE_TAGS := optional
LOCAL_MODULE_CLASS := SHARED_LIBRARIES
LOCAL_VENDOR_MODULE := true
include $(BUILD_SHARED_LIBRARY)
