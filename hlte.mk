#
# Copyright (C) 2014 The CyanogenMod Project
# Copyright (C) 2017-2021 The LineageOS Project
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

$(call inherit-product, $(SRC_TARGET_DIR)/product/languages_full.mk)

# Vibrator strength: the HAL writes pwm_value = 70 + 20 * log(amplitude) / log(1.4), so
# Android's High/Medium/Low (amplitude x1, x1/1.4, x1/1.96) give 70/50/30, floored at 10.
PRODUCT_VENDOR_PROPERTIES += \
    ro.vendor.vibrator.amplitude_node=/sys/class/timed_output/vibrator/pwm_value \
    ro.vendor.vibrator.amplitude_min=10 \
    ro.vendor.vibrator.amplitude_max=70 \
    ro.vendor.vibrator.amplitude_log_step=20

# Overlays
DEVICE_PACKAGE_OVERLAYS += $(LOCAL_PATH)/overlay
DEVICE_PACKAGE_OVERLAYS += $(LOCAL_PATH)/overlay-lineage

PRODUCT_PACKAGES += \
    WifiOverlayHlte

# Boot animation
TARGET_SCREEN_HEIGHT := 1920
TARGET_SCREEN_WIDTH := 1080

# OTA: grow /system after flashing (the image is built for the 16 GB model's partition)
PRODUCT_COPY_FILES += \
    $(LOCAL_PATH)/releasetools/check_restore.sh:install/bin/check_restore.sh \
    $(LOCAL_PATH)/releasetools/resize_system.sh:install/bin/resize_system.sh

# Audio
PRODUCT_COPY_FILES += \
    $(LOCAL_PATH)/audio/audio_effects.xml:$(TARGET_COPY_OUT_VENDOR)/etc/audio_effects.xml \
    $(LOCAL_PATH)/audio/audio_platform_info.xml:$(TARGET_COPY_OUT_VENDOR)/etc/audio_platform_info.xml \
    $(LOCAL_PATH)/audio/audio_policy_configuration.xml:$(TARGET_COPY_OUT_VENDOR)/etc/audio_policy_configuration.xml \
    $(LOCAL_PATH)/audio/mixer_paths.xml:$(TARGET_COPY_OUT_VENDOR)/etc/mixer_paths.xml

# Audio files
PRODUCT_COPY_FILES += \
    frameworks/av/services/audiopolicy/config/a2dp_in_audio_policy_configuration_7_0.xml:$(TARGET_COPY_OUT_VENDOR)/etc/a2dp_in_audio_policy_configuration_7_0.xml \
    frameworks/av/services/audiopolicy/config/bluetooth_audio_policy_configuration_7_0.xml:$(TARGET_COPY_OUT_VENDOR)/etc/bluetooth_audio_policy_configuration_7_0.xml \
    frameworks/av/services/audiopolicy/config/audio_policy_volumes.xml:$(TARGET_COPY_OUT_VENDOR)/etc/audio_policy_volumes.xml \
    frameworks/av/services/audiopolicy/config/default_volume_tables.xml:$(TARGET_COPY_OUT_VENDOR)/etc/default_volume_tables.xml \
    frameworks/av/services/audiopolicy/config/r_submix_audio_policy_configuration.xml:$(TARGET_COPY_OUT_VENDOR)/etc/r_submix_audio_policy_configuration.xml \
    frameworks/av/services/audiopolicy/config/usb_audio_policy_configuration.xml:$(TARGET_COPY_OUT_VENDOR)/etc/usb_audio_policy_configuration.xml

# Camera
# libsensorndkbridge provides the ALooper/ASensor NDK calls of libvdis
# (vendor code cannot load libandroid.so)
PRODUCT_PACKAGES += \
    C13QL_libTsAe \
    C13QS_libTsAe \
    D13QL_libTsAe \
    D13QS_libTsAe \
    D13QL_libTsAf \
    D13QS_libTsAf \
    libsensorndkbridge \
    libshim_camera \
    libshim_sdk22

# Device uses high-density artwork where available
PRODUCT_AAPT_CONFIG := normal hdpi xhdpi xxhdpi
PRODUCT_AAPT_PREF_CONFIG := xxhdpi

# Doze
PRODUCT_PACKAGES += \
    SamsungDoze \
    sensors.samsung_pickup \
    sensors.samsung_tap

# Charging control and fast charging in Settings > Battery
PRODUCT_PACKAGES += \
    vendor.lineage.health-service.default

# Compile the apps people open most completely. Without this they run interpreted from the day a
# build is flashed until Android's nightly optimisation has seen them used for a while (measured:
# calculator 1050 -> 830 ms, camera 1190 -> 1050 ms cold start). For others only what they use first
# is compiled, from the lists in msm8974-common/profiles: they start as fast, and completely
# compiled seven of them take 74 MB of the small system partition, which the Google apps need.
PRODUCT_DEXPREOPT_SPEED_APPS += \
    Aperture \
    Contacts \
    DeskClock \
    Dialer \
    ExactCalculator \
    Glimpse \
    IntentResolver \
    LatinIME \
    LineageParts \
    messaging \
    PackageInstaller \
    Recorder

# Face unlock: LibreMobileOS software face unlock (front camera + TensorFlow Lite, open source).
# The recognition runs in system_server, which loads libtensorflowlite_jni (face detector) and
# libyifan_facenet_jni (face recognizer) from /system/lib.
PRODUCT_PACKAGES += \
    FaceUnlockSettingsOverlayHlte \
    LMOFaceUnlock \
    libtensorflowlite_jni \
    libtensorflowlite_jni_xnnpack \
    libyifan_facenet_jni

PRODUCT_COPY_FILES += \
    frameworks/native/data/etc/android.hardware.biometrics.face.xml:$(TARGET_COPY_OUT_SYSTEM)/etc/permissions/android.hardware.biometrics.face.xml

# FlipFlap
PRODUCT_PACKAGES += \
    FlipFlap

# Gestures
PRODUCT_PACKAGES += \
    org.lineageos.keyhandler

# Input device
PRODUCT_COPY_FILES += \
    $(LOCAL_PATH)/idc/sec_e-pen.idc:system/usr/idc/sec_e-pen.idc

# Keylayouts
PRODUCT_COPY_FILES += \
    $(LOCAL_PATH)/keylayout/Button_Jack.kl:system/usr/keylayout/Button_Jack.kl \
    $(LOCAL_PATH)/keylayout/gpio-keys.kl:system/usr/keylayout/gpio-keys.kl \
    $(LOCAL_PATH)/keylayout/philips_remote_ir.kl:system/usr/keylayout/philips_remote_ir.kl \
    $(LOCAL_PATH)/keylayout/samsung_remote_ir.kl:system/usr/keylayout/samsung_remote_ir.kl \
    $(LOCAL_PATH)/keylayout/sec_touchkey.kl:system/usr/keylayout/sec_touchkey.kl \
    $(LOCAL_PATH)/keylayout/ue_rf4ce_remote.kl:system/usr/keylayout/ue_rf4ce_remote.kl

# Media
PRODUCT_COPY_FILES += \
    $(LOCAL_PATH)/configs/media_profiles_V1_0.xml:$(TARGET_COPY_OUT_VENDOR)/etc/media_profiles_V1_0.xml \
    $(LOCAL_PATH)/configs/media_codecs_performance.xml:$(TARGET_COPY_OUT_VENDOR)/etc/media_codecs_performance.xml

# Permissions
PRODUCT_COPY_FILES += \
    frameworks/native/data/etc/android.hardware.consumerir.xml:$(TARGET_COPY_OUT_VENDOR)/etc/permissions/android.hardware.consumerir.xml \
    frameworks/native/data/etc/android.hardware.sensor.ambient_temperature.xml:$(TARGET_COPY_OUT_VENDOR)/etc/permissions/android.hardware.sensor.ambient_temperature.xml \
    frameworks/native/data/etc/android.hardware.sensor.relative_humidity.xml:$(TARGET_COPY_OUT_VENDOR)/etc/permissions/android.hardware.sensor.relative_humidity.xml \
    frameworks/native/data/etc/android.hardware.telephony.cdma.xml:$(TARGET_COPY_OUT_VENDOR)/etc/permissions/android.hardware.telephony.cdma.xml \
    frameworks/native/data/etc/android.hardware.telephony.gsm.xml:$(TARGET_COPY_OUT_VENDOR)/etc/permissions/android.hardware.telephony.gsm.xml \
    frameworks/native/data/etc/handheld_core_hardware.xml:$(TARGET_COPY_OUT_VENDOR)/etc/permissions/handheld_core_hardware.xml

# Radio
PRODUCT_PACKAGES += \
    libril_samsung \
    libsecnativefeature \
    libshim_secril \
    rild_samsung

# Ramdisk
PRODUCT_PACKAGES += \
    fstab.qcom \
    init.qcom.rc \
    init.qcom.usb.rc \
    init.target.rc \
    ueventd.qcom.rc

# Sensors
PRODUCT_COPY_FILES += \
    $(LOCAL_PATH)/configs/sensors/_hals.conf:$(TARGET_COPY_OUT_VENDOR)/etc/sensors/_hals.conf

# Shims
PRODUCT_PACKAGES += \
    libshim_binder

# Shipping API level
$(call inherit-product, $(SRC_TARGET_DIR)/product/product_launched_with_k.mk)

# Thermal
PRODUCT_COPY_FILES += \
    $(LOCAL_PATH)/configs/thermal-engine-8974.conf:$(TARGET_COPY_OUT_VENDOR)/etc/thermal-engine-8974.conf

# Vibrator (AIDL wrapper around the libhardware vibrator.default module)
PRODUCT_PACKAGES += \
    android.hardware.vibrator-service.legacy

# Soong namespaces
PRODUCT_SOONG_NAMESPACES += \
    hardware/broadcom/libbt

# Wifi
PRODUCT_PACKAGES += \
    macloader

PRODUCT_COPY_FILES += \
    $(LOCAL_PATH)/configs/wpa_supplicant_overlay.conf:$(TARGET_COPY_OUT_VENDOR)/etc/wifi/wpa_supplicant_overlay.conf \
    $(LOCAL_PATH)/configs/p2p_supplicant_overlay.conf:$(TARGET_COPY_OUT_VENDOR)/etc/wifi/p2p_supplicant_overlay.conf

# Get non-open-source specific aspects
$(call inherit-product, vendor/samsung/hlte-common/hlte-common-vendor.mk)

# Common msm8974
$(call inherit-product, device/samsung/msm8974-common/msm8974.mk)

# Build recovery without BOARD_RECOVERYIMAGE_PARTITION_SIZE (see BoardConfigCommon.mk):
# the OTA zip needs the recovery fstab from it.
PRODUCT_BUILD_RECOVERY_IMAGE := true

# eBPF on the 3.4 kernel: report a supported kernel version to the BPF loaders
# (same value html6405/zhafknight use on smdk4412) and opt in to the legacy
# kernel path in NetBpfLoad.
PRODUCT_VENDOR_PROPERTIES += \
    ro.bpf.kver_override=5.4.300

# Data roaming and the storage manager start off
PRODUCT_PRODUCT_PROPERTIES += \
    ro.com.android.dataroaming=false \
    ro.storage_manager.enabled=false
