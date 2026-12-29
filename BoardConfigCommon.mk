# Copyright (C) 2014-2016 The CyanogenMod Project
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

# inherit from common msm8974
include device/samsung/msm8974-common/BoardConfigCommon.mk

COMMON_PATH := device/samsung/hlte-common

TARGET_SPECIFIC_HEADER_PATH := $(COMMON_PATH)/include
$(call soong_config_set,samsungVars,target_specific_header_path,$(COMMON_PATH)/include)

BUILD_FINGERPRINT := samsung/hltexx/hlte:5.0/LRX21V/N9005XXSGBRI2:user/release-keys

# Audio
AUDIO_FEATURE_LOW_LATENCY_PRIMARY := true
AUDIO_FEATURE_ENABLED_HWDEP_CAL := true
AUDIO_FEATURE_ENABLED_LOW_LATENCY_CAPTURE := true
USE_CUSTOM_AUDIO_POLICY := 1

# Bluetooth
BOARD_BLUETOOTH_BDROID_BUILDCFG_INCLUDE_DIR := $(COMMON_PATH)/bluetooth
# hardware/broadcom/libbt (libbt-vendor)
$(call soong_config_set,brcm_libbt,bdroid_buildcfg_include_dir,$(COMMON_PATH)/bluetooth)
$(call soong_config_set,brcm_libbt,custom_bt_config,:hlte_libbt_vnd_config)

# Bootloader
TARGET_BOOTLOADER_BOARD_NAME := MSM8974

# Filesystem
TARGET_FS_CONFIG_GEN += $(COMMON_PATH)/config.fs

# HIDL
DEVICE_MANIFEST_FILE += $(COMMON_PATH)/manifest.xml

# Kernel
BOARD_KERNEL_BASE := 0x00000000
# No user_debug (user-space fault reports) or msm_rtb.filter (register trace buffer):
# both are debug aids the kernel no longer builds in.
BOARD_KERNEL_CMDLINE := console=null androidboot.hardware=qcom ehci-hcd.park=3
BOARD_KERNEL_IMAGE_NAME := zImage
BOARD_KERNEL_PAGESIZE := 2048
BOARD_KERNEL_SEPARATED_DT := true
BOARD_MKBOOTIMG_ARGS := --ramdisk_offset 0x02000000 --tags_offset 0x01e00000
BOARD_RAMDISK_USE_XZ := true
BOARD_CUSTOM_BOOTIMG := true
BOARD_CUSTOM_BOOTIMG_MK := $(COMMON_PATH)/mkbootimg.mk
# The N9005 bootloader needs QCDT v2 (Lineage 17.1 dt_image.mk always passed -2).
BOARD_DTBTOOL_ARGS := -2
TARGET_KERNEL_SOURCE := kernel/samsung/msm8974
# The same source gives the same file: number and date of the build come from the last commit
TARGET_KERNEL_ADDITIONAL_FLAGS := \
    KBUILD_BUILD_VERSION=1 \
    KBUILD_BUILD_TIMESTAMP="$(shell TZ=UTC git -C $(TARGET_KERNEL_SOURCE) log -1 --format=%cd --date=format-local:'%a %b %d %H:%M:%S UTC %Y')"
TARGET_KERNEL_CLANG_COMPILE := false
TARGET_KERNEL_VERSION := 3.4

# Radio: Samsung libril/rild (libril_samsung, rild_samsung) from msm8974-common
ENABLE_VENDOR_RIL_SERVICE := true

# Legacy BLOB Support
# Shims are added as DT_NEEDED by blob_fixup in extract-files.sh: bionic has
# no LD_SHIM_LIBS, and blobs needing an old target SDK link libshim_sdk22.

# Partitions (non-A/B; Android 15+ defaults AB_OTA_UPDATER to true)
AB_OTA_UPDATER := false
BOARD_BOOTIMAGE_PARTITION_SIZE := 11534336
BOARD_CACHEIMAGE_PARTITION_SIZE := 314572800
# The recovery partition is 13631488 bytes, but Lineage recovery for
# Android 16 is ~15.7 MB. It is still built (the OTA zip needs the recovery
# fstab) but never flashed: this port is installed and updated with TWRP,
# and recovery updates on boot stay off (persist.vendor.recovery_update).
# No size is set, so the build does not check recovery.img against it;
# hlte.mk sets PRODUCT_BUILD_RECOVERY_IMAGE so it is still built.
# Stock layout: /system is 2256 MiB on the 16 GB N9005 and 2304 MiB on 32 GB and larger models.
# The image is built for the smaller one so the zip installs on every model; releasetools.py
# then grows the filesystem to fill bigger partitions (releasetools/resize_system.sh).
BOARD_SYSTEMIMAGE_PARTITION_SIZE := 2365587456
TARGET_RELEASETOOLS_EXTENSIONS := $(COMMON_PATH)
BOARD_USERDATAIMAGE_PARTITION_SIZE := 28334583808
BOARD_CACHEIMAGE_FILE_SYSTEM_TYPE := ext4
BOARD_FLASH_BLOCK_SIZE := 131072
BOARD_ROOT_EXTRA_FOLDERS := efs firmware firmware-modem persist
BOARD_ROOT_EXTRA_SYMLINKS := \
    /data/tombstones:/tombstones
TARGET_USERIMAGES_USE_EXT4 := true
TARGET_USERIMAGES_USE_F2FS := true

# Properties
TARGET_SYSTEM_PROP += $(COMMON_PATH)/system.prop

# Recovery
TARGET_RECOVERY_DENSITY := xhdpi
TARGET_RECOVERY_FSTAB := $(COMMON_PATH)/rootdir/etc/fstab.qcom

# SELinux
include $(COMMON_PATH)/sepolicy/sepolicy.mk

# Sensors
TARGET_NO_SENSOR_PERMISSION_CHECK := true

# Wifi
BOARD_HAVE_SAMSUNG_WIFI := true
BOARD_WLAN_DEVICE := bcmdhd
BOARD_HOSTAPD_DRIVER := NL80211
BOARD_HOSTAPD_PRIVATE_LIB := lib_driver_cmd_$(BOARD_WLAN_DEVICE)
BOARD_WPA_SUPPLICANT_DRIVER := NL80211
BOARD_WPA_SUPPLICANT_PRIVATE_LIB := lib_driver_cmd_$(BOARD_WLAN_DEVICE)
WPA_SUPPLICANT_VERSION := VER_0_8_X
WIFI_BAND := 802_11_ABG
# Wi-Fi with a hotspot beside it, or Wi-Fi with Wi-Fi Direct
WIFI_HAL_INTERFACE_COMBINATIONS := {{{STA}, 1}, {{AP}, 1}}, {{{STA}, 1}, {{P2P}, 1}}
WIFI_DRIVER_MODULE_ARG      := "firmware_path=/vendor/etc/wifi/bcmdhd_sta.bin nvram_path=/vendor/etc/wifi/nvram_net.txt"
WIFI_DRIVER_MODULE_AP_ARG   := "firmware_path=/vendor/etc/wifi/bcmdhd_apsta.bin nvram_path=/vendor/etc/wifi/nvram_net.txt"
WIFI_DRIVER_FW_PATH_PARAM   := "/sys/module/dhd/parameters/firmware_path"
WIFI_DRIVER_FW_PATH_STA     := "/vendor/etc/wifi/bcmdhd_sta.bin"
WIFI_DRIVER_FW_PATH_AP      := "/vendor/etc/wifi/bcmdhd_apsta.bin"
WIFI_DRIVER_NVRAM_PATH_PARAM:= "/sys/module/dhd/parameters/nvram_path"
WIFI_DRIVER_NVRAM_PATH      := "/vendor/etc/wifi/nvram_net.txt"
WIFI_HIDL_UNIFIED_SUPPLICANT_SERVICE_RC_ENTRY := true

# Inherit from the proprietary version
include vendor/samsung/hlte-common/BoardConfigVendor.mk

# /metadata mount point (a tmpfs is mounted there, see init.target.rc)
BOARD_USES_METADATA_PARTITION := true

# Linker SDK overrides (space-separated path=sdk; matched against a library's
# realpath or the executable path):
# - libsensirion_h_2.so (temperature/humidity sensor, needed by the Samsung
#   sensors HAL blob) has text relocations. Treat only this library as a
#   pre-M (SDK 22) load so the linker accepts it; without it no sensor works.
# - rild runs the Lollipop libsec-ril blob, which needs pre-P libc behaviour
#   (e.g. sem_wait retrying on EINTR); Lineage 18.1 used rild=27 as well.
$(call soong_config_set,bionic_legacy,sdk_version_overrides,/system/vendor/lib/libsensirion_h_2.so=22 /system/vendor/bin/hw/rild=27)

# Power HAL: double tap to wake toggles LOLZ's doubletap2wake
$(call soong_config_set,qtipower,tap_to_wake_node,/sys/android_touch/doubletap2wake)

# Charging control: the kernel holds the battery between two percentages. The phone runs from the
# cable then, but the percentage comes from the voltage and sinks a little after stopping. Without
# "bypass", Android leaves a distance between both, see config_chargingControlBatteryRechargeMargin.
HLTE_BATTERY := /sys/class/power_supply/battery
$(call soong_config_set,lineage_health,charging_control_charging_path,$(HLTE_BATTERY)/charging_enabled)
$(call soong_config_set,lineage_health,charging_control_limit_start_path,$(HLTE_BATTERY)/charge_control_start_threshold)
$(call soong_config_set,lineage_health,charging_control_limit_stop_path,$(HLTE_BATTERY)/charge_control_end_threshold)
$(call soong_config_set_bool,lineage_health,charging_control_supports_limit,true)
$(call soong_config_set_bool,lineage_health,charging_control_supports_bypass,false)
$(call soong_config_set,lineage_health,fast_charge_node,/sys/kernel/fast_charge/force_fast_charge)
$(call soong_config_set,lineage_health,fast_charge_value_none,0)
$(call soong_config_set,lineage_health,fast_charge_value_fast_charge,1)
