#!/bin/bash
#
# Copyright (C) 2014 The CyanogenMod Project
# Copyright (C) 2017-2021 The LineageOS Project
#
# SPDX-License-Identifier: Apache-2.0
#

set -e

if [ -z "${DEVICE_COMMON}" ]; then
    echo ""
    echo "error: This is a script in a common tree. Please execute" $(basename $0) "from a device tree."
    echo ""
    exit 1
fi

# Load extract_utils and do some sanity checks
MY_DIR="${BASH_SOURCE%/*}"
if [[ ! -d "${MY_DIR}" ]]; then MY_DIR="${PWD}"; fi

ANDROID_ROOT="${MY_DIR}/../../.."

HELPER="${ANDROID_ROOT}/tools/extract-utils/extract_utils.sh"
if [ ! -f "${HELPER}" ]; then
    echo "Unable to find helper script at ${HELPER}"
    exit 1
fi
source "${HELPER}"

function blob_fixup() {
    case "${1}" in
        vendor/bin/thermal-engine)
            sed -i 's|/system/etc|/vendor/etc|g' "${2}"
            ;;
        vendor/lib/libril-qcril-hook-oem.so)
            "${PATCHELF}" --replace-needed libril.so libril_samsung.so "${2}"
            ;;
        # bionic no longer has LD_SHIM_LIBS: link the shims in directly
        vendor/lib/hw/camera.vendor.msm8974.so)
            "${PATCHELF_0_17_2}" --add-needed libshim_camera.so "${2}"
            # target SDK 22: libmmjpeg.so (dlopened for JPEG encoding) has text relocations
            "${PATCHELF_0_17_2}" --add-needed libshim_sdk22.so "${2}"
            # only CameraParameters is used from it; libshim_camera provides that, and
            # the system library cannot be loaded from the sphal namespace
            "${PATCHELF_0_17_2}" --remove-needed libcamera_client.so "${2}"
            # isCACEnabled() returns 0: the camera program can't correct colour fringes as fast as a series of
            # pictures comes by day, loses two of them and hangs at the next start of the preview
            printf '\x00' | dd of="${2}" bs=1 seek=$((0x1d60c)) conv=notrunc status=none
            ;;
        vendor/lib/libperipheral_client.so)
            "${PATCHELF_0_17_2}" --add-needed libshim_binder.so "${2}"
            ;;
        # target SDK 22: libmmcamera_faceproc.so has text relocations
        vendor/bin/mm-qcamera-daemon)
            "${PATCHELF_0_17_2}" --add-needed libshim_sdk22.so "${2}"
            ;;
        vendor/lib/libsec-ril.so)
            "${PATCHELF_0_17_2}" --add-needed libshim_secril.so "${2}"
            ;;
        vendor/lib/libmmcamera2_sensor_modules.so)
            sed -i 's|system/etc|vendor/etc|g;
                    s|/system/lib|/vendor/lib|g' "${2}"
            ;;
        # libandroid.so is not loadable from vendor and no symbol from it is used;
        # the stale NEEDED entry made mm-qcamera-daemon fail to link (exit 1 loop).
        vendor/lib/libarcsoft_nighthawk.so)
            "${PATCHELF_0_17_2}" --remove-needed libandroid.so "${2}"
            ;;
        # libvdis does use libandroid.so (ALooper and ASensor calls for the gyro-based
        # video stabilisation), and the camera HAL failed to load from the sphal namespace
        # because of it; AOSP's vendor libsensorndkbridge implements those NDK calls.
        vendor/lib/libvdis.so)
            "${PATCHELF_0_17_2}" --replace-needed libandroid.so libsensorndkbridge.so "${2}"
            ;;
    esac
}

setup_vendor "${DEVICE_COMMON}" "${VENDOR}" "${ANDROID_ROOT}" true

extract "${MY_DIR}/common-proprietary-files.txt" "${SRC}"

export BOARD_COMMON=msm8974-common

"./../../${VENDOR}/${BOARD_COMMON}/extract-files.sh" "$@"
