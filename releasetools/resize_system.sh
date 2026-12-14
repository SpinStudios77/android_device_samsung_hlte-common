#!/sbin/sh
#
# SPDX-FileCopyrightText: The LineageOS Project
# SPDX-License-Identifier: Apache-2.0
#
# resize_system.sh - run by the ROM zip (in TWRP) after the system image is written: the image is
# built for the 16 GB Note 3's /system partition (2256 MiB), so on 32 GB and larger models this
# checks the ext4 filesystem and grows it to fill the bigger partition (2304 MiB). On 16 GB models
# the filesystem already fills the partition and resize2fs changes nothing.
#
# Never aborts the install: if a tool is missing or /system can't be unmounted, it leaves /system
# as written (still bootable, just without the extra space).
#
# @param none
# @return always 0; prints what it did to the recovery log

DEV=/dev/block/platform/msm_sdcc.1/by-name/system

# find_tool - locate a recovery binary.
# @param $1 tool name (e2fsck or resize2fs)
# @return prints the path, or nothing if not found
find_tool() {
    for p in "/sbin/$1" "/system/bin/$1" "/tmp/install/bin/$1"; do
        if [ -x "$p" ]; then
            echo "$p"
            return
        fi
    done
    command -v "$1" 2>/dev/null
}

# is_mounted - tell whether the system block device is mounted anywhere.
# @param none
# @return 0 if mounted, 1 otherwise
is_mounted() {
    real=$(readlink -f "$DEV")
    grep -q -E "^($DEV|$real) " /proc/mounts
}

E2FSCK=$(find_tool e2fsck)
RESIZE2FS=$(find_tool resize2fs)
if [ -z "$E2FSCK" ] || [ -z "$RESIZE2FS" ]; then
    echo "resize_system: e2fsck or resize2fs not found, /system left as written"
    exit 0
fi

for m in /system_root /system /mnt/system; do
    umount "$m" 2>/dev/null
done
if is_mounted; then
    echo "resize_system: /system is still mounted, not resizing"
    exit 0
fi

echo "resize_system: checking and growing /system with $E2FSCK and $RESIZE2FS"
"$E2FSCK" -fy "$DEV"
"$RESIZE2FS" "$DEV"
"$E2FSCK" -fy "$DEV"
exit 0
