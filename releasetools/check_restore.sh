#!/sbin/sh
#
# SPDX-FileCopyrightText: The LineageOS Project
# SPDX-License-Identifier: Apache-2.0
#
# check_restore.sh - run by the ROM zip (in TWRP) after the Google apps and other add-ons have been
# put back on /system: looks for empty files where they belong. They are what is left when the
# partition was full, and with an empty permission list Android doesn't start.
#
# @param none
# @return 1 if something is incomplete, 0 if all is well or it can't be checked; prints the names

DEV=/dev/block/platform/msm_sdcc.1/by-name/system
MNT=/tmp/check_system

mkdir -p "$MNT"
mount -t ext4 -o ro "$DEV" "$MNT" || exit 0
S="$MNT/system"
[ -d "$S" ] || S="$MNT"
EMPTY=$(find "$S/addon.d" "$S/app" "$S/priv-app" "$S/framework" "$S/etc/permissions" "$S/etc/sysconfig" \
    "$S/etc/default-permissions" "$S/product/app" "$S/product/priv-app" "$S/product/etc/permissions" \
    "$S/product/etc/sysconfig" -type f -size 0 2>/dev/null)
df -k "$MNT"
umount "$MNT"
[ -z "$EMPTY" ] && exit 0
echo "check_restore: empty files, /system was full:"
echo "$EMPTY"
exit 1
