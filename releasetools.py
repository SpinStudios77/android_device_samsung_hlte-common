#
# SPDX-FileCopyrightText: The LineageOS Project
# SPDX-License-Identifier: Apache-2.0
#
"""Custom OTA commands for hlte devices (non-A/B, block-based full OTAs)."""


def FullOTA_PostValidate(info):
    """Grows /system to fill its partition after the system image is written.

    The system image is built for the 16 GB Note 3's smaller /system partition, so it installs on
    every model; resize_system.sh (shipped in the zip's install/bin) then expands the filesystem
    on 32 GB+ models. It runs after the backuptool restore, which is the only hook after the image
    is written; on 16 GB models resizing is a no-op anyway.

    Args:
        info: the OTA generator's info object (info.script is the edify script being built).

    Returns:
        None.
    """
    info.script.AppendExtra('run_program("/tmp/install/bin/resize_system.sh");')
