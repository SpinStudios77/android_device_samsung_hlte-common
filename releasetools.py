#
# SPDX-FileCopyrightText: The LineageOS Project
# SPDX-License-Identifier: Apache-2.0
#
"""Custom OTA commands for hlte devices (non-A/B, block-based full OTAs)."""

GROW = 'run_program("/tmp/install/bin/resize_system.sh");'
CHECK = """if run_program("/tmp/install/bin/check_restore.sh") != "0" then
ui_print(" ");
ui_print("WARNING: /system is full, your Google apps (or");
ui_print("another add-on) did not come back completely.");
ui_print("Don't restart yet, the phone would not start.");
ui_print("Install a smaller Google package now.");
ui_print(" ");
endif;"""


def FullOTA_InstallBegin(info):
    """Grows /system to fill its partition right after the system image is written.

    The system image is built for the 16 GB Note 3's smaller /system partition, so it installs on
    every model; resize_system.sh (shipped in the zip's install/bin) then expands the filesystem
    on 32 GB+ models. That has to happen before the backuptool puts the Google apps back, which can
    need the additional 48 MB. The OTA generator has no hook there, so this adds the command in
    front of the one that restores.

    Args:
        info: the OTA generator's info object (info.script is the edify script being built).

    Returns:
        None.
    """
    run_backup = info.script.RunBackup

    def GrowAndRunBackup(command, *args, **kwargs):
        """Adds the backuptool command, and the one that grows /system before a restore.

        Args:
            command: "backup" or "restore".
            *args: passed on.
            **kwargs: passed on.

        Returns:
            None.
        """
        if command == "restore":
            info.script.AppendExtra(GROW)
            info.system_has_grown = True
        run_backup(command, *args, **kwargs)

    info.system_has_grown = False
    info.script.RunBackup = GrowAndRunBackup


def FullOTA_PostValidate(info):
    """Checks after the restore whether everything had enough space, and warns if not.

    Without backuptool in the zip nothing is restored, then this only grows /system.

    Args:
        info: the OTA generator's info object (info.script is the edify script being built).

    Returns:
        None.
    """
    info.script.AppendExtra(CHECK if info.system_has_grown else GROW)
