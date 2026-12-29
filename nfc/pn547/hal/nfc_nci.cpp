/*
 * Copyright (C) 2026 The LineageOS Project
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *      http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#define LOG_TAG "pn547-hal"

#include <errno.h>
#include <hardware/hardware.h>
#include <hardware/nfc.h>
#include <log/log.h>
#include <string.h>

#include "Pn547Hal.h"

using pn547::ChipPort;
using pn547::DriverPort;
using pn547::Pn547Hal;

/**
 * @brief Gives the driver program, there is only one because there is only one chip.
 * @return the program
 */
static Pn547Hal& hal() {
    static Pn547Hal* instance = new Pn547Hal(
            "/vendor/etc/libnfc-nxp.conf", "/data/nfc/pn547-radio-settings",
            [](const std::string& path) -> std::unique_ptr<ChipPort> {
                return std::make_unique<DriverPort>(path);
            });
    return *instance;
}

/**
 * @brief Frees what nfc_open() has made.
 * @param device the device
 * @return always 0
 */
static int nfc_close(hw_device_t* device) {
    delete reinterpret_cast<nfc_nci_device_t*>(device);
    return 0;
}

/**
 * @brief Gives android.hardware.nfc@1.0-impl its functions.
 * @param module this module
 * @param name must be NFC_NCI_CONTROLLER
 * @param device where the functions go
 * @return 0, or -EINVAL for another name
 */
static int nfc_open(const hw_module_t* module, const char* name, hw_device_t** device) {
    if (strcmp(name, NFC_NCI_CONTROLLER) != 0) return -EINVAL;

    auto* nci = new nfc_nci_device_t{};
    nci->common.tag = HARDWARE_DEVICE_TAG;
    nci->common.version = 0x00010000;
    nci->common.module = const_cast<hw_module_t*>(module);
    nci->common.close = nfc_close;
    nci->open = [](const nfc_nci_device*, nfc_stack_callback_t* events,
                   nfc_stack_data_callback_t* data) { return hal().open(events, data); };
    nci->write = [](const nfc_nci_device*, uint16_t size, const uint8_t* data) {
        return hal().write(size, data);
    };
    nci->core_initialized = [](const nfc_nci_device*, uint8_t*) { return hal().coreInitialized(); };
    /* Not 0 means: nothing to do, the search for cards can start at once */
    nci->pre_discover = [](const nfc_nci_device*) { return 1; };
    nci->close = [](const nfc_nci_device*) { return hal().close(); };
    nci->control_granted = [](const nfc_nci_device*) { return 0; };
    nci->power_cycle = [](const nfc_nci_device*) { return hal().powerCycle(); };
    *device = &nci->common;
    return 0;
}

static hw_module_methods_t nfc_module_methods = {
        .open = nfc_open,
};

extern "C" __attribute__((visibility("default"))) nfc_nci_module_t HAL_MODULE_INFO_SYM = {
        .common = {
                .tag = HARDWARE_MODULE_TAG,
                .module_api_version = 0x0100,
                .hal_api_version = 0x00,
                .id = NFC_NCI_HARDWARE_MODULE_ID,
                .name = "NXP PN547 NFC HAL",
                .author = "The LineageOS Project",
                .methods = &nfc_module_methods,
        },
};