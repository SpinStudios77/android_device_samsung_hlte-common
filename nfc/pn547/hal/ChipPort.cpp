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

#include "ChipPort.h"

#include <errno.h>
#include <fcntl.h>
#include <linux/ioctl.h>
#include <log/log.h>
#include <string.h>
#include <sys/ioctl.h>
#include <unistd.h>

namespace pn547 {

/* The driver's only command, see PN547_SET_PWR in the kernel's linux/pn547.h. */
#define PN547_SET_PWR _IOW(0xE9, 0x01, unsigned int)

bool DriverPort::open() {
    fd_ = TEMP_FAILURE_RETRY(::open(path_.c_str(), O_RDWR | O_CLOEXEC));
    if (fd_ < 0) ALOGE("cannot open %s: %s", path_.c_str(), strerror(errno));
    return fd_ >= 0;
}

void DriverPort::close() {
    if (fd_ >= 0) ::close(fd_);
    fd_ = -1;
}

int DriverPort::read(uint8_t* data, int size) {
    return TEMP_FAILURE_RETRY(::read(fd_, data, size));
}

int DriverPort::write(const uint8_t* data, int size) {
    return TEMP_FAILURE_RETRY(::write(fd_, data, size));
}

bool DriverPort::setPower(Power power) {
    if (::ioctl(fd_, PN547_SET_PWR, static_cast<unsigned long>(power)) == 0) return true;
    ALOGE("power command %lu failed: %s", static_cast<unsigned long>(power), strerror(errno));
    return false;
}

}  // namespace pn547