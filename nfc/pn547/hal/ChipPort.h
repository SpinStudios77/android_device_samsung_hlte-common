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
#pragma once

#include <stdint.h>

#include <string>

namespace pn547 {

/**
 * @brief The way to the chip: what the rest of the program needs from the kernel's driver.
 *
 * It is an interface, so the tests can put a simulated chip in the place of the real one.
 */
class ChipPort {
  public:
    /** What the driver can do with the chip's power line (numbers of the kernel's driver). */
    enum class Power : unsigned long {
        kOff = 0,        /**< switches the chip off */
        kOn = 1,         /**< switches the chip on, its own program runs */
        kCancelRead = 3, /**< wakes up a read() that waits for the chip */
    };

    virtual ~ChipPort() = default;

    /**
     * @brief Opens the way to the chip.
     * @return true if it worked
     */
    virtual bool open() = 0;

    /** @brief Closes the way to the chip. */
    virtual void close() = 0;

    /**
     * @brief Reads bytes from the chip and waits until it has some.
     * @param data where the bytes go
     * @param size how many bytes to read at most
     * @return number of bytes, or a negative number after an error or kCancelRead
     */
    virtual int read(uint8_t* data, int size) = 0;

    /**
     * @brief Sends bytes to the chip.
     * @param data the bytes
     * @param size how many
     * @return number of bytes sent, or a negative number after an error (also while it wakes up)
     */
    virtual int write(const uint8_t* data, int size) = 0;

    /**
     * @brief Uses the chip's power line.
     * @param power what to do
     * @return true if the driver accepted it
     */
    virtual bool setPower(Power power) = 0;
};

/** @brief The real way to the chip: Samsung's kernel driver (drivers/misc/pn547.c). */
class DriverPort : public ChipPort {
  public:
    /**
     * @brief Remembers which device file to use.
     * @param path device file, for example /dev/pn547
     */
    explicit DriverPort(std::string path) : path_(std::move(path)) {}

    /** @brief Closes the device file if it is still open. */
    ~DriverPort() override { close(); }

    bool open() override;
    void close() override;
    int read(uint8_t* data, int size) override;
    int write(const uint8_t* data, int size) override;
    bool setPower(Power power) override;

  private:
    std::string path_;
    int fd_ = -1;
};

}  // namespace pn547