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

#include <hardware/nfc.h>

#include <chrono>
#include <condition_variable>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>

#include "ChipConfig.h"
#include "ChipPort.h"
#include "NciFilter.h"

namespace pn547 {

/**
 * @brief The driver program for NXP's PN547 NFC chip (Note 3 models N900T, N900W8, N900R4, N900V).
 *
 * Android's NFC part calls open(), write() and so on. A thread of its own reads what the chip
 * sends, another one passes everything on to Android in the right order. The program never writes
 * the chip's own firmware; the one from Samsung's ROM stays on it.
 */
class Pn547Hal {
  public:
    /** Makes the way to the chip out of the device file's name. */
    using PortMaker = std::function<std::unique_ptr<ChipPort>(const std::string&)>;

    /**
     * @brief Prepares the program, it doesn't touch the chip yet.
     * @param config_path NXP's settings file
     * @param state_path file that remembers which radio settings the chip already has
     * @param make_port makes the way to the chip (the tests pass a simulated one)
     */
    Pn547Hal(std::string config_path, std::string state_path, PortMaker make_port);

    /** @brief Switches the chip off and ends the threads. */
    ~Pn547Hal();

    /**
     * @brief Switches the chip on and checks that it answers.
     * @param events gets the results (HAL_NFC_OPEN_CPLT_EVT and so on)
     * @param data gets the chip's messages
     * @return always 0, the result comes as an event
     */
    int open(nfc_stack_callback_t* events, nfc_stack_data_callback_t* data);

    /**
     * @brief Sends a message of Android to the chip.
     * @param size length of the message
     * @param data the message
     * @return length of the message, 0 if it could not be sent
     */
    int write(uint16_t size, const uint8_t* data);

    /**
     * @brief Gives the chip NXP's settings, right after Android has started it.
     * @return always 0, HAL_NFC_POST_INIT_CPLT_EVT comes when it is done
     */
    int coreInitialized();

    /**
     * @brief Switches the chip off.
     * @return always 0, HAL_NFC_CLOSE_CPLT_EVT comes when it is done
     */
    int close();

    /**
     * @brief Switches the chip off and on again.
     * @return always 0, HAL_NFC_OPEN_CPLT_EVT comes when it is done
     */
    int powerCycle();

  private:
    using Clock = std::chrono::steady_clock;

    /**
     * @brief Sends a message of our own and waits for the answer, which Android doesn't get.
     * @param command the message
     * @param timeout how long to wait
     * @return the answer, nothing if there was none in time
     */
    std::optional<Packet> ask(const Packet& command, std::chrono::milliseconds timeout);

    /**
     * @brief Sends a message, again and again for a moment if the chip still sleeps.
     * @param packet the message
     * @return true if it was sent
     */
    bool send(const Packet& packet);

    /**
     * @brief Keeps the confirmation of the next message away from Android, which doesn't know
     * about that message. Has to be called before the message is sent.
     */
    void hideOneCredit();

    /**
     * @brief Switches the chip off and on and starts its NCI program, up to four times.
     * @return true if the chip answered
     */
    bool startChip();

    /**
     * @brief Gives the chip one setting and notes in the log how it went. If the chip doesn't
     * answer at all, it is started again, so that one bad setting can't stop NFC.
     * @param name name of the setting for the log
     * @param command the message
     * @return true if the chip gave an answer (even if it refused the setting)
     */
    bool configure(const char* name, const Packet& command);

    /**
     * @brief Gives the chip a setting out of the settings file, if it is there.
     * @param name name of the setting
     * @return false if the chip gave no answer
     */
    bool configureFromFile(const char* name);

    /** @brief Tells the chip which clock the phone has for it, if it doesn't know yet. */
    void configureClock();

    /**
     * @brief Calculates a number that changes with every change of the radio settings.
     * @return the number as text
     */
    std::string radioSettingsMark() const;

    /** @brief Work of the reading thread: takes messages from the chip until close(). */
    void readLoop();

    /**
     * @brief Reads one complete message.
     * @param packet where it goes
     * @return false after an error or at the end
     */
    bool readPacket(Packet& packet);

    /**
     * @brief Decides who gets a message of the chip: ask() or Android.
     * @param packet the message
     */
    void dispatch(Packet packet);

    /** @brief Work of the thread that calls Android: one call after the other. */
    void callLoop();

    /**
     * @brief Tells Android that something is done.
     * @param event what
     * @param status HAL_NFC_STATUS_OK or HAL_NFC_STATUS_FAILED
     */
    void postEvent(nfc_event_t event, nfc_status_t status);

    /**
     * @brief Passes a message of the chip on to Android.
     * @param packet the message
     */
    void postData(Packet packet);

    /** @brief Ends the reading thread, switches the chip off and closes the way to it. */
    void stop();

    const std::string config_path_;
    const std::string state_path_;
    const PortMaker make_port_;

    std::mutex api_mutex_; /**< only one call of Android at a time */
    ChipConfig config_;
    std::unique_ptr<ChipPort> port_;

    std::mutex filter_mutex_; /**< protects filter_ */
    NciFilter filter_;

    /* The reading thread */
    std::thread reader_;
    std::mutex state_mutex_; /**< protects the values below */
    std::condition_variable state_changed_;
    bool running_ = false;            /**< the chip is in use */
    bool reader_done_ = true;         /**< the reading thread has ended */
    bool started_ = false;            /**< Android gets the chip's messages */
    std::optional<Packet> waiting_;   /**< the message whose answer ask() waits for */
    std::optional<Packet> answer_;    /**< that answer */

    /* The thread that calls Android */
    std::thread caller_;
    std::mutex call_mutex_; /**< protects the values below */
    std::condition_variable call_added_;
    std::deque<std::function<void()>> calls_;
    bool caller_ends_ = false;
    nfc_stack_callback_t* events_ = nullptr;
    nfc_stack_data_callback_t* data_ = nullptr;
};

}  // namespace pn547