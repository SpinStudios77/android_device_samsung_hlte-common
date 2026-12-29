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

#include "Pn547Hal.h"

#include <log/log.h>
#include <stdio.h>
#include <string.h>

#include <fstream>

namespace pn547 {

using namespace std::chrono_literals;

namespace {

/** How long the chip may take for an answer. NXP's program waits a second, too. */
constexpr auto kAnswerTime = 1000ms;
/** How often a message is sent again while the chip wakes up (10 ms apart). */
constexpr int kSendTries = 6;
/** The first two bytes of a header without the "more follows" bit */
constexpr uint8_t kKindMask = 0xE0;
constexpr uint8_t kGroupMask = 0x0F;
constexpr uint8_t kResponse = 0x40;

const Packet kReset = {0x20, 0x00, 0x01, 0x00}; /**< start NCI, keep the settings */
const Packet kInit = {0x20, 0x01, 0x00};
/** "The chip has started again by itself", Android then starts NFC again */
const Packet kChipLost = {0x60, 0x00, 0x06, 0xA0, 0x00, 0xC7, 0xD4, 0x00, 0x00};

/** Radio settings, the chip keeps them without power. They are only sent after a change. */
constexpr const char* kRadioSettings[] = {
        "NXP_RF_CONF_BLK_1", "NXP_RF_CONF_BLK_2", "NXP_RF_CONF_BLK_3", "NXP_RF_CONF_BLK_4",
        "NXP_RF_CONF_BLK_5", "NXP_RF_CONF_BLK_6", "NXP_CORE_CONF_EXTN", "NXP_CORE_MFCKEY_SETTING",
        "NXP_CORE_RF_FIELD",
};

/**
 * @brief Writes a message as text for the log.
 * @param packet the message
 * @return its bytes in hex, 40 at most
 */
std::string toText(const Packet& packet) {
    std::string text;
    char byte[4];
    for (size_t i = 0; i < packet.size() && i < 40; i++) {
        snprintf(byte, sizeof(byte), "%02X ", packet[i]);
        text += byte;
    }
    return text;
}

}  // namespace

Pn547Hal::Pn547Hal(std::string config_path, std::string state_path, PortMaker make_port)
    : config_path_(std::move(config_path)),
      state_path_(std::move(state_path)),
      make_port_(std::move(make_port)) {
    /* Not in the list above: the thread needs all the other members */
    caller_ = std::thread(&Pn547Hal::callLoop, this);
}

Pn547Hal::~Pn547Hal() {
    {
        std::lock_guard<std::mutex> api(api_mutex_);
        stop();
    }
    {
        std::lock_guard<std::mutex> lock(call_mutex_);
        caller_ends_ = true;
    }
    call_added_.notify_all();
    caller_.join();
}

int Pn547Hal::open(nfc_stack_callback_t* events, nfc_stack_data_callback_t* data) {
    std::lock_guard<std::mutex> api(api_mutex_);
    stop(); /* does nothing unless Android's NFC part has crashed and starts again */
    {
        std::lock_guard<std::mutex> lock(call_mutex_);
        calls_.clear();
        events_ = events;
        data_ = data;
    }

    if (!config_.load(config_path_)) ALOGE("cannot read %s", config_path_.c_str());
    port_ = make_port_(config_.text("NXP_NFC_DEV_NODE", "/dev/pn547"));
    if (!port_->open()) {
        port_.reset();
        postEvent(HAL_NFC_OPEN_CPLT_EVT, HAL_NFC_STATUS_FAILED);
        return 0;
    }
    {
        std::lock_guard<std::mutex> lock(filter_mutex_);
        filter_.reset(config_.number("MIFARE_READER_ENABLE", 1) == 1);
    }
    {
        std::lock_guard<std::mutex> lock(state_mutex_);
        running_ = true;
        reader_done_ = false;
        started_ = false;
        waiting_.reset();
    }
    reader_ = std::thread(&Pn547Hal::readLoop, this);

    if (!startChip()) {
        ALOGE("the chip doesn't answer");
        stop();
        postEvent(HAL_NFC_OPEN_CPLT_EVT, HAL_NFC_STATUS_FAILED);
        return 0;
    }
    {
        std::lock_guard<std::mutex> lock(state_mutex_);
        started_ = true;
    }
    postEvent(HAL_NFC_OPEN_CPLT_EVT, HAL_NFC_STATUS_OK);
    return 0;
}

bool Pn547Hal::startChip() {
    for (int i = 0; i < 4; i++) {
        port_->setPower(ChipPort::Power::kOff);
        port_->setPower(ChipPort::Power::kOn);
        auto reset = ask(kReset, kAnswerTime);
        if (!reset || reset->size() < 4 || (*reset)[3] != 0) continue;
        auto init = ask(kInit, kAnswerTime);
        if (!init || init->size() < 7 || (*init)[3] != 0) continue;
        /* The last bytes: kind of chip, main and minor version of its firmware */
        const size_t size = init->size();
        ALOGI("chip started, version %02X.%02X.%02X: %s", (*init)[size - 3], (*init)[size - 2],
              (*init)[size - 1], toText(*init).c_str());
        return true;
    }
    return false;
}

int Pn547Hal::coreInitialized() {
    std::lock_guard<std::mutex> api(api_mutex_);
    if (port_) {
        configureFromFile("NXP_ACT_PROP_EXTN");
        configureClock();
        configureFromFile("NXP_NFC_PROFILE_EXTN");

        const std::string mark = radioSettingsMark();
        std::string old_mark;
        std::ifstream(state_path_) >> old_mark;
        if (mark != old_mark) {
            bool answered = true;
            for (const char* name : kRadioSettings) answered &= configureFromFile(name);
            if (answered && !(std::ofstream(state_path_) << mark << std::flush)) {
                ALOGE("cannot write %s", state_path_.c_str());
            }
        }

        configureFromFile("NXP_CORE_STANDBY");
        configureFromFile("NXP_CORE_CONF");
        const uint8_t full_power = config_.number("NXP_SWP_FULL_PWR_ON", 0) == 1;
        configure("NXP_SWP_FULL_PWR_ON", {0x20, 0x02, 0x05, 0x01, 0xA0, 0xF1, 0x01, full_power});
    }
    postEvent(HAL_NFC_POST_INIT_CPLT_EVT, port_ ? HAL_NFC_STATUS_OK : HAL_NFC_STATUS_FAILED);
    return 0;
}

bool Pn547Hal::configureFromFile(const char* name) {
    auto command = config_.bytes(name);
    if (!command || command->size() < 3) return true;
    if (command->size() != static_cast<size_t>((*command)[2]) + 3) {
        ALOGE("%s has a wrong length, not sent", name);
        return true;
    }
    return configure(name, *command);
}

bool Pn547Hal::configure(const char* name, const Packet& command) {
    auto answer = ask(command, kAnswerTime);
    if (!answer) {
        ALOGE("%s: no answer, starting the chip again", name);
        startChip();
        return false;
    }
    const bool accepted = answer->size() > 3 && (*answer)[3] == 0;
    if (accepted) {
        ALOGI("%s: ok", name);
    } else {
        ALOGW("%s: refused: %s", name, toText(*answer).c_str());
    }
    return true;
}

void Pn547Hal::configureClock() {
    /* Clock source 2 is the phone's clock, the frequency is one of 13, 19.2, 24, 26, 38.4, 52 */
    const unsigned long source = config_.number("NXP_SYS_CLK_SRC_SEL", 2);
    const unsigned long frequency = config_.number("NXP_SYS_CLK_FREQ_SEL", 2);
    const uint8_t wait = config_.number("NXP_SYS_CLOCK_TO_CFG", 1);
    uint8_t clock = 0x08; /* a crystal of its own */
    if (source == 2) clock = 0x10 | (frequency >= 1 && frequency <= 6 ? frequency - 1 : 1);

    auto now = ask({0x20, 0x03, 0x05, 0x02, 0xA0, 0x03, 0xA0, 0x04}, kAnswerTime);
    const Packet wanted = {0x40, 0x03, 0x0A, 0x00, 0x02, 0xA0, 0x03,
                           0x01, clock, 0xA0, 0x04, 0x01, wait};
    if (now && *now == wanted) return;
    ALOGI("clock now: %s", now ? toText(*now).c_str() : "unknown");
    configure("clock", {0x20, 0x02, 0x09, 0x02, 0xA0, 0x03, 0x01, clock, 0xA0, 0x04, 0x01, wait});
}

std::string Pn547Hal::radioSettingsMark() const {
    uint64_t mark = 14695981039346656037ULL; /* FNV-1a */
    for (const char* name : kRadioSettings) {
        for (uint8_t byte : config_.bytes(name).value_or(Packet())) {
            mark = (mark ^ byte) * 1099511628211ULL;
        }
    }
    return std::to_string(mark);
}

int Pn547Hal::write(uint16_t size, const uint8_t* data) {
    std::lock_guard<std::mutex> api(api_mutex_);
    if (!port_ || size < 3) return 0;

    NciFilter::Command command;
    {
        std::lock_guard<std::mutex> lock(filter_mutex_);
        command = filter_.prepareCommand(Packet(data, data + size));
    }

    switch (command.action) {
        case NciFilter::Action::kAnswer:
            postData(command.answer);
            return size;

        case NciFilter::Action::kSend:
            if (send(command.first)) return size;
            break;

        case NciFilter::Action::kSendThenEnd:
            if (!send(command.first)) break;
            std::this_thread::sleep_for(10ms);
            hideOneCredit();
            if (send({0x00, 0x00, 0x00})) return size;
            break;

        case NciFilter::Action::kWriteBlock:
        case NciFilter::Action::kChangeValue: {
            auto answer = ask(command.first, kAnswerTime);
            if (answer && NciFilter::isMifareAck(*answer)) {
                hideOneCredit();
                if (command.action == NciFilter::Action::kWriteBlock) {
                    if (send(command.second)) return size;
                    break;
                }
                /* The card stays silent if all is well, the chip then reports a timeout */
                ask(command.second, kAnswerTime);
            }
            if (!answer) return size; /* Android has its own time limit */
            {
                std::lock_guard<std::mutex> lock(filter_mutex_);
                filter_.processAnswer(*answer);
            }
            postData(*answer);
            return size;
        }
    }

    ALOGE("the chip takes no messages any more, starting it again");
    port_->setPower(ChipPort::Power::kOff);
    port_->setPower(ChipPort::Power::kOn);
    postData(kChipLost);
    return 0;
}

void Pn547Hal::hideOneCredit() {
    std::lock_guard<std::mutex> lock(filter_mutex_);
    filter_.hideCredits(1);
}

bool Pn547Hal::send(const Packet& packet) {
    for (int i = 0; i < kSendTries; i++) {
        if (i > 0) std::this_thread::sleep_for(10ms);
        if (port_->write(packet.data(), packet.size()) == static_cast<int>(packet.size())) {
            return true;
        }
    }
    return false;
}

std::optional<Packet> Pn547Hal::ask(const Packet& command, std::chrono::milliseconds timeout) {
    {
        std::lock_guard<std::mutex> lock(state_mutex_);
        waiting_ = command;
        answer_.reset();
    }
    const bool sent = send(command);
    std::unique_lock<std::mutex> lock(state_mutex_);
    if (sent) state_changed_.wait_for(lock, timeout, [this] { return answer_.has_value(); });
    waiting_.reset();
    return std::move(answer_);
}

void Pn547Hal::dispatch(Packet packet) {
    {
        std::lock_guard<std::mutex> lock(state_mutex_);
        if (waiting_ && !answer_) {
            const Packet& asked = *waiting_;
            const bool to_card = (asked[0] & kKindMask) == 0;
            /* 60 08: the chip reports that the card didn't answer */
            const bool matches =
                    to_card ? packet[0] == asked[0] || (packet[0] == 0x60 && packet[1] == 0x08)
                            : (packet[0] & kKindMask) == kResponse &&
                                      (packet[0] & kGroupMask) == (asked[0] & kGroupMask) &&
                                      packet[1] == asked[1];
            if (matches) {
                answer_ = std::move(packet);
                state_changed_.notify_all();
                return;
            }
        }
        if (!started_) return;
    }
    {
        std::lock_guard<std::mutex> lock(filter_mutex_);
        if (!filter_.processAnswer(packet)) return;
    }
    postData(std::move(packet));
}

void Pn547Hal::readLoop() {
    Packet packet;
    while (true) {
        const bool complete = readPacket(packet);
        {
            std::lock_guard<std::mutex> lock(state_mutex_);
            if (!running_) {
                reader_done_ = true;
                state_changed_.notify_all();
                return;
            }
        }
        if (complete) {
            dispatch(packet);
        } else {
            /* An old "stop reading" or a disturbed line: just go on, but not in a hurry */
            std::this_thread::sleep_for(10ms);
        }
    }
}

bool Pn547Hal::readPacket(Packet& packet) {
    packet.assign(3, 0);
    size_t have = 0;
    while (have < packet.size()) {
        const int got = port_->read(packet.data() + have, packet.size() - have);
        if (got <= 0) return false;
        have += got;
        if (have == 3 && packet.size() == 3) {
            /* Without a message the line reads as ones */
            if (packet[0] == 0xFF && packet[1] == 0xFF) return false;
            packet.resize(3 + packet[2]);
        }
    }
    return true;
}

void Pn547Hal::callLoop() {
    std::unique_lock<std::mutex> lock(call_mutex_);
    while (true) {
        call_added_.wait(lock, [this] { return caller_ends_ || !calls_.empty(); });
        if (calls_.empty()) return;
        auto call = std::move(calls_.front());
        calls_.pop_front();
        lock.unlock();
        call();
        lock.lock();
    }
}

void Pn547Hal::postEvent(nfc_event_t event, nfc_status_t status) {
    std::lock_guard<std::mutex> lock(call_mutex_);
    if (events_ == nullptr) return;
    calls_.push_back([events = events_, event, status] { events(event, status); });
    call_added_.notify_all();
}

void Pn547Hal::postData(Packet packet) {
    std::lock_guard<std::mutex> lock(call_mutex_);
    if (data_ == nullptr) return;
    calls_.push_back([data = data_, packet = std::move(packet)]() mutable {
        data(packet.size(), packet.data());
    });
    call_added_.notify_all();
}

int Pn547Hal::powerCycle() {
    std::lock_guard<std::mutex> api(api_mutex_);
    const bool ok = port_ && port_->setPower(ChipPort::Power::kOff) &&
                    port_->setPower(ChipPort::Power::kOn);
    postEvent(HAL_NFC_OPEN_CPLT_EVT, ok ? HAL_NFC_STATUS_OK : HAL_NFC_STATUS_FAILED);
    return 0;
}

int Pn547Hal::close() {
    std::lock_guard<std::mutex> api(api_mutex_);
    if (port_) ask(kReset, 200ms); /* ends a search for cards */
    stop();
    postEvent(HAL_NFC_CLOSE_CPLT_EVT, HAL_NFC_STATUS_OK);
    return 0;
}

void Pn547Hal::stop() {
    if (!port_) return;
    if (reader_.joinable()) {
        std::unique_lock<std::mutex> lock(state_mutex_);
        running_ = false;
        while (!reader_done_) {
            /* Again and again: the thread may just be on its way into the driver */
            port_->setPower(ChipPort::Power::kCancelRead);
            state_changed_.wait_for(lock, 20ms, [this] { return reader_done_; });
        }
        lock.unlock();
        reader_.join();
    }
    port_->setPower(ChipPort::Power::kOff);
    port_.reset();
}

}  // namespace pn547