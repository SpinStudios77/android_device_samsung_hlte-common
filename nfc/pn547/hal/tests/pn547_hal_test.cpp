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

/* Runs the driver program on a PC against a simulated chip, see run.sh. */

#include <stdarg.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <fstream>
#include <mutex>
#include <set>

#include "../Pn547Hal.h"

using namespace pn547;
using namespace std::chrono_literals;

static std::atomic<int> failures{0};
static bool verbose = false;

/** Notes a failed check and goes on. */
#define CHECK(condition)                                            \
    do {                                                            \
        if (!(condition)) {                                         \
            failures++;                                             \
            printf("  FAILED line %d: %s\n", __LINE__, #condition); \
        }                                                           \
    } while (0)

/**
 * @brief Takes the place of Android's log.
 * @param tag who writes
 * @param format text with places for values
 * @return always 0
 */
extern "C" int __android_log_print(int, const char* tag, const char* format, ...) {
    if (!verbose) return 0;
    va_list values;
    va_start(values, format);
    printf("  [%s] ", tag);
    vprintf(format, values);
    printf("\n");
    va_end(values);
    return 0;
}

/** @brief A simulated PN547 behind Samsung's kernel driver, with a card in front of it. */
class SimulatedChip {
  public:
    /* What the tests can set */
    std::atomic<bool> missing{false}; /**< the device file can't be opened */
    bool dead = false;                /**< no answers at all */
    int dead_starts = 0;              /**< no answers after this many starts */
    bool sleeps = false;              /**< refuses the first two tries of every message */
    std::set<uint8_t> silent_on;      /**< no answer to settings with this many parameters */
    bool refuse_rf = false;           /**< refuses the radio settings */
    bool iso_15693 = false;           /**< the card is an ISO 15693 card, not MIFARE */
    uint8_t clock = 0x08, clock_wait = 1;

    /* What the tests can look at */
    std::mutex mutex;
    std::vector<Packet> received; /**< every message that arrived */
    Packet blocks[256];           /**< contents of the MIFARE card */
    std::atomic<int> open_count{0};
    int power_on = 0;
    bool wrong_length = false; /**< a message had a wrong length */

    /** @brief See ChipPort::read(). */
    int read(uint8_t* data, int size) {
        std::unique_lock<std::mutex> lock(mutex);
        if (out_.empty()) changed_.wait(lock, [this] { return cancel_ || !out_.empty(); });
        if (cancel_) { /* like the kernel: an old "stop reading" also ends the next read */
            cancel_ = false;
            return -1;
        }
        Packet& first = out_.front();
        const int count = std::min<int>(size, first.size());
        memcpy(data, first.data(), count);
        first.erase(first.begin(), first.begin() + count);
        if (first.empty()) out_.pop_front();
        return count;
    }

    /** @brief See ChipPort::write(). */
    int write(const uint8_t* data, int size) {
        std::lock_guard<std::mutex> lock(mutex);
        if (!powered_) return -1;
        if (sleeps && refused_ < 2) {
            refused_++;
            return -1;
        }
        refused_ = 0;
        const Packet packet(data, data + size);
        received.push_back(packet);
        if (size < 3 || size != packet[2] + 3) wrong_length = true;
        if (!dead && power_on > dead_starts) handle(packet);
        return size;
    }

    /** @brief See ChipPort::setPower(). */
    bool setPower(ChipPort::Power power) {
        std::lock_guard<std::mutex> lock(mutex);
        if (power == ChipPort::Power::kCancelRead) {
            cancel_ = true;
        } else {
            powered_ = power == ChipPort::Power::kOn;
            power_on += powered_;
            second_half_ = 0;
            out_.clear();
        }
        changed_.notify_all();
        return true;
    }

    /**
     * @brief Lets the chip send something.
     * @param packet the message
     */
    void say(Packet packet) {
        std::lock_guard<std::mutex> lock(mutex);
        answer(std::move(packet));
    }

    /**
     * @brief Tells how often a message has arrived.
     * @param packet the message
     * @return the number
     */
    int count(const Packet& packet) {
        std::lock_guard<std::mutex> lock(mutex);
        return std::count(received.begin(), received.end(), packet);
    }

    /**
     * @brief Tells how many big blocks of radio settings have arrived.
     * @return the number
     */
    int countRadioBlocks() {
        std::lock_guard<std::mutex> lock(mutex);
        return std::count_if(received.begin(), received.end(), [](const Packet& p) {
            return p[0] == 0x20 && p[1] == 0x02 && p[2] >= 0xF0;
        });
    }

  private:
    /**
     * @brief Puts a message in the queue for read().
     * @param packet the message
     */
    void answer(Packet packet) {
        out_.push_back(std::move(packet));
        changed_.notify_all();
    }

    /**
     * @brief Does what the chip does with a message.
     * @param p the message
     */
    void handle(const Packet& p) {
        if (p[0] == 0x20 && p[1] == 0x00) {
            answer({0x40, 0x00, 0x03, 0x00, 0x10, p[3]});
        } else if (p[0] == 0x20 && p[1] == 0x01) {
            Packet init = {0x40, 0x01, 0x00, 0x00, 0x03, 0x1E, 0x03, 0x00, 0x08,
                           0x00, 0x01, 0x02, 0x03, 0x80, 0x81, 0x82, 0x83, 0x02,
                           0xD0, 0x02, 0xFF, 0x02, 0x00, 0x04, 0x08, 0x01, 0x19};
            init[2] = init.size() - 3;
            answer(init);
        } else if (p[0] == 0x20 && p[1] == 0x03) {
            answer({0x40, 0x03, 0x0A, 0x00, 0x02, 0xA0, 0x03, 0x01, clock, 0xA0, 0x04, 0x01,
                    clock_wait});
        } else if (p[0] == 0x20 && p[1] == 0x02) {
            if (silent_on.count(p[3])) return;
            if (p.size() == 12 && p[5] == 0x03) {
                clock = p[7];
                clock_wait = p[11];
            }
            if (refuse_rf && p[3] > 0x10) {
                answer({0x40, 0x02, 0x04, 0x09, 0x01, 0xA0, 0x0D});
            } else {
                answer({0x40, 0x02, 0x02, 0x00, 0x00});
            }
        } else if (p[0] == 0x2F && p[1] == 0x11) {
            answer({0x4F, 0x11, 0x01, 0x00});
            answer({0x6F, 0x11, 0x01, 0x01});
        } else if (p[0] == 0x00) {
            card(p);
        } else if ((p[0] & 0xE0) == 0x20) {
            answer({static_cast<uint8_t>(p[0] + 0x20), p[1], 0x01, 0x00});
        }
    }

    /**
     * @brief Does what a card does. Its MIFARE key is 1 2 3 4 5 6 or FF FF FF FF FF FF.
     * @param p the message to it
     */
    void card(const Packet& p) {
        answer({0x60, 0x06, 0x03, 0x01, 0x00, 0x01});
        if (p.size() == 3) { /* end of frame for ISO 15693 */
            answer({0x00, 0x00, 0x02, 0x00, 0x00});
        } else if (iso_15693) {
            /* a write command: the card waits for the end of frame */
        } else if (p[3] == 0x40 && p.size() > 5) {
            const bool own = p[5] == 0x10 && p.size() == 12 && p[6] == 1 && p[11] == 6;
            const bool known = p[5] == 0x02 && p.size() == 6;
            answer({0x00, 0x00, 0x02, 0x40, static_cast<uint8_t>(own || known ? 0x00 : 0x03)});
        } else if (p[3] == 0x10 && second_half_ == 0xA0) {
            blocks[block_].assign(p.begin() + 4, p.end());
            answer({0x00, 0x00, 0x03, 0x10, 0x0A, 0x00});
            second_half_ = 0;
        } else if (p[3] == 0x10 && second_half_) {
            blocks[block_][0] += second_half_ == 0xC1 ? p[4] : -p[4];
            answer(error_as_notice_ ? Packet({0x60, 0x08, 0x02, 0xB2, 0x00})
                                    : Packet({0x00, 0x00, 0x02, 0x10, 0xB2}));
            error_as_notice_ = !error_as_notice_;
            second_half_ = 0;
        } else if (p[3] == 0x10 && p[4] == 0x30) {
            Packet data = {0x00, 0x00, 0x12, 0x10};
            data.insert(data.end(), blocks[p[5]].begin(), blocks[p[5]].end());
            data.push_back(0x00);
            answer(data);
        } else if (p[3] == 0x10 && p[5] == 0x07) {
            answer({0x00, 0x00, 0x03, 0x10, 0x04, 0x00}); /* this block refuses writing */
        } else if (p[3] == 0x10) {
            second_half_ = p[4];
            block_ = p[5];
            answer({0x00, 0x00, 0x03, 0x10, 0x0A, 0x00});
        }
    }

    std::condition_variable changed_;
    std::deque<Packet> out_;
    bool cancel_ = false, powered_ = false;
    int refused_ = 0;
    uint8_t second_half_ = 0, block_ = 0;
    bool error_as_notice_ = false; /**< how the chip says that the card gave no answer */
};

/** @brief Connects the program with the simulated chip. */
class SimulatedPort : public ChipPort {
  public:
    /** @param chip the chip */
    explicit SimulatedPort(SimulatedChip& chip) : chip_(chip) {}
    ~SimulatedPort() override { close(); }
    bool open() override {
        if (chip_.missing) return false;
        chip_.open_count++;
        opened_ = true;
        return true;
    }
    void close() override {
        if (opened_) chip_.open_count--;
        opened_ = false;
    }
    int read(uint8_t* data, int size) override { return chip_.read(data, size); }
    int write(const uint8_t* data, int size) override { return chip_.write(data, size); }
    bool setPower(Power power) override { return chip_.setPower(power); }

  private:
    SimulatedChip& chip_;
    bool opened_ = false;
};

/** @brief The part of Android: collects events and messages. */
struct Android {
    std::mutex mutex;
    std::condition_variable changed;
    std::deque<std::pair<int, int>> events;
    std::deque<Packet> packets;

    /**
     * @brief Waits for the next event.
     * @return event and result, -1 if none came
     */
    std::pair<int, int> event() {
        std::unique_lock<std::mutex> lock(mutex);
        if (!changed.wait_for(lock, 15s, [this] { return !events.empty(); })) return {-1, -1};
        auto result = events.front();
        events.pop_front();
        return result;
    }

    /**
     * @brief Waits for the next message.
     * @param time how long
     * @return the message, empty if none came
     */
    Packet packet(std::chrono::milliseconds time = 3000ms) {
        std::unique_lock<std::mutex> lock(mutex);
        if (!changed.wait_for(lock, time, [this] { return !packets.empty(); })) return {};
        Packet result = packets.front();
        packets.pop_front();
        return result;
    }
};

static std::atomic<Android*> android_side;

/**
 * @brief Gets the events of the program.
 * @param event what
 * @param status how it went
 */
static void onEvent(nfc_event_t event, nfc_status_t status) {
    Android& app = *android_side;
    std::lock_guard<std::mutex> lock(app.mutex);
    app.events.push_back({event, status});
    app.changed.notify_all();
}

/**
 * @brief Gets the messages of the chip.
 * @param size length
 * @param data the message
 */
static void onData(uint16_t size, uint8_t* data) {
    Android& app = *android_side;
    std::lock_guard<std::mutex> lock(app.mutex);
    app.packets.emplace_back(data, data + size);
    app.changed.notify_all();
}

/** @brief One test: a program, a chip and an Android of its own. */
struct Setup {
    SimulatedChip chip;
    Android app;
    const std::string state = "/tmp/pn547-test-state-" + std::to_string(getpid());
    std::unique_ptr<Pn547Hal> hal;

    /**
     * @brief Prepares everything.
     * @param config settings file
     */
    explicit Setup(const char* config) {
        unlink(state.c_str());
        android_side = &app;
        for (int i = 0; i < 256; i++) chip.blocks[i] = Packet(16, i);
        hal = std::make_unique<Pn547Hal>(config, state, [this](const std::string& path) {
            CHECK(path == "/dev/pn547");
            return std::make_unique<SimulatedPort>(chip);
        });
    }

    /** @brief Ends the program first, then removes its file. */
    ~Setup() {
        hal.reset();
        unlink(state.c_str());
    }

    /**
     * @brief Sends a message like Android does.
     * @param packet the message
     */
    void send(const Packet& packet) { hal->write(packet.size(), packet.data()); }

    /** @brief Starts NFC completely, like Android does. */
    void start() {
        hal->open(onEvent, onData);
        CHECK(app.event() == std::make_pair(int(HAL_NFC_OPEN_CPLT_EVT), int(HAL_NFC_STATUS_OK)));
        send({0x20, 0x00, 0x01, 0x01});
        CHECK(app.packet() == Packet({0x40, 0x00, 0x03, 0x00, 0x10, 0x01}));
        send({0x20, 0x01, 0x00});
        CHECK(app.packet().size() > 10);
        hal->coreInitialized();
        CHECK(app.event() ==
              std::make_pair(int(HAL_NFC_POST_INIT_CPLT_EVT), int(HAL_NFC_STATUS_OK)));
    }

    /** @brief Stops NFC. */
    void stop() {
        hal->close();
        CHECK(app.event().first == HAL_NFC_CLOSE_CPLT_EVT);
        CHECK(chip.open_count == 0);
        CHECK(!chip.wrong_length);
    }

    /** @brief Opens the chip and expects that it fails. */
    void failToOpen() {
        hal->open(onEvent, onData);
        CHECK(app.event() ==
              std::make_pair(int(HAL_NFC_OPEN_CPLT_EVT), int(HAL_NFC_STATUS_FAILED)));
        CHECK(chip.open_count == 0);
    }

    /** @brief Puts a MIFARE Classic card in front of the chip. */
    void mifareCard() {
        /* Reported as ISO-DEP (02), number 11 22 33 44, SEL_RES 08 = MIFARE Classic 1K */
        chip.say({0x61, 0x05, 0x14, 0x01, 0x02, 0x80, 0x00, 0xFF, 0x01, 0x09, 0x04, 0x00,
                  0x04, 0x11, 0x22, 0x33, 0x44, 0x01, 0x08, 0x00, 0x00, 0x00, 0x00});
        Packet got = app.packet();
        CHECK(got.size() == 23 && got[4] == 0x80 && got[5] == 0x80);
    }
};

/** The chip's confirmation of a message to a card */
static const Packet kCredit = {0x60, 0x06, 0x03, 0x01, 0x00, 0x01};

/** @brief NFC on and off, several times; the radio settings are only written once. */
static void testStart(const char* config) {
    Setup t(config);
    for (int i = 0; i < 5; i++) {
        t.start();
        t.stop();
    }
    CHECK(t.chip.countRadioBlocks() == 4);
    CHECK(t.chip.count({0x2F, 0x00, 0x01, 0x01}) == 5);
    CHECK(t.chip.count({0x2F, 0x02, 0x00}) == 5);
    CHECK(t.chip.clock == 0x11 && t.chip.clock_wait == 0x0A);
    CHECK(t.chip.count({0x20, 0x02, 0x09, 0x02, 0xA0, 0x03, 0x01, 0x11, 0xA0, 0x04, 0x01,
                        0x0A}) == 1);
}

/** @brief Chips with problems: missing, dead, late, refusing or not answering settings. */
static void testProblems(const char* config) {
    {
        Setup t(config);
        t.chip.missing = true;
        t.failToOpen();
        t.chip.missing = false;
        t.start();
        t.stop();
    }
    {
        Setup t(config);
        t.chip.dead = true;
        t.failToOpen();
        t.send({0x20, 0x00, 0x01, 0x01}); /* must not crash */
        t.hal->coreInitialized();
        CHECK(t.app.event() ==
              std::make_pair(int(HAL_NFC_POST_INIT_CPLT_EVT), int(HAL_NFC_STATUS_FAILED)));
        t.stop();
    }
    {
        Setup t(config);
        t.chip.dead_starts = 2;
        t.start();
        t.stop();
    }
    {
        Setup t(config);
        t.chip.refuse_rf = true;
        t.start();
        t.stop();
        t.start();
        t.stop();
        CHECK(t.chip.countRadioBlocks() == 4); /* a clear no is not asked again */
    }
    {
        Setup t(config);
        t.chip.silent_on = {0x20}; /* the first block of radio settings */
        t.start();
        CHECK(t.chip.power_on == 2);
        CHECK(std::ifstream(t.state).fail());
        t.stop();
        t.chip.silent_on.clear();
        t.start(); /* now they are sent again */
        t.stop();
        CHECK(t.chip.countRadioBlocks() == 8);
        CHECK(!std::ifstream(t.state).fail());
    }
}

/** @brief A sleeping chip refuses the first tries. */
static void testSleep(const char* config) {
    Setup t(config);
    t.chip.sleeps = true;
    t.start();
    t.send({0x21, 0x03, 0x03, 0x01, 0x00, 0x01});
    CHECK(t.app.packet() == Packet({0x41, 0x03, 0x01, 0x00}));
    t.stop();
}

/** @brief A chip that takes no messages any more is started again and Android hears of it. */
static void testLost(const char* config) {
    Setup t(config);
    t.start();
    t.chip.setPower(ChipPort::Power::kOff);
    t.send({0x21, 0x03, 0x03, 0x01, 0x00, 0x01});
    Packet got = t.app.packet();
    CHECK(got.size() == 9 && got[0] == 0x60 && got[1] == 0x00);
    t.send({0x20, 0x00, 0x01, 0x01});
    CHECK(t.app.packet() == Packet({0x40, 0x00, 0x03, 0x00, 0x10, 0x01}));
    t.hal->powerCycle();
    CHECK(t.app.event() == std::make_pair(int(HAL_NFC_OPEN_CPLT_EVT), int(HAL_NFC_STATUS_OK)));
    t.stop();
}

/** @brief Settings and lists that need a translation. */
static void testCommands(const char* config) {
    Setup t(config);
    t.start();
    t.send({0x21, 0x00, 0x07, 0x02, 0x04, 0x03, 0x02, 0x05, 0x03, 0x03});
    CHECK(t.app.packet() == Packet({0x41, 0x00, 0x01, 0x00}));
    CHECK(t.chip.count({0x21, 0x00, 0x0A, 0x03, 0x04, 0x03, 0x02, 0x05, 0x03, 0x03, 0x80, 0x01,
                        0x80}) == 1);
    t.send({0x22, 0x00, 0x01, 0x00});
    CHECK(t.app.packet() == Packet({0x42, 0x00, 0x02, 0x00, 0x00}));
    CHECK(t.chip.count({0x22, 0x00, 0x01, 0x00}) == 0);
    t.send({0x20, 0x02, 0x09, 0x04, 0x30, 0x00, 0x31, 0x00, 0x32, 0x00, 0x50, 0x00});
    CHECK(t.app.packet() == Packet({0x40, 0x02, 0x02, 0x00, 0x00}));
    CHECK(t.chip.count({0x20, 0x02, 0x0A, 0x04, 0x30, 0x00, 0x31, 0x00, 0x32, 0x01, 0x40, 0x50,
                        0x00}) == 1);
    t.send({0x20, 0x02, 0x07, 0x03, 0x30, 0x00, 0x31, 0x00, 0x32, 0x00});
    CHECK(t.app.packet() == Packet({0x40, 0x02, 0x02, 0x00, 0x00}));
    t.send({0x03, 0x00, 0x05, 0x81, 0x01, 0x03, 0x02, 0xC0});
    CHECK(t.app.packet(100ms).empty());
    CHECK(t.chip.count({0x03, 0x00, 0x04, 0x81, 0x01, 0x03, 0xC0}) == 1);
    t.chip.say({0x40, 0x02, 0x01, 0x06});
    CHECK(t.app.packet() == Packet({0x40, 0x02, 0x02, 0x00, 0x00}));
    t.stop();
}

/** @brief Reading, writing and counting on a MIFARE Classic card. */
static void testMifare(const char* config) {
    Setup t(config);
    t.start();
    t.mifareCard();

    /* the key FF FF FF FF FF FF is known to the chip */
    t.send({0x00, 0x00, 0x0C, 0x60, 0x05, 0x11, 0x22, 0x33, 0x44, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
            0xFF});
    CHECK(t.app.packet() == kCredit);
    CHECK(t.app.packet() == Packet({0x00, 0x00, 0x01, 0x00}));
    CHECK(t.chip.count({0x00, 0x00, 0x03, 0x40, 0x01, 0x02}) == 1);
    /* a key of its own, and a wrong one */
    t.send({0x00, 0x00, 0x0C, 0x60, 0x90, 0x11, 0x22, 0x33, 0x44, 1, 2, 3, 4, 5, 6});
    CHECK(t.app.packet() == kCredit);
    CHECK(t.app.packet() == Packet({0x00, 0x00, 0x01, 0x00}));
    CHECK(t.chip.count({0x00, 0x00, 0x09, 0x40, 0x21, 0x10, 1, 2, 3, 4, 5, 6}) == 1);
    t.send({0x00, 0x00, 0x0C, 0x61, 0x05, 0x11, 0x22, 0x33, 0x44, 9, 9, 9, 9, 9, 9});
    CHECK(t.app.packet() == kCredit);
    CHECK(t.app.packet() == Packet({0x00, 0x00, 0x01, 0x03}));

    /* write block 6 and read it back */
    Packet write = {0x00, 0x00, 0x12, 0xA0, 0x06};
    for (int i = 0; i < 16; i++) write.push_back(0x40 + i);
    t.send(write);
    CHECK(t.app.packet() == kCredit);
    Packet answer = t.app.packet();
    CHECK(answer.size() > 3 && answer[3] == 0x00);
    CHECK(t.app.packet(100ms).empty()); /* the second half's confirmation stays hidden */
    t.send({0x00, 0x00, 0x02, 0x30, 0x06});
    CHECK(t.app.packet() == kCredit);
    Packet read = t.app.packet();
    CHECK(read.size() == 19 && read[2] == 16 && read[3] == 0x40 && read[18] == 0x4F);

    /* a block that refuses */
    write[4] = 0x07;
    t.send(write);
    CHECK(t.app.packet() == kCredit);
    CHECK(t.app.packet() == Packet({0x00, 0x00, 0x01, 0xFF}));

    /* add 5 to block 6 and take 2 away again */
    for (uint8_t command : {0xC1, 0xC0}) {
        const uint8_t value = command == 0xC1 ? 5 : 2;
        t.send({0x00, 0x00, 0x06, command, 0x06, value, 0x00, 0x00, 0x00});
        CHECK(t.app.packet() == kCredit);
        answer = t.app.packet();
        CHECK(answer.size() > 3 && answer[3] == 0x00);
        CHECK(t.app.packet(100ms).empty());
    }
    CHECK(t.chip.blocks[6][0] == 0x43);

    t.chip.say({0x61, 0x06, 0x02, 0x00, 0x00});
    CHECK(t.app.packet().size() == 5);
    t.stop();
}

/** @brief Other cards: "still there?" for ISO-DEP, end of frame for ISO 15693. */
static void testOtherCards(const char* config) {
    Setup t(config);
    t.start();
    /* a bank card: SEL_RES 20 */
    const Packet bank = {0x61, 0x05, 0x14, 0x01, 0x02, 0x04, 0x00, 0xFF, 0x01, 0x09, 0x04, 0x00,
                         0x04, 0x11, 0x22, 0x33, 0x44, 0x01, 0x20, 0x00, 0x00, 0x00, 0x00};
    t.chip.say(bank);
    CHECK(t.app.packet() == bank);
    t.send({0x00, 0x00, 0x00});
    CHECK(t.app.packet() == kCredit);
    CHECK(t.app.packet() == Packet({0x00, 0x00, 0x01, 0x7E}));
    CHECK(t.chip.count({0x2F, 0x11, 0x00}) == 1);

    /* ISO 15693 */
    Packet icode(24, 0);
    memcpy(icode.data(), "\x61\x05\x15\x01\x01\x06\x06\xFF\x01\x0A", 10);
    t.chip.iso_15693 = true;
    t.chip.say(icode);
    Packet got = t.app.packet();
    CHECK(got.size() == 24 && got[21] == 1 && got[22] == 1);
    t.send({0x00, 0x00, 0x07, 0x40, 0x21, 0x05, 1, 2, 3, 4});
    CHECK(t.app.packet() == kCredit);
    CHECK(t.app.packet() == Packet({0x00, 0x00, 0x01, 0x00}));
    CHECK(t.app.packet(100ms).empty());
    t.stop();
}

/** @brief Android's NFC part crashes and opens the chip again without closing it. */
static void testReopen(const char* config) {
    Setup t(config);
    for (int i = 0; i < 20; i++) t.start();
    CHECK(t.chip.open_count == 1);
    t.stop();
}

/** @brief Messages from both sides at the same time, NFC switched off in the middle. */
static void testLoad(const char* config) {
    Setup t(config);
    for (int round = 0; round < 10; round++) {
        t.start();
        std::thread talking([&t] {
            for (int i = 0; i < 300; i++) t.chip.say({0x61, 0x07, 0x01, uint8_t(i & 1)});
        });
        for (int i = 0; i < 100; i++) t.send({0x21, 0x06, 0x01, 0x00});
        talking.join();
        t.stop();
        std::lock_guard<std::mutex> lock(t.app.mutex);
        t.app.packets.clear();
    }
}

/**
 * @brief Runs all tests.
 * @param count number of arguments
 * @param arguments settings file, -v for the program's log
 * @return 0 if everything is right
 */
int main(int count, char** arguments) {
    if (count < 2) return 2;
    verbose = count > 2 && !strcmp(arguments[2], "-v");
    setvbuf(stdout, nullptr, _IOLBF, 0);
    const std::pair<const char*, void (*)(const char*)> tests[] = {
            {"start", testStart},       {"problems", testProblems},
            {"sleep", testSleep},       {"lost", testLost},
            {"commands", testCommands}, {"mifare", testMifare},
            {"other cards", testOtherCards}, {"reopen", testReopen},
            {"load", testLoad},
    };
    for (auto& [name, test] : tests) {
        const int before = failures;
        const auto begin = std::chrono::steady_clock::now();
        test(arguments[1]);
        const auto time = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - begin);
        printf("%-12s %s  %lld ms\n", name, failures == before ? "ok" : "FAILED",
               static_cast<long long>(time.count()));
    }
    printf("%d failures\n", failures.load());
    return failures != 0;
}
