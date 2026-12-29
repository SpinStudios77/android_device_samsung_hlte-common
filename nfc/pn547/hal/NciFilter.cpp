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
#include "NciFilter.h"

#include <string.h>

#include <algorithm>

namespace pn547 {

namespace {

constexpr size_t kHeader = 3;

/* First bytes of a MIFARE command as Android sends it */
constexpr uint8_t kMifareAuthA = 0x60;
constexpr uint8_t kMifareAuthB = 0x61;
constexpr uint8_t kMifareWrite = 0xA0;
constexpr uint8_t kMifareDecrement = 0xC0;
constexpr uint8_t kMifareIncrement = 0xC1;
constexpr uint8_t kMifareRestore = 0xC2;

/* First bytes of the messages in the chip's own MIFARE language */
constexpr uint8_t kTagRaw = 0x10;
constexpr uint8_t kTagAuth = 0x40;
constexpr uint8_t kKeyB = 0x80;
constexpr uint8_t kKeyInMessage = 0x10;

/** Keys that the chip knows by their number */
constexpr uint8_t kKnownKeys[][6] = {
        {0xA0, 0xA1, 0xA2, 0xA3, 0xA4, 0xA5},
        {0xD3, 0xF7, 0xD3, 0xF7, 0xD3, 0xF7},
        {0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF},
};

/**
 * @brief Compares the start of a message.
 * @param packet the message
 * @param start the expected bytes
 * @return true if the message starts with them
 */
bool startsWith(const Packet& packet, std::initializer_list<uint8_t> start) {
    return packet.size() >= start.size() && std::equal(start.begin(), start.end(), packet.begin());
}

/**
 * @brief Builds a message to the card.
 * @param contents the contents
 * @return the message with its header
 */
Packet dataPacket(const Packet& contents) {
    Packet packet = {0x00, 0x00, static_cast<uint8_t>(contents.size())};
    packet.insert(packet.end(), contents.begin(), contents.end());
    return packet;
}

/**
 * @brief Writes the length of the contents into the header.
 * @param packet the message
 */
void fixLength(Packet& packet) {
    packet[2] = static_cast<uint8_t>(packet.size() - kHeader);
}

}  // namespace

void NciFilter::reset(bool mifare_reader) {
    mifare_reader_ = mifare_reader;
    mifare_ = iso_dep_ = iso_15693_ = false;
    hidden_credits_ = 0;
}

NciFilter::Command NciFilter::prepareCommand(Packet command) {
    Command result;
    const bool to_card = command.size() >= kHeader && command[0] == 0x00;

    if (to_card && mifare_ && command.size() > kHeader) return prepareMifare(command);

    if (to_card && iso_15693_ && command.size() > kHeader + 1) {
        /* Flag 0x40: the card waits for an extra end of frame before it answers a write command */
        static constexpr uint8_t kWrites[] = {0x21, 0x22, 0x24, 0x27, 0x28, 0x29, 0x2A};
        if ((command[3] & 0x40) && std::count(std::begin(kWrites), std::end(kWrites), command[4])) {
            result.action = Action::kSendThenEnd;
        }
        if (command[3] == 0x20 || command[3] == 0x24 || command[3] == 0x60) {
            command[3] += 0x02; /* the chip only talks to these cards at the high data rate */
        }
    } else if (to_card && iso_dep_ && command.size() == kHeader) {
        /* Android asks "still there?" with an empty message, the chip has a command for it */
        command = {0x2F, 0x11, 0x00};
    } else if (startsWith(command, {0x21, 0x00}) && command.size() > kHeader && mifare_reader_) {
        /* List of the card types that Android wants to read: add MIFARE Classic */
        bool known = false;
        for (size_t i = kHeader + 1; i + 2 < command.size(); i += 3) known |= command[i] == 0x80;
        if (!known) {
            command.insert(command.end(), {0x80, 0x01, 0x80});
            command[3]++;
            fixLength(command);
        }
    } else if (startsWith(command, {0x21, 0x03})) {
        mifare_ = iso_dep_ = iso_15693_ = false; /* the search for cards starts */
        hidden_credits_ = 0;
    } else if (startsWith(command, {0x22, 0x00, 0x01, 0x00})) {
        /* "Stop looking for secure elements": the chip doesn't know this */
        result.action = Action::kAnswer;
        result.answer = {0x42, 0x00, 0x02, 0x00, 0x00};
    } else if (startsWith(command, {0x20, 0x02, 0x09, 0x04, 0x30, 0x00, 0x31, 0x00, 0x32, 0x00}) &&
               command.size() == 12) {
        /* Empty values for card emulation: the chip needs a real one for SEL_INFO */
        command = {0x20, 0x02, 0x0A, 0x04, 0x30, 0x00, 0x31, 0x00, 0x32, 0x01, 0x40, 0x50, 0x00};
    } else if (startsWith(command, {0x20, 0x02, 0x07, 0x03, 0x30, 0x00, 0x31, 0x00, 0x32}) ||
               startsWith(command, {0x20, 0x02, 0x03, 0x01, 0x32})) {
        /* The same with only empty values: the chip would reject it, nothing has to be done */
        result.action = Action::kAnswer;
        result.answer = {0x40, 0x02, 0x02, 0x00, 0x00};
    } else if (command.size() > 5 && (command[0] & 0xF0) == 0x00 && command[0] != 0x00 &&
               command[3] == 0x81 && command[4] == 0x01 && command[5] == 0x03) {
        /* List of partners in the network with the SIM card: this chip only takes the SIM card */
        command.resize(6);
        command.push_back(0xC0);
        fixLength(command);
    }
    result.first = std::move(command);
    return result;
}

NciFilter::Command NciFilter::prepareMifare(const Packet& command) {
    Command result;
    const Packet card(command.begin() + kHeader, command.end());

    /** Puts the chip's "pass this on to the card" in front of some bytes. */
    auto raw = [](Packet contents) {
        contents.insert(contents.begin(), kTagRaw);
        return dataPacket(contents);
    };

    if ((card[0] == kMifareAuthA || card[0] == kMifareAuthB) && card.size() >= 12) {
        /* Android: command, block, 4 bytes of the card's number, 6 bytes of the key */
        const uint8_t block = card[1];
        const uint8_t sector = block < 128 ? block / 4 : 32 + (block - 128) / 16;
        uint8_t key = card[0] == kMifareAuthB ? kKeyB : 0;
        Packet contents = {kTagAuth, sector, 0};
        bool known = false;
        for (uint8_t i = 0; i < std::size(kKnownKeys) && !known; i++) {
            known = memcmp(kKnownKeys[i], &card[6], 6) == 0;
            if (known) key |= i;
        }
        if (!known) {
            key |= kKeyInMessage;
            contents.insert(contents.end(), card.begin() + 6, card.begin() + 12);
        }
        contents[2] = key;
        result.first = dataPacket(contents);
    } else if (card[0] == kMifareWrite && card.size() > 2) {
        result.action = Action::kWriteBlock;
        result.first = raw({card[0], card[1]});
        result.second = raw(Packet(card.begin() + 2, card.end()));
    } else if ((card[0] == kMifareIncrement || card[0] == kMifareDecrement ||
                card[0] == kMifareRestore) && card.size() >= 2) {
        Packet value(4, 0);
        if (card[0] != kMifareRestore) {
            for (size_t i = 0; i < value.size() && i + 2 < card.size(); i++) value[i] = card[i + 2];
        }
        result.action = Action::kChangeValue;
        result.first = raw({card[0], card[1]});
        result.second = raw(value);
    } else {
        result.first = raw(card);
    }
    return result;
}

bool NciFilter::processAnswer(Packet& packet) {
    if (packet.size() < kHeader) return false;

    if (startsWith(packet, {0x61, 0x05})) {
        processActivation(packet);
    } else if (startsWith(packet, {0x61, 0x06}) || startsWith(packet, {0x60, 0x00})) {
        mifare_ = iso_dep_ = iso_15693_ = false; /* the card is gone or the chip started again */
        hidden_credits_ = 0;
    } else if (startsWith(packet, {0x60, 0x06})) {
        return processCredits(packet);
    } else if (packet[0] == 0x00 && mifare_) {
        processMifare(packet);
    } else if (startsWith(packet, {0x00, 0x00}) && iso_15693_ && packet.size() > kHeader) {
        /* The last byte says whether it worked. Android only wants to see it if it didn't. */
        if (packet.back() == 0x00) {
            packet.pop_back();
            fixLength(packet);
        } else {
            packet.back() |= 0x01;
        }
    } else if (packet == Packet({0x40, 0x02, 0x01, 0x06})) {
        /* Setting refused because a search is running: Android gives up NFC because of it */
        packet = {0x40, 0x02, 0x02, 0x00, 0x00};
    } else if (startsWith(packet, {0x4F, 0x11, 0x01}) && packet.size() == 4) {
        /* "Still there?" was accepted: looks like the confirmation of a message to the card */
        if (packet[3] == 0x00) {
            packet = {0x60, 0x06, 0x03, 0x01, 0x00, 0x01};
        } else {
            packet = {0x60, 0x08, 0x02, 0xB2, 0x00};
        }
    } else if (startsWith(packet, {0x6F, 0x11, 0x01}) && packet.size() == 4) {
        /* The result: 1 = still there looks like an answer of the card, else a lost connection */
        if (packet[3] == 0x01) {
            packet = {0x00, 0x00, 0x01, 0x7E};
        } else {
            packet = {0x60, 0x08, 0x02, 0xB2, 0x00};
        }
    }
    return true;
}

void NciFilter::processActivation(Packet& packet) {
    mifare_ = iso_dep_ = iso_15693_ = false;
    hidden_credits_ = 0;
    if (packet.size() < 10) return;

    /* A MIFARE Classic card is reported as ISO-DEP. It only speaks that if its SEL_RES says so. */
    if (packet[4] == 0x02 && packet[5] == 0x80 && packet[6] == 0x00) {
        const size_t sel_res = 9 + packet[9];
        if (sel_res < packet.size() && !(packet[sel_res] & 0x20)) packet[4] = 0x80;
    }
    mifare_ = packet[4] == 0x80 && packet[5] == 0x80;
    iso_dep_ = packet[4] == 0x02;
    if (packet[4] == 0x01 && packet[5] == 0x06 && packet[6] == 0x06) {
        iso_15693_ = true;
        if (packet[2] == 0x15 && packet.size() > 22) packet[21] = packet[22] = 0x01; /* speed */
    }
}

bool NciFilter::processCredits(Packet& packet) {
    if (hidden_credits_ == 0 || packet.size() < 4) return true;
    Packet left(packet.begin(), packet.begin() + 4);
    left[3] = 0;
    for (size_t i = 4; i + 1 < packet.size(); i += 2) {
        uint8_t credits = packet[i + 1];
        if (packet[i] == 0x00) {
            const int hidden = std::min<int>(credits, hidden_credits_);
            hidden_credits_ -= hidden;
            credits -= hidden;
        }
        if (credits == 0) continue;
        left.push_back(packet[i]);
        left.push_back(credits);
        left[3]++;
    }
    fixLength(left);
    packet = std::move(left);
    return packet[3] > 0;
}

bool NciFilter::isMifareAck(const Packet& packet) {
    return packet.size() == kHeader + 3 && packet[3] == kTagRaw && packet[4] == 0x0A;
}

void NciFilter::processMifare(Packet& packet) {
    if (packet.size() <= kHeader) return;
    const size_t size = packet.size() - kHeader;
    uint8_t* contents = &packet[kHeader];

    if (contents[0] == kTagRaw && size == 3) {
        /* Yes or no of the card */
        if (contents[1] == 0x0A) {
            contents[0] = 0x00;
        } else {
            contents[0] = 0xFF;
            packet.resize(kHeader + 1);
        }
    } else if (contents[0] == kTagRaw && size > 1 && packet.back() == 0x00) {
        /* Contents of a block, with the chip's 0x10 in front and its result at the end */
        packet.pop_back();
        packet.erase(packet.begin() + kHeader);
    } else if (contents[0] == kTagAuth && size >= 2) {
        /* Result of the key check */
        contents[0] = contents[1];
        packet.resize(contents[0] == 0x00 ? packet.size() - 1 : kHeader + 1);
    }
    fixLength(packet);
}

}  // namespace pn547