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

#include "ChipConfig.h"

namespace pn547 {

/**
 * @brief Translates between Android and the chip.
 *
 * The PN547 is older than the final NCI standard and has its own way for some things: MIFARE
 * Classic cards, ISO 15693 cards and a few settings. What is done here follows NXP's published
 * program for this chip (halimpl/pn54x in Android 7) and, for MIFARE Classic, NXP's program in
 * Android 16, because Android talks to these cards differently since then.
 *
 * The class only looks at messages and remembers what kind of card is there. Sending and waiting
 * is Pn547Hal's work.
 */
class NciFilter {
  public:
    /** What has to happen with a message of Android. */
    enum class Action {
        kSend,          /**< send `first` */
        kAnswer,        /**< send nothing, give `answer` to Android */
        kSendThenEnd,   /**< send `first`, 10 ms later an empty message (end of frame) */
        kWriteBlock,    /**< send `first`; if the card agrees `second`, whose answer counts */
        kChangeValue,   /**< send `first`; if the card agrees `second`, which has no answer */
    };

    /** A translated message of Android. */
    struct Command {
        Action action = Action::kSend;
        Packet first;
        Packet second;
        Packet answer;
    };

    /**
     * @brief Forgets everything about the last card.
     * @param mifare_reader true if MIFARE Classic cards shall be read
     */
    void reset(bool mifare_reader);

    /**
     * @brief Translates a message of Android for the chip.
     * @param command the message, complete with its header
     * @return what to do with it
     */
    Command prepareCommand(Packet command);

    /**
     * @brief Translates a message of the chip for Android.
     * @param packet the message, it is changed in place
     * @return false if Android must not get it
     */
    bool processAnswer(Packet& packet);

    /**
     * @brief Tells whether the card agreed to the first half of a MIFARE command.
     * @param packet the chip's answer, not translated
     * @return true if it did
     */
    static bool isMifareAck(const Packet& packet);

    /**
     * @brief Announces messages that were sent without Android's knowledge. The chip confirms
     * every message to a card; these confirmations must not reach Android.
     * @param count how many
     */
    void hideCredits(int count) { hidden_credits_ += count; }

  private:
    /**
     * @brief Translates a message for a MIFARE Classic card.
     * @param command the message
     * @return what to do with it
     */
    static Command prepareMifare(const Packet& command);

    /**
     * @brief Translates the answer of a MIFARE Classic card.
     * @param packet the answer, it is changed in place
     */
    static void processMifare(Packet& packet);

    /**
     * @brief Looks at the message that a card is there.
     * @param packet the message, it is changed in place
     */
    void processActivation(Packet& packet);

    /**
     * @brief Takes the confirmations announced by hideCredits() out of a message.
     * @param packet the message, it is changed in place
     * @return false if nothing is left for Android
     */
    bool processCredits(Packet& packet);

    bool mifare_reader_ = true; /**< read MIFARE Classic cards */
    bool mifare_ = false;       /**< a MIFARE Classic card is there */
    bool iso_dep_ = false;      /**< a card with ISO-DEP is there */
    bool iso_15693_ = false;    /**< an ISO 15693 card is there */
    int hidden_credits_ = 0;    /**< see hideCredits() */
};

}  // namespace pn547