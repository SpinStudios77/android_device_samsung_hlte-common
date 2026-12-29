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

#include <map>
#include <optional>
#include <string>
#include <vector>

namespace pn547 {

/** One message to or from the chip: three bytes of header, then the contents. */
using Packet = std::vector<uint8_t>;

/**
 * @brief Reads NXP's settings file (libnfc-nxp.conf).
 *
 * It knows three kinds of lines: NAME=number, NAME="text" and NAME={bytes in hex}, where the
 * bytes may go over several lines. Everything after a # is a comment.
 */
class ChipConfig {
  public:
    /**
     * @brief Reads the file.
     * @param path the file
     * @return true if it could be read
     */
    bool load(const std::string& path);

    /**
     * @brief Takes the settings from a text, load() does the same with the file's contents.
     * @param text contents of a settings file
     */
    void parse(const std::string& text);

    /**
     * @brief Looks up a list of bytes.
     * @param name the setting
     * @return the bytes, nothing if the setting is missing or no list
     */
    std::optional<Packet> bytes(const std::string& name) const;

    /**
     * @brief Looks up a number.
     * @param name the setting
     * @param fallback result if the setting is missing or no number
     * @return the number
     */
    unsigned long number(const std::string& name, unsigned long fallback) const;

    /**
     * @brief Looks up a text.
     * @param name the setting
     * @param fallback result if the setting is missing or no text
     * @return the text without its quotes
     */
    std::string text(const std::string& name, const std::string& fallback) const;

  private:
    std::map<std::string, std::string> values_; /**< setting -> everything after the = */
};

}  // namespace pn547