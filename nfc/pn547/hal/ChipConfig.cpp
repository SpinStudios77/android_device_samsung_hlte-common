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

#include "ChipConfig.h"

#include <ctype.h>
#include <stdlib.h>

#include <fstream>
#include <sstream>

namespace pn547 {

/**
 * @brief Removes spaces at both ends of a text.
 * @param text the text
 * @return the text without them
 */
static std::string trim(const std::string& text) {
    size_t from = text.find_first_not_of(" \t\r\n");
    if (from == std::string::npos) return "";
    return text.substr(from, text.find_last_not_of(" \t\r\n") - from + 1);
}

bool ChipConfig::load(const std::string& path) {
    std::ifstream file(path);
    if (!file) return false;
    std::stringstream contents;
    contents << file.rdbuf();
    parse(contents.str());
    return true;
}

void ChipConfig::parse(const std::string& text) {
    values_.clear();
    std::istringstream lines(text);
    std::string line, open_name;
    while (std::getline(lines, line)) {
        line = line.substr(0, line.find('#'));
        std::string value;
        if (open_name.empty()) {
            size_t equals = line.find('=');
            if (equals == std::string::npos) continue;
            open_name = trim(line.substr(0, equals));
            value = trim(line.substr(equals + 1));
            values_[open_name] = value;
        } else {
            /* inside of { }: this line belongs to the setting above */
            value = trim(line);
            values_[open_name] += " " + value;
        }
        const std::string& all = values_[open_name];
        if (all.empty() || all[0] != '{' || all.find('}') != std::string::npos) open_name.clear();
    }
}

std::optional<Packet> ChipConfig::bytes(const std::string& name) const {
    auto found = values_.find(name);
    if (found == values_.end() || found->second.empty() || found->second[0] != '{') return {};
    Packet result;
    std::string digits;
    for (char c : found->second) {
        if (isxdigit(static_cast<unsigned char>(c))) {
            digits += c;
        } else if (!digits.empty()) {
            result.push_back(static_cast<uint8_t>(strtoul(digits.c_str(), nullptr, 16)));
            digits.clear();
        }
    }
    return result;
}

unsigned long ChipConfig::number(const std::string& name, unsigned long fallback) const {
    auto found = values_.find(name);
    if (found == values_.end()) return fallback;
    char* end = nullptr;
    unsigned long value = strtoul(found->second.c_str(), &end, 0);
    return end == found->second.c_str() ? fallback : value;
}

std::string ChipConfig::text(const std::string& name, const std::string& fallback) const {
    auto found = values_.find(name);
    if (found == values_.end() || found->second.size() < 2 || found->second[0] != '"') {
        return fallback;
    }
    return found->second.substr(1, found->second.find('"', 1) - 1);
}

}  // namespace pn547