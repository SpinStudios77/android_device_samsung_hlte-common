/*
 * Copyright (C) 2017-2026 The LineageOS Project
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <aidl/android/hardware/ir/ConsumerIrFreqRange.h>
#include <vector>

using aidl::android::hardware::ir::ConsumerIrFreqRange;

#define IR_PATH "/sys/class/sec/sec_ir/ir_send"

// The hlte IR driver expects the pattern in microseconds
#define MS_IR_SIGNAL

static const std::vector<ConsumerIrFreqRange> consumerirFreqs = {
        {30000, 30000}, {33000, 33000}, {36000, 36000},
        {38000, 38000}, {40000, 40000}, {56000, 56000},
};
