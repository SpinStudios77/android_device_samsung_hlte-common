/*
 * Copyright (C) 2026 The LineageOS Project
 *
 * SPDX-License-Identifier: Apache-2.0
 */

/*
 * libsec-ril.so (List::InitList and others) calls pthread_mutexattr_settype()
 * on a stack pthread_mutexattr_t that was never pthread_mutexattr_init()ed;
 * the blob does not import pthread_mutexattr_init at all. Whether the result
 * is the intended recursive mutex then depends on stack garbage: with a stray
 * shared/protocol bit, bionic's pthread_mutex_init() returns EINVAL and the
 * zeroed (normal) mutex deadlocks on the list's nested lock. On this device
 * that hangs RIL init in PowerManager::Initialize and the radio stays
 * UNAVAILABLE.
 *
 * blob_fixup renames the blob's pthread_mutexattr_settype import to this
 * function, which initializes the attr first. That is always correct here
 * because no caller in the blob initializes it.
 */

#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>

int shim_secril_mutexattr_settype(pthread_mutexattr_t* attr, int type) {
    pthread_mutexattr_init(attr);
    return pthread_mutexattr_settype(attr, type);
}

/*
 * libsec-ril.so imports android_atomic_release_cas(), an old libcutils
 * function that no longer exists. Same semantics as the removed
 * <cutils/atomic.h> version: returns 0 when *ptr was old_value and has been
 * replaced by new_value (release ordering), non-zero otherwise.
 */
int android_atomic_release_cas(int32_t old_value, int32_t new_value, volatile int32_t* ptr) {
    atomic_int_least32_t* a = (atomic_int_least32_t*)ptr;
    return !atomic_compare_exchange_strong_explicit(a, &old_value, new_value,
                                                    memory_order_release, memory_order_relaxed);
}
