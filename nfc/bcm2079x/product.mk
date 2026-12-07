#
# Copyright (C) 2018 The LineageOS Project
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

# NFC
$(call inherit-product, device/samsung/hlte-common/nfc/product.mk)

PRODUCT_PACKAGES += \
    android.hardware.nfc@1.0-impl \
    android.hardware.nfc@1.0-service \
    nfc_nci.bcm2079x.default

# The stock passthrough impl loads hw module "nfc_nci"; libhardware picks the variant from
# ro.hardware.nfc_nci, so this selects nfc_nci.bcm2079x.default.so.
PRODUCT_VENDOR_PROPERTIES += \
    ro.hardware.nfc_nci=bcm2079x.default

# libnfc-nci.conf is read by both the HAL and the NFC stack; the HAL then adds
# libnfc-nci-<chip id>.conf for the chip it finds (20791b04 or 20791b05).
PRODUCT_COPY_FILES += \
    device/samsung/hlte-common/nfc/bcm2079x/libnfc-nci.conf:$(TARGET_COPY_OUT_VENDOR)/etc/libnfc-nci.conf \
    device/samsung/hlte-common/nfc/bcm2079x/libnfc-brcm-20791b04.conf:$(TARGET_COPY_OUT_VENDOR)/etc/libnfc-nci-20791b04.conf \
    device/samsung/hlte-common/nfc/bcm2079x/libnfc-brcm-20791b05.conf:$(TARGET_COPY_OUT_VENDOR)/etc/libnfc-nci-20791b05.conf
