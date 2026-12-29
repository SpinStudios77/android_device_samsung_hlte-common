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
    nfc_nci.pn547

# The stock passthrough impl loads hw module "nfc_nci"; libhardware picks the variant from
# ro.hardware.nfc_nci, so this selects nfc_nci.pn547.so.
PRODUCT_VENDOR_PROPERTIES += \
    ro.hardware.nfc_nci=pn547

# libnfc-nci.conf is read by Android's NFC part, libnfc-nxp.conf by nfc_nci.pn547
PRODUCT_COPY_FILES += \
    device/samsung/hlte-common/nfc/pn547/libnfc-nci.conf:$(TARGET_COPY_OUT_VENDOR)/etc/libnfc-nci.conf \
    device/samsung/hlte-common/nfc/pn547/libnfc-nxp.conf:$(TARGET_COPY_OUT_VENDOR)/etc/libnfc-nxp.conf
