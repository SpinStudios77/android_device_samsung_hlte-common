#!/bin/bash
# Builds the driver program for the PC and runs it against a simulated chip.
# Usage: tests/run.sh [-v]    (inside of a LineageOS source tree, -v shows the program's log)
#   SANITIZE="thread address,undefined"   mistakes that the compiler looks for (default: both)
here=$(cd "$(dirname "$0")/.." && pwd)
top=${ANDROID_BUILD_TOP:-$(cd "$here/../../../../../.." && pwd)}
config=${CONFIG:-$here/../libnfc-nxp.conf}
work=$(mktemp -d)
result=0
for sanitize in ${SANITIZE:-thread address,undefined}; do
    echo "== $sanitize"
    g++ -std=c++20 -g -O1 -Wall -Wextra -Wno-missing-field-initializers -fsanitize=$sanitize \
        -I"$top/hardware/libhardware/include" -I"$top/system/logging/liblog/include" \
        -I"$top/system/core/libcutils/include" -I"$top/system/core/libsystem/include" \
        "$here"/{ChipConfig,ChipPort,NciFilter,Pn547Hal}.cpp "$here"/tests/pn547_hal_test.cpp \
        -o "$work/test" -lpthread && setarch -R "$work/test" "$config" "$@" || result=1
done
rm -r "$work"
exit $result
