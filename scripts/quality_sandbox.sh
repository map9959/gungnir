#!/bin/bash
# Run from the repository root. Input: one C++ translation unit on stdin.
# No host output directory or network is mounted into the sandbox.
set -eu
ulimit -c 0
exec /usr/bin/timeout -k 1 12 /usr/bin/prlimit --as=536870912 --cpu=6 \
    --fsize=8388608 --nofile=64 -- /usr/bin/bwrap \
    --die-with-parent --unshare-all --unshare-user --disable-userns --new-session --cap-drop ALL \
    --clearenv --setenv PATH /usr/bin --setenv HOME /tmp \
    --ro-bind /usr /usr --symlink usr/bin /bin --symlink usr/lib /lib \
    --symlink usr/lib64 /lib64 --dev /dev --size 67108864 --tmpfs /tmp \
    --chdir /tmp -- /bin/bash -ec '
        ulimit -u 128
        /usr/bin/g++ -std=c++17 -O0 -x c++ -o answer - <&0 2>compile.log || exit 65
        ulimit -f 16
        ulimit -t 2
        ulimit -v 131072
        (ulimit -u 1; exec ./answer </dev/null >result 2>/dev/null) || exit 66
        /usr/bin/cat result
    '
