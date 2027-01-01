#!/bin/sh
# Build the optional in-process backends from a checkout. Wheel directories
# only supply headers and native dynamic libraries. No interpreter is linked.
set -eu
cd "$(dirname "$0")/.."
if [ "$(uname -s)" != Darwin ] || [ "$(uname -m)" != arm64 ]; then
    echo "The full configuration requires Apple Silicon macOS." >&2
    exit 2
fi
fetch=0
tts=1
for arg in "$@"; do
    case "$arg" in
        --fetch) fetch=1 ;;
        --no-tts) tts=0 ;;
        *) echo "Usage: sh native/build_macos.sh [--fetch] [--no-tts]" >&2; exit 2 ;;
    esac
done

python_bin="./.venv/bin/python"
if [ ! -x "$python_bin" ]; then
    echo "Run uv sync --locked --extra mlx (add --extra tts for MOSS), or configure CMake with local SDKs." >&2
    exit 1
fi
site=$("$python_bin" -c 'from importlib.metadata import distribution
from pathlib import Path
import sys
dependencies = [("mlx","0.33.0")]
if sys.argv[1] == "1":
    dependencies.append(("onnxruntime","1.32.0"))
for name,expected in dependencies:
    if distribution(name).version != expected:
        raise SystemExit("Expected "+name+" "+expected+" from uv.lock")
print(Path(distribution("mlx").locate_file("")).resolve())' "$tts")
deps="$PWD/build/native-deps"
mkdir -p "$deps"
verify_file() {
    [ -f "$1" ] && [ "$(shasum -a 256 "$1" | cut -d ' ' -f1)" = "$2" ]
}
fetch_file() {
    if verify_file "$1" "$2"; then return; fi
    if [ "$fetch" != 1 ]; then
        echo "Missing or mismatched $1. Use --fetch to obtain pinned build dependencies." >&2
        exit 1
    fi
    curl --fail --silent --show-error --location --retry 2 --max-time 180 \
        --proto '=https' "$3" --output "$1.part"
    verify_file "$1.part" "$2" || { echo "Checksum failed for $1" >&2; exit 1; }
    mv "$1.part" "$1"
}
fetch_file "$deps/civetweb-1.16.tar.gz" \
    f0e471c1bf4e7804a6cfb41ea9d13e7d623b2bcc7bc1e2a4dd54951a24d60285 \
    https://codeload.github.com/civetweb/civetweb/tar.gz/refs/tags/v1.16
tar -xzf "$deps/civetweb-1.16.tar.gz" -C "$deps" civetweb-1.16/include \
    civetweb-1.16/src civetweb-1.16/LICENSE.md

build_runtime() {
    dir=$1
    shift
    cmake -S native -B "$dir" -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON \
        -DVOX_MLX=ON -DCMAKE_PREFIX_PATH="$site/mlx" \
        -DVOX_SERVER=ON -DCIVETWEB_ROOT="$deps/civetweb-1.16" "$@"
    cmake --build "$dir" --parallel 4
    ctest --test-dir "$dir" --output-on-failure
}

if [ "$tts" = 0 ]; then
    build_runtime build/native-no-tts -DVOX_MOSS=OFF
    exit 0
fi

ort="$deps/onnxruntime"
mkdir -p "$ort/include" "$ort/lib"
headers=https://raw.githubusercontent.com/microsoft/onnxruntime/v1.32.0/include/onnxruntime/core/session
while read -r hash file; do
    fetch_file "$ort/include/$file" "$hash" "$headers/$file"
done <<'HEADERS'
4a8df643e1667147db6a9de16570aac452cc17fb2423984530c964363d6ff5f8 onnxruntime_c_api.h
ff6d027e767d8249942c075789aedbb0a2bbeef826cb87064a276c5abf4fa265 onnxruntime_cxx_api.h
58f9c4ca7a329fc398743fde87bfa16d3f768f0de6c30fca5532c2787a9dbeb0 onnxruntime_cxx_inline.h
7ca769301114baeb8cb7e0aed901b44a0b3726079fd908daada68fb47bd33bb2 onnxruntime_ep_c_api.h
5ce3b054e798eced8d14f5b86e98692fd33470463f96194ce0700a2d53dd8721 onnxruntime_error_code.h
88b242845d25981633a0bbd1c148e273cf8bfb016ea3f57c4af41a06530f72b0 onnxruntime_float16.h
HEADERS
library="$site/onnxruntime/capi/libonnxruntime.1.32.0.dylib"
test -f "$library"
ln -sfn "$library" "$ort/lib/libonnxruntime.1.dylib"
ln -sfn libonnxruntime.1.dylib "$ort/lib/libonnxruntime.dylib"

# Version 0.2.1 includes the C++ dependencies in the official source tree.
fetch_file "$deps/sp-0.2.1.tgz" \
    8138cec27c2f2282f4a34d9a016e3374cd40e5c6e9cb335063db66a0a3b71fad \
    https://files.pythonhosted.org/packages/15/15/2e7a025fc62d764b151ae6d0f2a92f8081755ebe8d4a64099accc6f77ba6/sentencepiece-0.2.1.tar.gz
sp="$deps/sentencepiece-0.2.1/sentencepiece"
if [ ! -f "$sp/CMakeLists.txt" ]; then tar -xzf "$deps/sp-0.2.1.tgz" -C "$deps"; fi
cmake -S "$sp" -B "$deps/sp1" -DCMAKE_BUILD_TYPE=Release -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
    -DSPM_ENABLE_SHARED=OFF -DSPM_ENABLE_TCMALLOC=OFF -DSPM_BUILD_TEST=OFF \
    -DSPM_ABSL_PROVIDER=internal -DSPM_USE_BUILTIN_PROTOBUF=ON
cmake --build "$deps/sp1" --target sentencepiece-static --parallel 4
build_runtime build/native-full -DVOX_MOSS=ON \
    -DORT_INCLUDE="$ort/include" -DORT_LIBRARY="$ort/lib/libonnxruntime.dylib" \
    -DSPM_INCLUDE="$sp/src" -DSPM_LIBRARY="$deps/sp1/src/libsentencepiece.a"
