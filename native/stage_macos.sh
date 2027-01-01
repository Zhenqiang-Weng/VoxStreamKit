#!/bin/sh
# Stage a local, relocatable arm64 runtime after build_macos.sh. Never copy
# the interpreter, user audio, build logs, or model weights into the result.
set -eu
cd "$(dirname "$0")/.."
build=build/native-full
if [ "${1:-}" = "--no-tts" ]; then
    build=build/native-no-tts
    shift
fi
if [ "$#" -ne 1 ] || [ -z "$1" ]; then
    echo "Usage: sh native/stage_macos.sh [--no-tts] NEW_DIRECTORY" >&2
    exit 2
fi
site=$(./.venv/bin/python -c 'from importlib.metadata import distribution
print(distribution("mlx").locate_file(""))')
deps=build/native-deps/sentencepiece-0.2.1/sentencepiece
mkdir "$1"
out=$(cd "$1" && pwd)
mkdir "$out/lib" "$out/licenses"
cmake --install "$build" --component VoxTools --prefix "$out"
for binary in vox-live vox-audio vox-translate vox-serve; do
    test -x "$out/bin/$binary"
done
for binary in "$out"/bin/vox-*; do
    # CMake removes build-machine rpaths during install.
    codesign --force --sign - "$binary"
    codesign --verify "$binary"
done
for name in libmlx.dylib libjaccl.dylib mlx.metallib; do
    cp -L "$site/mlx/lib/$name" "$out/lib/"
done
cp LICENSE "$out/licenses/VoxStreamKit.txt"
cp native/RUN.md "$out/README.md"
cp build/native-deps/civetweb-1.16/LICENSE.md "$out/licenses/civetweb.md"
mkdir -p "$out/share/voxstreamkit/web"
cp src/voxstreamkit/web/*.html src/voxstreamkit/web/*.mjs src/voxstreamkit/web/*.css \
    src/voxstreamkit/web/*.js "$out/share/voxstreamkit/web/"
cp examples/fleurs-cmn.wav "$out/share/voxstreamkit/"
cp MEDIA.md "$out/licenses/MEDIA.md"
cp "$site/mlx-0.33.0.dist-info/licenses/LICENSE" "$out/licenses/mlx.txt"
cp "$site/mlx_metal-0.33.0.dist-info/licenses/LICENSE" "$out/licenses/mlx-metal.txt"
if [ "$build" = build/native-full ]; then
    test -x "$out/bin/vox-speak"
    cp -L build/native-deps/onnxruntime/lib/libonnxruntime.1.dylib "$out/lib/"
    cp "$site/onnxruntime/LICENSE" "$out/licenses/onnxruntime.txt"
    cp "$site/onnxruntime/ThirdPartyNotices.txt" "$out/licenses/onnxruntime-ThirdPartyNotices.txt"
    cp "$deps/LICENSE" "$out/licenses/sentencepiece.txt"
    for dep in absl darts_clone esaxx protobuf-lite; do
        cp "$deps/third_party/$dep/LICENSE" "$out/licenses/sentencepiece-$dep.txt"
    done
fi
"$out/bin/vox-live" --help
"$out/bin/vox-serve" --help
du -sh "$out"
