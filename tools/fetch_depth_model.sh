#!/usr/bin/env bash
# Downloads the monocular depth model used by run_camera.py (M2 camera tie-breaker).
#
# DepthAnything-V2-small, int8-quantized ONNX (~27 MB) -- well under the 200 MB pretrained
# model budget. It must be present offline at scoring time, so fetch it before scoring (or
# bake it into the image); run_camera.py errors clearly if it is missing.
set -euo pipefail

URL="https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/main/onnx/model_quantized.onnx"
SHA256=fcf51f1b230362b28690bb9d1809bf0431f29cad20534e3f589bd7285547f20d
DEST="$(dirname "$0")/../models/depth_anything_v2_small_quantized.onnx"

mkdir -p "$(dirname "$DEST")"

if [ -f "$DEST" ] && echo "$SHA256  $DEST" | sha256sum -c --status; then
    echo "depth model already present and matches the checksum"
    exit 0
fi

# A progress bar is worth having at a prompt and is noise in a CI log, where
# curl draws it to a redirected stderr one line per refresh.
[ -t 2 ] && PROGRESS=--progress-bar || PROGRESS=-sS

echo "downloading DepthAnything-V2-small (~27 MB) ..."
curl -fL "$PROGRESS" -o "$DEST" "$URL"

echo "$SHA256  $DEST" | sha256sum -c -
echo "depth model ready at $DEST"