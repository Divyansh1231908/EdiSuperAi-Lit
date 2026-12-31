#!/usr/bin/env bash
# Renders the 12 s, 60 fps loop. Needs gcc and ffmpeg.
set -euo pipefail
cd "$(dirname "$0")"
W=${W:-1080} H=${H:-2400} N=${N:-720} FPS=${FPS:-60}
bin=$(mktemp); trap 'rm -f "$bin"' EXIT
gcc -O3 -march=native -ffast-math -fopenmp src/blackhole.c -o "$bin" -lm
"$bin" "$W" "$H" "$N" | ffmpeg -v error -y -f rawvideo -pix_fmt rgb24 -s "${W}x${H}" -r "$FPS" -i - \
  -vf "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p" -an \
  -c:v libx264 -preset slow -crf 17 -maxrate 30M -bufsize 30M -profile:v high -bf 2 \
  -colorspace bt709 -color_primaries bt709 -color_trc bt709 -color_range tv \
  -movflags +faststart black-hole-live-wallpaper.mp4
"$bin" "$W" "$H" "$N" 0 | ffmpeg -v error -y -f rawvideo -pix_fmt rgb24 -s "${W}x${H}" -i - -frames:v 1 black-hole-still.png
