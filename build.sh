#!/usr/bin/env bash
# Renders the 12 s, 60 fps loop. Needs gcc and ffmpeg.
set -euo pipefail
cd "$(dirname "$0")"
W=${W:-1080} H=${H:-2400} N=${N:-720} FPS=${FPS:-60} OUT=${OUT:-.}
bin=$(mktemp); trap 'rm -f "$bin"' EXIT
gcc -O3 -march=native -ffast-math -fopenmp src/blackhole.c -o "$bin" -lm
"$bin" "$W" "$H" "$N" | ffmpeg -v error -y -f rawvideo -pix_fmt rgb24 -s "${W}x${H}" -r "$FPS" -i - \
  -map 0:v -vf "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p" -an \
  -c:v libx264 -preset medium -crf 16 -g "$N" -sc_threshold 0 -aq-mode 3 -maxrate 30M -bufsize 30M -profile:v high -bf 2 \
  -colorspace bt709 -color_primaries bt709 -color_trc bt709 -color_range tv \
  -movflags +faststart "$OUT/black-hole-live-wallpaper.mp4" \
  -map 0:v -frames:v 1 "$OUT/black-hole-still.png"
