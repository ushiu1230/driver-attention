#!/usr/bin/env bash
set -euo pipefail
task_tmp=$(mktemp -d)
rec="$task_tmp/C001/001/001"
mkdir -p "$rec"
printf 'Frame,gaze_x,gaze_y\n1,3200,360\n2,3200,360\n3,3200,360\n' > "$rec/sim_gaze_df.csv"
ffmpeg -loglevel error -f lavfi -i color=size=1280x144:rate=30 -frames:v 3 "$rec/rgb.mp4"
cp "$rec/rgb.mp4" "$rec/saliency.mp4"
bash scripts/prepare_dataset.sh "$task_tmp" 1
test -f "$rec/preprocessing.json"
grep -q '"gaze_source_size":\[720,6400\]' "$rec/preprocessing.json"
for kind in rgb saliency; do
    test "$(find "$rec/$kind" -name '*.jpg' | wc -l)" -eq 3
    test "$(ffprobe -v error -select_streams v:0 -show_entries stream=width,height -of csv=p=0 "$rec/$kind/000001.jpg")" = '1120,224'
done
before=$(stat -c %Y "$rec/rgb/000001.jpg")
bash scripts/prepare_dataset.sh "$task_tmp" 1
test "$before" = "$(stat -c %Y "$rec/rgb/000001.jpg")"
echo 'PASS: JPEG dimensions, frame counts, repeat prepare'
