# ASTRAL AGE — The Starbearer's Passage

[![make.fun](https://make.fun/badge/u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c.svg)](https://make.fun/bounty/u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c)
[![rank](https://make.fun/badge/u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c/shelbyxxx1/astral-age-sprint/rank.svg)](https://make.fun/bounty/u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c)
[![reward](https://make.fun/badge/u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c/shelbyxxx1/astral-age-sprint/reward.svg)](https://make.fun/bounty/u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c)

A forty-second, eight-tableau New Age space fantasy: a gold-hooded Starbearer carries a four-point star through a chrome portal, a moonlit causeway, a waking halo, a crystal grove, a city above the clouds, an encounter with a constellation leviathan, and the final threshold into a nebula sunrise. Deep violet skies, turquoise mist, liquid-metal monuments and turning celestial sigils recall an imaginary 1980s cosmic record sleeve. Every image, character, animation and sound is synthesized locally from original procedural geometry and deterministic noise; there are no downloaded assets, real people, brands, sampled music or generative service dependencies. An original stereo score layers slow-attack harmonic pads, soft bell arpeggios and a gentle sub pulse. Each shot lasts five seconds, with 0.4-second dissolves centered on the cuts, so every judged midpoint is an unobstructed, distinct composition.

## Regenerate

Requires Python 3, Pillow, NumPy, FFmpeg with libx264/AAC, and the locally installed DejaVu fonts. No network access or downloads are needed. Run from this repository:

```sh
python3 make_video.py
D=$(ffprobe -v error -show_entries format=duration -of csv=p=0 video.mp4)
for i in 0 1 2 3 4 5 6 7; do
  T=$(awk -v i=$i -v d="$D" 'BEGIN { printf "%.3f", (i + 0.5) * d / 8 }')
  ffmpeg -v error -y -ss "$T" -i video.mp4 -frames:v 1 -vf "scale=248:441:force_original_aspect_ratio=decrease,pad=248:441:(ow-iw)/2:(oh-ih)/2:black" still-$i.png
done
ffmpeg -v error -y -i still-%d.png -vf "tile=4x2:padding=4:color=black" -frames:v 1 -q:v 3 keyframes.jpg
rm still-*.png
```

The renderer streams exactly 960 RGB frames (720 × 1280, 24 fps) to FFmpeg, using H.264 CRF 20 / medium / yuv420p and AAC 128k from a synthesized 22050 Hz stereo WAV. It writes `video.mp4` with faststart; temporary audio is automatically removed. To inspect the eight midpoint compositions without rendering the film, run `python3 make_video.py --preview-dir /tmp/astral-age-previews`. The 1004 × 886 contact sheet is extracted from the actual encoded film, not from separate artwork. If it exceeds 1 MiB, repeat the final FFmpeg tile command before removing the stills, changing `-q:v 3` to `-q:v 8`.

## Entry

`main.py` uses only the Python standard library. It copies `keyframes.jpg` byte-for-byte to `$MAKEFUN_OUTPUT_DIR/entry.png` (default `/output/entry.png`) and prints that path, as required by the bounty's image entrypoint contract.

```sh
MAKEFUN_OUTPUT_DIR=/tmp/astral-age-output python3 main.py
```

Initialized with the official kit and MIT license before any entry source was written. Freshness anchor: `b132942480e088107081b990efbf94a64018dde8`, drand quicknet round `34639613`. The signed provenance is preserved in `.makefun/freshness.json`. This repository is an entry bundle only; it does not submit itself.
