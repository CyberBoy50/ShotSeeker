# ShotSeeker

**Shot-by-shot video analyser with a FleetZone Shorts mode.**

ShotSeeker reverse-engineers any video shot by shot: it finds every cut,
describes each shot (start/end, duration, dominant colour, brightness),
measures the pacing of the whole edit, and — in FleetZone Shorts mode —
scores each segment for Shorts potential and suggests the top 3–5
Shorts-ready clips with titles and hooks in the FleetZone style
(Hindi voiceover, English captions, vertical 9:16).

> **Use it only on videos you own or have rights to use.** ShotSeeker is
> an analysis tool, not a downloader — point it at your own footage,
> your own edits, or clips you have permission to study.

## What it does

| Command | What it does |
|---|---|
| `analyse <video>` | Detect shots (scene cuts) and list each one with start/end time, duration, dominant colour and brightness, plus pacing stats and Shorts suggestions |
| `shorts <video> [--top N]` | FleetZone Shorts mode: score every 15–60 s segment for Shorts potential (hook in the first 2 s, motion, duration, vertical framing) and output the top N segments with suggested titles/hooks |
| `summary <video>` | Overall pacing stats only: shots per minute, avg/longest/shortest shot |
| `--format json\|text` | Machine-readable JSON or human-readable text (default: text) |
| `--frames-json FILE` | Analyse from a saved ffprobe/scene JSON instead of a video file — works with no ffmpeg at all |

Scoring (0–100) for a Shorts segment: 30 pts duration (15–60 s ideal),
25 pts hook (a short punchy first shot), 25 pts motion (visual change
between shots), 20 pts pacing (shots per minute inside the segment).

## Install

```bash
git clone <your-repo>/ShotSeeker
cd ShotSeeker
python3 shotseeker.py --version   # ShotSeeker 1.0.0
```

**Requirements:** Python 3.10+ only. No Python packages to install.

**Optional, recommended:** `ffmpeg` + `ffprobe` (free) for reading real
video files:

```bash
sudo apt install ffmpeg     # Debian / Ubuntu / Kali
brew install ffmpeg         # macOS
```

OpenCV (`cv2`) is **not** required — ShotSeeker never uses it. If ffmpeg
is missing, the tool says so clearly and refuses gracefully instead of
crashing; you can still analyse from a `--frames-json` file.

## Usage

```bash
# 1. Full shot-by-shot breakdown
python3 shotseeker.py analyse myvideo.mp4

# 2. FleetZone Shorts mode — top 5 Shorts-ready segments
python3 shotseeker.py shorts myvideo.mp4 --top 5

# 3. Pacing stats only, as JSON
python3 shotseeker.py summary myvideo.mp4 --format json

# 4. Lower the scene threshold to catch subtler cuts (0–1, default 0.4)
python3 shotseeker.py analyse myvideo.mp4 --threshold 0.3

# 5. No ffmpeg on this machine? Analyse from a saved JSON input
python3 shotseeker.py analyse --frames-json fixtures/sample_frames.json
```

### Example output

```text
$ python3 shotseeker.py analyse demo.mp4
ShotSeeker v1.0.0 — demo.mp4
Duration: 6.0s  |  Resolution: 320x240  |  FPS: 10.0  |  Codec: h264
Shots: 2

SHOTS
  #1  0:00.0 - 0:03.0  (3.0s)  red, dark
  #2  0:03.0 - 0:06.0  (3.0s)  blue, very dark

PACING
  Shots per minute: 20.00 (fast — snappy, Shorts-style pacing)
  Avg shot length: 3.00s
  Longest shot: #1, 3.00s (0:00.0 - 0:03.0)
  Shortest shot: #1, 3.00s (0:00.0 - 0:03.0)

FLEETZONE SHORTS — top 1 segments (Hindi voiceover, English captions)
  #1  0:00.0 - 0:06.0  (6.0s)  score 75.0/100
      Title: Ye Scene Dekh Kar Aap Hairan Reh Jayenge!
      Hook: Open on shot 1 (0.0s in) — first 2 seconds must show the payoff, not the setup.
      - duration 6.0s is shorter than the ideal 15s minimum
      - decent hook: first shot is 3.0s
      - high motion/visual change between shots (mean colour shift 357)
      - good Shorts pacing: 20.0 shots/min
      Framing: Landscape source: crop the centre 9:16 slice for Shorts
      (keep the subject centred) or add a blurred background fill.
```

## How it works

1. **Probe** — `ffprobe` reads the video's duration, resolution, FPS and
   codec.
2. **Detect cuts** — `ffmpeg`'s `select='gt(scene,threshold)'` filter with
   `showinfo` reports the timestamp of every scene change.
3. **Sample shots** — the middle frame of each shot is extracted at small
   size and averaged (pure Python, no libraries) into a dominant colour
   and a brightness value.
4. **Score** — consecutive shots are grouped into 15–60 s candidate
   segments (preferring ~30 s) and scored for Shorts potential.
5. **Report** — text or JSON, with pacing stats and FleetZone titles.

No network calls, no paid APIs, no model keys, no telemetry. Everything
runs locally and offline (after ffmpeg is installed).

## Upgrade over the original

ShotSeeker is an original upgrade of the *idea* behind
[rea-video by JuneYaooo](https://github.com/JuneYaooo/rea-video)
(Apache-2.0, ~13.6k GitHub stars as listed in late November 2026) —
reverse-engineer any video shot by shot: filmed, AI-generated or coded,
and how to remake it, with breakdowns in the open VIDEO.md format.
ShotSeeker is **not a copy** of rea-video: all code here was written
from scratch. It improves on the original in the ways that matter for a
small creator channel like FleetZone:

1. **FleetZone Shorts mode built in** — rea-video tells you how a video
   was made; ShotSeeker tells you which 15–60 s slices of it are worth
   turning into a Short, with a 0–100 score, reasons, and ready hook
   titles (Hindi voiceover, English captions).
2. **Zero dependencies beyond ffmpeg** — rea-video runs as an agent skill
   and leans on a vision model for its verdicts. ShotSeeker's core is a
   deterministic local engine: Python 3.10+ standard library only, no
   model key, no cloud, no cost, no OpenCV.
3. **Works without ffmpeg too** — `--frames-json` input lets you analyse
   from saved ffprobe/scene JSON on any machine, which also makes the
   whole tool unit-testable without a single real video file.
4. **Pacing stats as a first-class output** — shots per minute, average /
   longest / shortest shot, and a plain-language pace label, so you can
   compare the rhythm of any reference edit against your own.
5. **Vertical-framing notes** — every Shorts suggestion says whether the
   source is already portrait or needs a centre 9:16 crop.

## Tests

```bash
python3 -m unittest test_shotseeker -v
# 53 tests, all passing
```

Most tests run on synthetic frame data and the fixtures in `fixtures/`
(`sample_ffprobe.json`, `sample_showinfo.txt`, `sample_frames.json`) —
no real video file needed. Two live tests generate a tiny video with
ffmpeg when it is installed and skip automatically otherwise.

## License

Apache-2.0 — see [LICENSE](LICENSE). Copyright 2026 Jahanzaib Yousaf.
