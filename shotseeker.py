#!/usr/bin/env python3
"""
ShotSeeker v1.0.0 — Shot-by-shot video analyser with a FleetZone Shorts mode.

An original upgrade of the *idea* behind rea-video (JuneYaooo/rea-video,
Apache-2.0, https://github.com/JuneYaooo/rea-video) — reverse-engineer any
video shot by shot. ShotSeeker is NOT a copy of rea-video: it is original
code written from scratch, and it is built for a different job:

  * SHOT DETECTION with nothing but free tools: ffprobe/ffmpeg scene
    detection when they are installed, or a --frames-json input (ffprobe
    scene JSON / sampled-frame data) when they are not. No paid API, no
    cloud, no model key. Works without OpenCV entirely.
  * PER-SHOT FACTS: start/end time, duration, dominant colour and
    brightness, sampled from the middle frame of each shot.
  * FLEETZONE SHORTS MODE: scores every shot/segment for Shorts potential
    (hook in the first 2 seconds, motion, 15-60 s duration, vertical
    framing) and returns the top 3-5 Shorts-ready segments with suggested
    titles/hooks in the FleetZone style (Hindi voiceover, English
    captions).
  * PACING STATS: shots per minute, average/longest/shortest shot.

USAGE — analyse videos you own or have rights to use only.

    python3 shotseeker.py analyse <video> [--format json|text]
    python3 shotseeker.py shorts  <video> [--top N] [--format json|text]
    python3 shotseeker.py summary <video> [--format json|text]

    Any subcommand also accepts --frames-json FILE to analyse from a
    saved ffprobe/scene JSON instead of a real video file (useful for
    testing, and for machines without ffmpeg).

    python3 shotseeker.py analyse video.mp4 --threshold 0.35
    python3 shotseeker.py shorts video.mp4 --top 5 --format json
"""

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

VERSION = "1.0.0"

FFMPEG_MISSING_MSG = (
    "ffmpeg/ffprobe not found on this machine. ShotSeeker needs ffmpeg "
    "and ffprobe to read a real video file. Install them "
    "(e.g. 'sudo apt install ffmpeg') or analyse from a saved JSON input "
    "instead: shotseeker.py analyse --frames-json FILE"
)
OPENCV_NOTE = (
    "OpenCV (cv2) is NOT required. ShotSeeker uses ffmpeg/ffprobe, which "
    "are free, and falls back to --frames-json input when they are absent."
)

# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class ToolError(Exception):
    """A user-facing error: print the message, exit non-zero, never crash."""


# ---------------------------------------------------------------------------
# Pure helpers (no ffmpeg needed — fully unit-testable)
# ---------------------------------------------------------------------------

SHOWINFO_TIME_RE = re.compile(r"pts_time:([0-9]+(?:\.[0-9]+)?)")
SHOWINFO_SCORE_RE = re.compile(r"mean_score:([0-9]+(?:\.[0-9]+)?)")


def parse_showinfo(text):
    """Parse ffmpeg showinfo stderr into a sorted list of cut times (seconds).

    ffmpeg is run with: -vf "select='gt(scene,THRESH)',showinfo"
    Every selected frame prints one showinfo line carrying its pts_time,
    which is the moment the new shot starts. The first line (t ~ 0) is the
    start of the video, not a cut, so it is dropped.
    """
    times = []
    for line in text.splitlines():
        m = SHOWINFO_TIME_RE.search(line)
        if m:
            try:
                times.append(float(m.group(1)))
            except ValueError:
                continue
    times = sorted(set(times))
    # Drop a cut at (or essentially at) time zero: that is the first frame.
    times = [t for t in times if t > 0.05]
    return times


def parse_ffprobe_json(text):
    """Parse ffprobe -show_format -show_streams JSON into metadata.

    Returns a dict with duration (float seconds), width, height, fps,
    codec_name and format_name. Missing fields fall back to None/0.0.
    Raises ToolError on invalid JSON or on ffprobe's own error payload.
    """
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ToolError("Could not parse ffprobe output as JSON: %s" % exc)
    if not isinstance(data, dict):
        raise ToolError("Unexpected ffprobe output: expected a JSON object.")
    streams = data.get("streams") or []
    video = None
    for stream in streams:
        if isinstance(stream, dict) and stream.get("codec_type") == "video":
            video = stream
            break
    if video is None and streams:
        video = streams[0] if isinstance(streams[0], dict) else None
    fmt = data.get("format") or {}
    duration = 0.0
    for src in (fmt.get("duration"), (video or {}).get("duration")):
        if src is not None:
            try:
                duration = float(src)
                break
            except (TypeError, ValueError):
                continue
    fps = 0.0
    if video is not None:
        rate = video.get("avg_frame_rate") or video.get("r_frame_rate") or ""
        if isinstance(rate, str) and "/" in rate:
            num, den = rate.split("/", 1)
            try:
                fps = float(num) / float(den) if float(den) else 0.0
            except (TypeError, ValueError, ZeroDivisionError):
                fps = 0.0
    return {
        "duration": duration,
        "width": int(video.get("width") or 0) if video else 0,
        "height": int(video.get("height") or 0) if video else 0,
        "fps": round(fps, 3),
        "codec": (video or {}).get("codec_name") or "",
        "format": fmt.get("format_name") or "",
    }


def shots_from_cuts(cuts, duration):
    """Turn cut times + total duration into a shot list.

    cuts: sorted list of times (seconds) where a new shot starts.
    Returns a list of dicts: {index, start, end, duration}. A video with
    no cuts is a single shot. Cuts outside (0, duration) are ignored and
    duplicate/near-duplicate cuts (< 0.1 s apart) are merged.
    """
    if duration <= 0:
        raise ToolError("Video duration must be greater than zero.")
    bounds = [0.0]
    for cut in sorted(cuts):
        if 0.05 < cut < duration - 0.05 and cut - bounds[-1] >= 0.1:
            bounds.append(round(float(cut), 3))
    bounds.append(round(float(duration), 3))
    shots = []
    for i in range(len(bounds) - 1):
        start, end = bounds[i], bounds[i + 1]
        if end - start < 0.05:
            continue
        shots.append({
            "index": len(shots) + 1,
            "start": round(start, 3),
            "end": round(end, 3),
            "duration": round(end - start, 3),
        })
    if not shots:  # extremely short video: one shot covering everything
        shots.append({"index": 1, "start": 0.0, "end": round(duration, 3),
                      "duration": round(duration, 3)})
    return shots


def mean_rgb_from_raw(raw, width, height, max_samples=4096):
    """Average RGB from raw rgb24 frame bytes (ffmpeg -pix_fmt rgb24).

    Samples pixels on a stride so huge frames stay fast. Returns
    (r, g, b) ints 0-255, or None when the buffer is too short.
    """
    if not raw or width <= 0 or height <= 0:
        return None
    needed = width * height * 3
    if len(raw) < needed:
        return None
    total = width * height
    step = max(1, total // max_samples)
    r_sum = g_sum = b_sum = count = 0
    for i in range(0, total, step):
        off = i * 3
        r_sum += raw[off]
        g_sum += raw[off + 1]
        b_sum += raw[off + 2]
        count += 1
    if count == 0:
        return None
    return (r_sum // count, g_sum // count, b_sum // count)


def brightness_of(rgb):
    """Perceived brightness 0-255 (luma) for an (r, g, b) tuple."""
    if rgb is None:
        return None
    r, g, b = rgb
    return round(0.2126 * r + 0.7152 * g + 0.0722 * b, 1)


def brightness_label(brightness):
    """Human label for a brightness value."""
    if brightness is None:
        return "unknown"
    if brightness < 40:
        return "very dark"
    if brightness < 85:
        return "dark"
    if brightness < 160:
        return "mid-tone"
    if brightness < 210:
        return "bright"
    return "very bright"


def dominant_colour_name(rgb):
    """Name the dominant colour of an (r, g, b) tuple.

    Buckets: near-grey (low saturation) first, then the strongest channel
    / channel pair. Pure, deterministic, no libraries needed.
    """
    if rgb is None:
        return "unknown"
    r, g, b = (int(v) for v in rgb)
    mx, mn = max(r, g, b), min(r, g, b)
    if mx - mn < 18:  # near-grey
        if mx < 40:
            return "black"
        if mx > 225:
            return "white"
        return "grey"
    if r >= g and r >= b:
        if g > 150 and b < 110:
            return "yellow"
        if b > 150 and g < 110:
            return "magenta"
        return "red"
    if g >= r and g >= b:
        if r > 150 and b < 110:
            return "yellow"
        if b > 150 and r < 110:
            return "cyan"
        return "green"
    if b >= r and b >= g:
        if r > 150 and g < 110:
            return "magenta"
        if g > 150 and r < 110:
            return "cyan"
        return "blue"


def colour_distance(a, b):
    """Euclidean distance between two RGB tuples (0-~441)."""
    if a is None or b is None:
        return 0.0
    return round(math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b))), 1)


def pacing_stats(shots):
    """Overall pacing stats for a shot list."""
    if not shots:
        raise ToolError("No shots to summarise.")
    durations = [s["duration"] for s in shots]
    total = round(sum(durations), 3)
    count = len(shots)
    avg = round(total / count, 3)
    longest = max(shots, key=lambda s: s["duration"])
    shortest = min(shots, key=lambda s: s["duration"])
    spm = round(count / (total / 60.0), 2) if total > 0 else 0.0
    if spm < 4:
        pace_label = "slow — long takes, calm pacing"
    elif spm <= 12:
        pace_label = "moderate — typical talking-head / vlog pacing"
    elif spm <= 25:
        pace_label = "fast — snappy, Shorts-style pacing"
    else:
        pace_label = "very fast — rapid cuts, high-energy edit"
    return {
        "shot_count": count,
        "total_duration": total,
        "shots_per_minute": spm,
        "avg_shot_length": avg,
        "longest_shot": {"index": longest["index"],
                         "duration": longest["duration"],
                         "start": longest["start"], "end": longest["end"]},
        "shortest_shot": {"index": shortest["index"],
                          "duration": shortest["duration"],
                          "start": shortest["start"],
                          "end": shortest["end"]},
        "pace_label": pace_label,
    }


# ---------------------------------------------------------------------------
# Shorts scoring (FleetZone mode)
# ---------------------------------------------------------------------------

SHORTS_MIN = 15.0
SHORTS_MAX = 60.0

HOOK_TITLES = [
    "Ye Scene Dekh Kar Aap Hairan Reh Jayenge!",
    "30 Second Mein Poori Kahani Badal Gayi!",
    "Is Clip Ko Miss Mat Karna — End Tak Dekho!",
    "Viral Hone Wala Moment — Aap Bhi Dekho!",
    "Ye Wala Shot Sabse Best Hai — Dekho Kyun!",
    "Sirf 60 Second — Phir Bhi Dil Jeet Liya!",
]


def framing_note(width, height):
    """Vertical-friendliness note for a Shorts (9:16) output."""
    if not width or not height:
        return "Framing unknown — check the source resolution before cropping."
    if height > width:
        return ("Vertical-friendly: already portrait, ready for Shorts "
                "with minimal cropping.")
    if width == height:
        return ("Square source: crop or pillarbox to 9:16 for Shorts, "
                "keep the subject centred.")
    return ("Landscape source: crop the centre 9:16 slice for Shorts "
            "(keep the subject centred) or add a blurred background fill.")


def score_segment(segment_shots, width=0, height=0):
    """Score one candidate segment (a list of consecutive shots) 0-100.

    30 pts duration (15-60 s ideal), 25 pts hook (short punchy first
    shot), 25 pts motion (colour/brightness change between shots),
    20 pts pacing (shots-per-minute inside the segment).
    Returns (score, reasons list).
    """
    if not segment_shots:
        return 0.0, ["empty segment"]
    duration = round(sum(s["duration"] for s in segment_shots), 3)
    reasons = []

    # Duration — 30 pts
    if SHORTS_MIN <= duration <= SHORTS_MAX:
        duration_score = 30.0
        reasons.append("duration %.1fs is in the ideal 15-60s Shorts range"
                       % duration)
    elif duration < SHORTS_MIN:
        duration_score = 30.0 * (duration / SHORTS_MIN)
        reasons.append("duration %.1fs is shorter than the ideal 15s "
                       "minimum" % duration)
    else:
        duration_score = max(0.0, 30.0 - (duration - SHORTS_MAX) * 0.5)
        reasons.append("duration %.1fs is longer than the ideal 60s "
                       "maximum — trim it" % duration)

    # Hook — 25 pts: a short first shot grabs attention in the first 2s
    first = segment_shots[0]["duration"]
    if first <= 2.0:
        hook_score = 25.0
        reasons.append("strong hook: first shot is only %.1fs" % first)
    elif first <= 4.0:
        hook_score = 18.0
        reasons.append("decent hook: first shot is %.1fs" % first)
    else:
        hook_score = 10.0
        reasons.append("weak hook: first shot runs %.1fs — open with a "
                       "faster cut" % first)

    # Motion — 25 pts: colour distance between consecutive shot mid-frames
    diffs = []
    for a, b in zip(segment_shots, segment_shots[1:]):
        ra, rb = a.get("rgb"), b.get("rgb")
        if ra is not None and rb is not None:
            diffs.append(colour_distance(ra, rb))
    if diffs:
        mean_diff = sum(diffs) / len(diffs)
        motion_score = min(25.0, mean_diff / 10.0)
        if mean_diff >= 150:
            reasons.append("high motion/visual change between shots "
                           "(mean colour shift %.0f)" % mean_diff)
        elif mean_diff >= 60:
            reasons.append("moderate visual change between shots "
                           "(mean colour shift %.0f)" % mean_diff)
        else:
            reasons.append("low visual change between shots — mostly "
                           "static framing (mean colour shift %.0f)"
                           % mean_diff)
    else:
        motion_score = 12.0
        reasons.append("single-shot segment: motion could not be measured "
                       "from shot changes")

    # Pacing — 20 pts
    minutes = duration / 60.0 if duration > 0 else 0.0
    spm = len(segment_shots) / minutes if minutes > 0 else 0.0
    if 6 <= spm <= 20:
        pacing_score = 20.0
        reasons.append("good Shorts pacing: %.1f shots/min" % spm)
    elif spm < 6:
        pacing_score = max(4.0, 20.0 * (spm / 6.0))
        reasons.append("slow pacing inside the segment: %.1f shots/min"
                       % spm)
    else:
        pacing_score = max(4.0, 20.0 - (spm - 20.0) * 0.5)
        reasons.append("very fast cutting inside the segment: %.1f "
                       "shots/min" % spm)

    total = round(duration_score + hook_score + motion_score
                  + pacing_score, 1)
    return total, reasons


def build_segments(shots, width=0, height=0):
    """Greedily group consecutive shots into 15-60 s candidate segments.

    A segment grows until it reaches >= 15 s; it stops before exceeding
    60 s unless a single shot already exceeds 60 s (kept whole). Every
    segment is scored, and the list is returned best-first.
    """
    segments = []
    current = []
    current_dur = 0.0
    for shot in shots:
        # Start a new segment once the current one is already a usable
        # Short (>= 15 s) and either adding this shot would pass 60 s,
        # or the current segment is already at the ~30 s sweet spot.
        if current and current_dur >= SHORTS_MIN and (
                current_dur + shot["duration"] > SHORTS_MAX
                or current_dur >= 30.0):
            segments.append(current)
            current, current_dur = [], 0.0
        current.append(shot)
        current_dur += shot["duration"]
    if current:
        segments.append(current)

    scored = []
    for group in segments:
        score, reasons = score_segment(group, width, height)
        scored.append({
            "start": group[0]["start"],
            "end": group[-1]["end"],
            "duration": round(sum(s["duration"] for s in group), 3),
            "shot_count": len(group),
            "shot_indexes": [s["index"] for s in group],
            "score": score,
            "reasons": reasons,
            "framing_note": framing_note(width, height),
        })
    scored.sort(key=lambda s: s["score"], reverse=True)
    return scored


def suggest_title(segment, rank):
    """Deterministic FleetZone-style hook title for a segment."""
    base = HOOK_TITLES[(rank - 1) % len(HOOK_TITLES)]
    return base


def shorts_suggestions(shots, width=0, height=0, top=5):
    """Top N Shorts-ready segments with titles/hooks for FleetZone."""
    if top < 1:
        raise ToolError("--top must be at least 1.")
    segments = build_segments(shots, width, height)
    picked = segments[:top]
    out = []
    for rank, seg in enumerate(picked, start=1):
        out.append({
            "rank": rank,
            "start": seg["start"],
            "end": seg["end"],
            "duration": seg["duration"],
            "shot_count": seg["shot_count"],
            "shot_indexes": seg["shot_indexes"],
            "score": seg["score"],
            "suggested_title": suggest_title(seg, rank),
            "hook": ("Open on shot %d (%.1fs in) — first 2 seconds must "
                     "show the payoff, not the setup."
                     % (seg["shot_indexes"][0], seg["start"])),
            "voiceover": "Hindi voiceover",
            "captions": "English captions",
            "framing_note": seg["framing_note"],
            "reasons": seg["reasons"],
        })
    return out


# ---------------------------------------------------------------------------
# Video access (ffmpeg / ffprobe) — graceful when missing
# ---------------------------------------------------------------------------


def require_ffmpeg():
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        raise ToolError(FFMPEG_MISSING_MSG)


def probe_video(path):
    """ffprobe metadata for a real video file."""
    cmd = ["ffprobe", "-v", "quiet", "-print_format", "json",
           "-show_format", "-show_streams", str(path)]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True,
                              timeout=60)
    except subprocess.TimeoutExpired:
        raise ToolError("ffprobe timed out reading %s" % path)
    except OSError as exc:
        raise ToolError("Could not run ffprobe: %s" % exc)
    if proc.returncode != 0:
        raise ToolError("ffprobe could not read %s — is it a valid video "
                        "file? (%s)" % (path, proc.stderr.strip()[:200]))
    meta = parse_ffprobe_json(proc.stdout)
    if meta["duration"] <= 0:
        raise ToolError("ffprobe found no duration for %s — not a readable "
                        "video file." % path)
    return meta


def detect_cuts(path, threshold=0.4):
    """Scene-cut times via ffmpeg's scene filter + showinfo."""
    if not (0.0 < threshold < 1.0):
        raise ToolError("--threshold must be between 0 and 1.")
    filt = "select='gt(scene,%.3f)',showinfo" % threshold
    cmd = ["ffmpeg", "-v", "info", "-i", str(path), "-vf", filt,
           "-f", "null", "-"]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True,
                              timeout=600)
    except subprocess.TimeoutExpired:
        raise ToolError("ffmpeg scene detection timed out on %s" % path)
    except OSError as exc:
        raise ToolError("Could not run ffmpeg: %s" % exc)
    return parse_showinfo(proc.stderr)


def sample_shot_frame(path, time, width=64, height=64):
    """Mean RGB + brightness of one frame at `time` seconds.

    Returns (rgb tuple, brightness) or (None, None) if the frame cannot
    be read — a single bad frame must never kill the whole analysis.
    """
    cmd = ["ffmpeg", "-v", "error", "-ss", str(time), "-i", str(path),
           "-frames:v", "1", "-vf", "scale=%d:%d" % (width, height),
           "-pix_fmt", "rgb24", "-f", "rawvideo", "-"]
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=60)
    except (subprocess.TimeoutExpired, OSError):
        return None, None
    if proc.returncode != 0 or not proc.stdout:
        return None, None
    rgb = mean_rgb_from_raw(proc.stdout, width, height)
    return rgb, brightness_of(rgb)


def enrich_shots(path, shots):
    """Attach dominant colour / brightness to each shot (mid-frame)."""
    for shot in shots:
        mid = round((shot["start"] + shot["end"]) / 2.0, 3)
        rgb, bright = sample_shot_frame(path, mid)
        shot["rgb"] = list(rgb) if rgb else None
        shot["dominant_colour"] = dominant_colour_name(rgb)
        shot["brightness"] = bright
        shot["brightness_label"] = brightness_label(bright)
    return shots


# ---------------------------------------------------------------------------
# --frames-json input (works with no ffmpeg at all)
# ---------------------------------------------------------------------------


def load_frames_json(path):
    """Load analysis input from a JSON file.

    Accepted shapes:
      {"duration": 54.0, "width": 1080, "height": 1920,
       "cuts": [12.5, 30.0],
       "frames": [{"time": 6.0, "rgb": [200, 30, 40]}, ...]}
      {"duration": 54.0, "shots": [{"start": 0, "end": 12.5, ...}, ...]}
      {"frames": [...]} with ffprobe-style {"frames": [{"pts_time": ...}]}
    Returns (metadata dict, shots list).
    """
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ToolError("Frames JSON file not found: %s" % path)
    except (OSError, json.JSONDecodeError) as exc:
        raise ToolError("Could not read frames JSON %s: %s" % (path, exc))
    if not isinstance(data, dict):
        raise ToolError("Frames JSON must be a JSON object.")
    meta = {
        "duration": float(data.get("duration") or 0.0),
        "width": int(data.get("width") or 0),
        "height": int(data.get("height") or 0),
        "fps": float(data.get("fps") or 0.0),
        "codec": str(data.get("codec") or ""),
        "format": str(data.get("format") or ""),
    }
    frames = data.get("frames") or []
    if isinstance(data.get("shots"), list) and data["shots"]:
        shots = []
        for i, s in enumerate(data["shots"], start=1):
            if not isinstance(s, dict):
                continue
            start = float(s.get("start", 0.0))
            end = float(s.get("end", start))
            rgb = s.get("rgb")
            if isinstance(rgb, (list, tuple)) and len(rgb) >= 3:
                rgb = [int(rgb[0]), int(rgb[1]), int(rgb[2])]
            else:
                rgb = None
            shots.append({
                "index": i, "start": round(start, 3), "end": round(end, 3),
                "duration": round(end - start, 3),
                "rgb": rgb,
                "dominant_colour": dominant_colour_name(rgb),
                "brightness": brightness_of(rgb),
                "brightness_label": brightness_label(brightness_of(rgb)),
            })
        if meta["duration"] <= 0 and shots:
            meta["duration"] = shots[-1]["end"]
        return meta, shots
    cuts = list(data.get("cuts") or [])
    # ffprobe -show_frames scene output: frames with pts_time + tags
    for fr in frames:
        if isinstance(fr, dict) and fr.get("pts_time") is not None:
            tags = fr.get("tags") or {}
            if str(tags.get("lavfi.scene_score", "")) not in ("", "0"):
                try:
                    cuts.append(float(fr["pts_time"]))
                except (TypeError, ValueError):
                    pass
    if meta["duration"] <= 0:
        raise ToolError("Frames JSON has no usable duration.")
    shots = shots_from_cuts(cuts, meta["duration"])
    # Attach sampled frame colours to the shot whose window holds them.
    for fr in frames:
        if not isinstance(fr, dict):
            continue
        t = fr.get("time")
        if t is None:
            t = fr.get("pts_time")
        rgb = fr.get("rgb")
        if t is None or rgb is None:
            continue
        try:
            t = float(t)
            rgb = [int(rgb[0]), int(rgb[1]), int(rgb[2])]
        except (TypeError, ValueError, IndexError):
            continue
        for shot in shots:
            if shot["start"] <= t < shot["end"] or (
                    shot is shots[-1] and t == shot["end"]):
                shot["rgb"] = rgb
                shot["dominant_colour"] = dominant_colour_name(rgb)
                shot["brightness"] = brightness_of(rgb)
                shot["brightness_label"] = brightness_label(
                    brightness_of(rgb))
                break
    for shot in shots:
        shot.setdefault("rgb", None)
        shot.setdefault("dominant_colour", "unknown")
        shot.setdefault("brightness", None)
        shot.setdefault("brightness_label", "unknown")
    return meta, shots


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def analyse_source(video=None, frames_json=None, threshold=0.4):
    """Analyse a video file or a frames-JSON file. Returns (meta, shots)."""
    if frames_json:
        return load_frames_json(frames_json)
    if not video:
        raise ToolError("Give a video file, or --frames-json FILE.")
    path = Path(video)
    if not path.exists():
        raise ToolError("Video file not found: %s" % video)
    require_ffmpeg()
    meta = probe_video(path)
    cuts = detect_cuts(path, threshold)
    shots = shots_from_cuts(cuts, meta["duration"])
    enrich_shots(path, shots)
    return meta, shots


def build_report(video, meta, shots, mode, top=5):
    """Assemble the full report dict for one mode."""
    report = {
        "tool": "ShotSeeker",
        "version": VERSION,
        "video": str(video) if video else None,
        "metadata": meta,
        "shot_count": len(shots),
        "shots": shots,
    }
    if mode in ("analyse", "summary"):
        report["pacing"] = pacing_stats(shots)
    if mode in ("analyse", "shorts"):
        report["shorts"] = shorts_suggestions(
            shots, meta.get("width", 0), meta.get("height", 0), top=top)
        report["shorts_note"] = (
            "FleetZone style: Hindi voiceover, English captions, "
            "vertical 9:16 output.")
    return report


def fmt_time(seconds):
    """mm:ss.s for display."""
    seconds = float(seconds)
    return "%d:%04.1f" % (int(seconds // 60), seconds % 60)


def report_text(report, mode):
    """Human-readable text rendering of a report."""
    lines = []
    lines.append("ShotSeeker v%s — %s" % (VERSION, report["video"] or "JSON input"))
    meta = report["metadata"]
    lines.append("Duration: %ss  |  Resolution: %sx%s  |  FPS: %s  |  Codec: %s"
                 % (meta["duration"], meta["width"] or "?",
                    meta["height"] or "?", meta["fps"] or "?",
                    meta["codec"] or "?"))
    lines.append("Shots: %d" % report["shot_count"])
    lines.append("")
    if mode in ("analyse", "shorts"):
        lines.append("SHOTS")
        for s in report["shots"]:
            lines.append("  #%d  %s - %s  (%.1fs)  %s, %s"
                         % (s["index"], fmt_time(s["start"]),
                            fmt_time(s["end"]), s["duration"],
                            s.get("dominant_colour", "unknown"),
                            s.get("brightness_label", "unknown")))
        lines.append("")
    if mode in ("analyse", "summary"):
        p = report["pacing"]
        lines.append("PACING")
        lines.append("  Shots per minute: %.2f (%s)"
                     % (p["shots_per_minute"], p["pace_label"]))
        lines.append("  Avg shot length: %.2fs" % p["avg_shot_length"])
        lines.append("  Longest shot: #%d, %.2fs (%s - %s)"
                     % (p["longest_shot"]["index"],
                        p["longest_shot"]["duration"],
                        fmt_time(p["longest_shot"]["start"]),
                        fmt_time(p["longest_shot"]["end"])))
        lines.append("  Shortest shot: #%d, %.2fs (%s - %s)"
                     % (p["shortest_shot"]["index"],
                        p["shortest_shot"]["duration"],
                        fmt_time(p["shortest_shot"]["start"]),
                        fmt_time(p["shortest_shot"]["end"])))
        lines.append("")
    if mode in ("analyse", "shorts"):
        lines.append("FLEETZONE SHORTS — top %d segments "
                     "(Hindi voiceover, English captions)"
                     % len(report["shorts"]))
        for seg in report["shorts"]:
            lines.append("  #%d  %s - %s  (%.1fs)  score %.1f/100"
                         % (seg["rank"], fmt_time(seg["start"]),
                            fmt_time(seg["end"]), seg["duration"],
                            seg["score"]))
            lines.append("      Title: %s" % seg["suggested_title"])
            lines.append("      Hook: %s" % seg["hook"])
            for reason in seg["reasons"]:
                lines.append("      - %s" % reason)
            lines.append("      Framing: %s" % seg["framing_note"])
        lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser():
    parser = argparse.ArgumentParser(
        prog="shotseeker",
        description="Shot-by-shot video analyser with a FleetZone Shorts "
                    "mode. Analyses videos you own or have rights to use.")
    parser.add_argument("--version", action="version",
                        version="ShotSeeker %s" % VERSION)
    parser.add_argument("--format", choices=["text", "json"],
                        default="text",
                        help="output format (default: text)")
    sub = parser.add_subparsers(dest="command")

    for name, help_text in (
            ("analyse", "detect shots and list them with colour/brightness"),
            ("shorts", "FleetZone Shorts mode: top Shorts-ready segments"),
            ("summary", "overall pacing stats only")):
        p = sub.add_parser(name, help=help_text)
        p.add_argument("video", nargs="?", default=None,
                       help="video file to analyse")
        p.add_argument("--frames-json", default=None, metavar="FILE",
                       help="analyse from a saved ffprobe/scene JSON "
                            "instead of a video file (no ffmpeg needed)")
        p.add_argument("--threshold", type=float, default=0.4,
                       help="scene-change sensitivity 0-1 (default 0.4; "
                            "lower = more cuts)")
        # --format is also accepted after the subcommand; SUPPRESS keeps
        # a top-level --format value intact when it is not repeated here.
        p.add_argument("--format", choices=["text", "json"],
                       default=argparse.SUPPRESS,
                       help="output format (default: text)")
        if name == "shorts":
            p.add_argument("--top", type=int, default=5,
                           help="how many segments to suggest (default 5)")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.command:
        parser.print_help()
        return 2
    try:
        if args.command == "shorts":
            top = args.top
        else:
            top = 5
        meta, shots = analyse_source(args.video, args.frames_json,
                                     args.threshold)
        report = build_report(args.video or args.frames_json, meta, shots,
                              args.command, top=top)
        if args.format == "json":
            print(json.dumps(report, indent=2))
        else:
            print(report_text(report, args.command))
        return 0
    except ToolError as exc:
        print("Error: %s" % exc, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
