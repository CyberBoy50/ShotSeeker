#!/usr/bin/env python3
"""Tests for ShotSeeker — shot detection, scoring, JSON I/O, CLI.

Most tests run on synthetic data / fixtures and need no real video file.
The two live tests at the end generate a tiny video with ffmpeg and are
skipped automatically when ffmpeg is not installed.
"""

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import shotseeker as ss

HERE = Path(__file__).resolve().parent
FIXTURES = HERE / "fixtures"
FFMPEG = shutil.which("ffmpeg") is not None
FFPROBE = shutil.which("ffprobe") is not None


def make_shots(durations, rgbs=None):
    """Build a shot list from durations; optional rgb per shot."""
    shots, t = [], 0.0
    for i, d in enumerate(durations):
        rgb = rgbs[i] if rgbs else None
        shots.append({
            "index": i + 1, "start": round(t, 3), "end": round(t + d, 3),
            "duration": round(d, 3), "rgb": list(rgb) if rgb else None,
            "dominant_colour": ss.dominant_colour_name(rgb),
            "brightness": ss.brightness_of(rgb),
            "brightness_label": ss.brightness_label(ss.brightness_of(rgb)),
        })
        t += d
    return shots


class TestParseShowinfo(unittest.TestCase):
    def test_fixture_cuts(self):
        text = (FIXTURES / "sample_showinfo.txt").read_text()
        self.assertEqual(ss.parse_showinfo(text), [12.5, 30.0, 45.0])

    def test_empty_text(self):
        self.assertEqual(ss.parse_showinfo(""), [])

    def test_no_scene_lines(self):
        self.assertEqual(ss.parse_showinfo("frame= 10 fps=30\n"), [])

    def test_zero_time_dropped(self):
        text = "n:0 pts_time:0\nn:5 pts_time:3.2\n"
        self.assertEqual(ss.parse_showinfo(text), [3.2])

    def test_unsorted_and_duplicates(self):
        text = "pts_time:9.0\npts_time:2.5\npts_time:9.0\npts_time:4.0\n"
        self.assertEqual(ss.parse_showinfo(text), [2.5, 4.0, 9.0])


class TestParseFfprobeJson(unittest.TestCase):
    def test_fixture(self):
        text = (FIXTURES / "sample_ffprobe.json").read_text()
        meta = ss.parse_ffprobe_json(text)
        self.assertEqual(meta["duration"], 54.0)
        self.assertEqual(meta["width"], 1080)
        self.assertEqual(meta["height"], 1920)
        self.assertEqual(meta["fps"], 30.0)
        self.assertEqual(meta["codec"], "h264")

    def test_invalid_json(self):
        with self.assertRaises(ss.ToolError):
            ss.parse_ffprobe_json("not json{")

    def test_non_object(self):
        with self.assertRaises(ss.ToolError):
            ss.parse_ffprobe_json("[1, 2]")

    def test_fractional_fps(self):
        meta = ss.parse_ffprobe_json(
            '{"format": {}, "streams": [{"codec_type": "video", '
            '"avg_frame_rate": "30000/1001", "width": 640, "height": 360}]}')
        self.assertAlmostEqual(meta["fps"], 29.97, places=2)


class TestShotsFromCuts(unittest.TestCase):
    def test_no_cuts_single_shot(self):
        shots = ss.shots_from_cuts([], 30.0)
        self.assertEqual(len(shots), 1)
        self.assertEqual(shots[0]["start"], 0.0)
        self.assertEqual(shots[0]["end"], 30.0)
        self.assertEqual(shots[0]["duration"], 30.0)

    def test_three_cuts_four_shots(self):
        shots = ss.shots_from_cuts([10.0, 20.0, 25.0], 30.0)
        self.assertEqual(len(shots), 4)
        self.assertEqual([s["duration"] for s in shots],
                         [10.0, 10.0, 5.0, 5.0])
        self.assertEqual([s["index"] for s in shots], [1, 2, 3, 4])

    def test_cut_at_zero_ignored(self):
        shots = ss.shots_from_cuts([0.0, 15.0], 30.0)
        self.assertEqual(len(shots), 2)

    def test_cut_beyond_duration_ignored(self):
        shots = ss.shots_from_cuts([15.0, 99.0], 30.0)
        self.assertEqual(len(shots), 2)

    def test_zero_duration_errors(self):
        with self.assertRaises(ss.ToolError):
            ss.shots_from_cuts([], 0.0)


class TestFrameColour(unittest.TestCase):
    def test_mean_rgb_uniform(self):
        raw = bytes([10, 20, 30]) * 100
        self.assertEqual(ss.mean_rgb_from_raw(raw, 10, 10), (10, 20, 30))

    def test_mean_rgb_short_buffer(self):
        self.assertIsNone(ss.mean_rgb_from_raw(b"\x01\x02", 10, 10))

    def test_brightness_white(self):
        self.assertEqual(ss.brightness_of((255, 255, 255)), 255.0)

    def test_brightness_black(self):
        self.assertEqual(ss.brightness_of((0, 0, 0)), 0.0)

    def test_brightness_labels(self):
        self.assertEqual(ss.brightness_label(10), "very dark")
        self.assertEqual(ss.brightness_label(60), "dark")
        self.assertEqual(ss.brightness_label(120), "mid-tone")
        self.assertEqual(ss.brightness_label(180), "bright")
        self.assertEqual(ss.brightness_label(240), "very bright")
        self.assertEqual(ss.brightness_label(None), "unknown")

    def test_dominant_colours(self):
        self.assertEqual(ss.dominant_colour_name((230, 30, 30)), "red")
        self.assertEqual(ss.dominant_colour_name((30, 200, 30)), "green")
        self.assertEqual(ss.dominant_colour_name((30, 30, 220)), "blue")
        self.assertEqual(ss.dominant_colour_name((240, 220, 40)), "yellow")
        self.assertEqual(ss.dominant_colour_name((10, 10, 10)), "black")
        self.assertEqual(ss.dominant_colour_name((245, 245, 245)), "white")
        self.assertEqual(ss.dominant_colour_name((128, 128, 128)), "grey")
        self.assertEqual(ss.dominant_colour_name(None), "unknown")

    def test_colour_distance(self):
        self.assertEqual(ss.colour_distance((0, 0, 0), (0, 0, 0)), 0.0)
        self.assertGreater(ss.colour_distance((255, 0, 0), (0, 0, 255)),
                           300)
        self.assertEqual(ss.colour_distance(None, (1, 2, 3)), 0.0)


class TestPacingStats(unittest.TestCase):
    def test_basic(self):
        shots = make_shots([10.0, 10.0, 10.0, 10.0, 10.0, 10.0])
        p = ss.pacing_stats(shots)
        self.assertEqual(p["shot_count"], 6)
        self.assertEqual(p["total_duration"], 60.0)
        self.assertEqual(p["shots_per_minute"], 6.0)
        self.assertEqual(p["avg_shot_length"], 10.0)

    def test_longest_and_shortest(self):
        shots = make_shots([2.0, 30.0, 5.0])
        p = ss.pacing_stats(shots)
        self.assertEqual(p["longest_shot"]["index"], 2)
        self.assertEqual(p["longest_shot"]["duration"], 30.0)
        self.assertEqual(p["shortest_shot"]["index"], 1)

    def test_fast_pace_label(self):
        shots = make_shots([2.0] * 30)  # 30 shots/min
        p = ss.pacing_stats(shots)
        self.assertIn("very fast", p["pace_label"])

    def test_slow_pace_label(self):
        shots = make_shots([30.0, 30.0])
        p = ss.pacing_stats(shots)
        self.assertIn("slow", p["pace_label"])

    def test_empty_errors(self):
        with self.assertRaises(ss.ToolError):
            ss.pacing_stats([])


class TestScoring(unittest.TestCase):
    def test_ideal_segment_scores_high(self):
        shots = make_shots([1.5, 8.0, 10.0, 10.5],
                           rgbs=[(255, 0, 0), (0, 0, 255),
                                 (0, 255, 0), (255, 255, 0)])
        score, reasons = ss.score_segment(shots, 1080, 1920)
        self.assertGreaterEqual(score, 70)
        self.assertTrue(any("ideal 15-60s" in r for r in reasons))

    def test_too_short_segment_penalised(self):
        shots = make_shots([1.0, 2.0])
        score, _ = ss.score_segment(shots)
        self.assertLess(score, 60)

    def test_too_long_segment_penalised(self):
        shots = make_shots([40.0, 40.0])
        score, reasons = ss.score_segment(shots)
        self.assertLess(score, 70)
        self.assertTrue(any("longer than" in r for r in reasons))

    def test_weak_hook_noted(self):
        shots = make_shots([12.0, 8.0, 10.0])
        _, reasons = ss.score_segment(shots)
        self.assertTrue(any("weak hook" in r for r in reasons))

    def test_score_bounded(self):
        shots = make_shots([1.0, 29.0, 30.0],
                           rgbs=[(0, 0, 0), (255, 255, 255), (128, 0, 0)])
        score, _ = ss.score_segment(shots)
        self.assertGreaterEqual(score, 0)
        self.assertLessEqual(score, 100)


class TestSegmentsAndTitles(unittest.TestCase):
    def test_build_segments_groups_15_to_60(self):
        shots = make_shots([10.0, 10.0, 10.0, 10.0, 10.0, 10.0])
        segs = ss.build_segments(shots, 1080, 1920)
        self.assertEqual(len(segs), 2)
        for seg in segs:
            self.assertGreaterEqual(seg["duration"], 15.0)
            self.assertLessEqual(seg["duration"], 60.0)

    def test_build_segments_sorted_best_first(self):
        shots = make_shots([1.0, 29.0, 30.0, 30.0],
                           rgbs=[(255, 0, 0), (0, 0, 255),
                                 (0, 255, 0), (255, 255, 0)])
        segs = ss.build_segments(shots)
        scores = [s["score"] for s in segs]
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_single_long_shot_kept_whole(self):
        shots = make_shots([90.0])
        segs = ss.build_segments(shots)
        self.assertEqual(len(segs), 1)
        self.assertEqual(segs[0]["duration"], 90.0)

    def test_shorts_suggestions_top_n(self):
        shots = make_shots([10.0] * 12)
        out = ss.shorts_suggestions(shots, 1080, 1920, top=3)
        self.assertEqual(len(out), 3)
        self.assertEqual([s["rank"] for s in out], [1, 2, 3])

    def test_shorts_suggestion_fields(self):
        shots = make_shots([1.5, 10.0, 10.0, 10.0],
                           rgbs=[(255, 0, 0), (0, 0, 255),
                                 (0, 255, 0), (255, 255, 0)])
        out = ss.shorts_suggestions(shots, 1080, 1920, top=1)
        seg = out[0]
        self.assertEqual(seg["voiceover"], "Hindi voiceover")
        self.assertEqual(seg["captions"], "English captions")
        self.assertTrue(seg["suggested_title"])
        self.assertTrue(seg["hook"])
        self.assertIn("Vertical-friendly", seg["framing_note"])

    def test_titles_deterministic(self):
        shots = make_shots([10.0] * 6)
        first = ss.shorts_suggestions(shots, top=2)
        second = ss.shorts_suggestions(shots, top=2)
        self.assertEqual([s["suggested_title"] for s in first],
                         [s["suggested_title"] for s in second])


class TestFramingNote(unittest.TestCase):
    def test_portrait(self):
        self.assertIn("Vertical-friendly",
                      ss.framing_note(1080, 1920))

    def test_landscape(self):
        self.assertIn("Landscape", ss.framing_note(1920, 1080))

    def test_square(self):
        self.assertIn("Square", ss.framing_note(1080, 1080))


class TestFramesJson(unittest.TestCase):
    def test_fixture(self):
        meta, shots = ss.load_frames_json(FIXTURES / "sample_frames.json")
        self.assertEqual(meta["duration"], 54.0)
        self.assertEqual(meta["width"], 1080)
        self.assertEqual(len(shots), 4)
        self.assertEqual(shots[0]["dominant_colour"], "red")
        self.assertEqual(shots[1]["dominant_colour"], "blue")
        self.assertEqual(shots[2]["dominant_colour"], "green")

    def test_shots_shape(self):
        data = {"duration": 40.0, "shots": [
            {"start": 0, "end": 20, "rgb": [255, 0, 0]},
            {"start": 20, "end": 40, "rgb": [0, 0, 255]}]}
        with tempfile.NamedTemporaryFile("w", suffix=".json",
                                        delete=False) as fh:
            json.dump(data, fh)
            path = fh.name
        meta, shots = ss.load_frames_json(path)
        self.assertEqual(len(shots), 2)
        self.assertEqual(shots[0]["duration"], 20.0)
        self.assertEqual(shots[1]["dominant_colour"], "blue")

    def test_missing_file(self):
        with self.assertRaises(ss.ToolError):
            ss.load_frames_json("/no/such/file.json")

    def test_invalid_json(self):
        with tempfile.NamedTemporaryFile("w", suffix=".json",
                                        delete=False) as fh:
            fh.write("{oops")
            path = fh.name
        with self.assertRaises(ss.ToolError):
            ss.load_frames_json(path)

    def test_no_duration_errors(self):
        with tempfile.NamedTemporaryFile("w", suffix=".json",
                                        delete=False) as fh:
            json.dump({"cuts": [5.0]}, fh)
            path = fh.name
        with self.assertRaises(ss.ToolError):
            ss.load_frames_json(path)


class TestCli(unittest.TestCase):
    def run_cli(self, *argv):
        return subprocess.run(
            [sys.executable, str(HERE / "shotseeker.py"), *argv],
            capture_output=True, text=True, cwd=str(HERE))

    def test_help(self):
        proc = self.run_cli("--help")
        self.assertEqual(proc.returncode, 0)
        self.assertIn("analyse", proc.stdout)
        self.assertIn("shorts", proc.stdout)

    def test_version(self):
        proc = self.run_cli("--version")
        self.assertEqual(proc.returncode, 0)
        self.assertIn("ShotSeeker", proc.stdout)

    def test_missing_video_file(self):
        proc = self.run_cli("analyse", "/no/such/video.mp4")
        self.assertEqual(proc.returncode, 2)
        self.assertIn("not found", proc.stderr)

    def test_analyse_frames_json_text(self):
        proc = self.run_cli("analyse", "--frames-json",
                            str(FIXTURES / "sample_frames.json"))
        self.assertEqual(proc.returncode, 0)
        self.assertIn("Shots: 4", proc.stdout)
        self.assertIn("FLEETZONE SHORTS", proc.stdout)

    def test_shorts_frames_json_json(self):
        proc = self.run_cli("shorts", "--frames-json",
                            str(FIXTURES / "sample_frames.json"),
                            "--top", "2", "--format", "json")
        self.assertEqual(proc.returncode, 0)
        data = json.loads(proc.stdout)
        self.assertEqual(len(data["shorts"]), 2)
        self.assertEqual(data["shorts"][0]["voiceover"], "Hindi voiceover")

    def test_summary_frames_json_json(self):
        proc = self.run_cli("summary", "--frames-json",
                            str(FIXTURES / "sample_frames.json"),
                            "--format", "json")
        self.assertEqual(proc.returncode, 0)
        data = json.loads(proc.stdout)
        self.assertEqual(data["pacing"]["shot_count"], 4)
        self.assertAlmostEqual(data["pacing"]["shots_per_minute"], 4.44,
                               places=2)


@unittest.skipUnless(FFMPEG and FFPROBE, "ffmpeg/ffprobe not installed")
class TestLiveVideo(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def make_video(self, name, args):
        out = self.dir / name
        cmd = ["ffmpeg", "-y", "-v", "error", *args, str(out)]
        subprocess.run(cmd, check=True, timeout=120)
        return out

    def test_analyse_single_colour_video(self):
        video = self.make_video(
            "one.mp4",
            ["-f", "lavfi", "-i", "color=c=red:s=320x240:d=6:r=10",
             "-c:v", "libx264", "-pix_fmt", "yuv420p"])
        meta, shots = ss.analyse_source(str(video))
        self.assertAlmostEqual(meta["duration"], 6.0, places=1)
        self.assertEqual(len(shots), 1)
        self.assertEqual(shots[0]["dominant_colour"], "red")

    def test_analyse_two_scene_video_detects_cut(self):
        video = self.make_video(
            "two.mp4",
            ["-f", "lavfi", "-i", "color=c=red:s=320x240:d=3:r=10",
             "-f", "lavfi", "-i", "color=c=blue:s=320x240:d=3:r=10",
             "-filter_complex", "[0:v][1:v]concat=n=2:v=1:a=0",
             "-c:v", "libx264", "-pix_fmt", "yuv420p"])
        meta, shots = ss.analyse_source(str(video))
        self.assertAlmostEqual(meta["duration"], 6.0, places=1)
        self.assertGreaterEqual(len(shots), 2)
        colours = [s["dominant_colour"] for s in shots]
        self.assertIn("red", colours)
        self.assertIn("blue", colours)


if __name__ == "__main__":
    unittest.main()
