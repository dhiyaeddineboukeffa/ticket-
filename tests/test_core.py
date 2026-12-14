import csv
import json
import os
import sys
import tempfile
import threading
import time
import tkinter as tk
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from offline_manager import OfflineManager
from settings_manager import SettingsManager
from video_processor import VideoProcessor, _resolve_tracker_path
from camera_manager import LatestFrameGrabber
from person_reid import PersonReIDGallery, extract_appearance_embedding
import app as app_mod


class _DummyTensor:
    def __init__(self, arr):
        self._arr = np.asarray(arr)

    def cpu(self):
        return self

    def int(self):
        return _DummyTensor(self._arr.astype(int))

    def tolist(self):
        return self._arr.tolist()

    def __iter__(self):
        return iter(self._arr)

    def __len__(self):
        return len(self._arr)


class _DummyBoxes:
    def __init__(self, items, confs=None):
        # items: list of (x, y, w, h, track_id) or None if no IDs
        if not items:
            self.xywh = _DummyTensor(np.zeros((0, 4)))
            self.id = None
            self.conf = None
            self._n = 0
        else:
            coords = [[x, y, w, h] for x, y, w, h, _ in items]
            ids = [tid for _, _, _, _, tid in items]
            self.xywh = _DummyTensor(coords)
            self.id = None if any(tid is None for tid in ids) else _DummyTensor(ids)
            self.conf = _DummyTensor(confs) if confs is not None else None
            self._n = len(items)

    def __len__(self):
        return self._n


class _DummyResult:
    def __init__(self, frame, items, confs=None):
        self.boxes = _DummyBoxes(items, confs=confs)
        self._frame = frame
        self.plot_calls = 0

    def plot(self):
        self.plot_calls += 1
        out = self._frame.copy()
        out[0, 0] = (1, 2, 3)
        return out


class TestOfflineManager(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        self.tmp.close()
        self.csv_tmp = tempfile.NamedTemporaryFile(suffix=".csv", delete=False)
        self.csv_tmp.close()
        self.mgr = OfflineManager(db_path=self.tmp.name)

    def tearDown(self):
        for p in (self.tmp.name, self.csv_tmp.name):
            if os.path.exists(p):
                os.remove(p)

    def test_export_to_csv_matches_api_payload_schema(self):
        payload = [
            {"createdAt": "2026-12-14T16:20:00", "in": 4, "out": 2, "inFrame": 6},
            {"createdAt": "2026-12-14T16:20:01", "in": 5, "out": 2, "inFrame": 5},
        ]
        self.mgr.save_pending_payload(payload)
        ok, count = self.mgr.export_to_csv(self.csv_tmp.name)
        self.assertTrue(ok)
        self.assertEqual(count, 2)

        with open(self.csv_tmp.name, "r", encoding="utf-8") as f:
            rows = list(csv.reader(f))

        self.assertEqual(
            rows[0],
            ["Queue_ID", "Batch_Created_At", "Created_At", "In", "Out", "In_Frame", "Attempts"],
        )
        self.assertEqual(rows[1][2:7], ["2026-12-14T16:20:00", "4", "2", "6", "0"])
        self.assertEqual(rows[2][2:7], ["2026-12-14T16:20:01", "5", "2", "5", "0"])

    def test_attempts_cap_skips_poison_batch_but_keeps_for_csv(self):
        self.mgr.save_pending_payload([{"createdAt": "bad", "in": 0, "out": 0, "inFrame": 0}])
        self.mgr.save_pending_payload([{"createdAt": "good", "in": 1, "out": 0, "inFrame": 1}])
        first_id = self.mgr.get_pending_payloads()[0][0]
        for _ in range(OfflineManager.MAX_CLIENT_ATTEMPTS):
            self.mgr.increment_attempts(first_id)

        pending = self.mgr.get_pending_payloads()
        self.assertEqual(len(pending), 1)
        self.assertEqual(pending[0][1][0]["createdAt"], "good")
        self.assertEqual(self.mgr.get_pending_count(), 1)

        ok, exported = self.mgr.export_to_csv(self.csv_tmp.name)
        self.assertTrue(ok)
        self.assertEqual(exported, 2)

    def test_idempotent_save_deduplicates_identical_batches(self):
        payload = [{"createdAt": "2026-12-14T16:35:00", "in": 2, "out": 1, "inFrame": 4}]
        id1, ins1 = self.mgr.save_pending_payload(payload)
        id2, ins2 = self.mgr.save_pending_payload(payload)
        self.assertTrue(ins1)
        self.assertFalse(ins2)
        self.assertEqual(id1, id2)
        self.assertEqual(self.mgr.get_pending_count(), 1)
        batches = self.mgr.get_pending_batches()
        self.assertEqual(batches[0][2], OfflineManager.compute_batch_key(payload))


class TestSettingsManager(unittest.TestCase):
    def test_update_setting_without_save_defers_disk_write(self):
        tmp = tempfile.NamedTemporaryFile(suffix=".json", delete=False)
        tmp.close()
        try:
            os.remove(tmp.name)
            sm = SettingsManager(settings_file=tmp.name)
            sm.save_settings(sm.default_settings.copy())
            sm.update_setting("conf_threshold", 0.72, save=False)
            self.assertEqual(sm.get_setting("conf_threshold"), 0.72)
            with open(tmp.name, "r", encoding="utf-8") as f:
                on_disk = json.load(f)
            self.assertEqual(on_disk["conf_threshold"], 0.45)

            sm.save_settings(sm.settings)
            with open(tmp.name, "r", encoding="utf-8") as f:
                on_disk = json.load(f)
            self.assertEqual(on_disk["conf_threshold"], 0.72)
        finally:
            if os.path.exists(tmp.name):
                os.remove(tmp.name)


class TestVideoProcessorGeometryAndTracking(unittest.TestCase):
    def _make_processor(self, fake_detections):
        dummy_model = SimpleNamespace(
            track=lambda frame, **kwargs: [fake_detections.pop(0)]
        )
        with patch("video_processor.YOLO", return_value=dummy_model):
            vp = VideoProcessor(model_path="yolov8n.pt", class_list_path="coco.txt")
        return vp

    def test_segments_intersect_handles_collinear_and_endpoints(self):
        self.assertTrue(VideoProcessor._segments_intersect((0, 0), (10, 0), (5, -5), (5, 5)))
        self.assertTrue(VideoProcessor._segments_intersect((0, 0), (10, 0), (5, 0), (15, 0)))
        self.assertTrue(VideoProcessor._segments_intersect((0, 0), (10, 0), (10, 0), (10, 5)))
        self.assertFalse(VideoProcessor._segments_intersect((0, 0), (10, 0), (12, 0), (20, 0)))
        self.assertFalse(VideoProcessor._segments_intersect((0, 0), (10, 0), (15, -5), (15, 5)))

    def test_end_cap_walk_past_line_does_not_count(self):
        frame = np.zeros((200, 300, 3), dtype=np.uint8)
        # Line from (100, 100) to (150, 100); person walks at x=180 (30px past p2!)
        results = [
            _DummyResult(frame, [(180, 75, 20, 40, 1)]),
            _DummyResult(frame, [(180, 80, 20, 40, 1)]),
            _DummyResult(frame, [(180, 120, 20, 40, 1)]),
        ]
        vp = self._make_processor(results)
        vp.set_line_and_direction([[100, 100], [150, 100]])

        for _ in range(3):
            _, cin, cout, _ = vp.process_frame(frame)
        self.assertEqual((cin, cout), (0, 0))

    def test_hysteresis_blocks_jitter_on_line_and_requires_min_age(self):
        frame = np.zeros((200, 300, 3), dtype=np.uint8)
        # Line at y=100; dead-zone is +/-8px (92..108).
        # Track 1: wobbles inside dead-zone then exits cleanly -> counts once only after clearing +/-8px.
        # Track 2: crosses in only 2 frames (hits < MIN_TRACK_AGE=3) -> ignored.
        results = [
            _DummyResult(frame, [(125, 85, 20, 40, 1), (135, 85, 20, 40, 2)]),  # hit 1
            _DummyResult(frame, [(125, 97, 20, 40, 1), (135, 115, 20, 40, 2)]), # hit 2 (track 2 < MIN_TRACK_AGE)
            _DummyResult(frame, [(125, 104, 20, 40, 1)]),                       # hit 3 inside dead-zone (no count yet)
            _DummyResult(frame, [(125, 96, 20, 40, 1)]),                        # hit 4 wobble inside dead-zone
            _DummyResult(frame, [(125, 115, 20, 40, 1)]),                       # hit 5 clears +8px -> 1 crossing!
        ]
        vp = self._make_processor(results)
        vp.set_line_and_direction([[100, 100], [150, 100]])

        counts = []
        for _ in range(5):
            _, cin, cout, _ = vp.process_frame(frame)
            counts.append(cin + cout)
        self.assertEqual(counts, [0, 0, 0, 0, 1])

    def test_survives_brief_missed_frames_without_losing_crossing(self):
        frame = np.zeros((200, 300, 3), dtype=np.uint8)
        # Line y=100; track 7 builds age on y=80..85, drops out for 2 frames, reappears at y=120
        results = [
            _DummyResult(frame, [(125, 78, 20, 40, 7)]),
            _DummyResult(frame, [(125, 82, 20, 40, 7)]),
            _DummyResult(frame, []),
            _DummyResult(frame, [(250, 80, 20, 40, 99)]),
            _DummyResult(frame, [(125, 120, 20, 40, 7)]),
        ]
        vp = self._make_processor(results)
        vp.set_line_and_direction([[100, 100], [150, 100]])

        for _ in range(5):
            _, cin, cout, _ = vp.process_frame(frame)
        self.assertEqual(cin + cout, 1)

    def test_unlocked_bytetrack_passes_low_conf_and_resets_predictor_trackers(self):
        captured_confs = []
        fake_tr = SimpleNamespace(
            args=SimpleNamespace(track_high_thresh=0.25, new_track_thresh=0.25, track_low_thresh=0.1),
            reset_calls=0,
        )
        fake_tr.reset = lambda: setattr(fake_tr, "reset_calls", fake_tr.reset_calls + 1)
        fake_hook = SimpleNamespace(removed=False)
        fake_hook.remove = lambda: setattr(fake_hook, "removed", True)

        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        dummy_model = SimpleNamespace(
            predictor=SimpleNamespace(_feats=[]),
        )
        def fake_track(frm, **kwargs):
            captured_confs.append(kwargs["conf"])
            if not hasattr(dummy_model.predictor, "trackers"):
                dummy_model.predictor.trackers = [fake_tr]
                dummy_model.predictor._hook = fake_hook
            return [_DummyResult(frm, [(50, 50, 10, 20, 1)])]
        dummy_model.track = fake_track
        with patch("video_processor.YOLO", return_value=dummy_model) as mock_yolo:
            vp = VideoProcessor(conf_threshold=0.55, tracker_type="bytetrack_people.yaml")

            vp.process_frame(frame)
            self.assertEqual(captured_confs[0], 0.55)
            self.assertEqual(fake_tr.args.track_high_thresh, 0.55)
            self.assertEqual(fake_tr.args.new_track_thresh, 0.55)

            self.assertTrue(os.path.exists(_resolve_tracker_path("bytetrack_people.yaml")))
            self.assertTrue(os.path.exists(_resolve_tracker_path("botsort_reid.yaml")))

            vp.reset_tracking()
            self.assertEqual(fake_tr.reset_calls, 1)

            # Switching tracker engine marks model for clean YOLO re-init without callback duplication
            vp.set_tracker("botsort_reid.yaml")
            self.assertEqual(mock_yolo.call_count, 2)

    def test_prunes_after_max_missed_frames(self):
        frame = np.zeros((200, 300, 3), dtype=np.uint8)
        results = [_DummyResult(frame, [(125, 80, 20, 40, 5)])]
        results.extend(_DummyResult(frame, []) for _ in range(VideoProcessor.MAX_MISSED_FRAMES + 1))
        total_frames = len(results)
        vp = self._make_processor(results)
        vp.set_line_and_direction([[100, 100], [150, 100]])

        for _ in range(total_frames):
            vp.process_frame(frame)
        self.assertNotIn(5, vp.track_history)

    def test_static_background_false_positive_is_suppressed_while_people_remain(self):
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        # Track 1: static hanging bag (conf=0.58, moves <= 2px) -> suppressed across all frames
        # Track 2: sitting person (conf=0.88, stationary) -> confirmed immediately
        # Track 3: walking person (conf=0.58, moves 15px by frame 3) -> confirmed once moving
        results = [
            _DummyResult(frame, [(80, 120, 40, 60, 1), (200, 120, 60, 100, 2), (100, 180, 30, 60, 3)], confs=[0.58, 0.88, 0.58]),
            _DummyResult(frame, [(81, 120, 40, 60, 1), (200, 120, 60, 100, 2), (106, 180, 30, 60, 3)], confs=[0.59, 0.89, 0.59]),
            _DummyResult(frame, [(81, 121, 40, 60, 1), (200, 120, 60, 100, 2), (115, 180, 30, 60, 3)], confs=[0.57, 0.90, 0.58]),
        ]
        vp = self._make_processor(results)
        vp.set_line_and_direction([[150, 20], [150, 220]])

        in_frames = []
        for _ in range(3):
            _, _, _, n = vp.process_frame(frame, draw_annotations=False)
            in_frames.append(n)
        self.assertEqual(in_frames, [1, 1, 2])
        self.assertNotIn(1, vp.track_history)
        self.assertIn(2, vp.track_history)
        self.assertIn(3, vp.track_history)

    def test_draw_annotations_false_skips_plot(self):
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        r = _DummyResult(frame, [(50, 50, 20, 40, 1)])
        vp = self._make_processor([r])
        out, _, _, in_frame = vp.process_frame(frame, draw_annotations=False)
        self.assertEqual(r.plot_calls, 0)
        self.assertEqual(in_frame, 1)
        self.assertIs(out, frame)


class TestLatestFrameGrabber(unittest.TestCase):
    def test_drops_stale_frames_and_reconnects_on_failure(self):
        gate = threading.Event()

        class FakeCap:
            def __init__(self, frames, gate_after=None):
                self.frames = list(frames)
                self.gate_after = gate_after
                self.reads = 0
                self.opened = True
                self.released = False
            def isOpened(self):
                return self.opened
            def read(self):
                if self.gate_after is not None and self.reads == self.gate_after:
                    gate.wait(timeout=2.0)
                self.reads += 1
                if not self.frames:
                    return False, None
                val = self.frames.pop(0)
                if val is None:
                    return False, None
                return True, val
            def release(self):
                self.opened = False
                self.released = True

        # Initial cap yields frames 1..5, waits on gate, then fails repeatedly -> reconnects to cap2 (frame 99)
        cap1 = FakeCap([np.full((4, 4, 3), i, dtype=np.uint8) for i in range(1, 6)] + [None] * 15, gate_after=5)
        cap2 = FakeCap([np.full((4, 4, 3), 99, dtype=np.uint8)] * 10)
        reopened = []
        statuses = []

        grabber = LatestFrameGrabber(
            cap1,
            open_fn=lambda: (reopened.append(True), cap2)[1],
            on_status=lambda msg, err: statuses.append((msg, err)),
            reconnect_after_failures=3,
        )
        grabber.start()
        try:
            # Wait until producer finishes frames 1..5 before reading once
            deadline1 = time.time() + 2.0
            while cap1.reads < 5 and time.time() < deadline1:
                time.sleep(0.01)
            ok, frm, seq, fatal = grabber.read_latest(0, timeout=1.0)
            self.assertTrue(ok)
            self.assertFalse(fatal)
            self.assertEqual(int(frm[0, 0, 0]), 5)

            gate.set()
            deadline2 = time.time() + 3.0
            got_99 = False
            while time.time() < deadline2:
                ok2, frm2, seq, _ = grabber.read_latest(seq, timeout=0.3)
                if ok2 and int(frm2[0, 0, 0]) == 99:
                    got_99 = True
                    break
            self.assertTrue(got_99, f"Did not reconnect to cap2; statuses={statuses}")
            self.assertTrue(reopened)
        finally:
            gate.set()
            grabber.stop()
            self.assertTrue(cap1.released)
            self.assertTrue(cap2.released)


class TestAppIntegration(unittest.TestCase):
    def test_app_bugs_fixed_end_to_end(self):
        with open(os.path.join(PROJECT_ROOT, "settings.json"), "rb") as f:
            orig_settings = f.read()

        tmp_db = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        tmp_db.close()

        post_log = []
        post_headers = []
        mode = {"status": 200}

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"{}")

            def do_POST(self):
                length = int(self.headers.get("Content-Length", 0))
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                post_log.append((mode["status"], payload))
                post_headers.append(self.headers.get("X-Idempotency-Key"))
                self.send_response(mode["status"])
                self.end_headers()
                self.wfile.write(b"{}")

            def log_message(self, format, *args):
                pass

        srv = HTTPServer(("127.0.0.1", 0), Handler)
        port = srv.server_address[1]
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        mock_url = f"http://127.0.0.1:{port}/api/transaction/Passenger"

        try:
            root = tk.Tk()
            root.withdraw()
            with patch("camera_manager.CameraManager.open_video_source", return_value=None):
                inst = app_mod.PeopleCounterApp(root)
            inst.offline_manager = OfflineManager(db_path=tmp_db.name)

            # 1. Verify hardware tag isn't hardcoded when CUDA is present
            if torch.cuda.is_available():
                self.assertIn(torch.cuda.get_device_name(0), inst.widgets["hw_tag_label"].cget("text"))

            # 2. Verify action buttons have takefocus=False
            self.assertEqual(str(inst.widgets["switch_dir_btn"].cget("takefocus")), "0")

            # 3. Verify Spacebar inside TEntry does not trigger playback toggle
            inst.video_source_var.set("video")
            with patch.object(inst.event_handlers, "toggle_playback") as mock_toggle:
                fake_entry_event = SimpleNamespace(widget=inst.widgets["api_entry"])
                inst._on_space_pressed(fake_entry_event)
                mock_toggle.assert_not_called()

                fake_root_event = SimpleNamespace(widget=root)
                ret = inst._on_space_pressed(fake_root_event)
                self.assertEqual(ret, "break")
                mock_toggle.assert_called_once()

            # 4. Verify resolution-proportional line scaling keeps settings_manager paired
            inst.line_coords = [[100, 100], [200, 200]]
            inst.settings_manager.update_setting("line_frame_size", [640, 480], save=False)
            inst._sync_line_to_frame_size(1280, 960)
            self.assertEqual(inst.line_coords, [[200, 200], [400, 400]])
            self.assertEqual(inst.settings_manager.get_setting("line_coords"), [[200, 200], [400, 400]])
            self.assertEqual(inst.settings_manager.get_setting("line_frame_size"), [1280, 960])

            # 5. Verify sync_offline_cache skips poisoned 400 batch after MAX_CLIENT_ATTEMPTS and flushes valid 200 batch
            inst.offline_manager.save_pending_payload([{"createdAt": "bad", "in": 0, "out": 0, "inFrame": 0}])
            bad_id = inst.offline_manager.get_pending_payloads()[0][0]
            for _ in range(OfflineManager.MAX_CLIENT_ATTEMPTS):
                inst.offline_manager.increment_attempts(bad_id)
            inst.offline_manager.save_pending_payload([{"createdAt": "ok", "in": 2, "out": 1, "inFrame": 3}])

            inst.api_endpoint_var.set(mock_url)
            inst.event_handlers.sync_offline_cache()
            deadline = time.time() + 4.0
            while time.time() < deadline:
                root.update()
                if inst.offline_manager.get_pending_count() == 0:
                    break
                time.sleep(0.05)

            self.assertEqual(inst.offline_manager.get_pending_count(), 0)
            self.assertEqual(len(post_log), 1)
            self.assertEqual(post_log[0][1][0]["createdAt"], "ok")
            self.assertEqual(
                post_headers[0],
                OfflineManager.compute_batch_key(post_log[0][1]),
            )

            # 6. Verify HTTP 400 increments attempts via _flush_pending_locked without deleting row
            post_log.clear()
            mode["status"] = 400
            inst.offline_manager.save_pending_payload([{"createdAt": "reject_400", "in": 1, "out": 0, "inFrame": 1}])
            for _ in range(OfflineManager.MAX_CLIENT_ATTEMPTS):
                inst._flush_offline_cache(api_url=mock_url)
            self.assertEqual(inst.offline_manager.get_pending_count(), 0)

            # 7. Verify load_first_frame and _load_webcam_preview_if_idle never clobber active running capture
            inst.running = True
            sentinel_cap = object()
            inst.cap = sentinel_cap
            inst.video_source_var.set("webcam")
            inst._load_webcam_preview_if_idle()
            inst.load_first_frame()
            self.assertIs(inst.cap, sentinel_cap)
            inst.running = False
            inst.cap = None

            # 8. Verify stale _update_ui_frame does not overwrite counts after stop
            inst.widgets["in_frame_val"].set("0")
            inst._ui_update_pending = True
            inst._update_ui_frame(np.zeros((10, 10, 3), dtype=np.uint8), 5, 2, 12)
            self.assertEqual(inst.widgets["in_frame_val"].get(), "0")
            self.assertFalse(inst._ui_update_pending)

            if inst.cap:
                inst.cap.release()
                inst.cap = None
            inst.video_playback_controls.release()
            root.destroy()
        finally:
            srv.shutdown()
            srv.server_close()
            with open(os.path.join(PROJECT_ROOT, "settings.json"), "wb") as f:
                f.write(orig_settings)
            if os.path.exists(tmp_db.name):
                os.remove(tmp_db.name)


class TestPersonReIDGallery(unittest.TestCase):
    @staticmethod
    def _draw_person(frame, x, y, w, h, top_bgr, mid_bgr, bot_bgr):
        # Paint distinct head/shirt/pants regions with light texture so std > 1.5
        y_a, y_b, y_c, y_d = y, y + int(h * 0.25), y + int(h * 0.65), y + h
        frame[y_a:y_b, x:x + w] = top_bgr
        frame[y_b:y_c, x:x + w] = mid_bgr
        frame[y_c:y_d, x:x + w] = bot_bgr
        frame[y_b:y_c:2, x:x + w:2] = np.clip(np.array(mid_bgr) + 20, 0, 255)

    def test_reidentifies_person_after_disappearing_and_separates_different_person(self):
        gallery = PersonReIDGallery(sim_threshold=0.72, instant_sim_threshold=0.75, max_inactive_sec=30.0)
        f1 = np.full((240, 400, 3), 20, dtype=np.uint8)
        # Person A (blue shirt, khaki pants) on left side
        self._draw_person(f1, 40, 40, 60, 140, (140, 170, 210), (200, 70, 30), (90, 160, 190))
        pids = gallery.update(f1, [[40, 40, 100, 180]], [1], now=1.0)
        self.assertEqual(pids, [1])
        # Build stable gallery samples for Person A
        for t in (1.1, 1.2):
            self.assertEqual(gallery.update(f1, [[42, 40, 102, 180]], [1], now=t), [1])

        # Person A disappears for 5 seconds, then reappears on the right side with raw_id=3 (+2!)
        f2 = np.full((240, 400, 3), 20, dtype=np.uint8)
        self._draw_person(f2, 270, 45, 60, 140, (140, 170, 210), (200, 70, 30), (90, 160, 190))
        pids_reentry = gallery.update(f2, [[270, 45, 330, 185]], [3], now=6.2)
        self.assertEqual(pids_reentry, [1])

        # Person B (bright red shirt, black pants) enters simultaneously -> gets pid=2, never steals 1
        self._draw_person(f2, 140, 45, 60, 140, (140, 170, 210), (30, 30, 220), (30, 30, 30))
        pids_both = gallery.update(f2, [[270, 45, 330, 185], [140, 45, 200, 185]], [3, 4], now=6.3)
        self.assertEqual(pids_both, [1, 2])

    def test_provisional_edge_entry_merges_and_blank_crop_is_ignored(self):
        self.assertIsNone(extract_appearance_embedding(np.zeros((200, 200, 3), dtype=np.uint8), [20, 20, 80, 160]))

        gallery = PersonReIDGallery(sim_threshold=0.72, instant_sim_threshold=0.80, max_inactive_sec=30.0)
        f1 = np.full((240, 400, 3), 20, dtype=np.uint8)
        self._draw_person(f1, 40, 40, 60, 140, (140, 170, 210), (40, 180, 60), (160, 100, 40))
        self._draw_person(f1, 160, 40, 60, 140, (140, 170, 210), (40, 40, 210), (35, 35, 35))
        # Two people observed initially -> pid 1 (green shirt) and pid 2 (red shirt)
        for t in (1.0, 1.1, 1.2):
            self.assertEqual(
                gallery.update(f1, [[40, 40, 100, 180], [160, 40, 220, 180]], [1, 2], now=t),
                [1, 2],
            )

        # Both leave; Person 1 re-enters partially occluded/noisy first (raw_id=9 -> provisional), then clearly on frame 2
        f_noise = np.full((240, 400, 3), 20, dtype=np.uint8)
        self._draw_person(f_noise, 280, 40, 60, 140, (90, 90, 90), (85, 85, 85), (80, 80, 80))
        first_pids = gallery.update(f_noise, [[280, 40, 340, 180]], [9], now=3.0)
        self.assertEqual(first_pids, [3])

        f_clear = np.full((240, 400, 3), 20, dtype=np.uint8)
        self._draw_person(f_clear, 280, 40, 60, 140, (140, 170, 210), (40, 180, 60), (160, 100, 40))
        second_pids = gallery.update(f_clear, [[280, 40, 340, 180]], [9], now=3.1)
        self.assertEqual(second_pids, [1])

    def test_gallery_evicts_after_max_inactive_sec(self):
        gallery = PersonReIDGallery(max_inactive_sec=5.0)
        f1 = np.full((200, 200, 3), 20, dtype=np.uint8)
        self._draw_person(f1, 40, 20, 60, 140, (140, 170, 210), (200, 70, 30), (90, 160, 190))
        self.assertEqual(gallery.update(f1, [[40, 20, 100, 160]], [1], now=1.0), [1])
        # After 10s (> 5.0s TTL), person 1 expired so raw_id=2 gets new persistent ID 2
        self.assertEqual(gallery.update(f1, [[40, 20, 100, 160]], [2], now=11.0), [2])


if __name__ == "__main__":
    unittest.main()
