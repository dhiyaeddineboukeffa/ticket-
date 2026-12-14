import cv2
from ultralytics import YOLO
import numpy as np
import os
import time
import torch

from person_reid import PersonReIDGallery

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def _resolve_asset_path(file_path):
    if file_path and not os.path.isabs(file_path) and not os.path.dirname(file_path):
        candidate = os.path.join(BASE_DIR, file_path)
        if os.path.exists(candidate):
            return candidate
    return file_path


def _resolve_tracker_path(tracker_name):
    if tracker_name and not os.path.isabs(tracker_name):
        for folder in (os.path.join(BASE_DIR, "trackers"), BASE_DIR):
            candidate = os.path.join(folder, tracker_name)
            if os.path.exists(candidate):
                return candidate
    return tracker_name


class VideoProcessor:
    COOLDOWN_FRAMES = 15
    MAX_MISSED_FRAMES = 30
    HYSTERESIS_PX = 8.0
    MIN_TRACK_AGE = 3
    STATIC_CONF_TRUST_THRESH = 0.70
    STATIC_MIN_MOTION_PX = 10.0

    def __init__(self, model_path='yolov8n.pt', class_list_path='coco.txt', conf_threshold=0.45, tracker_type='bytetrack_people.yaml'):
        self.device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
        self.model_path = model_path
        self.model = YOLO(_resolve_asset_path(model_path))
        self.class_list = self._load_class_list(_resolve_asset_path(class_list_path))
        self.person_class_index = self.class_list.index('person') if 'person' in self.class_list else -1

        self.conf_threshold = float(conf_threshold)
        self.tracker_type = tracker_type
        self._tracker_dirty = False

        self.line_coords = None
        self.line_vector = None
        self.line_normal = None
        self.unit_normal = None

        self.direction_swapped = False
        self.reid_gallery = PersonReIDGallery()
        self._raw_track_gate = {}

        # Real-time performance metrics
        self.last_latency_ms = 0.0
        self.last_fps = 0.0
        self._fps_history = []

        self.reset()

    def _sync_tracker_thresholds(self):
        """Syncs runtime ByteTrack/BoT-SORT thresholds to UI confidence."""
        predictor = getattr(self.model, 'predictor', None)
        trackers = getattr(predictor, 'trackers', None) if predictor is not None else None
        if not trackers:
            return
        high = float(self.conf_threshold)
        low = min(high, max(0.25, high * 0.6))
        for tr in trackers:
            args = getattr(tr, 'args', None)
            if args is not None:
                args.track_high_thresh = high
                args.new_track_thresh = high
                args.track_low_thresh = low

    def _reset_internal_trackers(self):
        """Resets Ultralytics tracker state without duplicating registered callbacks."""
        predictor = getattr(self.model, 'predictor', None)
        if predictor is None:
            return
        if self._tracker_dirty:
            self.model = YOLO(_resolve_asset_path(self.model_path))
            self._tracker_dirty = False
            return
        trackers = getattr(predictor, 'trackers', None)
        if trackers:
            for tr in trackers:
                try:
                    tr.reset()
                except Exception:
                    pass

    def set_confidence(self, conf):
        """Updates detection confidence threshold and live tracker thresholds."""
        self.conf_threshold = float(conf)
        self._sync_tracker_thresholds()

    def set_tracker(self, tracker_name):
        """Updates tracker config and marks predictor for clean re-init on next run."""
        if tracker_name != self.tracker_type:
            self.tracker_type = tracker_name
            if getattr(self.model, 'predictor', None) is not None:
                self._tracker_dirty = True
        self.reset_tracking()

    def reload_model(self, model_path):
        """Dynamically reloads a different model weight file."""
        resolved = _resolve_asset_path(model_path)
        if os.path.exists(resolved) or model_path.endswith('.pt'):
            self.model_path = model_path
            self.model = YOLO(resolved)
            self.reset()

    def _load_class_list(self, file_path):
        if not os.path.exists(file_path):
            print(f"Warning: Class list file not found at {file_path}. Only 'person' will be detected.")
            return ['person']
        with open(file_path, "r") as file:
            return file.read().strip().split("\n")

    def set_line_and_direction(self, line_coords):
        self.line_coords = line_coords
        self.line_vector = None
        self.line_normal = None
        self.unit_normal = None
        if line_coords and len(line_coords) == 2:
            p1 = np.array(self.line_coords[0], dtype=float)
            p2 = np.array(self.line_coords[1], dtype=float)
            self.line_vector = p2 - p1
            self.line_normal = np.array([-self.line_vector[1], self.line_vector[0]])
            norm = float(np.linalg.norm(self.line_normal))
            if norm > 0:
                self.unit_normal = self.line_normal / norm

    def switch_direction(self):
        """Swaps the logic for IN and OUT counts."""
        self.direction_swapped = not self.direction_swapped

    def set_direction_swapped(self, is_swapped):
        """Sets the direction based on loaded settings."""
        self.direction_swapped = is_swapped

    def get_in_arrow_vector(self):
        """Calculates the normalized vector for the 'IN' arrow to be drawn by the UI."""
        if self.unit_normal is None:
            return None
        return self.unit_normal if self.direction_swapped else -self.unit_normal

    def reset(self):
        self.track_history = {}
        self.counter_in = 0
        self.counter_out = 0
        self.people_in_frame = 0
        self._fps_history.clear()
        self._raw_track_gate.clear()
        self.reid_gallery.reset()
        self._reset_internal_trackers()

    def reset_tracking(self):
        """Clears per-track positions and internal tracker state without resetting cumulative IN/OUT counters."""
        self.track_history.clear()
        self.people_in_frame = 0
        self._raw_track_gate.clear()
        self.reid_gallery.reset()
        self._reset_internal_trackers()

    def reset_counters(self):
        """Resets the IN and OUT counters without resetting the model."""
        self.counter_in = 0
        self.counter_out = 0
        self.reset_tracking()

    @staticmethod
    def _orientation(A, B, C):
        """Returns cross product orientation (>0 CCW, <0 CW, 0 collinear)."""
        return (B[0] - A[0]) * (C[1] - A[1]) - (B[1] - A[1]) * (C[0] - A[0])

    @staticmethod
    def _on_segment(A, B, C):
        """Returns True if point B lies on closed segment AC."""
        return (
            min(A[0], C[0]) <= B[0] <= max(A[0], C[0])
            and min(A[1], C[1]) <= B[1] <= max(A[1], C[1])
        )

    @classmethod
    def _segments_intersect(cls, A, B, C, D):
        """Returns True if closed line segments AB and CD intersect (including collinear/endpoints)."""
        o1 = cls._orientation(A, B, C)
        o2 = cls._orientation(A, B, D)
        o3 = cls._orientation(C, D, A)
        o4 = cls._orientation(C, D, B)

        if (o1 > 0 and o2 < 0 or o1 < 0 and o2 > 0) and (o3 > 0 and o4 < 0 or o3 < 0 and o4 > 0):
            return True
        if o1 == 0 and cls._on_segment(A, C, B):
            return True
        if o2 == 0 and cls._on_segment(A, D, B):
            return True
        if o3 == 0 and cls._on_segment(C, A, D):
            return True
        if o4 == 0 and cls._on_segment(C, B, D):
            return True
        return False

    @staticmethod
    def _crossing_param_along_line(p1, p2, prev_pt, curr_pt):
        """Returns normalized parameter t along segment p1->p2 where prev_pt->curr_pt crosses the infinite line, or None."""
        lx = p2[0] - p1[0]
        ly = p2[1] - p1[1]
        mx = curr_pt[0] - prev_pt[0]
        my = curr_pt[1] - prev_pt[1]
        denom = lx * (-my) - ly * (-mx)
        if abs(denom) < 1e-9:
            return None
        rx = prev_pt[0] - p1[0]
        ry = prev_pt[1] - p1[1]
        return (rx * (-my) - ry * (-mx)) / denom

    def _filter_static_false_positives(self, boxes_xywh, raw_ids, confs):
        """
        Suppresses stationary low-confidence detections (e.g. hanging bags/coats) until
        they either reach STATIC_CONF_TRUST_THRESH or move >= STATIC_MIN_MOTION_PX.
        """
        active_rids = set()
        kept_indices = []
        for idx, (box, raw_id, det_conf) in enumerate(zip(boxes_xywh, raw_ids, confs)):
            rid = int(raw_id)
            active_rids.add(rid)
            cx, cy = float(box[0]), float(box[1])
            gate = self._raw_track_gate.get(rid)
            if gate is None:
                gate = {
                    'init_pos': (cx, cy),
                    'max_disp': 0.0,
                    'max_conf': float(det_conf),
                    'confirmed': float(det_conf) >= self.STATIC_CONF_TRUST_THRESH,
                    'missed': 0,
                }
                self._raw_track_gate[rid] = gate
            else:
                gate['missed'] = 0
                disp = float(np.hypot(cx - gate['init_pos'][0], cy - gate['init_pos'][1]))
                if disp > gate['max_disp']:
                    gate['max_disp'] = disp
                if float(det_conf) > gate['max_conf']:
                    gate['max_conf'] = float(det_conf)
                if not gate['confirmed'] and (
                    gate['max_conf'] >= self.STATIC_CONF_TRUST_THRESH
                    or gate['max_disp'] >= self.STATIC_MIN_MOTION_PX
                ):
                    gate['confirmed'] = True
            if gate['confirmed']:
                kept_indices.append(idx)

        stale_gates = []
        for rid, gate in self._raw_track_gate.items():
            if rid not in active_rids:
                gate['missed'] += 1
                if gate['missed'] > self.MAX_MISSED_FRAMES:
                    stale_gates.append(rid)
        for rid in stale_gates:
            del self._raw_track_gate[rid]
        return kept_indices

    def process_frame(self, frame, draw_annotations=True):
        t_start = time.perf_counter()
        
        # Check if CUDA is available
        if self.device == 'cpu' and torch.cuda.is_available():
            self.device = 'cuda:0'

        is_cuda = self.device.startswith('cuda')

        # Respect user's confidence threshold so low-conf background objects cannot hijack tracks
        detector_conf = float(self.conf_threshold)
        tracker_arg = _resolve_tracker_path(self.tracker_type)

        results = self.model.track(
            frame,
            persist=True,
            classes=[self.person_class_index],
            conf=detector_conf,
            iou=0.5,
            tracker=tracker_arg,
            device=self.device,
            half=is_cuda,
            verbose=False
        )
        self._sync_tracker_thresholds()

        t_elapsed = time.perf_counter() - t_start
        self.last_latency_ms = t_elapsed * 1000.0
        current_fps = 1.0 / t_elapsed if t_elapsed > 0 else 0.0
        self._fps_history.append(current_fps)
        if len(self._fps_history) > 15:
            self._fps_history.pop(0)
        self.last_fps = sum(self._fps_history) / len(self._fps_history)
        
        num_boxes = len(results[0].boxes) if results[0].boxes is not None else 0
        self.people_in_frame = num_boxes

        if results[0].boxes is None or results[0].boxes.id is None:
            annotated_frame = results[0].plot() if draw_annotations else frame
            if self.line_coords is None or len(self.line_coords) < 2:
                return annotated_frame, self.counter_in, self.counter_out, self.people_in_frame
            # Keep brief track history across single-frame ID dropouts before pruning
            stale_ids = []
            for tid, data in self.track_history.items():
                data['missed'] = data.get('missed', 0) + 1
                if data['cooldown'] > 0:
                    data['cooldown'] -= 1
                if data['missed'] > self.MAX_MISSED_FRAMES:
                    stale_ids.append(tid)
            for tid in stale_ids:
                del self.track_history[tid]
            return annotated_frame, self.counter_in, self.counter_out, self.people_in_frame

        boxes_all = results[0].boxes.xywh.cpu().tolist()
        raw_all_ids = results[0].boxes.id.int().cpu().tolist()
        if hasattr(results[0].boxes, 'conf') and results[0].boxes.conf is not None:
            confs_all = results[0].boxes.conf.cpu().tolist()
        else:
            confs_all = [1.0] * len(raw_all_ids)

        kept_idx = self._filter_static_false_positives(boxes_all, raw_all_ids, confs_all)
        if len(kept_idx) < len(raw_all_ids):
            if hasattr(results[0].boxes, 'data') and getattr(results[0].boxes, 'is_track', False):
                keep_t = torch.as_tensor(kept_idx, dtype=torch.long, device=results[0].boxes.data.device)
                results[0] = results[0][keep_t] if len(kept_idx) > 0 else results[0][:0]

        self.people_in_frame = len(kept_idx)
        boxes = [boxes_all[i] for i in kept_idx]
        raw_track_ids = [raw_all_ids[i] for i in kept_idx]
        kept_confs = [confs_all[i] for i in kept_idx]

        if raw_track_ids and hasattr(results[0].boxes, 'xyxy'):
            xyxy_all = results[0].boxes.xyxy.cpu().numpy()
            xyxy_boxes = xyxy_all if len(xyxy_all) == len(raw_track_ids) else [xyxy_all[i] for i in kept_idx]
            track_ids = self.reid_gallery.update(frame, xyxy_boxes, raw_track_ids, confs=kept_confs)
        else:
            track_ids = raw_track_ids

        # Update displayed IDs on the YOLO Boxes object before plotting (clone out of InferenceMode tensor)
        if track_ids and hasattr(results[0].boxes, 'data') and getattr(results[0].boxes, 'is_track', False):
            boxes_data = results[0].boxes.data.clone()
            boxes_data[:, -3] = torch.as_tensor(
                track_ids,
                dtype=boxes_data.dtype,
                device=boxes_data.device,
            )
            results[0].boxes.data = boxes_data

        annotated_frame = results[0].plot() if draw_annotations else frame

        if self.line_coords is None or len(self.line_coords) < 2:
            return annotated_frame, self.counter_in, self.counter_out, self.people_in_frame

        p1 = tuple(self.line_coords[0])
        p2 = tuple(self.line_coords[1])
        p1_arr = np.array(p1, dtype=float)

        for box, track_id in zip(boxes, track_ids):
            x, y, w, h = box
            curr_center = (float(x), float(y))
            if self.unit_normal is None:
                continue
            dist = float(np.dot(np.array(curr_center) - p1_arr, self.unit_normal))
            curr_zone = 1 if dist >= self.HYSTERESIS_PX else (-1 if dist <= -self.HYSTERESIS_PX else 0)

            if track_id not in self.track_history:
                self.track_history[track_id] = {
                    'pos': curr_center,
                    'side': dist,
                    'hits': 1,
                    'last_zone': curr_zone,
                    'last_zone_pos': curr_center if curr_zone != 0 else None,
                    'cooldown': 0,
                    'missed': 0
                }
            else:
                data = self.track_history[track_id]
                data['hits'] = data.get('hits', 1) + 1
                data['missed'] = 0

                if data['cooldown'] > 0:
                    data['cooldown'] -= 1

                prev_zone = data.get('last_zone', 0)
                if (
                    data['cooldown'] == 0
                    and data['hits'] >= self.MIN_TRACK_AGE
                    and curr_zone != 0
                    and prev_zone != 0
                    and curr_zone != prev_zone
                ):
                    anchor = data.get('last_zone_pos') or data['pos']
                    intersected = self._segments_intersect(p1, p2, anchor, curr_center)
                    t_param = self._crossing_param_along_line(p1, p2, anchor, curr_center)
                    crossed_finite_segment = (t_param is not None) and (-0.02 <= t_param <= 1.02)

                    if intersected or crossed_finite_segment:
                        motion_vec = np.array(curr_center) - np.array(anchor)
                        motion_side = float(np.dot(motion_vec, self.unit_normal))

                        is_in = motion_side < 0 if not self.direction_swapped else motion_side > 0

                        line_pt1 = (int(p1[0]), int(p1[1]))
                        line_pt2 = (int(p2[0]), int(p2[1]))

                        if is_in:
                            self.counter_in += 1
                            if draw_annotations:
                                cv2.line(annotated_frame, line_pt1, line_pt2, (0, 255, 0), 4)
                            data['cooldown'] = self.COOLDOWN_FRAMES
                        else:
                            self.counter_out += 1
                            if draw_annotations:
                                cv2.line(annotated_frame, line_pt1, line_pt2, (0, 0, 255), 4)
                            data['cooldown'] = self.COOLDOWN_FRAMES

                data['pos'] = curr_center
                data['side'] = dist
                if curr_zone != 0:
                    data['last_zone'] = curr_zone
                    data['last_zone_pos'] = curr_center

        # Prune track_history only after MAX_MISSED_FRAMES consecutive missed frames
        current_ids = set(track_ids)
        stale_ids = []
        for tid, data in self.track_history.items():
            if tid not in current_ids:
                data['missed'] = data.get('missed', 0) + 1
                if data['cooldown'] > 0:
                    data['cooldown'] -= 1
                if data['missed'] > self.MAX_MISSED_FRAMES:
                    stale_ids.append(tid)
        for tid in stale_ids:
            del self.track_history[tid]

        return annotated_frame, self.counter_in, self.counter_out, self.people_in_frame