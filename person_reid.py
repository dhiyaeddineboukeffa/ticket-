from collections import deque
import time

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment


def extract_appearance_embedding(frame, box):
    """
    Extracts a fast, illumination-robust, horizontally mirror-averaged appearance embedding
    from a person bounding box [x1, y1, x2, y2] in BGR format.
    Returns None for tiny or completely flat/blank crops (e.g., closed camera shutter).
    """
    if frame is None or frame.size == 0:
        return None
    h_img, w_img = frame.shape[:2]
    x1, y1, x2, y2 = [int(round(float(v))) for v in box]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w_img, x2), min(h_img, y2)
    bw, bh = x2 - x1, y2 - y1
    if bw < 10 or bh < 16:
        return None

    # Trim outer margins to reduce background bleed around body edges
    mx = int(bw * 0.14)
    my = int(bh * 0.05)
    cx1 = min(x2 - 4, x1 + mx)
    cx2 = max(cx1 + 4, x2 - mx)
    cy1 = min(y2 - 4, y1 + my)
    cy2 = max(cy1 + 4, y2 - my)
    crop = frame[cy1:cy2, cx1:cx2]
    if crop.size == 0 or float(np.std(crop)) < 1.5:
        return None

    # 1. Mirror-averaged 4x8 zero-centered LAB grid (handles left/right turns cleanly)
    grid_crop = cv2.resize(crop, (4, 8), interpolation=cv2.INTER_AREA)
    lab_grid = cv2.cvtColor(grid_crop, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab_sym = 0.5 * (lab_grid + lab_grid[:, ::-1, :])
    lab_sym[:, :, 0] = (lab_sym[:, :, 0] - 128.0) / 128.0
    lab_sym[:, :, 1] = (lab_sym[:, :, 1] - 128.0) / 64.0
    lab_sym[:, :, 2] = (lab_sym[:, :, 2] - 128.0) / 64.0
    spatial_vec = lab_sym.ravel()
    spatial_vec /= (np.linalg.norm(spatial_vec) + 1e-6)

    # 2. 4 vertical body strips (head, upper torso, lower torso, legs) with Root-HSV histograms
    crop_m = cv2.resize(crop, (48, 96), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(crop_m, cv2.COLOR_BGR2HSV)
    parts = [spatial_vec * 0.65]
    for ya, yb in ((0, 22), (22, 46), (46, 70), (70, 96)):
        hist = cv2.calcHist([hsv[ya:yb]], [0, 1, 2], None, [8, 4, 4], [0, 180, 0, 256, 0, 256]).flatten()
        hist = np.sqrt(np.maximum(hist, 0.0))
        hist /= (np.linalg.norm(hist) + 1e-6)
        parts.append(hist * 0.25)

    vec = np.concatenate(parts).astype(np.float32)
    vec /= (np.linalg.norm(vec) + 1e-6)
    return vec


class PersonReIDGallery:
    """
    Maintains a persistent appearance gallery across short/medium disappearances so
    individuals keep their assigned ID even after stepping out of frame or tracker resets.
    """

    PROVISIONAL_FRAMES = 4

    def __init__(
        self,
        sim_threshold=0.72,
        instant_sim_threshold=0.75,
        max_inactive_sec=120.0,
        max_samples=6,
        ema_alpha=0.20,
    ):
        self.sim_threshold = float(sim_threshold)
        self.instant_sim_threshold = float(instant_sim_threshold)
        self.max_inactive_sec = float(max_inactive_sec)
        self.max_samples = int(max_samples)
        self.ema_alpha = float(ema_alpha)
        self.reset()

    def reset(self):
        self._next_pid = 1
        self._raw_to_pid = {}      # raw_track_id -> persistent_id
        self._pid_to_raw = {}      # persistent_id -> raw_track_id
        self._gallery = {}         # persistent_id -> {'ema': vec, 'samples': deque, 'last_seen': float}
        self._provisional = {}     # raw_track_id -> {'pid': int, 'hits': int, 'samples': list}

    def _evict_stale(self, now):
        expired_pids = [
            pid for pid, info in self._gallery.items()
            if (now - info['last_seen']) > self.max_inactive_sec
        ]
        for pid in expired_pids:
            old_raw = self._pid_to_raw.pop(pid, None)
            if old_raw is not None and self._raw_to_pid.get(old_raw) == pid:
                del self._raw_to_pid[old_raw]
                self._provisional.pop(old_raw, None)
            del self._gallery[pid]

    def _update_gallery_entry(self, pid, emb, now, conf=1.0):
        if emb is None:
            if pid in self._gallery:
                self._gallery[pid]['last_seen'] = now
            return
        entry = self._gallery.get(pid)
        if entry is None:
            self._gallery[pid] = {
                'ema': emb.copy(),
                'samples': deque([emb.copy()], maxlen=self.max_samples),
                'last_seen': now,
            }
            return

        entry['last_seen'] = now
        # Only adapt appearance memory on confident detections so partial glitches don't pollute it
        if conf < 0.65:
            return
        ema = (1.0 - self.ema_alpha) * entry['ema'] + self.ema_alpha * emb
        ema /= (np.linalg.norm(ema) + 1e-6)
        entry['ema'] = ema
        if not entry['samples'] or max(float(np.dot(emb, s)) for s in entry['samples']) < 0.96:
            entry['samples'].append(emb.copy())

    def _score_similarity(self, query_emb, pid):
        entry = self._gallery[pid]
        ema_sim = float(np.dot(query_emb, entry['ema']))
        sample_sim = max(float(np.dot(query_emb, s)) for s in entry['samples']) if entry['samples'] else ema_sim
        return 0.6 * sample_sim + 0.4 * ema_sim

    def _bind(self, raw_id, pid, emb, now, conf=1.0):
        prev_raw = self._pid_to_raw.get(pid)
        if prev_raw is not None and prev_raw != raw_id and self._raw_to_pid.get(prev_raw) == pid:
            del self._raw_to_pid[prev_raw]
            self._provisional.pop(prev_raw, None)
        self._raw_to_pid[raw_id] = pid
        self._pid_to_raw[pid] = raw_id
        self._update_gallery_entry(pid, emb, now, conf=conf)

    def _promote_provisional(self, rid, matched_pid, emb, now, conf=1.0):
        prov = self._provisional.pop(rid, None)
        if prov is not None:
            old_pid = prov['pid']
            if old_pid != matched_pid:
                self._gallery.pop(old_pid, None)
                if self._pid_to_raw.get(old_pid) == rid:
                    del self._pid_to_raw[old_pid]
                if old_pid == self._next_pid - 1:
                    self._next_pid -= 1
        self._bind(rid, matched_pid, emb, now, conf=conf)

    def update(self, frame, xyxy_boxes, raw_ids, now=None, confs=None):
        """
        Maps raw tracker IDs to persistent person IDs based on stored appearance embeddings.
        Returns a list of persistent integer IDs aligned with raw_ids.
        """
        if not raw_ids:
            return []
        if now is None:
            now = time.monotonic()

        self._evict_stale(now)
        raw_set = set(int(r) for r in raw_ids)

        locked_pids = set()
        for rid in raw_set:
            if rid in self._raw_to_pid:
                locked_pids.add(self._raw_to_pid[rid])

        embeddings = [extract_appearance_embedding(frame, box) for box in xyxy_boxes]
        det_confs = [float(c) for c in confs] if confs is not None and len(confs) == len(raw_ids) else [1.0] * len(raw_ids)
        remapped = [None] * len(raw_ids)
        reid_candidates = []  # (frame_idx, raw_id, is_provisional)

        # Pass 1: handle known bindings; collect new or short provisional edge-entry tracks for ReID
        for i, (raw_id, emb) in enumerate(zip(raw_ids, embeddings)):
            rid = int(raw_id)
            if rid in self._raw_to_pid:
                pid = self._raw_to_pid[rid]
                prov = self._provisional.get(rid)
                if prov is not None:
                    prov['hits'] += 1
                    if emb is not None:
                        prov['samples'].append(emb)
                    if prov['hits'] <= self.PROVISIONAL_FRAMES:
                        reid_candidates.append((i, rid, True))
                        continue
                    self._provisional.pop(rid, None)
                remapped[i] = pid
                self._update_gallery_entry(pid, emb, now, conf=det_confs[i])
            else:
                reid_candidates.append((i, rid, False))

        if not reid_candidates:
            return remapped

        # Pass 2: match candidate raw tracks one-to-one against inactive gallery identities
        prov_pids = {self._provisional[r]['pid'] for _, r, is_p in reid_candidates if is_p and r in self._provisional}
        inactive_pids = [
            pid for pid in self._gallery
            if pid not in locked_pids and pid not in prov_pids and self._pid_to_raw.get(pid) not in raw_set
        ]

        query_candidates = []
        for idx, rid, is_p in reid_candidates:
            emb = embeddings[idx]
            vecs = []
            if emb is not None:
                vecs.append(emb)
            if is_p and rid in self._provisional and len(self._provisional[rid]['samples']) > 1:
                q_mean = np.mean(self._provisional[rid]['samples'], axis=0).astype(np.float32)
                q_mean /= (np.linalg.norm(q_mean) + 1e-6)
                vecs.append(q_mean)
            query_candidates.append(vecs)

        matched_positions = set()
        if inactive_pids:
            cost = np.full((len(reid_candidates), len(inactive_pids)), 1.0, dtype=np.float32)
            sims = np.zeros((len(reid_candidates), len(inactive_pids)), dtype=np.float32)
            for qi, vecs in enumerate(query_candidates):
                if not vecs:
                    continue
                for gi, pid in enumerate(inactive_pids):
                    sim = max(self._score_similarity(v, pid) for v in vecs)
                    sims[qi, gi] = sim
                    cost[qi, gi] = 1.0 - sim

            row_ind, col_ind = linear_sum_assignment(cost)
            for qi, gi in zip(row_ind, col_ind):
                idx, rid, is_p = reid_candidates[qi]
                pid = inactive_pids[gi]
                if is_p:
                    req_thresh = self.sim_threshold
                elif len(inactive_pids) == 1:
                    req_thresh = self.sim_threshold
                else:
                    req_thresh = self.instant_sim_threshold

                if sims[qi, gi] >= req_thresh and pid not in locked_pids:
                    if is_p:
                        old_prov_pid = self._provisional[rid]['pid']
                        locked_pids.discard(old_prov_pid)
                        self._promote_provisional(rid, pid, embeddings[idx], now, conf=det_confs[idx])
                    else:
                        self._bind(rid, pid, embeddings[idx], now, conf=det_confs[idx])
                    locked_pids.add(pid)
                    remapped[idx] = pid
                    matched_positions.add(qi)

        # Pass 3: keep unmatched provisional tracks or mint new provisional persistent IDs
        for qi, (idx, rid, is_p) in enumerate(reid_candidates):
            if qi in matched_positions:
                continue
            emb = embeddings[idx]
            if is_p:
                pid = self._raw_to_pid[rid]
                self._update_gallery_entry(pid, emb, now, conf=det_confs[idx])
                remapped[idx] = pid
            else:
                new_pid = self._next_pid
                self._next_pid += 1
                self._bind(rid, new_pid, emb, now, conf=det_confs[idx])
                if emb is not None and self.PROVISIONAL_FRAMES > 1:
                    self._provisional[rid] = {
                        'pid': new_pid,
                        'hits': 1,
                        'samples': [emb.copy()],
                    }
                locked_pids.add(new_pid)
                remapped[idx] = new_pid

        return remapped
