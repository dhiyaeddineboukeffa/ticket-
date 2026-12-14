import cv2
import os
import threading
import time

# Deprioritize MSMF on Windows so OpenCV doesn't default to problematic MSMF grabber
if os.name == 'nt':
    os.environ.setdefault("OPENCV_VIDEOIO_PRIORITY_MSMF", "0")
    try:
        cv2.setLogLevel(0)
    except Exception:
        pass

class CameraManager:
    def __init__(self):
        self._lock = threading.Lock()

    def get_available_webcams(self):
        """
        Detects and returns a list of available webcam devices.
        Returns a list of dicts: [{'index': 0, 'name': 'USB HD Webcam', 'label': '0: USB HD Webcam'}, ...]
        Uses pygrabber FilterGraph on Windows for instant, non-blocking DirectShow device naming.
        """
        devices = []
        if os.name == 'nt':
            with self._lock:
                co_init = False
                graph = None
                try:
                    import comtypes
                    from pygrabber.dshow_graph import FilterGraph
                    comtypes.CoInitialize()
                    co_init = True
                    graph = FilterGraph()
                    names = graph.get_input_devices()
                    for idx, name in enumerate(names):
                        devices.append({
                            'index': idx,
                            'name': name,
                            'label': f"{idx}: {name}"
                        })
                    if devices:
                        return devices
                except Exception:
                    pass
                finally:
                    if graph is not None:
                        del graph
                    if co_init:
                        try:
                            comtypes.CoUninitialize()
                        except Exception:
                            pass

        # Fallback device discovery
        with self._lock:
            backend = cv2.CAP_DSHOW if os.name == 'nt' else cv2.CAP_ANY
            for i in range(4): 
                try:
                    cap = cv2.VideoCapture(i, backend)
                    if cap.isOpened():
                        ret, frame = cap.read()
                        if ret and frame is not None:
                            devices.append({
                                'index': i,
                                'name': f"Camera {i}",
                                'label': f"{i}: Camera {i}"
                            })
                        cap.release()
                    else:
                        if i >= 2 and not devices:
                            break
                except Exception:
                    pass
        return devices

    def open_video_source(self, source_type, source_path):
        """
        Opens a video capture object based on source type and path.
        Returns the cv2.VideoCapture object or None if failed.
        """
        with self._lock:
            cap = None
            if source_type == "video":
                if not source_path:
                    return None
                cap = cv2.VideoCapture(source_path)
            elif source_type == "webcam":
                try:
                    if isinstance(source_path, str) and ":" in source_path:
                        cam_idx = int(source_path.split(":")[0].strip())
                    else:
                        cam_idx = int(source_path)
                except (ValueError, TypeError):
                    return None

                # On Windows, DirectShow (CAP_DSHOW) avoids MSMF capture failure (-2147483638)
                if os.name == 'nt':
                    try:
                        cap = cv2.VideoCapture(cam_idx, cv2.CAP_DSHOW)
                        if not cap.isOpened():
                            if cap:
                                cap.release()
                            cap = cv2.VideoCapture(cam_idx)
                    except Exception:
                        cap = cv2.VideoCapture(cam_idx)
                else:
                    cap = cv2.VideoCapture(cam_idx)

                if cap and cap.isOpened():
                    # Set buffer size to 1 for lowest latency real-time streaming
                    try:
                        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    except Exception:
                        pass
                    # Flush uninitialized hardware/driver buffer frames (DirectShow Frame 0 static artifact)
                    for _ in range(5):
                        cap.read()
            elif source_type == "ipcam":
                if not source_path:
                    return None
                cap = cv2.VideoCapture(source_path)

            if cap and not cap.isOpened():
                cap.release()
                return None
            return cap


class LatestFrameGrabber:
    """
    Continuously reads live camera/RTSP frames on a dedicated thread and retains only
    the latest frame so AI inference never falls behind buffered frames.
    Automatically attempts reconnect with exponential backoff on stream drops.
    """

    def __init__(self, cap, open_fn=None, on_status=None, reconnect_after_failures=10):
        self.cap = cap
        self.open_fn = open_fn
        self.on_status = on_status
        self.reconnect_after_failures = reconnect_after_failures

        self._cond = threading.Condition()
        self._running = False
        self._thread = None
        self._latest_frame = None
        self._seq = 0
        self._failed_permanently = False

    def start(self):
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._reader_loop, daemon=True)
        self._thread.start()

    def _reader_loop(self):
        consecutive_failures = 0
        backoff = 0.5
        while self._running:
            cap = self.cap
            if cap is not None and cap.isOpened():
                ret, frame = cap.read()
                if ret and frame is not None:
                    consecutive_failures = 0
                    backoff = 0.5
                    with self._cond:
                        self._latest_frame = frame
                        self._seq += 1
                        self._cond.notify_all()
                    continue

            consecutive_failures += 1
            if consecutive_failures < self.reconnect_after_failures:
                time.sleep(0.02)
                continue

            if callable(self.open_fn):
                if callable(self.on_status):
                    self.on_status("Stream interrupted. Reconnecting...", True)
                if self.cap is not None:
                    try:
                        self.cap.release()
                    except Exception:
                        pass
                    self.cap = None
                time.sleep(backoff)
                if not self._running:
                    break
                try:
                    new_cap = self.open_fn()
                except Exception:
                    new_cap = None
                if new_cap is not None and new_cap.isOpened():
                    self.cap = new_cap
                    consecutive_failures = 0
                    backoff = 0.5
                    if callable(self.on_status):
                        self.on_status("Stream reconnected.", False)
                    continue
                backoff = min(backoff * 2.0, 5.0)
            else:
                with self._cond:
                    self._failed_permanently = True
                    self._cond.notify_all()
                break

    def read_latest(self, last_seq, timeout=0.5):
        """Waits for a frame newer than last_seq; returns (ok, frame, seq, fatal)."""
        with self._cond:
            if self._seq == last_seq and not self._failed_permanently and self._running:
                self._cond.wait(timeout=timeout)
            if self._failed_permanently:
                return False, None, self._seq, True
            if self._seq == last_seq or self._latest_frame is None:
                return False, None, last_seq, False
            return True, self._latest_frame.copy(), self._seq, False

    def stop(self):
        self._running = False
        with self._cond:
            self._cond.notify_all()
        if self._thread and threading.current_thread() != self._thread:
            self._thread.join(timeout=1.5)
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass
            self.cap = None
