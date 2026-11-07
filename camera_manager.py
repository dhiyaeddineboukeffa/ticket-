import cv2
import os
import threading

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
            try:
                from pygrabber.dshow_graph import FilterGraph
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
