import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import threading
import time
from datetime import datetime
import os
import requests 

# Import refactored modules
from camera_manager import CameraManager, LatestFrameGrabber
from video_playback_controls import VideoPlaybackControls
from app_logger import AppLogger
from settings_manager import SettingsManager
from video_processor import VideoProcessor
from offline_manager import OfflineManager

# Import new UI-related modules
import gui_elements
from event_handlers import EventHandlers
from video_display_manager import VideoDisplayManager

class PeopleCounterApp:
    def __init__(self, root):
        self.root = root
        self.root.title("People Counter v2.0")
        self.root.geometry("1280x720")
        self.root.configure(bg="#F0F8FF")

        # --- Initialize Managers and Core Logic ---
        self.settings_manager = SettingsManager()
        self.logger = AppLogger()
        self.camera_manager = CameraManager()
        self.video_playback_controls = VideoPlaybackControls()
        self.processor = VideoProcessor(model_path='yolov8n.pt', class_list_path='coco.txt', conf_threshold=0.45, tracker_type='bytetrack_people.yaml')
        self.offline_manager = OfflineManager()

        # --- State Variables (Tkinter StringVars for UI binding) ---
        self.video_source_var = tk.StringVar()
        self.video_path_var = tk.StringVar()
        self.ip_url_var = tk.StringVar()
        self.webcam_index_var = tk.StringVar(value="0")
        self.api_endpoint_var = tk.StringVar() 
        self.conf_var = tk.DoubleVar(value=0.45)
        self.model_var = tk.StringVar(value="yolov8n.pt")
        self.tracker_var = tk.StringVar(value="bytetrack_people.yaml") 

        # --- Application Internal State ---
        self.cap = None
        self.frame_grabber = None
        self.running = False
        self.drawing_line = False
        self.line_coords = []
        self.last_preview_frame = None
        self.active_source_type = "video"
        self.active_api_url = ""

        self.log_data = [] # Data collected for API export
        self._log_lock = threading.Lock()
        self._send_lock = threading.Lock()
        self._ui_update_pending = False
        self._resize_after_id = None
        self._initializing = False
        self._active_send_thread = None
        self._pending_flush_url = ""
        self._last_logged_counts = None
        self._last_logged_record = None
        self.start_time = None
        self.video_thread = None

        # --- UI Initialization ---
        self.style = ttk.Style()
        self.style.theme_use('clam')
        self._configure_styles()

        # Dictionary to hold references to UI widgets created by gui_elements
        self.widgets = {}

        # Initialize EventHandlers *before* building the UI
        self.event_handlers = EventHandlers(self)

        self.video_display_manager = None # Placeholder, initialized after _build_ui

        self._build_ui() # Build the UI layout

        # Now that self.widgets['video_label'] exists, initialize VideoDisplayManager properly
        self.video_display_manager = VideoDisplayManager(
            self.widgets['video_label'],
            on_resize=self._on_video_resized
        )

        # --- Load Settings and Initial State ---
        self._initializing = True
        self.load_initial_settings()
        self.conf_var.trace_add("write", self._on_conf_changed)
        self.event_handlers.on_source_change()
        self._initializing = False
        if self.video_source_var.get() == "webcam":
            self.update_webcam_list(on_complete=self._load_webcam_preview_if_idle)
        else:
            self.update_webcam_list()

    def _configure_styles(self):
        """Configures dark slate ttk styles for the modern operations console."""
        self.root.configure(bg="#0F172A")
        
        self.style.configure(".", background="#0F172A", foreground="#F8FAFC")
        self.style.configure("TFrame", background="#0F172A")
        self.style.configure("LeftPanel.TFrame", background="#0F172A")
        self.style.configure("Card.TFrame", background="#1E293B")
        
        self.style.configure("TLabelframe", background="#1E293B", bordercolor="#334155", relief="flat")
        self.style.configure("TLabelframe.Label", background="#1E293B", foreground="#38BDF8", font=("Segoe UI", 9, "bold"))
        
        self.style.configure("TLabel", background="#1E293B", foreground="#F8FAFC", font=("Segoe UI", 9))
        self.style.configure("Bold.TLabel", background="#1E293B", foreground="#F8FAFC", font=("Segoe UI", 12, "bold"))
        self.style.configure("Count.TLabel", background="#1E293B", font=("Consolas", 18, "bold"))
        self.style.configure("Status.TLabel", background="#0F172A", font=("Segoe UI", 9), foreground="#38BDF8")
        self.style.configure("Error.Status.TLabel", background="#0F172A", font=("Segoe UI", 9, "bold"), foreground="#EF4444")
        
        self.style.configure("TNotebook", background="#0F172A", borderwidth=0)
        self.style.configure("TNotebook.Tab", background="#1E293B", foreground="#94A3B8", padding=[14, 6], font=("Segoe UI", 9, "bold"))
        self.style.map("TNotebook.Tab", background=[("selected", "#2563EB")], foreground=[("selected", "#FFFFFF")])
        
        # Action Buttons
        self.style.configure("TButton", background="#334155", foreground="#FFFFFF", borderwidth=0, padding=5, font=("Segoe UI", 9, "bold"))
        self.style.map("TButton", background=[("active", "#475569"), ("disabled", "#1E293B")], foreground=[("disabled", "#64748B")])
        
        self.style.configure("Primary.TButton", background="#2563EB", foreground="#FFFFFF", borderwidth=0, padding=5, font=("Segoe UI", 9, "bold"))
        self.style.map("Primary.TButton", background=[("active", "#1D4ED8"), ("disabled", "#1E293B")], foreground=[("disabled", "#64748B")])
        
        self.style.configure("Secondary.TButton", background="#334155", foreground="#F8FAFC", borderwidth=0, padding=4, font=("Segoe UI", 9))
        self.style.map("Secondary.TButton", background=[("active", "#475569"), ("disabled", "#1E293B")], foreground=[("disabled", "#64748B")])
        
        self.style.configure("Start.TButton", background="#10B981", foreground="#FFFFFF", borderwidth=0, padding=6, font=("Segoe UI", 10, "bold"))
        self.style.map("Start.TButton", background=[("active", "#059669"), ("disabled", "#1E293B")], foreground=[("disabled", "#64748B")])
        
        self.style.configure("Stop.TButton", background="#EF4444", foreground="#FFFFFF", borderwidth=0, padding=6, font=("Segoe UI", 10, "bold"))
        self.style.map("Stop.TButton", background=[("active", "#DC2626"), ("disabled", "#1E293B")], foreground=[("disabled", "#64748B")])
        
        self.style.configure("TRadiobutton", background="#1E293B", foreground="#F8FAFC", font=("Segoe UI", 9))
        self.style.map("TRadiobutton", background=[("active", "#1E293B")], foreground=[("active", "#38BDF8")])
        
        self.style.configure("TEntry", fieldbackground="#0F172A", foreground="#F8FAFC", bordercolor="#334155", insertcolor="#FFFFFF")
        self.style.configure("TCombobox", fieldbackground="#0F172A", background="#334155", foreground="#F8FAFC", arrowcolor="#F8FAFC", bordercolor="#334155")
        self.style.map("TCombobox", fieldbackground=[("readonly", "#0F172A")], selectbackground=[("readonly", "#1E293B")], selectforeground=[("readonly", "#38BDF8")])
        
        self.style.configure("Horizontal.TProgressbar", thickness=4, troughcolor="#1E293B", background="#10B981", bordercolor="#334155")
        self.style.configure("Horizontal.TScale", background="#1E293B", troughcolor="#0F172A", sliderlength=14, bordercolor="#334155")

    def _build_ui(self):
        """Assembles the UI using components from gui_elements.py."""
        self.root.title("People Counter Pro v2.0 - AI Vision Analytics")
        self.root.bind("<Escape>", self.event_handlers.cancel_drawing)
        self.root.bind("<space>", self._on_space_pressed)

        # Main notebook for tabs
        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill='both', expand=True, padx=8, pady=8)

        main_tab_frame, settings_tab_frame = gui_elements.build_notebook_tabs(self.root, self.notebook)
        
        # Main frame within the main tab, uses grid for left/right panels
        main_frame = ttk.Frame(main_tab_frame)
        main_frame.pack(fill='both', expand=True)
        main_frame.grid_rowconfigure(0, weight=1)
        main_frame.grid_columnconfigure(0, weight=0)
        main_frame.grid_columnconfigure(1, weight=1)

        left_panel = ttk.Frame(main_frame)
        left_panel.grid(row=0, column=0, sticky='nsew', padx=(0, 8))

        right_panel = ttk.Frame(main_frame)
        right_panel.grid(row=0, column=1, sticky='nsew')

        # Build left control panel (with scrollbar)
        left_panel_callbacks = {
            'on_source_change': self.event_handlers.on_source_change,
            'select_file': self.event_handlers.select_file,
            'on_webcam_selected': self.event_handlers.on_webcam_selected,
            'refresh_webcam': self.event_handlers.refresh_webcam,
            'start_drawing': self.event_handlers.start_drawing,
            'cancel_drawing': self.event_handlers.cancel_drawing,
            'clear_line': self.event_handlers.clear_line,
            'switch_direction': self.event_handlers.switch_direction,
            'reset_counts': self.event_handlers.reset_counts,
            'start_processing': self.event_handlers.start_processing,
            'stop_processing': self.event_handlers.stop_processing,
            'on_left_canvas_configure': self.event_handlers.on_left_canvas_configure
        }
        self.widgets.update(gui_elements.build_left_control_panel(
            left_panel, self.video_source_var, self.video_path_var,
            self.ip_url_var, self.webcam_index_var, left_panel_callbacks
        ))

        # Build right video panel
        right_panel_callbacks = {
            'toggle_playback': self.event_handlers.toggle_playback,
            'on_seek_slider_moved': self.event_handlers.on_seek_slider_moved,
            'step_video_seconds': self.event_handlers.step_video_seconds,
            'handle_video_click': self.event_handlers.handle_video_click,
            'on_video_label_configure': lambda e: None # Temporarily set, re-bound later
        }
        self.widgets.update(gui_elements.build_right_video_panel(right_panel, right_panel_callbacks))

        # Build status bar and progress bar (at root level)
        self.widgets.update(gui_elements.build_status_and_progress_bar(self.root))

        # Build settings tab content, passing AI and API configuration
        settings_callbacks = {
            'on_model_change': self._on_model_selected,
            'on_tracker_change': self._on_tracker_selected,
            'test_api_connection': self.event_handlers.test_api_connection,
            'sync_offline_cache': self.event_handlers.sync_offline_cache,
            'export_offline_csv': self.event_handlers.export_offline_csv
        }

        self.widgets.update(gui_elements.build_settings_tab_content(
            settings_tab_frame, self.api_endpoint_var,
            self.conf_var, self.model_var, self.tracker_var, settings_callbacks
        ))

    def _on_space_pressed(self, event=None):
        """Toggles video playback on Spacebar only when focus is not inside text inputs."""
        widget = event.widget if event else self.root.focus_get()
        w_class = widget.winfo_class() if widget else ""
        if w_class in ("TEntry", "Entry", "TCombobox", "Text"):
            return
        if self.video_source_var.get() == "video":
            self.event_handlers.toggle_playback()
            return "break"

    def _on_video_resized(self):
        """Debounces preview redraw when the video panel is resized while idle."""
        if self.running or self.last_preview_frame is None:
            return
        if self._resize_after_id is not None:
            try:
                self.root.after_cancel(self._resize_after_id)
            except Exception:
                pass
        self._resize_after_id = self._safe_after(self.refresh_preview, delay_ms=80)

    def _on_model_selected(self, event=None):
        selected_model = self.model_var.get()
        self.processor.reload_model(selected_model)
        self.settings_manager.update_setting("model_name", selected_model)
        self.logger.info(f"YOLO Model switched to: {selected_model}")
        self.update_status(f"Loaded model: {selected_model}")

    def _on_tracker_selected(self, event=None):
        selected_tracker = self.tracker_var.get()
        self.processor.set_tracker(selected_tracker)
        self.settings_manager.update_setting("tracker_type", selected_tracker)
        self.logger.info(f"Tracker switched to: {selected_tracker}")
        self.update_status(f"Using tracker: {selected_tracker}")

    def _on_conf_changed(self, *args):
        try:
            val = float(self.conf_var.get())
            self.processor.set_confidence(val)
            self.settings_manager.update_setting("conf_threshold", val, save=False)
        except Exception:
            pass

    def load_initial_settings(self):
        """Loads settings from SettingsManager and applies them to UI."""
        settings = self.settings_manager.load_settings()

        # Apply video source settings
        self.video_source_var.set(settings.get("video_source_type", "video"))
        self.video_path_var.set(settings.get("video_path", ""))
        self.ip_url_var.set(settings.get("ip_url", ""))
        saved_cam = settings.get("webcam_index", 0)
        self.webcam_index_var.set(str(saved_cam))

        # Apply line settings
        self.line_coords = settings.get("line_coords", [])
        if self.line_coords:
            self.processor.set_line_and_direction(self.line_coords)
            self.widgets['instruction_label'].config(text="Saved line loaded. Click 'Draw New Line' to change it.")

        direction_swapped = settings.get("direction_swapped", False)
        self.processor.set_direction_swapped(direction_swapped)

        # AI & Tracker Settings
        conf = float(settings.get("conf_threshold", 0.45))
        self.conf_var.set(conf)
        self.processor.set_confidence(conf)

        model_name = settings.get("model_name", "yolov8n.pt")
        self.model_var.set(model_name)
        if model_name != self.processor.model_path:
            self.processor.reload_model(model_name)

        tracker_name = settings.get("tracker_type", "bytetrack_people.yaml")
        self.tracker_var.set(tracker_name)
        self.processor.set_tracker(tracker_name)

        # Load API Endpoint from settings
        self.api_endpoint_var.set(settings.get("api_endpoint", "https://tramcreditalgeria.up.railway.app/api/transaction/Passenger"))

        if 'offline_count_lbl' in self.widgets:
            pending_count = self.offline_manager.get_pending_count()
            self.widgets['offline_count_lbl'].config(text=f"{pending_count} cached batches in SQLite")

        self.logger.info("Settings loaded.")
        self.update_status("Settings loaded.")

    def get_selected_webcam_index(self):
        """Extracts integer webcam index from webcam_index_var."""
        val = str(self.webcam_index_var.get())
        try:
            if ":" in val:
                return int(val.split(":")[0].strip())
            return int(val)
        except (ValueError, TypeError):
            return 0

    def update_webcam_list(self, on_complete=None):
        """Starts asynchronous detection of webcams to prevent UI freeze on startup."""
        self.logger.info("Detecting webcams...")
        self.update_status("Detecting webcams...")
        threading.Thread(target=self._run_webcam_detection, args=(on_complete,), daemon=True).start()

    def _safe_after(self, func, delay_ms=0):
        """Thread-safe UI scheduler guarding against closed windows and Tkinter thread errors."""
        try:
            if self.root and self.root.winfo_exists():
                return self.root.after(delay_ms, func)
        except Exception:
            pass
        return None

    def _run_webcam_detection(self, on_complete=None):
        """Runs webcam discovery in a background thread."""
        available_cams = self.camera_manager.get_available_webcams()
        self._safe_after(lambda: self._apply_webcam_list(available_cams, on_complete))

    def _apply_webcam_list(self, available_cams, on_complete=None):
        """Applies detected webcams to the dropdown widget on the main thread."""
        if not available_cams:
            self.widgets['webcam_dropdown']['values'] = ["No cameras found"]
            self.webcam_index_var.set("No cameras found")
            self.widgets['webcam_dropdown'].config(state='disabled')
            self.logger.warning("No webcams detected.")
            self.update_status("No webcams detected.", is_error=True)
        else:
            labels = [cam['label'] if isinstance(cam, dict) else f"{cam}: Camera {cam}" for cam in available_cams]
            self.widgets['webcam_dropdown']['values'] = labels
            
            # Match currently saved index with available labels
            current_idx = self.get_selected_webcam_index()
            matched_label = next((lbl for lbl in labels if lbl.startswith(f"{current_idx}:")), labels[0])
            self.webcam_index_var.set(matched_label)
            self.widgets['webcam_dropdown'].config(state='readonly')
            self.logger.info(f"Detected webcams: {labels}")
            self.update_status(f"Detected {len(labels)} webcam(s).")
        if callable(on_complete):
            on_complete()

    @staticmethod
    def _resolve_video_path(path):
        if path and not os.path.isabs(path) and not os.path.exists(path):
            candidate = os.path.join(os.path.dirname(os.path.abspath(__file__)), path)
            if os.path.exists(candidate):
                return candidate
        return path

    def _sync_line_to_frame_size(self, frame_w, frame_h):
        """Scales saved line_coords proportionally when switching between different frame resolutions."""
        if not self.line_coords or len(self.line_coords) != 2 or frame_w <= 0 or frame_h <= 0:
            return
        saved_size = self.settings_manager.get_setting("line_frame_size", [])
        if isinstance(saved_size, (list, tuple)) and len(saved_size) == 2:
            sw, sh = saved_size
            if sw > 0 and sh > 0 and (sw != frame_w or sh != frame_h):
                self.line_coords = [
                    [int(round(pt[0] * frame_w / sw)), int(round(pt[1] * frame_h / sh))]
                    for pt in self.line_coords
                ]
                self.processor.set_line_and_direction(self.line_coords)
                self.settings_manager.update_setting("line_coords", self.line_coords, save=False)
        self.settings_manager.update_setting("line_frame_size", [frame_w, frame_h], save=False)

    def _load_webcam_preview_if_idle(self):
        """Loads webcam preview only if analysis is not running and source is still webcam."""
        if not self.running and self.video_source_var.get() == "webcam":
            self.load_first_frame()

    def load_first_frame(self):
        """
        Loads the first frame of the selected video source for preview and line drawing.
        If current cap is active, release it first.
        """
        if self.running:
            return
        self.update_status("Loading first frame for preview...")
        self.logger.info("Attempting to load first frame for preview.")
        if self.cap:
            try:
                self.cap.release()
            except Exception:
                pass
            self.cap = None

        source_type = self.video_source_var.get()
        source_path = ""
        if source_type == "video":
            source_path = self._resolve_video_path(self.video_path_var.get())
        elif source_type == "webcam":
            source_path = str(self.get_selected_webcam_index())
        elif source_type == "ipcam":
            source_path = self.ip_url_var.get()

        self.cap = self.camera_manager.open_video_source(source_type, source_path)
        if self.cap:
            ret, frame = self.cap.read()
            if ret:
                self.last_preview_frame = frame.copy()
                self._sync_line_to_frame_size(frame.shape[1], frame.shape[0])
                self.video_display_manager.set_original_frame_dimensions(frame.shape[1], frame.shape[0])

                # Check if camera frame is pitch black (physical privacy shutter closed or sensor disabled)
                if source_type == "webcam" and frame.max() == 0:
                    display_frame = frame.copy()
                    h, w = display_frame.shape[:2]
                    cv2.putText(
                        display_frame,
                        "[ Camera Connected - Privacy Shutter Closed? ]",
                        (max(20, w // 2 - 250), h // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (56, 189, 248), 2, cv2.LINE_AA
                    )
                    cv2.putText(
                        display_frame,
                        "Check laptop webcam physical slider or Fn camera key",
                        (max(20, w // 2 - 230), h // 2 + 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (148, 163, 184), 1, cv2.LINE_AA
                    )
                    self.video_display_manager.show_frame(display_frame, self.line_coords, self.processor, self.logger)
                    self.update_status("Webcam active. Sensor is dark - check privacy slider or Fn key.")
                else:
                    self.video_display_manager.show_frame(frame, self.line_coords, self.processor, self.logger)

                # If it's a video file, set up playback controls
                if source_type == "video":
                    self.video_playback_controls.set_video_capture(self.cap)
                    total_frames = self.video_playback_controls.get_total_frames()
                    self.widgets['seek_slider'].config(to=total_frames)
                    self.widgets['seek_slider'].set(0)
                    self.widgets['play_pause_btn'].config(text="Play", state='normal')
                    self.widgets['seek_slider'].config(state='normal')
                    self.update_timecode_label()
                else: # Disable playback controls for webcam/ipcam
                    self.video_playback_controls.release()
                    self.widgets['play_pause_btn'].config(text="Play", state='disabled')
                    self.widgets['seek_slider'].config(state='disabled')

                self.logger.info("First frame loaded successfully.")
                self.update_status("Video source loaded for preview.")
            else:
                self.logger.error("Failed to read first frame from source.")
                self.update_status("Failed to read first frame from source.", is_error=True)
                self.video_display_manager.clear_display("Failed to load video. Check source.")
                if self.cap:
                    self.cap.release()
                    self.cap = None
        else:
            self.logger.error(f"Failed to open video source: {source_path}")
            self.update_status(f"Failed to open video source: {source_path}", is_error=True)
            self.video_display_manager.clear_display("Failed to load video. Check source.")
            self.video_playback_controls.release()
            self.widgets['play_pause_btn'].config(text="Play", state='disabled')
            self.widgets['seek_slider'].config(state='disabled')


        if not self.line_coords and self.cap:
            self.widgets['instruction_label'].config(text="Video loaded. Click 'Draw Line' then click twice on the video to set a line.")
        elif self.line_coords and self.cap:
             self.widgets['instruction_label'].config(text="Saved line loaded. Click 'Draw New Line' to change it.")
        else:
            self.widgets['instruction_label'].config(text="Load video before drawing.")

    def refresh_preview(self):
        """Redraws the counting line and badges on the preview frame without querying hardware."""
        if not self.running and self.video_display_manager is not None:
            if self.last_preview_frame is not None:
                source_type = self.video_source_var.get()
                frame_to_show = self.last_preview_frame.copy()
                if source_type == "webcam" and frame_to_show.max() == 0:
                    h, w = frame_to_show.shape[:2]
                    cv2.putText(
                        frame_to_show,
                        "[ Camera Connected - Privacy Shutter Closed? ]",
                        (max(20, w // 2 - 250), h // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (56, 189, 248), 2, cv2.LINE_AA
                    )
                    cv2.putText(
                        frame_to_show,
                        "Check laptop webcam physical slider or Fn camera key",
                        (max(20, w // 2 - 230), h // 2 + 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (148, 163, 184), 1, cv2.LINE_AA
                    )
                self.video_display_manager.show_frame(frame_to_show, self.line_coords, self.processor, self.logger)
            elif self.cap:
                self.load_first_frame()


    def start_processing_logic(self):
        """Contains the core logic to start video processing."""
        if self.running: return
        if not self.line_coords or len(self.line_coords) < 2:
            messagebox.showwarning("No Line", "Please draw or load a counting line first.")
            self.logger.warning("Attempted to start processing without a counting line.")
            self.update_status("Define counting line first.", is_error=True)
            return

        self.update_status("Opening video source...")

        if self.frame_grabber:
            self.frame_grabber.stop()
            self.frame_grabber = None

        # Always release previous capture to prevent resource lock
        if self.cap:
            try:
                self.cap.release()
            except Exception:
                pass
            self.cap = None

        # Guarantee processor has the active counting line and direction
        if self.line_coords and len(self.line_coords) == 2:
            self.processor.set_line_and_direction(self.line_coords)
            self.processor.set_direction_swapped(self.settings_manager.get_setting("direction_swapped", False))

        # Open video source (will get a new cap if one exists and is released)
        current_source_type = self.video_source_var.get()
        current_source_path = ""
        if current_source_type == "video":
            current_source_path = self._resolve_video_path(self.video_path_var.get())
            self.video_playback_controls.release() # Release any preview cap
        elif current_source_type == "webcam":
            current_source_path = str(self.get_selected_webcam_index())
        elif current_source_type == "ipcam":
            current_source_path = self.ip_url_var.get()

        self.cap = self.camera_manager.open_video_source(current_source_type, current_source_path)

        if not self.cap:
            messagebox.showerror("Error", f"Failed to open video source: {current_source_path}")
            self.logger.error(f"Failed to open video source: {current_source_path}. Processing aborted.")
            self.update_status(f"Failed to open video source: {current_source_path}", is_error=True)
            return

        # Reset track history so reused IDs from earlier runs cannot trigger phantom crossings
        self.processor.reset_tracking()

        # Set video playback controls for processing if it's a video file; otherwise start non-blocking LatestFrameGrabber
        if current_source_type == "video":
            self.video_playback_controls.set_video_capture(self.cap)
            self.video_playback_controls.play()
            self.widgets['play_pause_btn'].config(text="Pause", state='normal')
            self.widgets['seek_slider'].config(state='normal')
            self.widgets['seek_slider'].config(to=self.video_playback_controls.get_total_frames())
            self.update_timecode_label()
        else:
            self.video_playback_controls.release()
            self.widgets['play_pause_btn'].config(state='disabled')
            self.widgets['seek_slider'].config(state='disabled')
            live_cap = self.cap
            self.cap = None
            self.frame_grabber = LatestFrameGrabber(
                live_cap,
                open_fn=lambda st=current_source_type, sp=current_source_path: self.camera_manager.open_video_source(st, sp),
                on_status=lambda msg, err: self._safe_after(lambda m=msg, e=err: self.update_status(m, is_error=e)),
            )
            self.frame_grabber.start()

        self.running = True
        self.active_source_type = current_source_type
        self.active_api_url = self.api_endpoint_var.get().strip()
        self.widgets['start_btn'].config(state='disabled')
        self.widgets['stop_btn'].config(state='normal')
        self.widgets['draw_line_btn'].config(state='disabled')
        self.widgets['switch_dir_btn'].config(state='disabled')
        self.start_time = datetime.now()
        with self._log_lock:
            self.log_data.clear()
        self._last_logged_counts = (self.processor.counter_in, self.processor.counter_out)
        self._last_logged_record = None

        self.logger.info(f"Started processing from {current_source_type} source: {current_source_path}")
        self.update_status("Processing started...")
        self.widgets['progress_bar'].config(mode='indeterminate')
        self.widgets['progress_bar'].start()

        self.video_thread = threading.Thread(target=self.video_loop, args=(current_source_type,), daemon=True)
        self.video_thread.start()

        # Save current video source selection to settings
        self.settings_manager.update_setting("video_source_type", current_source_type)
        if current_source_type == "video":
            self.settings_manager.update_setting("video_path", self.video_path_var.get())
        elif current_source_type == "webcam":
            self.settings_manager.update_setting("webcam_index", self.get_selected_webcam_index())
        elif current_source_type == "ipcam":
            self.settings_manager.update_setting("ip_url", self.ip_url_var.get())

    def stop_processing_logic(self, reload_preview=True):
        """Contains the core logic to stop video processing."""
        if not self.running: return
        self.running = False
        self.logger.info("Stopping processing.")
        self.update_status("Stopping processing...")

        if self.frame_grabber:
            self.frame_grabber.stop()
            self.frame_grabber = None

        if self.video_thread and threading.current_thread() != self.video_thread:
             self.video_thread.join(timeout=2.0)

        self.widgets['start_btn'].config(state='normal')
        self.widgets['stop_btn'].config(state='disabled')
        self.widgets['draw_line_btn'].config(state='normal')
        self.widgets['switch_dir_btn'].config(state='normal')

        # Reset playback controls
        self.widgets['play_pause_btn'].config(text="Play", state='disabled')
        self.widgets['seek_slider'].config(state='disabled')
        self.widgets['progress_bar'].stop()
        self.widgets['progress_bar'].config(value=0, mode='determinate')

        if self.cap:
            try:
                self.cap.release()
            except Exception:
                pass
            self.cap = None
        self.video_playback_controls.release()

        # Record final counts if crossings occurred after the last logged snapshot
        final_counts = (self.processor.counter_in, self.processor.counter_out)
        with self._log_lock:
            if final_counts != self._last_logged_counts and (final_counts[0] > 0 or final_counts[1] > 0):
                ts = datetime.now().isoformat(timespec='seconds')
                rec = {
                    'createdAt': ts,
                    'in': final_counts[0],
                    'out': final_counts[1],
                    'inFrame': 0,
                }
                if (ts, final_counts[0], final_counts[1], 0) != self._last_logged_record:
                    self.log_data.append(rec)
                    self._last_logged_counts = final_counts
                    self._last_logged_record = (ts, final_counts[0], final_counts[1], 0)
            data_to_send = list(self.log_data)
            self.log_data.clear()

        api_url = self.api_endpoint_var.get().strip()
        if data_to_send:
            # Write-ahead persist synchronously so data survives immediate window close or crash
            self.offline_manager.save_pending_payload(data_to_send)
            self._refresh_offline_count_ui()
            if api_url:
                self._start_flush_thread(api_url)
        elif api_url and self.offline_manager.get_pending_count() > 0:
            self._start_flush_thread(api_url)

        # Reset in-frame occupancy on stop, but keep cumulative IN/OUT counts visible
        if 'in_frame_val' in self.widgets:
            self.widgets['in_frame_val'].set("0")
        if 'people_in_frame_var' in self.widgets:
            self.widgets['people_in_frame_var'].set("In Frame: 0")

        self.update_status("Processing stopped. Ready.")
        self.logger.info("Processing stopped.")
        if reload_preview:
            self._safe_after(self.load_first_frame, delay_ms=100)

    def video_loop(self, source_type=None):
        if source_type is None:
            source_type = getattr(self, 'active_source_type', 'video')

        log_interval = 1.0
        last_log_time = time.time()
        sync_interval = 3.0
        last_sync_time = time.time()
        last_frame_seq = 0

        frame_interval = 0.0
        if source_type == "video":
            props = self.video_playback_controls.get_video_properties()
            fps = props.get('fps', 30.0) or 30.0
            if fps <= 0 or fps > 120:
                fps = 30.0
            frame_interval = 1.0 / fps

        while self.running:
            loop_start = time.perf_counter()
            frame = None
            ret = False

            if source_type == "video":
                if self.video_playback_controls.is_playing():
                    ret, frame = self.video_playback_controls.get_frame()
                else:
                    time.sleep(0.05) # Idle while paused — prevents 100% CPU/GPU spin
                    continue

                if ret and self.video_playback_controls.cap:
                    current_frame_pos = self.video_playback_controls.get_current_frame_pos()
                    total_frames = self.video_playback_controls.get_total_frames()
                    if total_frames > 0:
                        progress_percent = (current_frame_pos / total_frames) * 100
                        self._safe_after(lambda p=progress_percent: self.widgets['progress_bar'].config(value=p, mode='determinate'))
                        self._safe_after(lambda v=current_frame_pos: self.widgets['seek_slider'].set(v))
                if not ret:
                    self.logger.info("End of video stream or error reading frame. Stopping processing.")
                    self._safe_after(self.stop_processing_logic)
                    break
            else: # Live Webcam or IP Camera via LatestFrameGrabber
                grabber = self.frame_grabber
                if grabber is None:
                    break
                ok, frame, new_seq, fatal = grabber.read_latest(last_frame_seq, timeout=0.5)
                if fatal:
                    self.logger.info("Live stream disconnected permanently. Stopping processing.")
                    self._safe_after(self.stop_processing_logic)
                    break
                if not ok:
                    continue
                last_frame_seq = new_seq
                ret = True

            should_render = not self._ui_update_pending
            frame, in_c, out_c, people_in_frame = self.processor.process_frame(frame, draw_annotations=should_render)
            if should_render:
                if source_type == "webcam" and frame.max() == 0:
                    h, w = frame.shape[:2]
                    cv2.putText(
                        frame,
                        "[ Camera Sensor Dark - Open Lens Shutter ]",
                        (max(20, w // 2 - 220), h // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (56, 189, 248), 2, cv2.LINE_AA
                    )
                self._ui_update_pending = True
                self._safe_after(lambda f=frame, i=in_c, o=out_c, p=people_in_frame: self._update_ui_frame(f, i, o, p))

            now = time.time()
            counts_changed = (in_c, out_c) != self._last_logged_counts
            if counts_changed or (now - last_log_time >= log_interval):
                timestamp_iso = datetime.now().isoformat(timespec='seconds')
                rec_sig = (timestamp_iso, in_c, out_c, people_in_frame)
                if rec_sig != self._last_logged_record:
                    with self._log_lock:
                        self.log_data.append({
                            'createdAt': timestamp_iso,
                            'in': in_c,
                            'out': out_c,
                            'inFrame': people_in_frame
                        })
                    self._last_logged_record = rec_sig
                    self.logger.debug(f"Logged data: createdAt={timestamp_iso}, IN={in_c}, OUT={out_c}, InFrame={people_in_frame}")
                self._last_logged_counts = (in_c, out_c)
                last_log_time = now

            # Write-ahead persist & flush periodic updates to API while tracking
            if now - last_sync_time >= sync_interval:
                with self._log_lock:
                    if self.log_data:
                        live_batch = list(self.log_data)
                        self.log_data.clear()
                    else:
                        live_batch = []
                if live_batch:
                    self.offline_manager.save_pending_payload(live_batch)
                    self._refresh_offline_count_ui()
                api_url = getattr(self, 'active_api_url', '').strip()
                if api_url and (live_batch or self.offline_manager.get_pending_count() > 0):
                    self._start_flush_thread(api_url)
                last_sync_time = now

            if frame_interval > 0:
                remaining = frame_interval - (time.perf_counter() - loop_start)
                if remaining > 0.001:
                    time.sleep(remaining)

        if self.running:
            self._safe_after(self.stop_processing_logic)

    def update_timecode_label(self):
        """Updates the video timecode readout from current playback position."""
        if 'timecode_lbl' in self.widgets and self.video_playback_controls.cap:
            try:
                pos = self.video_playback_controls.get_current_frame_pos()
                total = self.video_playback_controls.get_total_frames()
                props = self.video_playback_controls.get_video_properties()
                fps = props.get('fps', 30.0) or 30.0
                cur_sec = int(pos / fps)
                tot_sec = int(total / fps)
                self.widgets['timecode_lbl'].config(text=f"{cur_sec//60:02d}:{cur_sec%60:02d} / {tot_sec//60:02d}:{tot_sec%60:02d}")
            except Exception:
                pass

    def _update_ui_frame(self, frame, in_c, out_c, people_in_frame):
        """Updates live counts, performance stats, and renders video frame without queue flooding."""
        if not self.running:
            self._ui_update_pending = False
            return
        self._update_live_counts(in_c, out_c, people_in_frame)
        if hasattr(self.processor, 'last_fps') and 'perf_stats_var' in self.widgets:
            dev_label = "GPU (CUDA)" if getattr(self.processor, 'device', '').startswith('cuda') else "CPU"
            self.widgets['perf_stats_var'].set(f"FPS: {self.processor.last_fps:.1f}  |  {self.processor.last_latency_ms:.1f}ms  |  {dev_label}")

        # Update playback timecode if video file
        if self.video_source_var.get() == "video":
            self.update_timecode_label()

        self.video_display_manager.show_frame(frame, self.line_coords, self.processor, self.logger)
        self._ui_update_pending = False

    def _update_live_counts(self, in_c, out_c, people_in_frame):
        """Updates the live count labels and KPI metric cards in the UI."""
        # Structured KPI Cards
        if 'in_count_val' in self.widgets:
            self.widgets['in_count_val'].set(str(in_c))
        if 'out_count_val' in self.widgets:
            self.widgets['out_count_val'].set(str(out_c))
        if 'in_frame_val' in self.widgets:
            self.widgets['in_frame_val'].set(str(people_in_frame))
        if 'net_flow_val' in self.widgets:
            net = in_c - out_c
            prefix = "+" if net > 0 else ""
            self.widgets['net_flow_val'].set(f"{prefix}{net}")

        # Legacy stringvars for backwards compatibility
        if 'in_count_var' in self.widgets:
            self.widgets['in_count_var'].set(f"IN: {in_c}")
        if 'out_count_var' in self.widgets:
            self.widgets['out_count_var'].set(f"OUT: {out_c}")
        if 'people_in_frame_var' in self.widgets:
            self.widgets['people_in_frame_var'].set(f"In Frame: {people_in_frame}")

    def update_status(self, message, is_error=False):
        """Updates the status bar with a message."""
        if 'status_label' in self.widgets:
            color = "#EF4444" if is_error else "#38BDF8"
            self.widgets['status_label'].config(text=f"● {message}", fg=color)


    def _refresh_offline_count_ui(self):
        """Updates the SQLite offline queue label safely on the main thread."""
        count = self.offline_manager.get_pending_count()
        def _apply():
            if 'offline_count_lbl' in self.widgets:
                self.widgets['offline_count_lbl'].config(text=f"{count} cached batches in SQLite")
        self._safe_after(_apply)

    def _start_flush_thread(self, api_url):
        """Triggers a single-flight background flush that drains batches queued mid-flight."""
        self._pending_flush_url = (api_url or "").strip()
        if self._active_send_thread is not None and self._active_send_thread.is_alive():
            return
        t = threading.Thread(target=self._flush_loop, daemon=True)
        self._active_send_thread = t
        t.start()

    def _flush_loop(self):
        while True:
            api_url = (self._pending_flush_url or "").strip()
            if not api_url:
                break
            with self._send_lock:
                sent, deferred = self._flush_pending_locked(api_url)
                remaining = self.offline_manager.get_pending_count()
            self._refresh_offline_count_ui()
            if deferred > 0:
                self._safe_after(lambda r=remaining: self.update_status(f"Saved to offline cache ({r} batches queued).", is_error=True))
                break
            if sent > 0 and remaining == 0:
                self._safe_after(lambda: self.update_status("Data sent to API successfully!", is_error=False))
            if remaining == 0:
                break

    def _flush_pending_locked(self, api_url):
        """Flushes retryable offline batches idempotently while holding self._send_lock. Returns (sent, deferred)."""
        pending = self.offline_manager.get_pending_batches()
        sent = 0
        deferred = 0
        for rec_id, old_batch, batch_key in pending:
            headers = {
                'Content-Type': 'application/json',
                'X-Idempotency-Key': batch_key,
            }
            try:
                res = requests.post(api_url, json=old_batch, headers=headers, timeout=15)
                if res.status_code < 400:
                    self.offline_manager.remove_payload(rec_id)
                    sent += 1
                elif 400 <= res.status_code < 500 and res.status_code not in (408, 429):
                    self.offline_manager.increment_attempts(rec_id)
                    self.logger.warning(f"Offline batch {rec_id} rejected with HTTP {res.status_code}: {res.text[:200]}")
                else:
                    self.logger.warning(f"Offline flush deferred at batch {rec_id} (HTTP {res.status_code}).")
                    deferred += 1
                    break
            except Exception as ex:
                self.logger.warning(f"Offline flush interrupted ({ex}).")
                deferred += 1
                break
        return sent, deferred

    def _send_data_async(self, payload, api_url=None):
        """Write-ahead persists payload to SQLite then flushes to the API endpoint idempotently."""
        if api_url is None:
            api_url = getattr(self, 'active_api_url', '')
        api_url = (api_url or '').strip()

        if payload:
            self.offline_manager.save_pending_payload(payload)
            self._refresh_offline_count_ui()

        if not api_url:
            self.logger.warning("Attempted to send data but API endpoint is not configured. Saved offline.")
            self._safe_after(lambda: self.update_status("API not set. Data saved offline.", is_error=True))
            return

        self.logger.info(f"Syncing {len(payload) if payload else 0} data points to API: {api_url}")
        self._safe_after(lambda: self.update_status("Sending data to API...", is_error=False))

        with self._send_lock:
            sent, deferred = self._flush_pending_locked(api_url)

        pending_count = self.offline_manager.get_pending_count()
        self._refresh_offline_count_ui()
        if deferred == 0 and pending_count == 0:
            self.logger.info(f"Data successfully synced to API ({sent} batch(es)).")
            self._safe_after(lambda: self.update_status("Data sent to API successfully!", is_error=False))
        else:
            self._safe_after(lambda: self.update_status(f"Saved to offline cache ({pending_count} batches queued).", is_error=True))

    def _flush_offline_cache(self, api_url=None):
        """Flushes queued offline records to the API server."""
        if api_url is None:
            api_url = getattr(self, 'active_api_url', '').strip()
        else:
            api_url = api_url.strip()
        if not api_url:
            return
        with self._send_lock:
            sent, deferred = self._flush_pending_locked(api_url)
        pending_count = self.offline_manager.get_pending_count()
        self._refresh_offline_count_ui()
        if sent > 0 and deferred == 0:
            self._safe_after(lambda: self.update_status("Data sent to API successfully!", is_error=False))
        elif deferred > 0:
            self._safe_after(lambda: self.update_status(f"Saved to offline cache ({pending_count} batches queued).", is_error=True))

    def send_data_to_api(self):
        """Sends collected session data to the specified API endpoint."""
        with self._log_lock:
            data = list(self.log_data)
            self.log_data.clear()
        if not data:
            self.logger.info("No log data to send to API for this session.")
            self.update_status("No data to send to API.", is_error=False)
            return
        api_url = self.api_endpoint_var.get()
        t = threading.Thread(target=self._send_data_async, args=(data, api_url), daemon=True)
        self._active_send_thread = t
        t.start()

    def on_closing(self):
        if self._resize_after_id is not None:
            try:
                self.root.after_cancel(self._resize_after_id)
            except Exception:
                pass
            self._resize_after_id = None

        # Update settings in memory and persist once
        self.settings_manager.update_setting("api_endpoint", self.api_endpoint_var.get(), save=False)
        self.settings_manager.update_setting("conf_threshold", float(self.conf_var.get()), save=False)
        self.settings_manager.update_setting("model_name", self.model_var.get(), save=False)
        self.settings_manager.update_setting("tracker_type", self.tracker_var.get(), save=False)
        self.settings_manager.save_settings(self.settings_manager.settings)

        if self.running:
            self.stop_processing_logic(reload_preview=False)
        elif self.cap:
            try:
                self.cap.release()
            except Exception:
                pass
            self.cap = None
        if self._active_send_thread is not None and self._active_send_thread.is_alive():
            self._active_send_thread.join(timeout=1.5)
        self.video_playback_controls.release()
        self.root.destroy()