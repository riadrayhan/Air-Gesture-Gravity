"""Low-latency threaded camera capture with automatic reconnect.

The driver is read on a background thread so the main loop never blocks
on I/O and always works with the LATEST frame (no buffer lag). If the
camera drops (unplugged, driver hiccup) it keeps retrying in the
background instead of killing the app.
"""

import logging
import sys
import threading

import cv2

from . import config

log = logging.getLogger(__name__)


class Camera:
    """Background frame grabber. Usage:

        cam = Camera().start()
        cam.wait_open(8.0)
        ok, frame = cam.read(timeout=2.0)   # blocks until a FRESH frame
        cam.stop()
    """

    RECONNECT_DELAY = 1.5      # seconds between re-open attempts
    MAX_READ_FAILS = 10        # consecutive read errors -> reconnect

    def __init__(self, index=None):
        self.index = config.CAM_INDEX if index is None else index
        self._lock = threading.Lock()
        self._new = threading.Event()      # a fresh frame is waiting
        self._opened = threading.Event()   # first frame ever arrived
        self._stop = threading.Event()
        self._frame = None
        self._thread = None

    # ------------------------------------------------ public API

    def start(self):
        self._thread = threading.Thread(target=self._run, daemon=True,
                                        name="camera-capture")
        self._thread.start()
        return self

    def wait_open(self, timeout=8.0):
        """Block until the first frame arrives. False = camera unusable."""
        return self._opened.wait(timeout)

    def read(self, timeout=2.0):
        """(ok, frame) - waits for a frame not returned before."""
        if not self._new.wait(timeout):
            return False, None
        self._new.clear()
        with self._lock:
            return True, self._frame

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    # ------------------------------------------------ capture thread

    def _open(self):
        backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
        cap = cv2.VideoCapture(self.index, backend)
        if not cap.isOpened():
            cap.release()
            return None
        # MJPG first: many webcams cap YUY2 at ~5-10 fps at 720p
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)
        cap.set(cv2.CAP_PROP_FPS, config.CAM_FPS)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def _run(self):
        cap, fails = None, 0
        while not self._stop.is_set():
            if cap is None:
                cap = self._open()
                if cap is None:
                    log.warning("camera %d unavailable - retrying...",
                                self.index)
                    self._stop.wait(self.RECONNECT_DELAY)
                    continue
                log.info("camera %d opened (%dx%d @ %.0f fps)", self.index,
                         cap.get(cv2.CAP_PROP_FRAME_WIDTH),
                         cap.get(cv2.CAP_PROP_FRAME_HEIGHT),
                         cap.get(cv2.CAP_PROP_FPS) or config.CAM_FPS)
                fails = 0
            ok, frame = cap.read()
            if not ok or frame is None:
                fails += 1
                if fails >= self.MAX_READ_FAILS:
                    log.warning("camera stream lost - reconnecting")
                    cap.release()
                    cap = None
                continue
            fails = 0
            with self._lock:
                self._frame = frame        # fresh buffer every read -> safe
            self._opened.set()
            self._new.set()
        if cap is not None:
            cap.release()
