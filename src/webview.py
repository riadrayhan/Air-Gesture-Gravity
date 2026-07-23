"""Embedded webview: real websites rendered INSIDE the virtual screen.

A headless browser (Edge, falling back to Chrome) runs in a background
thread and continuously screenshots the page; the latest frame is blitted
into the app window. Clicks and scrolls from the gesture UI are queued
and forwarded to the page, so the REAL site is fully browsable.
"""

import atexit
import threading
import time

import cv2
import numpy as np

_INSTANCES = []


def available():
    """True when selenium is importable (the webview can be attempted)."""
    try:
        import selenium  # noqa: F401
        return True
    except Exception:
        return False


def _stop_all():
    for view in list(_INSTANCES):
        try:
            view.stop()
        except Exception:
            pass


atexit.register(_stop_all)


class WebView:
    """One live page. status: 'starting' -> 'ready' | 'error'."""

    def __init__(self, url, width, height):
        self.url = url
        self.w = max(320, int(width))
        self.h = max(240, int(height))
        self.status = "starting"
        self.error = ""
        self._frame = None
        self._lock = threading.Lock()
        self._stop_evt = threading.Event()
        self._pending = []
        self._driver = None
        _INSTANCES.append(self)
        threading.Thread(target=self._run, daemon=True).start()

    # ------------------------------------------------ public API

    def latest(self):
        with self._lock:
            return None if self._frame is None else self._frame

    def click(self, x, y):
        self._pending.append(("click", int(x), int(y)))

    def scroll(self, dy):
        self._pending.append(("scroll", int(dy), 0))

    def back(self):
        """Queue a browser history 'back' on the live page."""
        self._pending.append(("back", None, None))

    def navigate(self, url):
        """Queue navigation to a new URL on the live page."""
        self._pending.append(("nav", url, None))

    def run_js(self, script):
        """Queue a fire-and-forget JS statement on the page."""
        self._pending.append(("js", script, None))

    def stop(self):
        self._stop_evt.set()
        if self in _INSTANCES:
            _INSTANCES.remove(self)

    # ------------------------------------------------ browser thread

    def _make_driver(self):
        from selenium import webdriver
        last_exc = None
        for name in ("edge", "chrome"):
            try:
                opts = (webdriver.EdgeOptions() if name == "edge"
                        else webdriver.ChromeOptions())
                for arg in (f"--window-size={self.w},{self.h}",
                            "--headless=new",
                            "--autoplay-policy=no-user-gesture-required",
                            "--force-device-scale-factor=1",
                            "--disable-gpu", "--log-level=3",
                            "--disable-extensions", "--no-first-run"):
                    opts.add_argument(arg)
                opts.add_experimental_option("excludeSwitches",
                                             ["enable-logging"])
                return (webdriver.Edge(options=opts) if name == "edge"
                        else webdriver.Chrome(options=opts))
            except Exception as exc:                 # try next browser
                last_exc = exc
        raise RuntimeError(f"no headless browser: {last_exc}")

    def _run(self):
        try:
            self._driver = self._make_driver()
            self._driver.set_page_load_timeout(40)
            try:
                # window size includes chrome; grow it so the page
                # viewport matches the requested display size
                inner = self._driver.execute_script(
                    "return [window.innerWidth, window.innerHeight];")
                self._driver.set_window_size(self.w + (self.w - inner[0]),
                                             self.h + (self.h - inner[1]))
            except Exception:
                pass
            try:
                self._driver.get(self.url)
            except Exception:
                pass                                 # slow pages still render
            self.status = "ready"
            while not self._stop_evt.is_set():
                while self._pending:
                    kind, a, b = self._pending.pop(0)
                    try:
                        if kind == "click":
                            self._driver.execute_script(
                                "var el=document.elementFromPoint("
                                "arguments[0],arguments[1]);"
                                "if(el){el.click();}", a, b)
                        elif kind == "nav":
                            self._driver.set_page_load_timeout(15)
                            self._driver.get(a)
                        elif kind == "back":
                            self._driver.back()
                        elif kind == "js":
                            self._driver.execute_script(a)
                        elif kind == "scroll":
                            # scroll the window; if nothing moved, scroll the
                            # inner container under the page centre instead
                            self._driver.execute_script(
                                "var d=arguments[0],"
                                "se=document.scrollingElement"
                                "||document.documentElement,"
                                "y0=se?se.scrollTop:0;"
                                "window.scrollBy(0,d);"
                                "if(se&&se.scrollTop===y0){"
                                "var el=document.elementFromPoint("
                                "innerWidth/2,innerHeight/2);"
                                "while(el){"
                                "if(el.scrollHeight>el.clientHeight+4){"
                                "el.scrollTop+=d;break;}"
                                "el=el.parentElement;}}", a)
                    except Exception:
                        pass
                try:
                    png = self._driver.get_screenshot_as_png()
                    img = cv2.imdecode(np.frombuffer(png, np.uint8),
                                       cv2.IMREAD_COLOR)
                    if img is not None:
                        with self._lock:
                            self._frame = img
                except Exception:
                    pass
                self._stop_evt.wait(0.12)
        except Exception as exc:
            self.status = "error"
            self.error = str(exc).split("\n")[0][:90]
        finally:
            try:
                if self._driver is not None:
                    self._driver.quit()
            except Exception:
                pass
