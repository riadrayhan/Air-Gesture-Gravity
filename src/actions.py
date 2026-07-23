"""Launch real applications / websites and forward scrolling to the OS."""

import subprocess
import sys
import webbrowser

from . import config

try:
    import pyautogui
    pyautogui.FAILSAFE = False
except Exception:                      # pyautogui is optional
    pyautogui = None

URLS = {
    "youtube": "https://www.youtube.com",
    "google": "https://www.google.com",
    "gmail": "https://mail.google.com",
    "maps": "https://www.google.com/maps",
    "weather": "https://www.google.com/search?q=weather",
    "news": "https://news.google.com",
}


def launch(action):
    """Open the requested app. Returns a human readable status string."""
    if action in URLS:
        webbrowser.open(URLS[action])
        return "Opened in browser"
    try:
        if action == "notepad":
            if sys.platform == "win32":
                subprocess.Popen(["notepad.exe"])
            elif sys.platform == "darwin":
                subprocess.Popen(["open", "-a", "TextEdit"])
            else:
                subprocess.Popen(["gedit"])
            return "Text editor launched"
        if action == "calculator":
            if sys.platform == "win32":
                subprocess.Popen(["calc.exe"])
            elif sys.platform == "darwin":
                subprocess.Popen(["open", "-a", "Calculator"])
            else:
                subprocess.Popen(["gnome-calculator"])
            return "Calculator launched"
        if action == "paint":
            if sys.platform == "win32":
                subprocess.Popen(["mspaint.exe"])
            else:
                webbrowser.open("https://jspaint.app")
            return "Paint launched"
    except Exception as exc:
        return f"Failed: {exc}"
    return "Unknown app"


def system_scroll(dy_px):
    """Scroll the focused OS window. Hand down (dy > 0) -> page scrolls down."""
    if pyautogui is None or not dy_px:
        return
    try:
        pyautogui.scroll(int(-dy_px * config.SCROLL_GAIN))
    except Exception:
        pass
