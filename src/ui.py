"""On-screen UI: virtual screen, gravity animated panels, app card, HUD."""

import math
import time
import webbrowser
from urllib.parse import quote_plus

import cv2
import numpy as np

from . import config, voice, webview
from .physics import GravityDrop, GravityFall

FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_BOLD = cv2.FONT_HERSHEY_DUPLEX

CLR_ACCENT = (255, 178, 44)        # azure (BGR)
CLR_PURPLE = (255, 70, 190)        # hollow purple (BGR)
CLR_TEXT = (245, 245, 245)
CLR_DIM = (176, 176, 176)
CLR_OK = (110, 220, 90)
CLR_DANGER = (70, 70, 230)
CLR_BAR = (22, 18, 15)             # HUD bars (over the camera feed)
CLR_SURFACE = (40, 35, 29)         # HUD chips
CLR_SURFACE_HI = (58, 51, 43)
CLR_EDGE = (74, 66, 56)

# ---- virtual screen: clean WHITE theme --------------------------------
CLR_SCREEN_BG = (255, 255, 255)    # screen background
CLR_PANEL = (246, 243, 240)        # side panel surface
CLR_CARD = (255, 255, 255)         # option card face
CLR_CARD_HOVER = (255, 244, 234)   # hovered card (light azure tint)
CLR_CARD_EDGE = (228, 222, 216)    # hairline card border
CLR_CARD_SHADOW = (214, 208, 202)  # soft drop shadow on white
CLR_INK = (48, 42, 36)             # primary text on white
CLR_INK_DIM = (150, 142, 134)      # secondary text on white

ITEM_LOOKUP = {
    action: (label, color)
    for label, action, color in config.LEFT_ITEMS + config.RIGHT_ITEMS
}


# ------------------------------------------------------------------ helpers

def lerp_color(a, b, k):
    k = max(0.0, min(1.0, k))
    return tuple(int(ca + (cb - ca) * k) for ca, cb in zip(a, b))

def put_center(img, text, center, scale, color, thickness=1, font=FONT):
    (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
    org = (int(center[0] - tw / 2), int(center[1] + th / 2))
    cv2.putText(img, text, org, font, scale, color, thickness, cv2.LINE_AA)


def fit_text_scale(text, max_w, base=0.6, thickness=2, font=FONT):
    (tw, _), _ = cv2.getTextSize(text, font, base, thickness)
    if tw <= max_w or tw == 0:
        return base
    return base * max_w / tw


def rounded_rect(img, pt1, pt2, color, radius=10, thickness=-1):
    x1, y1 = int(pt1[0]), int(pt1[1])
    x2, y2 = int(pt2[0]), int(pt2[1])
    if x2 <= x1 or y2 <= y1:
        return
    r = max(1, min(radius, (x2 - x1) // 2, (y2 - y1) // 2))
    if thickness < 0:
        cv2.rectangle(img, (x1 + r, y1), (x2 - r, y2), color, -1)
        cv2.rectangle(img, (x1, y1 + r), (x2, y2 - r), color, -1)
        for c in ((x1 + r, y1 + r), (x2 - r, y1 + r),
                  (x1 + r, y2 - r), (x2 - r, y2 - r)):
            cv2.circle(img, c, r, color, -1, cv2.LINE_AA)
    else:
        cv2.line(img, (x1 + r, y1), (x2 - r, y1), color, thickness, cv2.LINE_AA)
        cv2.line(img, (x1 + r, y2), (x2 - r, y2), color, thickness, cv2.LINE_AA)
        cv2.line(img, (x1, y1 + r), (x1, y2 - r), color, thickness, cv2.LINE_AA)
        cv2.line(img, (x2, y1 + r), (x2, y2 - r), color, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x1 + r, y1 + r), (r, r), 180, 0, 90, color, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x2 - r, y1 + r), (r, r), 270, 0, 90, color, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x2 - r, y2 - r), (r, r), 0, 0, 90, color, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x1 + r, y2 - r), (r, r), 90, 0, 90, color, thickness, cv2.LINE_AA)


def dashed_rect(img, rect, color, dash=16, gap=12, thickness=2, phase=0.0):
    x1, y1, x2, y2 = (int(v) for v in rect)

    def dashed_line(p, q):
        length = math.hypot(q[0] - p[0], q[1] - p[1])
        if length < 1:
            return
        step = dash + gap
        pos = -(phase % step)
        while pos < length:
            s = max(0.0, pos) / length
            e = min(length, pos + dash) / length
            if e > s:
                a = (int(p[0] + (q[0] - p[0]) * s), int(p[1] + (q[1] - p[1]) * s))
                b = (int(p[0] + (q[0] - p[0]) * e), int(p[1] + (q[1] - p[1]) * e))
                cv2.line(img, a, b, color, thickness, cv2.LINE_AA)
            pos += step

    dashed_line((x1, y1), (x2, y1))
    dashed_line((x2, y1), (x2, y2))
    dashed_line((x2, y2), (x1, y2))
    dashed_line((x1, y2), (x1, y1))


def draw_corners(img, rect, color, length=28, thickness=4):
    x1, y1, x2, y2 = (int(v) for v in rect)
    for cx, cy, dx, dy in ((x1, y1, 1, 1), (x2, y1, -1, 1),
                           (x1, y2, 1, -1), (x2, y2, -1, -1)):
        cv2.line(img, (cx, cy), (cx + dx * length, cy), color, thickness, cv2.LINE_AA)
        cv2.line(img, (cx, cy), (cx, cy + dy * length), color, thickness, cv2.LINE_AA)


def draw_hand_badge(img, pos, ok):
    """Small L-sign status badge near a hand: green = good, red = fix it."""
    x, y = int(pos[0]), int(pos[1] + 28)
    color = CLR_OK if ok else CLR_DANGER
    cv2.circle(img, (x, y), 16, CLR_SURFACE, -1, cv2.LINE_AA)
    cv2.circle(img, (x, y), 16, color, 2, cv2.LINE_AA)
    put_center(img, "L", (x, y), 0.55, color, 2)


def draw_corner_handles(frame, tips):
    """Fingertip corner handles while spanning the box: ring + dot per
    pointing index fingertip, plus a thin diagonal between the two."""
    pts = [(int(p[0]), int(p[1])) for p in tips[:2]]
    if len(pts) == 2:
        cv2.line(frame, pts[0], pts[1], tuple(c // 2 for c in CLR_ACCENT),
                 1, cv2.LINE_AA)
    pulse = 0.5 + 0.5 * math.sin(time.time() * 4.0)
    for x, y in pts:
        cv2.circle(frame, (x, y), 12, (60, 54, 48), 3, cv2.LINE_AA)
        cv2.circle(frame, (x, y), 12, lerp_color(CLR_ACCENT, CLR_PURPLE, pulse),
                   2, cv2.LINE_AA)
        cv2.circle(frame, (x, y), 3, (255, 255, 255), -1, cv2.LINE_AA)


def draw_progress(img, center, progress, radius=38, label=""):
    cx, cy = int(center[0]), int(center[1])
    col = lerp_color(CLR_ACCENT, CLR_PURPLE, progress)
    cv2.circle(img, (cx, cy), radius, (58, 52, 45), 2, cv2.LINE_AA)      # track
    if progress > 0:
        cv2.ellipse(img, (cx, cy), (radius, radius), -90, 0,
                    int(360 * min(1.0, progress)), col, 4, cv2.LINE_AA)
    put_center(img, f"{int(progress * 100)}%", (cx, cy), 0.48, CLR_TEXT, 1)
    if label:
        (lw, _), _ = cv2.getTextSize(label, FONT, 0.42, 1)
        rounded_rect(img, (cx - lw // 2 - 9, cy + radius + 8),
                     (cx + lw // 2 + 9, cy + radius + 28),
                     CLR_SURFACE, radius=10, thickness=-1)
        put_center(img, label, (cx, cy + radius + 18), 0.42, col, 1)


def draw_cursor(frame, pt, pinching, pinch=None, dwell=0.0):
    x, y = int(pt[0]), int(pt[1])
    color = CLR_PURPLE if pinching else (255, 255, 255)
    cv2.circle(frame, (x, y), 12, (70, 62, 54), 2, cv2.LINE_AA)   # contrast edge
    cv2.circle(frame, (x, y), 10, color, 1, cv2.LINE_AA)      # main ring
    for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):         # precision ticks
        cv2.line(frame, (x + dx * 13, y + dy * 13),
                 (x + dx * 17, y + dy * 17), color, 1, cv2.LINE_AA)
    cv2.circle(frame, (x, y), 3,
               CLR_PURPLE if pinching else (80, 220, 255), -1, cv2.LINE_AA)
    if dwell > 0.0:
        # hover-to-click countdown ring (track + fill)
        col = lerp_color(CLR_ACCENT, CLR_PURPLE, dwell)
        cv2.circle(frame, (x, y), 21, (60, 54, 46), 2, cv2.LINE_AA)
        cv2.ellipse(frame, (x, y), (21, 21), -90, 0,
                    int(360 * min(1.0, dwell)), col, 2, cv2.LINE_AA)
    if pinching:
        cv2.circle(frame, (x, y), 16, CLR_PURPLE, 1, cv2.LINE_AA)
    elif pinch is not None:
        # ring fills as thumb + index close in -> shows how close a click is
        k = (0.85 - pinch) / (0.85 - config.PINCH_CLICK_RATIO)
        k = max(0.0, min(1.0, k))
        if k > 0.04:
            col = lerp_color((255, 255, 255), CLR_PURPLE, k)
            cv2.ellipse(frame, (x, y), (15, 15), -90, 0,
                        int(360 * k), col, 1, cv2.LINE_AA)


def _hint_chip(frame, x, baseline, key, label, dry=False):
    """Bottom-bar keyboard/gesture hint chip. Returns its width."""
    pad, gap = 8, 6
    (kw, _), _ = cv2.getTextSize(key, FONT_BOLD, 0.38, 1)
    (lw, _), _ = cv2.getTextSize(label, FONT, 0.38, 1)
    w = pad + kw + gap + lw + pad
    if not dry:
        rounded_rect(frame, (x, baseline - 16), (x + w, baseline + 6),
                     CLR_SURFACE, radius=10, thickness=-1)
        rounded_rect(frame, (x, baseline - 16), (x + w, baseline + 6),
                     CLR_EDGE, radius=10, thickness=1)
        cv2.putText(frame, key, (x + pad, baseline), FONT_BOLD, 0.38,
                    CLR_ACCENT, 1, cv2.LINE_AA)
        cv2.putText(frame, label, (x + pad + kw + gap, baseline), FONT, 0.38,
                    CLR_DIM, 1, cv2.LINE_AA)
    return w


def draw_hud(frame, state_text, fps, sub_text=""):
    h, w = frame.shape[:2]
    for y1_, y2_ in ((0, 46), (h - 34, h)):      # blend only the bar regions
        bar = frame[y1_:y2_]
        dark = np.empty_like(bar)
        dark[:] = CLR_BAR
        cv2.addWeighted(dark, 0.78, bar, 0.22, 0, bar)

    # hairline brand gradient under the top bar
    seg = max(24, w // 28)
    for i in range(0, w, seg):
        k = i / max(1, w - seg)
        cv2.line(frame, (i, 46), (min(w, i + seg), 46),
                 lerp_color(CLR_ACCENT, CLR_PURPLE, k), 1)

    # logo mark + two-tone wordmark
    rounded_rect(frame, (12, 10), (38, 36), CLR_ACCENT, radius=8, thickness=-1)
    put_center(frame, "AG", (25, 23), 0.45, CLR_BAR, 2)
    cv2.putText(frame, "AIR GESTURE", (48, 22), FONT_BOLD, 0.5,
                CLR_TEXT, 1, cv2.LINE_AA)
    cv2.putText(frame, "GRAVITY", (48, 38), FONT_BOLD, 0.42,
                CLR_ACCENT, 1, cv2.LINE_AA)

    # status pill, truly centered, with a pulsing state dot
    if state_text:
        (tw, _), _ = cv2.getTextSize(state_text, FONT, 0.5, 1)
        cx = w // 2
        x1, x2 = cx - tw // 2 - 22, cx + tw // 2 + 14
        rounded_rect(frame, (x1, 8), (x2, 38), CLR_SURFACE, radius=15,
                     thickness=-1)
        rounded_rect(frame, (x1, 8), (x2, 38), CLR_EDGE, radius=15,
                     thickness=1)
        pulse = 0.5 + 0.5 * math.sin(time.time() * 3.0)
        cv2.circle(frame, (x1 + 13, 23), 4,
                   lerp_color(CLR_ACCENT, CLR_PURPLE, pulse), -1, cv2.LINE_AA)
        cv2.putText(frame, state_text, (x1 + 24, 28), FONT, 0.5,
                    CLR_TEXT, 1, cv2.LINE_AA)

    # FPS chip with health dot
    fps_i = int(fps)
    dot = CLR_OK if fps_i >= 22 else ((60, 200, 255) if fps_i >= 14 else CLR_DANGER)
    label = f"{fps_i} FPS"
    (lw, _), _ = cv2.getTextSize(label, FONT, 0.42, 1)
    x1 = w - lw - 42
    rounded_rect(frame, (x1, 12), (w - 12, 34), CLR_SURFACE, radius=11,
                 thickness=-1)
    cv2.circle(frame, (x1 + 12, 23), 3, dot, -1, cv2.LINE_AA)
    cv2.putText(frame, label, (x1 + 22, 28), FONT, 0.42, CLR_DIM, 1,
                cv2.LINE_AA)

    if sub_text:
        put_center(frame, sub_text, (w // 2, 66), 0.5, CLR_DIM, 1)

    # bottom hint chips
    hints = [("ESC", "quit"), ("R", "reset"), ("POINT x2", "make box"),
             ("L SIGN", "full screen"), ("HOLD 1s", "click"),
             ("PINCH", "click"), ("2 FINGERS", "scroll"),
             ("FISTS", "reset screen")]
    x = 14
    for key, lbl in hints:
        cw = _hint_chip(frame, x, h - 12, key, lbl, dry=True)
        if x + cw > w - 12:
            break
        _hint_chip(frame, x, h - 12, key, lbl)
        x += cw + 8


# ------------------------------------------------------------------ widgets

class Button:
    """Panel button that drops into place under gravity."""

    def __init__(self, label, action, color, delay, start_y):
        self.label = label
        self.action = action
        self.color = color
        self.delay = delay
        self.start_y = start_y
        self.drop = None
        self.x = self.y = self.w = self.h = 0
        self.hover = False
        self.dwell = 0.0
        self.flash_until = 0.0

    def set_target(self, x, y, w, h):
        self.x, self.w, self.h = int(x), int(w), int(h)
        if self.drop is None:
            self.drop = GravityDrop(self.start_y, y, config.GRAVITY,
                                    config.BOUNCE_DAMPING, self.delay)
        else:
            self.drop.retarget(y)

    def update(self, dt):
        if self.drop is not None:
            self.y = int(self.drop.update(dt))

    def contains(self, pt):
        return (pt is not None
                and self.x <= pt[0] <= self.x + self.w
                and self.y <= pt[1] <= self.y + self.h)

    def draw(self, frame, y_off=0):
        if self.drop is None:
            return
        x, y, w, h = self.x, self.y + y_off, self.w, self.h
        rounded_rect(frame, (x + 2, y + 3), (x + w + 2, y + h + 3),
                     CLR_CARD_SHADOW, radius=12, thickness=-1)   # soft shadow
        base = CLR_CARD_HOVER if self.hover else CLR_CARD
        rounded_rect(frame, (x, y), (x + w, y + h), base, radius=12, thickness=-1)
        if time.time() < self.flash_until:
            rounded_rect(frame, (x - 3, y - 3), (x + w + 3, y + h + 3),
                         CLR_PURPLE, radius=14, thickness=2)
        rounded_rect(frame, (x, y), (x + w, y + h),
                     CLR_ACCENT if self.hover else CLR_CARD_EDGE,
                     radius=12, thickness=1)
        # app icon tile + label
        s = min(22, h - 12)
        ix, iy = x + 8, y + (h - s) // 2
        rounded_rect(frame, (ix, iy), (ix + s, iy + s), self.color,
                     radius=6, thickness=-1)
        put_center(frame, self.label[0], (ix + s // 2, iy + s // 2),
                   0.42, (255, 255, 255), 1)
        tx = ix + s + 9
        scale = fit_text_scale(self.label, x + w - tx - 8, base=0.5, thickness=1)
        cv2.putText(frame, self.label, (tx, y + h // 2 + 5), FONT, scale,
                    CLR_INK, 1, cv2.LINE_AA)
        if self.hover and self.dwell > 0.0:
            # hover-to-click progress bar filling along the bottom edge
            bw = int((w - 12) * min(1.0, self.dwell))
            col = lerp_color(CLR_ACCENT, CLR_PURPLE, self.dwell)
            cv2.rectangle(frame, (x + 6, y + h - 7), (x + 6 + max(2, bw), y + h - 4),
                          col, -1, cv2.LINE_AA)


class AppView:
    """An application window that opens INSIDE the virtual screen.

    Fills the whole middle area, drops in with gravity, and renders its
    content clipped to the window body (so feeds can scroll). Subclasses
    draw real-looking app content and may expose extra clickable targets
    (calculator keys, paint palette, ...) via target_at() / press().
    """

    HEADER = 32
    BODY_BG = (246, 243, 240)

    def __init__(self, action, label, color, area):
        mx1, my1, mx2, my2 = area
        self.action = action
        self.label = label
        self.color = color
        self.x = mx1 + 4
        self.w = (mx2 - mx1) - 8
        self.h = (my2 - my1) - 8
        self.bw = self.w - 4                     # body (content) size
        self.bh = self.h - self.HEADER - 2
        self.drop = GravityDrop(my1 - self.h - 80, my1 + 4,
                                config.GRAVITY, config.BOUNCE_DAMPING)
        self.fall = None
        self.y = int(self.drop.pos)
        self.gone = False
        self.opened = time.time()
        self.scroll = 0.0
        self.content_h = self.bh
        self.hover_key = None
        self.hover_progress = 0.0
        self.last_press = ("", 0.0)

    # ---------------------------------------------- lifecycle

    def close(self):
        if self.fall is None:
            self.fall = GravityFall(self.y, config.GRAVITY, kick=-350.0)

    def update(self, dt, frame_h):
        if self.fall is not None:
            self.y = int(self.fall.update(dt))
            if self.y > frame_h + 60:
                self.gone = True
        else:
            self.y = int(self.drop.update(dt))

    @property
    def close_rect(self):
        s = 24
        return (self.x + self.w - s - 6, self.y + 4, s, s)

    # ---------------------------------------------- interaction hooks

    def target_at(self, pt):
        """App-specific clickable target id under pt (or None)."""
        return None

    def press(self, key):
        """Handle a click on one of this app's own targets."""

    def interact(self, cursor, down, erase=False):
        """Raw cursor + pinch/palm state every frame (used by Paint)."""

    def set_hover(self, key, progress):
        self.hover_key = key
        self.hover_progress = progress if key else 0.0

    def scroll_by(self, dy):
        lim = max(0.0, self.content_h - self.bh)
        self.scroll = min(lim, max(0.0, self.scroll + dy * 1.6))

    def to_body(self, pt):
        """Frame coords -> body-content coords."""
        return (pt[0] - (self.x + 2), pt[1] - (self.y + self.HEADER))

    # ---------------------------------------------- drawing

    def draw(self, frame, y_off=0):
        fh, fw = frame.shape[:2]
        x, w, h = self.x, self.w, self.h
        y = self.y + y_off
        if y > fh:
            return
        rounded_rect(frame, (x + 3, y + 4), (x + w + 3, y + h + 4),
                     CLR_CARD_SHADOW, radius=12, thickness=-1)   # drop shadow
        rounded_rect(frame, (x, y), (x + w, y + h), (250, 248, 246),
                     radius=12, thickness=-1)                    # window chrome
        rounded_rect(frame, (x, y), (x + w, y + self.HEADER + 10),
                     self.color, radius=12, thickness=-1)        # title bar
        # traffic-light window dots
        for i, dc in enumerate(((70, 70, 235), (60, 200, 255), (110, 200, 90))):
            cv2.circle(frame, (x + 14 + i * 14, y + 16), 4, dc, -1, cv2.LINE_AA)
        cv2.putText(frame, self.label, (x + 56, y + 21), FONT_BOLD, 0.55,
                    (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(frame, time.strftime("%H:%M"), (x + w - 88, y + 21),
                    FONT, 0.42, lerp_color(self.color, (255, 255, 255), 0.75),
                    1, cv2.LINE_AA)

        # body, clipped to the window (and the frame) so content can scroll
        bx1, by1 = x + 2, y + self.HEADER
        bx2, by2 = x + w - 2, y + h - 2
        fx1, fy1 = max(0, bx1), max(0, by1)
        fx2, fy2 = min(fw, bx2), min(fh, by2)
        if fx2 - fx1 > 4 and fy2 - fy1 > 4:
            roi = frame[fy1:fy2, fx1:fx2]
            self.draw_body(roi, bx1 - fx1, by1 - fy1)
        rounded_rect(frame, (x, y), (x + w, y + h), CLR_CARD_EDGE,
                     radius=12, thickness=1)                     # hairline

        bx, by, bs, _ = self.close_rect
        by += y_off
        hovered = self.hover_key == "__close__"
        rounded_rect(frame, (bx, by), (bx + bs, by + bs),
                     (90, 90, 245) if hovered else CLR_DANGER,
                     radius=6, thickness=-1)
        put_center(frame, "X", (bx + bs // 2, by + bs // 2), 0.5, CLR_TEXT, 2)

    def draw_body(self, roi, ox, oy):
        rounded_rect(roi, (ox, oy), (ox + self.bw, oy + self.bh),
                     self.BODY_BG, radius=10, thickness=-1)
        put_center(roi, f"{self.label} is open", (ox + self.bw // 2,
                   oy + self.bh // 2), 0.7, CLR_INK, 2)

    def _key_state(self, key):
        """(hovered, dwell 0..1, pressed-flash) for an app target id."""
        hovered = self.hover_key == key
        dwell = self.hover_progress if hovered else 0.0
        pressed = self.last_press[0] == key and time.time() - self.last_press[1] < 0.22
        return hovered, dwell, pressed


class YouTubeApp(AppView):
    """YouTube-style app: hover a video ~1 s and it PLAYS in a player view."""

    BODY_BG = (26, 24, 24)
    VIDEOS = [
        ("Hand tracking magic",   (52, 60, 220)),
        ("Gravity UI explained",  (200, 140, 40)),
        ("OpenCV in 10 minutes",  (80, 170, 90)),
        ("Hollow Purple scene",   (200, 80, 190)),
        ("Python tips & tricks",  (60, 170, 230)),
        ("Build a virtual screen", (150, 100, 80)),
        ("MediaPipe deep dive",   (90, 90, 230)),
        ("Best coding music",     (170, 130, 60)),
    ]

    def __init__(self, *a):
        super().__init__(*a)
        m = 10
        self.cols = 2 if self.bw >= 340 else 1
        self.gw = (self.bw - m * (self.cols + 1)) // self.cols
        self.th = max(50, int(self.gw * 0.5))
        rows = (len(self.VIDEOS) + self.cols - 1) // self.cols
        self.feed_h = 52 + rows * (self.th + 42) + 8
        self.content_h = self.feed_h
        self.playing = None                # index of the playing video
        self.play_t0 = 0.0

    # ---------------------------------------------- layout helpers

    def _thumb_pos(self, i):
        m = 10
        r, c = divmod(i, self.cols)
        vx = m + c * (self.gw + m)
        vy = 52 + r * (self.th + 42) - int(self.scroll)
        return vx, vy

    def _video_h(self):
        return min(int((self.bw - 20) * 0.42), max(90, self.bh - 200))

    def _upnext_rects(self):
        rects = []
        y = 40 + self._video_h() + 74
        for i in range(len(self.VIDEOS)):
            if i == self.playing:
                continue
            if y + 34 > self.bh - 6:
                break
            rects.append((f"yt:{i}", (10, y, self.bw - 20, 30)))
            y += 38
        return rects

    # ---------------------------------------------- interaction

    def target_at(self, pt):
        if self.fall is not None:
            return None
        px, py = self.to_body(pt)
        if not (0 <= px <= self.bw and 0 <= py <= self.bh):
            return None
        if self.playing is None:
            for i in range(len(self.VIDEOS)):
                vx, vy = self._thumb_pos(i)
                if vx <= px <= vx + self.gw and vy <= py <= vy + self.th:
                    return f"yt:{i}"
            return None
        if 10 <= px <= 84 and 6 <= py <= 32:
            return "yt:back"
        for key, (rx, ry, rw, rh) in self._upnext_rects():
            if rx <= px <= rx + rw and ry <= py <= ry + rh:
                return key
        return None

    def press(self, key):
        self.last_press = (key, time.time())
        if key == "yt:back":
            self.playing = None
            self.content_h = self.feed_h
            return
        self.playing = int(key.split(":", 1)[1])
        self.play_t0 = time.time()
        self.scroll = 0.0
        self.content_h = self.bh           # player view doesn't scroll

    # ---------------------------------------------- drawing

    def draw_body(self, roi, ox, oy):
        rounded_rect(roi, (ox, oy), (ox + self.bw, oy + self.bh),
                     self.BODY_BG, radius=10, thickness=-1)
        if self.playing is None:
            self._draw_feed(roi, ox, oy)
        else:
            self._draw_player(roi, ox, oy)

    def _dwell_bar(self, roi, x1, y2, width, dwell):
        bw_ = int(width * min(1.0, dwell))
        cv2.rectangle(roi, (x1, y2 - 5), (x1 + max(2, bw_), y2 - 2),
                      lerp_color(CLR_ACCENT, CLR_PURPLE, dwell), -1)

    def _draw_feed(self, roi, ox, oy):
        m, ys = 10, int(self.scroll)
        sy = oy + 8 - ys                                     # search bar
        rounded_rect(roi, (ox + m, sy), (ox + self.bw - m, sy + 30),
                     (48, 44, 42), radius=14, thickness=-1)
        cv2.putText(roi, "Search", (ox + m + 14, sy + 21), FONT, 0.5,
                    (150, 150, 150), 1, cv2.LINE_AA)
        cv2.circle(roi, (ox + self.bw - m - 18, sy + 15), 7,
                   (150, 150, 150), 2, cv2.LINE_AA)
        for i, (title, col) in enumerate(self.VIDEOS):
            vx, vy = self._thumb_pos(i)
            vx += ox
            vy += oy
            if vy > oy + self.bh or vy + self.th + 36 < oy:
                continue
            hovered, dwell, pressed = self._key_state(f"yt:{i}")
            rounded_rect(roi, (vx, vy), (vx + self.gw, vy + self.th),
                         lerp_color(col, (255, 255, 255), 0.25) if hovered else col,
                         radius=8, thickness=-1)
            cx_, cy_ = vx + self.gw // 2, vy + self.th // 2
            cv2.circle(roi, (cx_, cy_), 16, (250, 250, 250), -1, cv2.LINE_AA)
            tri = np.array([[cx_ - 5, cy_ - 8], [cx_ - 5, cy_ + 8],
                            [cx_ + 9, cy_]], np.int32)
            cv2.fillConvexPoly(roi, tri, (40, 40, 40), cv2.LINE_AA)
            rounded_rect(roi, (vx + self.gw - 42, vy + self.th - 20),
                         (vx + self.gw - 6, vy + self.th - 5),
                         (20, 20, 20), radius=4, thickness=-1)
            cv2.putText(roi, f"{3 + i}:{15 + 7 * i % 45:02d}",
                        (vx + self.gw - 40, vy + self.th - 8), FONT, 0.34,
                        (230, 230, 230), 1, cv2.LINE_AA)
            if hovered or pressed:
                rounded_rect(roi, (vx, vy), (vx + self.gw, vy + self.th),
                             CLR_PURPLE if pressed else CLR_TEXT,
                             radius=8, thickness=2)
                if dwell > 0.0:
                    self._dwell_bar(roi, vx + 5, vy + self.th, self.gw - 10, dwell)
            cv2.circle(roi, (vx + 10, vy + self.th + 14), 8, col, -1, cv2.LINE_AA)
            scale = fit_text_scale(title, self.gw - 28, base=0.44)
            cv2.putText(roi, title, (vx + 24, vy + self.th + 18), FONT, scale,
                        (235, 235, 235), 1, cv2.LINE_AA)
            cv2.putText(roi, f"{12 + i * 7}K views - {i + 1}d ago",
                        (vx + 24, vy + self.th + 34), FONT, 0.36,
                        (150, 150, 150), 1, cv2.LINE_AA)

    def _draw_back(self, roi, ox, oy, key):
        hovered, dwell, _ = self._key_state(key)
        col = (86, 80, 74) if hovered else (56, 52, 48)
        rounded_rect(roi, (ox + 10, oy + 6), (ox + 84, oy + 32), col,
                     radius=8, thickness=-1)
        put_center(roi, "< Back", (ox + 47, oy + 19), 0.42, CLR_TEXT, 1)
        if hovered and dwell > 0.0:
            self._dwell_bar(roi, ox + 14, oy + 32, 66, dwell)

    def _draw_player(self, roi, ox, oy):
        i = self.playing
        if i is None:
            return
        title, col = self.VIDEOS[i]
        self._draw_back(roi, ox, oy, "yt:back")

        vw, vh = self.bw - 20, self._video_h()
        vx, vy = ox + 10, oy + 40
        t = time.time() - self.play_t0
        rounded_rect(roi, (vx, vy), (vx + vw, vy + vh), col, radius=8,
                     thickness=-1)
        # drifting light bands = "video is playing"
        for k in range(3):
            bx = vx + int((t * (70 + 25 * k) + k * 140) % (vw + 160)) - 80
            x1, x2 = max(vx, bx), min(vx + vw, bx + 60)
            if x2 > x1:
                sub = roi[vy:vy + vh, x1:x2]
                cv2.addWeighted(sub, 0.82, np.full_like(sub, 255), 0.18, 0, sub)
        put_center(roi, title, (vx + vw // 2, vy + vh // 2 - 6), 0.62,
                   (255, 255, 255), 2)
        pulse = 0.5 + 0.5 * math.sin(time.time() * 5.0)
        cv2.circle(roi, (vx + vw // 2 - 46, vy + vh // 2 + 22), 5,
                   lerp_color((90, 90, 235), (40, 40, 255), pulse), -1, cv2.LINE_AA)
        put_center(roi, "PLAYING", (vx + vw // 2 + 8, vy + vh // 2 + 22),
                   0.42, (245, 245, 245), 1)
        # red progress bar + timestamp
        dur = 127 + (i * 47) % 240
        p = (t % dur) / dur
        cv2.rectangle(roi, (vx, vy + vh - 5), (vx + vw, vy + vh - 2),
                      (60, 56, 52), -1)
        cv2.rectangle(roi, (vx, vy + vh - 5), (vx + int(vw * p), vy + vh - 2),
                      (60, 60, 235), -1)
        el, du = int(t % dur), int(dur)
        cv2.putText(roi, f"{el // 60}:{el % 60:02d} / {du // 60}:{du % 60:02d}",
                    (vx + 8, vy + vh - 12), FONT, 0.4, (245, 245, 245), 1,
                    cv2.LINE_AA)
        for k in range(3):                                   # equalizer bars
            bh_ = 5 + int(7 * (0.5 + 0.5 * math.sin(time.time() * 6 + k * 1.4)))
            cv2.rectangle(roi, (vx + vw - 34 + k * 9, vy + vh - 10 - bh_),
                          (vx + vw - 28 + k * 9, vy + vh - 10), (245, 245, 245), -1)
        scale = fit_text_scale(title, vw - 8, base=0.55)
        cv2.putText(roi, title, (vx, vy + vh + 22), FONT_BOLD, scale,
                    (240, 240, 240), 1, cv2.LINE_AA)
        cv2.putText(roi, f"{12 + i * 7}K views  -  #{i + 1} on trending",
                    (vx, vy + vh + 42), FONT, 0.4, (150, 150, 150), 1, cv2.LINE_AA)

        cv2.putText(roi, "Up next", (ox + 10, vy + vh + 66), FONT, 0.44,
                    (200, 200, 200), 1, cv2.LINE_AA)
        for key, (rx, ry, rw, rh) in self._upnext_rects():
            j = int(key.split(":", 1)[1])
            t2, c2 = self.VIDEOS[j]
            hovered, dwell, _ = self._key_state(key)
            rounded_rect(roi, (ox + rx, oy + ry), (ox + rx + rw, oy + ry + rh),
                         (52, 48, 44) if hovered else (38, 35, 32),
                         radius=6, thickness=-1)
            rounded_rect(roi, (ox + rx + 4, oy + ry + 4),
                         (ox + rx + 46, oy + ry + rh - 4), c2,
                         radius=4, thickness=-1)
            tri = np.array([[ox + rx + 21, oy + ry + rh // 2 - 6],
                            [ox + rx + 21, oy + ry + rh // 2 + 6],
                            [ox + rx + 31, oy + ry + rh // 2]], np.int32)
            cv2.fillConvexPoly(roi, tri, (255, 255, 255), cv2.LINE_AA)
            scale = fit_text_scale(t2, rw - 66, base=0.4)
            cv2.putText(roi, t2, (ox + rx + 54, oy + ry + rh // 2 + 4), FONT,
                        scale, (225, 225, 225), 1, cv2.LINE_AA)
            if hovered and dwell > 0.0:
                self._dwell_bar(roi, ox + rx + 4, oy + ry + rh, rw - 8, dwell)


class ClockApp(AppView):
    """Clock: live time + date, a stopwatch and a countdown TIMER."""

    BODY_BG = (36, 32, 28)

    def __init__(self, *a):
        super().__init__(*a)
        self.content_h = self.bh                 # nothing to scroll
        self.sw_t0 = None                        # stopwatch running since
        self.sw_base = 0.0                       # accumulated seconds
        self.tm_set = 5 * 60.0                   # timer duration (seconds)
        self.tm_left = self.tm_set               # remaining while paused
        self.tm_end = None                       # absolute end while running
        self.tm_done_t = 0.0                     # hit zero at (flash ~6 s)

    # ---------------------------------------------- stopwatch / timer

    def _sw_elapsed(self):
        return self.sw_base + (time.time() - self.sw_t0 if self.sw_t0 else 0.0)

    def _tm_remaining(self):
        if self.tm_end is not None:
            return max(0.0, self.tm_end - time.time())
        return self.tm_left

    def _tm_tick(self):
        if self.tm_end is not None and self.tm_end - time.time() <= 0.0:
            self.tm_end = None                   # finished -> flash
            self.tm_left = 0.0
            self.tm_done_t = time.time()
        if self.tm_done_t and time.time() - self.tm_done_t > 6.0:
            self.tm_done_t = 0.0                 # flash over -> re-arm
            self.tm_left = self.tm_set

    # ---------------------------------------------- layout

    def _rows(self):
        d1 = int(self.bh * 0.32)
        d2 = max(d1 + 96, int(self.bh * 0.60))
        return d1, d2

    def _buttons(self):
        d1, d2 = self._rows()
        bw_, bh_, gap = 86, 26, 10
        out = {}
        x = max(8, (self.bw - bw_ * 2 - gap) // 2)
        out["clk:toggle"] = (x, d1 + 56, bw_, bh_)
        out["clk:reset"] = (x + bw_ + gap, d1 + 56, bw_, bh_)
        tw = 52
        x = max(8, (self.bw - tw * 4 - gap * 3) // 2)
        for i, key in enumerate(("clk:tm-", "clk:tm+", "clk:tmgo", "clk:tmr")):
            out[key] = (x + i * (tw + gap), d2 + 56, tw, bh_)
        return out

    def target_at(self, pt):
        if self.fall is not None:
            return None
        px, py = self.to_body(pt)
        for key, (rx, ry, rw, rh) in self._buttons().items():
            if rx <= px <= rx + rw and ry <= py <= ry + rh:
                return key
        return None

    def press(self, key):
        self.last_press = (key, time.time())
        if key == "clk:toggle":
            if self.sw_t0 is None:
                self.sw_t0 = time.time()
            else:
                self.sw_base += time.time() - self.sw_t0
                self.sw_t0 = None
        elif key == "clk:reset":
            self.sw_t0, self.sw_base = None, 0.0
        elif key == "clk:tm-" and self.tm_end is None and not self.tm_done_t:
            self.tm_set = max(60.0, self.tm_set - 60.0)
            self.tm_left = self.tm_set
        elif key == "clk:tm+" and self.tm_end is None and not self.tm_done_t:
            self.tm_set = min(99 * 60.0, self.tm_set + 60.0)
            self.tm_left = self.tm_set
        elif key == "clk:tmgo":
            if self.tm_done_t:                   # dismiss the TIME'S UP flash
                self.tm_done_t = 0.0
                self.tm_left = self.tm_set
            elif self.tm_end is None:            # start / resume
                if self.tm_left <= 0.0:
                    self.tm_left = self.tm_set
                self.tm_end = time.time() + self.tm_left
            else:                                # pause
                self.tm_left = max(0.0, self.tm_end - time.time())
                self.tm_end = None
        elif key == "clk:tmr":                   # reset the timer
            self.tm_end, self.tm_done_t = None, 0.0
            self.tm_left = self.tm_set

    # ---------------------------------------------- drawing

    def draw_body(self, roi, ox, oy):
        self._tm_tick()
        rounded_rect(roi, (ox, oy), (ox + self.bw, oy + self.bh),
                     self.BODY_BG, radius=10, thickness=-1)
        cx = ox + self.bw // 2
        # live clock + date
        now_txt = time.strftime("%H:%M:%S")
        put_center(roi, now_txt, (cx, oy + int(self.bh * 0.14)),
                   fit_text_scale(now_txt, self.bw - 60, base=1.4),
                   (245, 245, 245), 3)
        put_center(roi, time.strftime("%A, %d %B %Y"),
                   (cx, oy + int(self.bh * 0.14) + 32), 0.48,
                   (170, 165, 160), 1)
        d1, d2 = self._rows()
        for dy_ in (d1, d2):
            cv2.line(roi, (ox + 26, oy + dy_), (ox + self.bw - 26, oy + dy_),
                     (70, 64, 58), 1, cv2.LINE_AA)
        # stopwatch
        put_center(roi, "STOPWATCH", (cx, oy + d1 + 16), 0.4,
                   (150, 145, 140), 1)
        el = self._sw_elapsed()
        sw_txt = f"{int(el // 60):02d}:{int(el % 60):02d}.{int(el * 10) % 10}"
        put_center(roi, sw_txt, (cx, oy + d1 + 42),
                   fit_text_scale(sw_txt, self.bw - 90, base=0.85),
                   CLR_ACCENT if self.sw_t0 else (235, 235, 235), 2)
        # timer
        put_center(roi, "TIMER", (cx, oy + d2 + 16), 0.4, (150, 145, 140), 1)
        if self.tm_done_t:
            pulse = 0.5 + 0.5 * math.sin(time.time() * 8.0)
            put_center(roi, "TIME'S UP!", (cx, oy + d2 + 42),
                       fit_text_scale("TIME'S UP!", self.bw - 90, base=0.85),
                       lerp_color((70, 70, 235), (255, 255, 255), pulse), 2)
        else:
            rem = self._tm_remaining()
            tm_txt = f"{int(rem // 60):02d}:{int(rem % 60):02d}"
            put_center(roi, tm_txt, (cx, oy + d2 + 42),
                       fit_text_scale(tm_txt, self.bw - 90, base=0.85),
                       CLR_ACCENT if self.tm_end else (235, 235, 235), 2)
        # buttons
        labels = {"clk:toggle": "STOP" if self.sw_t0 else "START",
                  "clk:reset": "RESET",
                  "clk:tm-": "-1m", "clk:tm+": "+1m",
                  "clk:tmgo": ("OK" if self.tm_done_t
                               else ("PAUSE" if self.tm_end else "GO")),
                  "clk:tmr": "RST"}
        for key, (rx, ry, rw, rh) in self._buttons().items():
            hovered, dwell, pressed = self._key_state(key)
            if key == "clk:toggle":
                base = CLR_DANGER if self.sw_t0 else (80, 165, 70)
            elif key == "clk:tmgo":
                base = CLR_DANGER if self.tm_end else (80, 165, 70)
            else:
                base = (56, 52, 48)
            dim = (key in ("clk:tm-", "clk:tm+")
                   and (self.tm_end is not None or bool(self.tm_done_t)))
            col = lerp_color(base, (255, 255, 255), 0.18) if hovered else base
            if dim:
                col = (46, 43, 40)
            x1, y1, x2, y2 = ox + rx, oy + ry, ox + rx + rw, oy + ry + rh
            rounded_rect(roi, (x1, y1), (x2, y2),
                         CLR_PURPLE if pressed else col, radius=8, thickness=-1)
            put_center(roi, labels[key], ((x1 + x2) // 2, (y1 + y2) // 2),
                       0.42, (120, 116, 112) if dim else CLR_TEXT, 1)
            if hovered and dwell > 0.0 and not dim:
                fill = int((rw - 10) * min(1.0, dwell))
                cv2.rectangle(roi, (x1 + 5, y2 - 5),
                              (x1 + 5 + max(2, fill), y2 - 2),
                              lerp_color(CLR_ACCENT, CLR_PURPLE, dwell), -1)



class GoogleApp(AppView):
    """Google-style search page: hover a result ~1 s to open the page."""

    BODY_BG = (250, 250, 250)
    LETTERS = [("G", (244, 133, 66)), ("o", (53, 67, 234)), ("o", (5, 188, 251)),
               ("g", (244, 133, 66)), ("l", (83, 168, 52)), ("e", (53, 67, 234))]
    RESULTS = [
        ("Air Gesture Gravity - control apps with your hands",
         "airgesture.dev > projects"),
        ("Hand tracking with MediaPipe - a practical guide",
         "developers.google.com > mediapipe"),
        ("Gravity based UI animation in pure OpenCV",
         "opencv.org > tutorials > physics-ui"),
    ]

    def __init__(self, *a):
        super().__init__(*a)
        self.feed_h = 150 + len(self.RESULTS) * 74
        self.content_h = self.feed_h
        self.open_idx = None

    def target_at(self, pt):
        if self.fall is not None:
            return None
        px, py = self.to_body(pt)
        if not (0 <= px <= self.bw and 0 <= py <= self.bh):
            return None
        if self.open_idx is not None:
            if 10 <= px <= 84 and 6 <= py <= 32:
                return "g:back"
            return None
        for i in range(len(self.RESULTS)):
            ry = 130 + i * 74 - int(self.scroll)
            if 18 <= px <= self.bw - 24 and ry - 14 <= py <= ry + 50:
                return f"g:{i}"
        return None

    def press(self, key):
        self.last_press = (key, time.time())
        if key == "g:back":
            self.open_idx = None
            self.content_h = self.feed_h
            return
        self.open_idx = int(key.split(":", 1)[1])
        self.scroll = 0.0
        self.content_h = self.bh

    def draw_body(self, roi, ox, oy):
        rounded_rect(roi, (ox, oy), (ox + self.bw, oy + self.bh),
                     self.BODY_BG, radius=10, thickness=-1)
        if self.open_idx is not None:
            self._draw_page(roi, ox, oy)
            return
        ys = int(self.scroll)
        # logo
        widths = [cv2.getTextSize(ch, FONT_BOLD, 1.1, 2)[0][0]
                  for ch, _ in self.LETTERS]
        lx = ox + (self.bw - sum(widths)) // 2
        ly = oy + 44 - ys
        for (ch, col), cw in zip(self.LETTERS, widths):
            cv2.putText(roi, ch, (lx, ly), FONT_BOLD, 1.1, col, 2, cv2.LINE_AA)
            lx += cw
        # search box with blinking caret
        sw = min(self.bw - 40, 360)
        sx = ox + (self.bw - sw) // 2
        sy = oy + 62 - ys
        rounded_rect(roi, (sx, sy), (sx + sw, sy + 32), (255, 255, 255),
                     radius=16, thickness=-1)
        rounded_rect(roi, (sx, sy), (sx + sw, sy + 32), (205, 205, 205),
                     radius=16, thickness=1)
        cv2.putText(roi, "air gestures", (sx + 16, sy + 21), FONT, 0.5,
                    (70, 70, 70), 1, cv2.LINE_AA)
        if int(time.time() * 2) % 2 == 0:
            tw = cv2.getTextSize("air gestures", FONT, 0.5, 1)[0][0]
            cv2.line(roi, (sx + 20 + tw, sy + 8), (sx + 20 + tw, sy + 24),
                     (70, 70, 70), 1, cv2.LINE_AA)
        # results
        for i, (title, url) in enumerate(self.RESULTS):
            ry = oy + 130 + i * 74 - ys
            if ry > oy + self.bh or ry + 60 < oy:
                continue
            hovered, dwell, pressed = self._key_state(f"g:{i}")
            if hovered or pressed:
                rounded_rect(roi, (ox + 16, ry - 16), (ox + self.bw - 20, ry + 52),
                             (243, 246, 250), radius=8, thickness=-1)
                rounded_rect(roi, (ox + 16, ry - 16), (ox + self.bw - 20, ry + 52),
                             CLR_PURPLE if pressed else (215, 200, 160),
                             radius=8, thickness=1)
                if dwell > 0.0:
                    bw_ = int((self.bw - 46) * min(1.0, dwell))
                    cv2.rectangle(roi, (ox + 21, ry + 49),
                                  (ox + 21 + max(2, bw_), ry + 52),
                                  lerp_color(CLR_ACCENT, CLR_PURPLE, dwell), -1)
            cv2.putText(roi, url, (ox + 24, ry), FONT, 0.38,
                        (90, 130, 90), 1, cv2.LINE_AA)
            scale = fit_text_scale(title, self.bw - 48, base=0.5)
            cv2.putText(roi, title, (ox + 24, ry + 20), FONT, scale,
                        (190, 90, 26), 1, cv2.LINE_AA)
            cv2.rectangle(roi, (ox + 24, ry + 30), (ox + self.bw - 40, ry + 36),
                          (215, 215, 215), -1)
            cv2.rectangle(roi, (ox + 24, ry + 42), (ox + self.bw - 90, ry + 48),
                          (222, 222, 222), -1)

    def _draw_page(self, roi, ox, oy):
        idx = self.open_idx
        if idx is None:
            return
        title, url = self.RESULTS[idx]
        hovered, dwell, _ = self._key_state("g:back")
        rounded_rect(roi, (ox + 10, oy + 6), (ox + 84, oy + 32),
                     (238, 238, 238) if hovered else (228, 228, 228),
                     radius=8, thickness=-1)
        put_center(roi, "< Back", (ox + 47, oy + 19), 0.42, (60, 60, 60), 1)
        if hovered and dwell > 0.0:
            bw_ = int(66 * min(1.0, dwell))
            cv2.rectangle(roi, (ox + 14, oy + 32), (ox + 14 + max(2, bw_), oy + 35),
                          lerp_color(CLR_ACCENT, CLR_PURPLE, dwell), -1)
        # address bar
        rounded_rect(roi, (ox + 92, oy + 8), (ox + self.bw - 12, oy + 30),
                     (238, 238, 238), radius=11, thickness=-1)
        cv2.circle(roi, (ox + 106, oy + 19), 5, (90, 170, 90), -1, cv2.LINE_AA)
        addr = url.split(" ")[0]
        cv2.putText(roi, f"https://{addr}", (ox + 118, oy + 24), FONT, 0.4,
                    (100, 100, 100), 1, cv2.LINE_AA)
        # page content
        scale = fit_text_scale(title, self.bw - 44, base=0.6)
        cv2.putText(roi, title, (ox + 22, oy + 62), FONT_BOLD, scale,
                    (45, 45, 45), 1, cv2.LINE_AA)
        cv2.line(roi, (ox + 22, oy + 74), (ox + self.bw - 22, oy + 74),
                 (225, 225, 225), 1, cv2.LINE_AA)
        iy1, iy2 = oy + 86, min(oy + 86 + 90, oy + self.bh - 96)
        if iy2 > iy1 + 24:
            col = self.LETTERS[idx % len(self.LETTERS)][1]
            rounded_rect(roi, (ox + 22, iy1), (ox + self.bw - 22, iy2),
                         lerp_color(col, (255, 255, 255), 0.72),
                         radius=8, thickness=-1)
            put_center(roi, "HERO IMAGE", (ox + self.bw // 2, (iy1 + iy2) // 2),
                       0.55, lerp_color(col, (0, 0, 0), 0.3), 1)
        ty = (iy2 if iy2 > iy1 + 24 else iy1) + 24
        for k in range(6):
            wjit = (self.bw - 44) * (0.94 - 0.13 * ((k * 37) % 3))
            if ty > oy + self.bh - 14:
                break
            cv2.rectangle(roi, (ox + 22, ty), (ox + 22 + int(wjit), ty + 7),
                          (222, 222, 222), -1)
            ty += 18


class NotepadApp(AppView):
    """Text editor with VOICE TYPING: press SPEAK, talk, and your words
    are written onto the page (Google speech-to-text)."""

    BODY_BG = (205, 200, 196)
    TOP = 38                       # toolbar height (body coords)
    LH = 24                        # text line height

    def __init__(self, *a):
        super().__init__(*a)
        self.lines = []
        self.voice = None                        # active VoiceListener
        self.note = ("", 0.0, CLR_DIM)           # msg, expires-at, color
        self.new_from = 0                        # typewriter: first new line
        self.new_t0 = 0.0
        self._mic = (10, 6, 92, 26)
        self._clr = (108, 6, 68, 26)
        self._resize()

    # ------------------------------------------------ text handling

    def _resize(self):
        self.content_h = self.TOP + 40 + max(1, len(self.lines)) * self.LH + 18

    def _append(self, text):
        """Word-wrap the recognized speech onto the page."""
        maxw = max(60, self.bw - 92)
        line, added = "", []
        for wd in text.split():
            trial = (line + " " + wd).strip()
            if line and cv2.getTextSize(trial, FONT, 0.46, 1)[0][0] > maxw:
                added.append(line)
                line = wd
            else:
                line = trial
        if line:
            added.append(line)
        self.new_from = len(self.lines)
        self.new_t0 = time.time()
        self.lines.extend(added)
        self._resize()
        self.scroll = max(0.0, self.content_h - self.bh)   # follow the text

    def _poll_voice(self):
        if self.voice is None:
            return
        st = self.voice.status
        if st == "listening":
            self.note = ("Listening... speak now", time.time() + 0.4, CLR_ACCENT)
        elif st == "thinking":
            self.note = ("Thinking...", time.time() + 0.4, CLR_ACCENT)
        elif st == "ok":
            self._append(self.voice.text)
            self.note = ("Written!", time.time() + 1.6, (90, 170, 90))
            self.voice = None
        else:                                    # error
            self.note = (self.voice.error, time.time() + 3.5, CLR_DANGER)
            self.voice = None

    # ------------------------------------------------ interaction

    def target_at(self, pt):
        if self.fall is not None:
            return None
        px, py = self.to_body(pt)
        if not (0 <= px <= self.bw and 0 <= py <= self.bh):
            return None
        for key, (rx, ry, rw, rh) in (("note:mic", self._mic),
                                      ("note:clear", self._clr)):
            if rx <= px <= rx + rw and ry <= py <= ry + rh:
                return key
        return None

    def press(self, key):
        self.last_press = (key, time.time())
        if key == "note:clear":
            self.lines, self.scroll = [], 0.0
            self._resize()
            return
        if key != "note:mic" or self.voice is not None:
            return
        if not voice.available():
            self.note = ("voice needs: pip install SpeechRecognition pyaudio",
                         time.time() + 4.0, CLR_DANGER)
            return
        self.voice = voice.VoiceListener()
        self.note = ("Listening... speak now", time.time() + 1.0, CLR_ACCENT)

    # ------------------------------------------------ drawing

    def draw_body(self, roi, ox, oy):
        self._poll_voice()
        rounded_rect(roi, (ox, oy), (ox + self.bw, oy + self.bh),
                     self.BODY_BG, radius=10, thickness=-1)
        m, ys = 14, int(self.scroll)
        top = self.TOP
        # paper sheet (top pinned under the toolbar while scrolled)
        sy1 = max(top + 4, top + m - ys)
        rounded_rect(roi, (ox + m + 3, oy + sy1 + 3),
                     (ox + self.bw - m + 3, oy + self.content_h - ys),
                     (150, 146, 142), radius=4, thickness=-1)    # sheet shadow
        rounded_rect(roi, (ox + m, oy + sy1),
                     (ox + self.bw - m, oy + self.content_h - 3 - ys),
                     (252, 252, 250), radius=4, thickness=-1)    # paper
        cv2.line(roi, (ox + m + 34, oy + sy1),
                 (ox + m + 34, oy + self.content_h - 3 - ys),
                 (200, 160, 160), 1, cv2.LINE_AA)                # red margin
        if not self.lines:
            put_center(roi, "Point at SPEAK, hold 1 second,",
                       (ox + self.bw // 2, oy + top + 62 - ys), 0.46,
                       (150, 150, 150), 1)
            put_center(roi, "then TALK - your words appear here",
                       (ox + self.bw // 2, oy + top + 86 - ys), 0.46,
                       (150, 150, 150), 1)
        # text lines (typewriter effect on the newest chunk)
        budget = int((time.time() - self.new_t0) * 28)
        cy = oy + top + m + 26 - ys
        caret = None
        for i, line in enumerate(self.lines):
            shown = line if i < self.new_from else line[:max(0, budget)]
            if i >= self.new_from:
                budget -= len(line)
            if cy > oy + self.bh + 20:
                break
            if cy >= oy + top + 24:
                cv2.line(roi, (ox + m + 8, cy + 6),
                         (ox + self.bw - m - 8, cy + 6),
                         (225, 228, 232), 1, cv2.LINE_AA)
                cv2.putText(roi, shown, (ox + m + 42, cy), FONT, 0.46,
                            (60, 60, 70), 1, cv2.LINE_AA)
                tw = cv2.getTextSize(shown, FONT, 0.46, 1)[0][0]
                caret = (ox + m + 44 + tw, cy)
            cy += self.LH
        if caret and int(time.time() * 2) % 2 == 0:          # blinking caret
            cv2.line(roi, (caret[0], caret[1] - 12), (caret[0], caret[1] + 2),
                     (60, 60, 70), 1, cv2.LINE_AA)
        # toolbar (drawn last: fixed above the scrolling paper)
        rounded_rect(roi, (ox, oy), (ox + self.bw, oy + top), self.BODY_BG,
                     radius=10, thickness=-1)
        cv2.rectangle(roi, (ox, oy + top - 12), (ox + self.bw, oy + top),
                      self.BODY_BG, -1)
        cv2.line(roi, (ox, oy + top), (ox + self.bw, oy + top),
                 (185, 180, 176), 1, cv2.LINE_AA)
        for key, (rx, ry, rw, rh), label, base in (
                ("note:mic", self._mic, "SPEAK", (70, 70, 200)),
                ("note:clear", self._clr, "CLEAR", (120, 114, 108))):
            hovered, dwell, pressed = self._key_state(key)
            col = CLR_PURPLE if pressed else (
                lerp_color(base, (255, 255, 255), 0.22) if hovered else base)
            x1, y1 = ox + rx, oy + ry
            x2, y2 = x1 + rw, y1 + rh
            rounded_rect(roi, (x1, y1), (x2, y2), col, radius=8, thickness=-1)
            put_center(roi, label,
                       ((x1 + x2) // 2 + (7 if key == "note:mic" else 0),
                        (y1 + y2) // 2), 0.42, CLR_TEXT, 1)
            if key == "note:mic":                            # mic dot pulses
                pulse = 0.5 + 0.5 * math.sin(time.time() * 6.0)
                mcol = ((235, 235, 235) if self.voice is None
                        else lerp_color((80, 80, 255), (255, 255, 255), pulse))
                cv2.circle(roi, (x1 + 13, (y1 + y2) // 2), 4, mcol, -1,
                           cv2.LINE_AA)
            if hovered and dwell > 0.0:
                bw_ = int((rw - 8) * min(1.0, dwell))
                cv2.rectangle(roi, (x1 + 4, y2 - 4),
                              (x1 + 4 + max(2, bw_), y2 - 2),
                              lerp_color(CLR_ACCENT, CLR_PURPLE, dwell), -1)
        note, until, ncol = self.note
        if note and time.time() < until:
            cv2.putText(roi, note[:48], (ox + 186, oy + 23), FONT, 0.4,
                        ncol, 1, cv2.LINE_AA)


class CalculatorApp(AppView):
    """A WORKING calculator - hover (or pinch) its keys to press them."""

    BODY_BG = (36, 32, 28)
    KEYS = [["C", "+/-", "%", "/"],
            ["7", "8", "9", "*"],
            ["4", "5", "6", "-"],
            ["1", "2", "3", "+"],
            ["0", ".", "<", "="]]

    def __init__(self, *a):
        super().__init__(*a)
        self.acc = None
        self.op = None
        self.entry = ""
        self.err = False
        m, gap = 12, 8
        disp_h = 46
        rows = len(self.KEYS)
        kw = (self.bw - 2 * m - 3 * gap) // 4
        kh = max(24, (self.bh - disp_h - 2 * m - (rows - 1) * gap - 8) // rows)
        self._disp = (m, m, self.bw - m, m + disp_h)
        self._keys = {}
        for r, row in enumerate(self.KEYS):
            for c, k in enumerate(row):
                kx = m + c * (kw + gap)
                ky = m + disp_h + 8 + r * (kh + gap)
                self._keys[k] = (kx, ky, kw, kh)

    # ---- logic (no eval - tiny immediate-execution calculator)

    @staticmethod
    def _apply(a, op, b):
        try:
            return {"+": a + b, "-": a - b, "*": a * b,
                    "/": a / b if b != 0 else None}[op]
        except ZeroDivisionError:
            return None

    @staticmethod
    def _fmt(v):
        if v is None:
            return "Err"
        if abs(v - round(v)) < 1e-9 and abs(v) < 1e15:
            return str(int(round(v)))
        return f"{v:.6g}"

    @property
    def display(self):
        if self.err:
            return "Err"
        if self.entry:
            return self.entry
        return self._fmt(self.acc) if self.acc is not None else "0"

    def press(self, key):
        key = key.split(":", 1)[1]
        self.last_press = ("calc:" + key, time.time())
        if key == "C":
            self.acc, self.op, self.entry, self.err = None, None, "", False
        elif self.err:
            return
        elif key.isdigit():
            if len(self.entry) < 12:
                self.entry += key
        elif key == ".":
            if "." not in self.entry and len(self.entry) < 12:
                self.entry = (self.entry or "0") + "."
        elif key == "<":
            self.entry = self.entry[:-1]
            if self.entry in ("-", "-0"):
                self.entry = ""
        elif key == "+/-":
            if self.entry:
                self.entry = (self.entry[1:] if self.entry.startswith("-")
                              else "-" + self.entry)
            elif self.acc is not None:
                self.acc = -self.acc
        elif key == "%":
            if self.entry:
                self.entry = self._fmt(float(self.entry) / 100.0)
        elif key in "+-*/":
            if self.entry:
                b = float(self.entry)
                self.acc = (b if self.acc is None or self.op is None
                            else self._apply(self.acc, self.op, b))
                self.err = self.acc is None
                self.entry = ""
            self.op = key
        elif key == "=" and self.op is not None and self.entry:
            self.acc = self._apply(self.acc, self.op, float(self.entry))
            self.err = self.acc is None
            self.op, self.entry = None, ""

    def target_at(self, pt):
        if self.fall is not None:
            return None
        px, py = self.to_body(pt)
        for k, (kx, ky, kw, kh) in self._keys.items():
            if kx <= px <= kx + kw and ky <= py <= ky + kh:
                return "calc:" + k
        return None

    def draw_body(self, roi, ox, oy):
        rounded_rect(roi, (ox, oy), (ox + self.bw, oy + self.bh),
                     self.BODY_BG, radius=10, thickness=-1)
        dx1, dy1, dx2, dy2 = self._disp
        rounded_rect(roi, (ox + dx1, oy + dy1), (ox + dx2, oy + dy2),
                     (22, 30, 22), radius=8, thickness=-1)
        txt = self.display
        scale = fit_text_scale(txt, dx2 - dx1 - 24, base=0.9, thickness=2)
        (tw, _), _ = cv2.getTextSize(txt, FONT, scale, 2)
        cv2.putText(roi, txt, (ox + dx2 - 14 - tw, oy + dy1 + 32), FONT, scale,
                    (120, 235, 140), 2, cv2.LINE_AA)
        if self.op:
            cv2.putText(roi, self.op, (ox + dx1 + 10, oy + dy1 + 30), FONT,
                        0.6, (90, 160, 100), 1, cv2.LINE_AA)
        for k, (kx, ky, kw, kh) in self._keys.items():
            hovered, dwell, pressed = self._key_state("calc:" + k)
            if k == "=":
                col = CLR_PURPLE
            elif k == "C":
                col = CLR_DANGER
            elif k in ("+", "-", "*", "/", "+/-", "%", "<"):
                col = (120, 86, 46)
            else:
                col = (72, 64, 56)
            if pressed:
                col = lerp_color(col, (255, 255, 255), 0.45)
            elif hovered:
                col = lerp_color(col, (255, 255, 255), 0.18)
            x1, y1 = ox + kx, oy + ky
            x2, y2 = x1 + kw, y1 + kh
            rounded_rect(roi, (x1, y1), (x2, y2), col, radius=8, thickness=-1)
            if hovered:
                rounded_rect(roi, (x1, y1), (x2, y2), CLR_TEXT,
                             radius=8, thickness=2)
                if dwell > 0.0:
                    bw_ = int((kw - 10) * min(1.0, dwell))
                    cv2.rectangle(roi, (x1 + 5, y2 - 7),
                                  (x1 + 5 + max(2, bw_), y2 - 4),
                                  lerp_color(CLR_ACCENT, CLR_PURPLE, dwell), -1)
            put_center(roi, k, ((x1 + x2) // 2, (y1 + y2) // 2),
                       0.48 if len(k) > 1 else 0.62, CLR_TEXT,
                       1 if len(k) > 1 else 2)


class PaintApp(AppView):
    """Paint: PINCH and move to draw; OPEN PALM (5 fingers) erases;
    hover the palette to change color."""

    BODY_BG = (40, 36, 32)
    PALETTE = [(60, 60, 230), (60, 140, 245), (60, 200, 255),
               (90, 190, 90), (230, 160, 60), (40, 40, 40)]
    ERASE_R = 26                 # eraser radius (canvas px)

    def __init__(self, *a):
        super().__init__(*a)
        self.color_idx = 0
        self.strokes = []            # [(color_idx, [pts...]), ...]
        self.cur = None
        self.erase_pos = None        # (x, y, t) last eraser touch
        self.canvas = (8, 8, self.bw - 56, self.bh - 8)    # body coords

    def _swatch_rects(self):
        sx = self.bw - 44
        rects = {f"paint:c{i}": (sx, 10 + i * 38, 32, 30)
                 for i in range(len(self.PALETTE))}
        rects["paint:clear"] = (sx, 10 + len(self.PALETTE) * 38 + 6, 32, 26)
        return rects

    def target_at(self, pt):
        if self.fall is not None:
            return None
        px, py = self.to_body(pt)
        for key, (rx, ry, rw, rh) in self._swatch_rects().items():
            if rx <= px <= rx + rw and ry <= py <= ry + rh:
                return key
        return None

    def press(self, key):
        self.last_press = (key, time.time())
        if key == "paint:clear":
            self.strokes, self.cur = [], None
        elif key.startswith("paint:c"):
            self.color_idx = int(key[7:])

    def _erase(self, px, py):
        """Remove stroke points under the eraser, splitting strokes."""
        r2 = self.ERASE_R * self.ERASE_R
        out = []
        for color_idx, pts in self.strokes:
            seg = []
            for p in pts:
                if (p[0] - px) ** 2 + (p[1] - py) ** 2 > r2:
                    seg.append(p)
                else:
                    if len(seg) > 1:
                        out.append((color_idx, seg))
                    seg = []
            if len(seg) > 1:
                out.append((color_idx, seg))
        self.strokes = out

    def interact(self, cursor, down, erase=False):
        cx1, cy1, cx2, cy2 = self.canvas
        if erase and cursor is not None:
            if self.cur is not None and len(self.cur[1]) > 1:
                self.strokes.append(self.cur)      # close any open stroke
            self.cur = None
            px, py = self.to_body(cursor)
            if cx1 <= px <= cx2 and cy1 <= py <= cy2:
                self._erase(px, py)
                self.erase_pos = (int(px), int(py), time.time())
            return
        if cursor is not None and down:
            px, py = self.to_body(cursor)
            if cx1 <= px <= cx2 and cy1 <= py <= cy2:
                if self.cur is None:
                    self.cur = (self.color_idx, [])
                self.cur[1].append((int(px), int(py)))
                return
        if self.cur is not None and len(self.cur[1]) > 1:
            self.strokes.append(self.cur)
        self.cur = None

    def draw_body(self, roi, ox, oy):
        rounded_rect(roi, (ox, oy), (ox + self.bw, oy + self.bh),
                     self.BODY_BG, radius=10, thickness=-1)
        cx1, cy1, cx2, cy2 = self.canvas
        rounded_rect(roi, (ox + cx1, oy + cy1), (ox + cx2, oy + cy2),
                     (250, 250, 250), radius=8, thickness=-1)
        if not self.strokes and self.cur is None:
            put_center(roi, "PINCH + move = draw",
                       (ox + (cx1 + cx2) // 2, oy + (cy1 + cy2) // 2 - 12),
                       0.5, (170, 170, 170), 1)
            put_center(roi, "OPEN PALM (5 fingers) = eraser",
                       (ox + (cx1 + cx2) // 2, oy + (cy1 + cy2) // 2 + 14),
                       0.46, (150, 150, 150), 1)
        for color_idx, pts in self.strokes + ([self.cur] if self.cur else []):
            col = self.PALETTE[color_idx]
            for p, q in zip(pts, pts[1:]):
                cv2.line(roi, (ox + p[0], oy + p[1]), (ox + q[0], oy + q[1]),
                         col, 4, cv2.LINE_AA)
        if (self.erase_pos is not None
                and time.time() - self.erase_pos[2] < 0.3):    # eraser ring
            ex, ey = self.erase_pos[0], self.erase_pos[1]
            cv2.circle(roi, (ox + ex, oy + ey), self.ERASE_R,
                       (255, 255, 255), 2, cv2.LINE_AA)
            cv2.circle(roi, (ox + ex, oy + ey), self.ERASE_R + 3,
                       (150, 150, 150), 1, cv2.LINE_AA)
        for key, (rx, ry, rw, rh) in self._swatch_rects().items():
            hovered, dwell, pressed = self._key_state(key)
            x1, y1, x2, y2 = ox + rx, oy + ry, ox + rx + rw, oy + ry + rh
            if key == "paint:clear":
                rounded_rect(roi, (x1, y1), (x2, y2), CLR_DANGER,
                             radius=6, thickness=-1)
                put_center(roi, "CLR", ((x1 + x2) // 2, (y1 + y2) // 2),
                           0.38, CLR_TEXT, 1)
            else:
                i = int(key[7:])
                rounded_rect(roi, (x1, y1), (x2, y2), self.PALETTE[i],
                             radius=6, thickness=-1)
                if i == self.color_idx:
                    rounded_rect(roi, (x1 - 2, y1 - 2), (x2 + 2, y2 + 2),
                                 CLR_TEXT, radius=8, thickness=2)
            if hovered:
                rounded_rect(roi, (x1, y1), (x2, y2), CLR_ACCENT,
                             radius=6, thickness=2)
                if dwell > 0.0:
                    bw_ = int((rw - 6) * min(1.0, dwell))
                    cv2.rectangle(roi, (x1 + 3, y2 - 5),
                                  (x1 + 3 + max(2, bw_), y2 - 2),
                                  lerp_color(CLR_ACCENT, CLR_PURPLE, dwell), -1)


APP_CLASSES = {
    "youtube": YouTubeApp,
    "google": GoogleApp,
    "notepad": NotepadApp,
    "calculator": CalculatorApp,
    "paint": PaintApp,
    "clock": ClockApp,
}


class WebApp(AppView):
    """The REAL website, live inside the virtual screen.

    A slim browser toolbar sits on top (LIVE dot, URL, 'Open' chip that
    launches the OS browser); below it the page streams from a headless
    browser. Hovering any spot ~1 s clicks THAT spot on the real page;
    the scroll gesture scrolls the real page.
    """

    URLS = {
        "youtube": "https://m.youtube.com",
        "google": "https://www.google.com",
        "gmail": "https://mail.google.com",
        "maps": "https://www.google.com/maps",
        "weather": "https://www.google.com/search?q=weather",
        "news": "https://news.google.com",
    }
    TOP = 26                    # toolbar height inside the body
    CELL = 36                   # dwell-click grid cell (px)

    def __init__(self, *a):
        super().__init__(*a)
        self.url = self.URLS[self.action]
        self.ph = self.bh - self.TOP                 # page view height
        self.view = (webview.WebView(self.url, self.bw, self.ph)
                     if webview.available() else None)
        self.content_h = self.bh                     # scroll goes to the page
        self._chip = (self.bw - 66, 4, 60, 19)       # 'Open' chip in toolbar
        self._back = (4, 4, 26, 19)                  # browser 'back' chip
        # voice search: mic chip left of the Open chip
        self.has_mic = self.action in ("youtube", "google", "maps", "news")
        self._mic = (self.bw - 66 - 40, 4, 34, 19)
        self.voice = None                            # active VoiceListener
        self.voice_note = ("", 0.0, CLR_DIM)         # msg, expires, color

    # ------------------------------------------------ interaction

    def scroll_by(self, dy):
        if self.view is not None:
            self.view.scroll(int(dy * 3.0))

    def close(self):
        if self.view is not None:
            self.view.stop()
        super().close()

    def target_at(self, pt):
        if self.fall is not None:
            return None
        px, py = self.to_body(pt)
        if not (0 <= px < self.bw and 0 <= py < self.bh):
            return None
        bx, by, bw_, bh_ = self._back
        if bx <= px <= bx + bw_ and by <= py <= by + bh_:
            return "web:back"
        if self.has_mic:
            mx, my, mw, mh = self._mic
            if mx <= px <= mx + mw and my <= py <= my + mh:
                return "web:mic"
        cx, cy, cw, ch = self._chip
        if cx <= px <= cx + cw and cy <= py <= cy + ch:
            return "web:open"
        if (self.view is not None and self.view.status == "ready"
                and py >= self.TOP):
            gx = int(px) // self.CELL
            gy = int(py - self.TOP) // self.CELL
            return f"web:{gx},{gy}"
        return None

    def press(self, key):
        self.last_press = (key, time.time())
        if key == "web:open":
            webbrowser.open(self.url)
            return
        if key == "web:back":
            if self.view is not None:
                self.view.back()
            return
        if key == "web:mic":
            self._start_voice()
            return
        if self.view is None:
            return
        cell = key.split(":", 1)[1]
        gx, gy = (int(v) for v in cell.split(","))
        x = gx * self.CELL + self.CELL // 2
        y = gy * self.CELL + self.CELL // 2
        img = self.view.latest()
        if img is not None:
            # display coords -> real page viewport coords
            ih, iw = img.shape[:2]
            x = int(x * iw / max(1, self.bw))
            y = int(y * ih / max(1, self.ph))
        self.view.click(x, y)

    # ------------------------------------------------ voice search

    def _start_voice(self):
        if self.voice is not None:                   # already listening
            return
        if not voice.available():
            self.voice_note = ("voice needs: pip install SpeechRecognition pyaudio",
                               time.time() + 4.0, CLR_DANGER)
            return
        if self.view is None or self.view.status != "ready":
            self.voice_note = ("page not ready yet...",
                               time.time() + 2.5, CLR_DIM)
            return
        self.voice = voice.VoiceListener()

    VOICE_URLS = {
        "youtube": "https://m.youtube.com/results?search_query=",
        "google": "https://www.google.com/search?q=",
        "maps": "https://www.google.com/maps/search/",
        "news": "https://news.google.com/search?q=",
    }

    def _poll_voice(self):
        """Advance the voice flow; on success search (YouTube: auto-play)."""
        if self.voice is None or self.view is None:
            return
        if self.voice.status == "ok":
            q = self.voice.text
            self.view.navigate(self.VOICE_URLS[self.action] + quote_plus(q))
            if self.action == "youtube":
                # click the first video once the results render (~12 s retry)
                self.view.run_js(
                    "var n=0,t=setInterval(function(){"
                    "var a=document.querySelector('a[href*=\"/watch\"]');"
                    "if(a){a.click();clearInterval(t);}"
                    "if(++n>24){clearInterval(t);}},500);")
                self.voice_note = ('Playing: "%s"' % q[:36],
                                   time.time() + 4.5, CLR_OK)
            else:
                self.voice_note = ('Searching: "%s"' % q[:36],
                                   time.time() + 4.5, CLR_OK)
            self.voice = None
        elif self.voice.status == "error":
            self.voice_note = (self.voice.error, time.time() + 3.5, CLR_DANGER)
            self.voice = None

    # ------------------------------------------------ drawing

    def draw_body(self, roi, ox, oy):
        rounded_rect(roi, (ox, oy), (ox + self.bw, oy + self.bh),
                     (18, 16, 14), radius=10, thickness=-1)
        # -- browser toolbar
        cv2.rectangle(roi, (ox, oy), (ox + self.bw, oy + self.TOP),
                      (33, 29, 25), -1)
        bx, by, bw_, bh_ = self._back                    # back chip
        hovered, dwell, _ = self._key_state("web:back")
        rounded_rect(roi, (ox + bx, oy + by), (ox + bx + bw_, oy + by + bh_),
                     CLR_SURFACE_HI if hovered else CLR_SURFACE,
                     radius=9, thickness=-1)
        rounded_rect(roi, (ox + bx, oy + by), (ox + bx + bw_, oy + by + bh_),
                     CLR_ACCENT if hovered else CLR_EDGE, radius=9, thickness=1)
        put_center(roi, "<", (ox + bx + bw_ // 2, oy + by + bh_ // 2),
                   0.42, CLR_TEXT, 1)
        if hovered and dwell > 0.0:
            fill = int((bw_ - 8) * min(1.0, dwell))
            cv2.rectangle(roi, (ox + bx + 4, oy + by + bh_),
                          (ox + bx + 4 + max(2, fill), oy + by + bh_ + 2),
                          lerp_color(CLR_ACCENT, CLR_PURPLE, dwell), -1)
        pulse = 0.5 + 0.5 * math.sin(time.time() * 4.0)
        live = self.view is not None and self.view.status == "ready"
        cv2.circle(roi, (ox + 40, oy + 13), 4,
                   lerp_color((60, 60, 130), (60, 60, 245), pulse)
                   if live else (90, 90, 90), -1, cv2.LINE_AA)
        cv2.putText(roi, "LIVE" if live else "....", (ox + 49, oy + 17),
                    FONT_BOLD, 0.34, (70, 70, 235) if live else CLR_DIM, 1,
                    cv2.LINE_AA)
        url_txt = self.url.replace("https://", "")
        cv2.putText(roi, url_txt, (ox + 90, oy + 17), FONT, 0.38,
                    CLR_DIM, 1, cv2.LINE_AA)
        cx, cy, cw, ch = self._chip
        hovered, dwell, _ = self._key_state("web:open")
        rounded_rect(roi, (ox + cx, oy + cy), (ox + cx + cw, oy + cy + ch),
                     CLR_SURFACE_HI if hovered else CLR_SURFACE,
                     radius=9, thickness=-1)
        rounded_rect(roi, (ox + cx, oy + cy), (ox + cx + cw, oy + cy + ch),
                     CLR_ACCENT if hovered else CLR_EDGE, radius=9, thickness=1)
        put_center(roi, "Open ^", (ox + cx + cw // 2, oy + cy + ch // 2),
                   0.34, CLR_TEXT, 1)
        if hovered and dwell > 0.0:
            bw_ = int((cw - 8) * min(1.0, dwell))
            cv2.rectangle(roi, (ox + cx + 4, oy + cy + ch),
                          (ox + cx + 4 + max(2, bw_), oy + cy + ch + 2),
                          lerp_color(CLR_ACCENT, CLR_PURPLE, dwell), -1)

        # -- live page frame
        img = self.view.latest() if self.view is not None else None
        if img is not None:
            disp = cv2.resize(img, (self.bw, self.ph),
                              interpolation=cv2.INTER_AREA)
            dx0, dy0 = max(0, ox), max(0, oy + self.TOP)
            sx, sy = dx0 - ox, dy0 - (oy + self.TOP)
            h_av = min(roi.shape[0] - dy0, self.ph - sy)
            w_av = min(roi.shape[1] - dx0, self.bw - sx)
            if h_av > 0 and w_av > 0:
                roi[dy0:dy0 + h_av, dx0:dx0 + w_av] = \
                    disp[sy:sy + h_av, sx:sx + w_av]
        elif self.view is None or self.view.status == "error":
            put_center(roi, "Webview unavailable",
                       (ox + self.bw // 2, oy + self.bh // 2 - 22),
                       0.6, CLR_TEXT, 1)
            err = (self.view.error if self.view is not None
                   else "pip install selenium")
            put_center(roi, err[:60], (ox + self.bw // 2, oy + self.bh // 2 + 4),
                       0.4, CLR_DIM, 1)
            put_center(roi, "hover [Open ^] to launch your browser",
                       (ox + self.bw // 2, oy + self.bh // 2 + 28),
                       0.42, CLR_ACCENT, 1)
        else:
            ang = (time.time() * 260.0) % 360.0
            ctr = (ox + self.bw // 2, oy + self.bh // 2 - 10)
            cv2.circle(roi, ctr, 20, (58, 52, 45), 2, cv2.LINE_AA)
            cv2.ellipse(roi, ctr, (20, 20), ang, 0, 100, CLR_ACCENT, 2,
                        cv2.LINE_AA)
            put_center(roi, f"Opening real {self.label}...",
                       (ox + self.bw // 2, oy + self.bh // 2 + 26),
                       0.5, CLR_DIM, 1)

        # -- hovered click-cell highlight + dwell fill
        if (self.hover_key and self.hover_key.startswith("web:")
                and self.hover_key not in ("web:open", "web:mic", "web:back")):
            gx, gy = (int(v) for v in self.hover_key[4:].split(","))
            x1 = ox + gx * self.CELL
            y1 = oy + self.TOP + gy * self.CELL
            x2 = min(ox + self.bw - 1, x1 + self.CELL)
            y2 = min(oy + self.bh - 1, y1 + self.CELL)
            col = lerp_color(CLR_ACCENT, CLR_PURPLE, self.hover_progress)
            rounded_rect(roi, (x1, y1), (x2, y2), col, radius=6, thickness=2)
            if self.hover_progress > 0.0:
                bw_ = int((x2 - x1 - 8) * min(1.0, self.hover_progress))
                cv2.rectangle(roi, (x1 + 4, y2 - 5), (x1 + 4 + max(2, bw_), y2 - 2),
                              col, -1)

        # -- voice search (mic chip + status banner) on top of everything
        if self.has_mic:
            self._poll_voice()
            self._draw_mic(roi, ox, oy)

    def _draw_mic(self, roi, ox, oy):
        """Mic chip in the toolbar + voice status banner under it."""
        mx, my, mw, mh = self._mic
        hovered, dwell, _ = self._key_state("web:mic")
        listening = self.voice is not None and self.voice.status == "listening"
        thinking = self.voice is not None and self.voice.status == "thinking"
        pulse = 0.5 + 0.5 * math.sin(time.time() * 6.0)
        if listening:
            base = lerp_color((40, 40, 150), (55, 55, 235), pulse)
        elif thinking:
            base = (40, 140, 190)
        else:
            base = CLR_SURFACE_HI if hovered else CLR_SURFACE
        x1, y1 = ox + mx, oy + my
        x2, y2 = x1 + mw, y1 + mh
        rounded_rect(roi, (x1, y1), (x2, y2), base, radius=9, thickness=-1)
        rounded_rect(roi, (x1, y1), (x2, y2),
                     CLR_ACCENT if hovered else CLR_EDGE, radius=9, thickness=1)
        # mic glyph: capsule + cradle + stand
        gx, gy = (x1 + x2) // 2, (y1 + y2) // 2 - 2
        cv2.rectangle(roi, (gx - 2, gy - 4), (gx + 2, gy + 2),
                      (255, 255, 255), -1)
        cv2.ellipse(roi, (gx, gy + 1), (5, 4), 0, 0, 180, (255, 255, 255),
                    1, cv2.LINE_AA)
        cv2.line(roi, (gx, gy + 5), (gx, gy + 7), (255, 255, 255), 1,
                 cv2.LINE_AA)
        if hovered and dwell > 0.0:
            bw_ = int((mw - 8) * min(1.0, dwell))
            cv2.rectangle(roi, (x1 + 4, y2), (x1 + 4 + max(2, bw_), y2 + 2),
                          lerp_color(CLR_ACCENT, CLR_PURPLE, dwell), -1)

        note, until, ncol = self.voice_note
        if listening:
            txt, col = ("Listening... say a video name"
                        if self.action == "youtube"
                        else "Listening... say what to search"), (70, 70, 235)
        elif thinking:
            txt, col = "Recognizing...", (40, 150, 200)
        elif time.time() < until and note:
            txt, col = note, ncol
        else:
            return
        (tw, _), _ = cv2.getTextSize(txt, FONT, 0.42, 1)
        bx1 = ox + max(6, (self.bw - tw - 34) // 2)
        by1 = oy + self.TOP + 8
        rounded_rect(roi, (bx1, by1), (bx1 + tw + 34, by1 + 24),
                     (30, 27, 24), radius=12, thickness=-1)
        rounded_rect(roi, (bx1, by1), (bx1 + tw + 34, by1 + 24),
                     col, radius=12, thickness=1)
        cv2.circle(roi, (bx1 + 13, by1 + 12), 4,
                   lerp_color(tuple(c // 2 for c in col), col, pulse), -1,
                   cv2.LINE_AA)
        cv2.putText(roi, txt, (bx1 + 24, by1 + 17), FONT, 0.42,
                    (245, 245, 245), 1, cv2.LINE_AA)


class VirtualScreen:
    """The locked rectangle: small app items on the LEFT + RIGHT panels,
    the opened (playing) item fills the MIDDLE area."""

    def __init__(self, rect, frame_shape):
        fh, fw = frame_shape[:2]
        x1, y1, x2, y2 = (int(v) for v in rect)
        x1 = max(10, x1)
        y1 = max(56, y1)
        x2 = min(fw - 10, x2)
        y2 = min(fh - 44, y2)
        self.rect = (x1, y1, x2, y2)
        self.left_buttons = []
        self.right_buttons = []
        self._make_buttons()
        self.card = None
        self.dying_cards = []
        self.fall = None
        self.y_off = 0
        self.gone = False
        self.last_scroll = 0.0
        self.scroll_dir = 0

    def _make_buttons(self):
        x1, y1, x2, y2 = self.rect
        # slim side panels -> the middle (stage) gets most of the space
        self.pw = max(92, min(150, int((x2 - x1) * 0.18)))
        self.left_buttons = [
            Button(label, action, color, delay=0.05 + i * 0.1,
                   start_y=y1 - 140 - 40 * i)
            for i, (label, action, color) in enumerate(config.LEFT_ITEMS)
        ]
        self.right_buttons = [
            Button(label, action, color, delay=0.12 + i * 0.1,
                   start_y=y1 - 140 - 40 * i)
            for i, (label, action, color) in enumerate(config.RIGHT_ITEMS)
        ]

    # -------------------------------------------------- layout / state

    @property
    def middle_area(self):
        x1, y1, x2, y2 = self.rect
        return (x1 + self.pw + 10, y1 + 10, x2 - self.pw - 10, y2 - 10)

    def _layout(self):
        x1, y1, x2, y2 = self.rect
        m = 8
        title_h = 26
        n = max(1, len(self.left_buttons), len(self.right_buttons))
        avail = (y2 - y1) - title_h - m
        bh = int(min(40, max(26, avail / n - m)))
        for i, b in enumerate(self.left_buttons):
            b.set_target(x1 + m, y1 + title_h + i * (bh + m), self.pw - 2 * m, bh)
        for i, b in enumerate(self.right_buttons):
            b.set_target(x2 - self.pw + m, y1 + title_h + i * (bh + m),
                         self.pw - 2 * m, bh)

    def start_fall(self):
        if self.fall is None:
            if self.card is not None and self.card.fall is None:
                self.card.close()            # stops any webview thread too
            self.fall = GravityFall(0.0, config.GRAVITY, kick=-340.0)

    def update(self, dt, frame_h):
        if self.fall is not None:
            self.y_off = int(self.fall.update(dt))
            if self.rect[1] + self.y_off > frame_h + 60:
                self.gone = True
            return
        self._layout()
        for b in self.left_buttons + self.right_buttons:
            b.update(dt)
        if self.card is not None:
            self.card.update(dt, frame_h)
            if self.card.gone:
                self.card = None
        for c in self.dying_cards:
            c.update(dt, frame_h)
        self.dying_cards = [c for c in self.dying_cards if not c.gone]

    # -------------------------------------------------- interaction

    def update_hover(self, cursor, dwell_progress=0.0):
        for b in self.left_buttons + self.right_buttons:
            b.hover = b.contains(cursor)
            b.dwell = dwell_progress if b.hover else 0.0
        if self.card is not None:
            key = self.card.target_at(cursor) if cursor is not None else None
            self.card.set_hover(key, dwell_progress)

    def interact(self, cursor, down, erase=False):
        """Raw cursor + pinch/palm state for apps that use it (Paint)."""
        if self.card is not None and self.card.fall is None:
            self.card.interact(cursor, down, erase)

    def scroll_app(self, dy):
        """Scroll the open app's content. Returns True if handled."""
        if self.card is not None and self.card.fall is None:
            self.card.scroll_by(dy)
            return True
        return False

    def target_at(self, pt):
        """Clickable target id under pt: action key, app target,
        '__close__' or None."""
        if pt is None or self.fall is not None:
            return None
        if self.card is not None and self.card.fall is None:
            bx, by, bs, _ = self.card.close_rect
            if bx <= pt[0] <= bx + bs and by <= pt[1] <= by + bs:
                return "__close__"
            t = self.card.target_at(pt)
            if t:
                return t
        for b in self.left_buttons + self.right_buttons:
            if b.contains(pt):
                return b.action
        return None

    def handle_click(self, pt):
        """Returns an action key, '__close__', '__app__' (in-app press)
        or None."""
        if self.fall is not None:
            return None
        if self.card is not None and self.card.fall is None:
            bx, by, bs, _ = self.card.close_rect
            if bx <= pt[0] <= bx + bs and by <= pt[1] <= by + bs:
                self.card.close()
                return "__close__"
            t = self.card.target_at(pt)
            if t:
                self.card.press(t)
                return "__app__"
        for b in self.left_buttons + self.right_buttons:
            if b.contains(pt):
                b.flash_until = time.time() + 0.25
                return b.action
        return None

    def open_card(self, action, status=None):
        label, color = ITEM_LOOKUP.get(action, (action.title(), CLR_ACCENT))
        if self.card is not None:
            self.card.close()
            self.dying_cards.append(self.card)
        if action in WebApp.URLS and webview.available():
            cls = WebApp                     # the REAL website, live
        else:
            cls = APP_CLASSES.get(action, AppView)
        self.card = cls(action, label, color, self.middle_area)

    def note_scroll(self, dy):
        self.last_scroll = time.time()
        self.scroll_dir = 1 if dy > 0 else -1

    # -------------------------------------------------- drawing

    def draw(self, frame):
        off = self.y_off
        x1, y1, x2, y2 = self.rect
        y1o, y2o = y1 + off, y2 + off

        # white screen background (blend only the screen region)
        fh, fw = frame.shape[:2]
        rx1, ry1 = max(0, x1), max(0, y1o)
        rx2, ry2 = min(fw, x2), min(fh, y2o)
        if rx2 - rx1 > 2 and ry2 - ry1 > 2:
            sub = frame[ry1:ry2, rx1:rx2]
            ov = sub.copy()
            cv2.rectangle(ov, (0, 0), (rx2 - rx1, ry2 - ry1),
                          CLR_SCREEN_BG, -1)
            cv2.rectangle(ov, (0, 0), (x1 + self.pw - rx1, ry2 - ry1),
                          CLR_PANEL, -1)
            cv2.rectangle(ov, (x2 - self.pw - rx1, 0),
                          (rx2 - rx1, ry2 - ry1), CLR_PANEL, -1)
            cv2.addWeighted(ov, 0.93, sub, 0.07, 0, sub)

        # chrome: soft outer glow + hairline border + corner accents
        cv2.rectangle(frame, (x1 - 2, y1o - 2), (x2 + 2, y2o + 2),
                      tuple(c // 3 for c in CLR_PURPLE), 1, cv2.LINE_AA)
        cv2.rectangle(frame, (x1, y1o), (x2, y2o), (205, 198, 192), 1)
        draw_corners(frame, (x1, y1o, x2, y2o), CLR_ACCENT, length=18,
                     thickness=2)
        cv2.line(frame, (x1 + self.pw, y1o + 6), (x1 + self.pw, y2o - 6),
                 CLR_CARD_EDGE, 1, cv2.LINE_AA)
        cv2.line(frame, (x2 - self.pw, y1o + 6), (x2 - self.pw, y2o - 6),
                 CLR_CARD_EDGE, 1, cv2.LINE_AA)
        for title, cx_ in (("APPS", x1 + self.pw // 2),
                           ("TOOLS", x2 - self.pw // 2)):
            put_center(frame, title, (cx_, y1o + 13), 0.36, CLR_ACCENT, 1)
            cv2.line(frame, (cx_ - 18, y1o + 22), (cx_ + 18, y1o + 22),
                     tuple(int(c * 0.75) for c in CLR_ACCENT), 1,
                     cv2.LINE_AA)

        for b in self.left_buttons + self.right_buttons:
            b.draw(frame, off)

        for c in self.dying_cards:
            c.draw(frame, off)

        mx1, my1, mx2, my2 = self.middle_area
        cxm, cym = (mx1 + mx2) // 2, (my1 + my2) // 2 + off
        if self.card is not None:
            self.card.draw(frame, off)
        else:
            # empty stage: dashed drop-zone placeholder in the middle
            pw_, ph_ = min(230, mx2 - mx1 - 24), 110
            pr = (cxm - pw_ // 2, cym - ph_ // 2, cxm + pw_ // 2, cym + ph_ // 2)
            dashed_rect(frame, pr, CLR_CARD_EDGE, dash=10, gap=8, thickness=1,
                        phase=time.time() * 30.0)
            pulse = 0.5 + 0.5 * math.sin(time.time() * 2.4)
            cv2.circle(frame, (cxm, cym - 16), 15,
                       lerp_color(CLR_CARD_EDGE, CLR_ACCENT, pulse), 1,
                       cv2.LINE_AA)
            put_center(frame, "+", (cxm, cym - 16), 0.55,
                       lerp_color(CLR_INK_DIM, CLR_INK, pulse), 1)
            put_center(frame, "Point at an app - hold 1 s (or pinch) to open",
                       (cxm, cym + 14), 0.46,
                       lerp_color(CLR_INK_DIM, CLR_INK, pulse * 0.6), 1)
            put_center(frame, "it opens here", (cxm, cym + 34), 0.4,
                       CLR_INK_DIM, 1)

        # scroll feedback: chevrons on the right edge of the middle area
        if self.fall is None and time.time() - self.last_scroll < 0.35 \
                and self.scroll_dir != 0:
            d = self.scroll_dir
            ax = mx2 - 24
            for i in range(3):
                ay = cym + d * (10 + i * 12)
                cv2.line(frame, (ax - 8, ay), (ax, ay + d * 7),
                         CLR_ACCENT, 2, cv2.LINE_AA)
                cv2.line(frame, (ax, ay + d * 7), (ax + 8, ay),
                         CLR_ACCENT, 2, cv2.LINE_AA)
