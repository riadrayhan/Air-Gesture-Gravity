"""Gesture recognition built on hand landmarks.

Gestures:
- two index fingertips (one per hand) -> box corners: pull them apart to
  EXPAND the candidate rectangle, hold steady to set that shape
- one-hand "L" sign   -> the screen expands to FULL SCREEN
- index pointing      -> cursor
- thumb+index pinch   -> click
- index+middle up     -> scroll
- both fists held     -> reset
"""

import time

from . import config

WRIST = 0
THUMB_IP, THUMB_TIP = 3, 4
INDEX_MCP, INDEX_PIP, INDEX_TIP = 5, 6, 8
MIDDLE_PIP, MIDDLE_TIP = 10, 12
RING_PIP, RING_TIP = 14, 16
PINKY_PIP, PINKY_TIP = 18, 20


def finger_extended(hand, tip, pip):
    """Rotation invariant: tip clearly farther from the wrist than the PIP."""
    return hand.dist(tip, WRIST) > hand.dist(pip, WRIST) * 1.08


def thumb_extended(hand):
    return hand.dist(THUMB_TIP, INDEX_MCP) > 0.55 * hand.scale


def fingers_up(hand):
    """[thumb, index, middle, ring, pinky] booleans."""
    return [
        thumb_extended(hand),
        finger_extended(hand, INDEX_TIP, INDEX_PIP),
        finger_extended(hand, MIDDLE_TIP, MIDDLE_PIP),
        finger_extended(hand, RING_TIP, RING_PIP),
        finger_extended(hand, PINKY_TIP, PINKY_PIP),
    ]


def _folded(hand, tip, pip):
    """Forgiving 'not extended': tip not clearly beyond the PIP."""
    return hand.dist(tip, WRIST) < hand.dist(pip, WRIST) * 1.22


def is_l_shape(hand):
    """Thumb + index out, middle + ring folded - works with EITHER hand,
    forgiving on purpose so it still reads from far away."""
    return (thumb_extended(hand)
            and finger_extended(hand, INDEX_TIP, INDEX_PIP)
            and _folded(hand, MIDDLE_TIP, MIDDLE_PIP)
            and _folded(hand, RING_TIP, RING_PIP))


def is_pointing(hand):
    """Index finger extended - one box-corner fingertip (thumb ignored,
    natural pointing often leaves it half-out)."""
    return finger_extended(hand, INDEX_TIP, INDEX_PIP)


def is_fist(hand):
    """A REAL fist only: finger tips curled clearly INSIDE (tip closer to
    the wrist than its PIP joint). A relaxed half-open hand - e.g. right
    after framing the box - must NOT count, or the screen resets itself."""
    strict = ((INDEX_TIP, INDEX_PIP), (MIDDLE_TIP, MIDDLE_PIP),
              (RING_TIP, RING_PIP))
    return (all(hand.dist(t, WRIST) < hand.dist(p, WRIST) * 0.96
                for t, p in strict)
            and hand.dist(PINKY_TIP, WRIST) < hand.dist(PINKY_PIP, WRIST) * 1.08)


def is_open_palm(hand):
    """All five fingers extended - Paint's ERASER pose (also pauses the
    dwell auto-click, so an open hand can rest without clicking)."""
    return all(fingers_up(hand))


def pinch_ratio(hand):
    return hand.dist(THUMB_TIP, INDEX_TIP) / hand.scale


def frame_rect(hands, frame_shape):
    """Rectangle spanned by the LEFT and RIGHT index fingertips.

    Point with both index fingers (one per hand): the two fingertips are
    opposite corners of the box - pull them apart to EXPAND it.

    Returns (rect, status). rect is (x1, y1, x2, y2) when status is "ok" or
    "small" (candidate too small, shown for feedback); otherwise None with
    status "hands" (fewer than two hands) or "shape" (not both pointing).
    """
    if len(hands) < 2:
        return None, "hands"
    a, b = hands[0], hands[1]
    if not (is_pointing(a) and is_pointing(b)):
        return None, "shape"
    pa, pb = a.lm[INDEX_TIP], b.lm[INDEX_TIP]
    x1, y1 = min(pa[0], pb[0]), min(pa[1], pb[1])
    x2, y2 = max(pa[0], pb[0]), max(pa[1], pb[1])
    h, w = frame_shape[:2]
    if (x2 - x1) < w * config.MIN_RECT_W_FRAC or (y2 - y1) < h * config.MIN_RECT_H_FRAC:
        return (x1, y1, x2, y2), "small"
    return (x1, y1, x2, y2), "ok"


class SteadyTimer:
    """How long has the candidate rectangle stayed still? -> progress 0..1."""

    def __init__(self, hold_seconds, tolerance):
        self.hold = hold_seconds
        self.tol = tolerance
        self.ref = None            # smoothed reference rectangle
        self.start = None

    def reset(self):
        self.ref = None
        self.start = None

    def update(self, rect):
        if rect is None:
            self.reset()
            return 0.0
        now = time.time()
        if self.ref is None:
            self.ref = tuple(float(v) for v in rect)
            self.start = now
            return 0.0
        if any(abs(c - r) > self.tol for c, r in zip(rect, self.ref)):
            self.ref = tuple(float(v) for v in rect)
            self.start = now
            return 0.0
        # gently follow the hand while steady
        self.ref = tuple(r + (c - r) * 0.15 for c, r in zip(rect, self.ref))
        return min(1.0, (now - self.start) / self.hold)


class ClickDetector:
    """Pinch (thumb-index) click with hysteresis + cooldown."""

    def __init__(self):
        self.down = False
        self.last_click = 0.0

    def update(self, hand):
        """Returns True exactly once per pinch."""
        if hand is None:
            self.down = False
            return False
        clicked = False
        ratio = pinch_ratio(hand)
        now = time.time()
        if not self.down and ratio < config.PINCH_CLICK_RATIO:
            self.down = True
            if now - self.last_click > config.CLICK_COOLDOWN:
                self.last_click = now
                clicked = True
        elif self.down and ratio > config.PINCH_RELEASE_RATIO:
            self.down = False
        return clicked


class DwellClicker:
    """Hold the cursor on the SAME target ~1 s -> AUTOMATIC click.

    Feed it the hovered target id every frame; it fires exactly once per
    visit - leave the target and come back to click it again.
    """

    def __init__(self, seconds=None):
        self.seconds = seconds if seconds is not None else config.DWELL_SECONDS
        self.key = None
        self.start = 0.0
        self.fired = False

    @property
    def progress(self):
        """0..1 fill for the dwell bars / cursor ring."""
        if self.key is None or self.fired:
            return 0.0
        return min(1.0, (time.time() - self.start) / self.seconds)

    def suppress(self):
        """Block auto-fire on the current target (a pinch handled it)."""
        self.fired = True

    def update(self, key):
        """Returns True exactly once when the hold time is reached."""
        if key != self.key:
            self.key = key
            self.start = time.time()
            self.fired = False
            return False
        if key is None or self.fired:
            return False
        if time.time() - self.start >= self.seconds:
            self.fired = True
            return True
        return False


class ScrollDetector:
    """Index + middle finger up (pinky folded) -> hand movement scrolls."""

    def __init__(self):
        self.prev_y = None
        self.active = False
        self.last_move = 0.0

    @property
    def engaged(self):
        """True only while REALLY scrolling (pose + recent movement).

        A relaxed point often reads as index+middle up; blocking hover on
        pose alone would make dwell-clicks impossible for those users.
        """
        return self.active and (time.time() - self.last_move) < 0.5

    def update(self, hand):
        """Returns vertical scroll delta in px (positive = hand moved down)."""
        if hand is None:
            self.prev_y = None
            self.active = False
            return 0.0
        f = fingers_up(hand)
        # forgiving pose: index + middle up, pinky down (many hands can't
        # fold the ring finger while the middle finger is extended)
        self.active = f[1] and f[2] and not f[4]
        if not self.active:
            self.prev_y = None
            return 0.0
        y = (hand.lm[INDEX_TIP][1] + hand.lm[MIDDLE_TIP][1]) / 2.0
        if self.prev_y is None:
            self.prev_y = y
            return 0.0
        dy = y - self.prev_y
        self.prev_y = y
        if abs(dy) < config.SCROLL_DEADZONE:
            return 0.0
        self.last_move = time.time()
        return dy


class HoldTimer:
    """Generic 'hold a pose for N seconds' -> progress 0..1."""

    def __init__(self, seconds):
        self.seconds = seconds
        self.start = None

    def reset(self):
        self.start = None

    def update(self, active):
        if not active:
            self.start = None
            return 0.0
        if self.start is None:
            self.start = time.time()
        return min(1.0, (time.time() - self.start) / self.seconds)
