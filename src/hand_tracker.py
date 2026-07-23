"""MediaPipe hand tracking wrapper (the ML part)."""

import math

import cv2
import mediapipe as mp

from . import config


class Hand:
    """One detected hand: 21 pixel landmarks + handedness + palm scale."""

    __slots__ = ("lm", "label", "scale")

    def __init__(self, lm, label):
        self.lm = lm                                    # [(x, y), ...] pixels
        self.label = label                              # "Left" | "Right"
        self.scale = max(1.0, math.dist(lm[0], lm[9]))  # wrist -> middle MCP

    def dist(self, a, b):
        return math.dist(self.lm[a], self.lm[b])


class HandTracker:
    def __init__(self):
        self._hands = mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=config.MAX_HANDS,
            min_detection_confidence=config.DETECTION_CONFIDENCE,
            min_tracking_confidence=config.TRACKING_CONFIDENCE,
        )
        self._drawer = mp.solutions.drawing_utils
        styles = mp.solutions.drawing_styles      # cached once - these
        self._lm_style = styles.get_default_hand_landmarks_style()
        self._conn_style = styles.get_default_hand_connections_style()
        self._last_results = None

    def process(self, frame_bgr):
        """Detect hands in a (already mirrored) BGR frame -> list[Hand].

        Inference runs on a downscaled copy (PROCESS_WIDTH): MediaPipe
        resizes internally anyway, so this saves CPU with no accuracy
        loss. Landmarks are normalized, so pixel coords always map back
        to the FULL-resolution frame.
        """
        h, w = frame_bgr.shape[:2]
        pw = config.PROCESS_WIDTH
        if pw and w > pw:
            small = cv2.resize(frame_bgr, (pw, int(h * pw / w)),
                               interpolation=cv2.INTER_LINEAR)
        else:
            small = frame_bgr
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        results = self._hands.process(rgb)
        self._last_results = results
        hands = []
        if results.multi_hand_landmarks:
            for lms, handed in zip(results.multi_hand_landmarks,
                                   results.multi_handedness):
                pts = [(int(p.x * w), int(p.y * h)) for p in lms.landmark]
                label = handed.classification[0].label
                hands.append(Hand(pts, label))
        return hands

    def draw(self, frame):
        results = self._last_results
        if results and results.multi_hand_landmarks:
            for lms in results.multi_hand_landmarks:
                self._drawer.draw_landmarks(
                    frame, lms, mp.solutions.hands.HAND_CONNECTIONS,
                    self._lm_style, self._conn_style,
                )

    def close(self):
        self._hands.close()
