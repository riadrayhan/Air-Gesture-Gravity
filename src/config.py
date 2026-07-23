"""Central configuration for Air Gesture Gravity."""

# -- Camera ----------------------------------------------------------
CAM_INDEX = 0
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720
CAM_FPS = 30                      # requested camera frame rate
FLIP_FRAME = True                 # mirror (selfie) view

# -- Hand tracking (MediaPipe) ---------------------------------------
MAX_HANDS = 2
DETECTION_CONFIDENCE = 0.5        # lower = detects smaller / farther hands
TRACKING_CONFIDENCE = 0.4
PROCESS_WIDTH = 640               # downscale frames to this width for ML
                                  # (models resize internally - big CPU win,
                                  #  same accuracy; 0 = full resolution)

# -- 'L' sign -> full-screen gesture ---------------------------------
L_HOLD_SECONDS = 0.8              # hold the L sign this long to trigger
EXPAND_SECONDS = 0.55             # box expand-to-fullscreen animation time

# -- Two-hand fingertip box gesture ----------------------------------
BOX_HOLD_SECONDS = 0.9            # hold the box steady this long to set it
BOX_STABILITY_TOL = 48            # px of wobble allowed while holding
MIN_RECT_W_FRAC = 0.18            # box min width (fraction of frame)
MIN_RECT_H_FRAC = 0.16            # box min height (fraction of frame)

# -- Pointer / click -------------------------------------------------
SMOOTHING = 0.35                  # cursor smoothing factor (0..1, higher = snappier)
DWELL_SECONDS = 1.0               # hold the cursor on a target this long
                                  # -> AUTOMATIC click (pinch also works)
PINCH_CLICK_RATIO = 0.35          # pinch(thumb-index)/hand-scale that triggers click
PINCH_RELEASE_RATIO = 0.52        # must open past this to re-arm (hysteresis)
PINCH_HOLD_RATIO = 0.55          # below this the hand still counts as pointing (mid-pinch)
CLICK_COOLDOWN = 0.45             # seconds between clicks

# -- Scrolling (index + middle finger) -------------------------------
SCROLL_GAIN = 3.0                 # hand speed -> OS scroll amount
SCROLL_DEADZONE = 4               # px per frame ignored as jitter

# -- Reset -----------------------------------------------------------
FIST_RESET_SECONDS = 1.0          # hold both fists this long to reset the screen
FIST_GRACE_SECONDS = 1.5          # ignore the fist reset right after the
                                  # screen locks (hands are still relaxing)

# -- Voice search (YouTube mic button) -------------------------------
VOICE_LANGUAGE = "en-US"          # speech language, e.g. "bn-BD" for Bangla
VOICE_TIMEOUT = 6.0               # seconds to wait for speech to start
VOICE_PHRASE_LIMIT = 7.0          # max seconds of one spoken phrase

# -- Gravity physics (UI animation) ----------------------------------
GRAVITY = 3200.0                  # px / s^2
BOUNCE_DAMPING = 0.45             # energy kept on each bounce

# -- Panel apps  (label, action-key, BGR color) ----------------------
LEFT_ITEMS = [
    ("YouTube",  "youtube",  (60, 60, 235)),
    ("Google",   "google",   (96, 168, 48)),
    ("Gmail",    "gmail",    (36, 110, 240)),
    ("Maps",     "maps",     (244, 133, 66)),
    ("Weather",  "weather",  (0, 180, 255)),
    ("News",     "news",     (170, 120, 70)),
]
RIGHT_ITEMS = [
    ("Text Editor", "notepad",    (190, 150, 40)),
    ("Calculator",  "calculator", (160, 86, 190)),
    ("Paint",       "paint",      (80, 190, 230)),
    ("Clock",       "clock",      (50, 145, 245)),
]
