# Air Gesture Gravity

Control a virtual screen in the air with your hands — webcam + Python + MediaPipe ML,
with gravity-physics UI animations.

## How it works

| Step | Gesture | Result |
|------|---------|--------|
| 1a | **Point with BOTH index fingers** (one per hand, thumbs tucked) | A dashed box appears between the two fingertips — **pull them apart to expand**, hold steady ~0.9 s to set that shape |
| 1b | **Show an 'L' sign** (thumb + index out) and hold ~0.8 s | The box **expands to FULL SCREEN** with a smooth animation |
| 2 | **Hollow Purple locks it** | It becomes your *virtual screen* (white theme): **small app items on the left + right panels** drop in with gravity |
| 4 | **Point with index finger** | A cursor follows your fingertip |
| 5 | **Hold the cursor on anything ~1 s** (or PINCH thumb + index) | Click — the app **opens in the MIDDLE of the screen**: real YouTube, Google, Gmail, Maps, Weather & News (live webview with a **< back** button), Notepad with **voice typing**, a **full Calculator** (decimal, %, backspace), **Paint** (pinch draws, **open palm erases**) and a **Clock** with stopwatch & **countdown timer** |
| 6 | **Click the mic on YouTube / Google / Maps / News, or SPEAK in the Text Editor, then talk** | Voice — YouTube **auto-plays** the first match, the others search what you said, the editor **writes your words onto the page** |
| 7 | **Index + middle finger up, move hand up/down** | Scroll the open app's content (or the real focused window when nothing is open) |
| 8 | **Pinch the red [X]** on the card | Card falls away with gravity |
| 9 | **Both hands in fists, hold 1 s** (or press `R`) | Whole screen falls away — make a new box |
| 10 | **`ESC`** on the keyboard | Quit |

Voice (YouTube search + Text Editor typing) needs `SpeechRecognition` +
`pyaudio` (in [requirements.txt](requirements.txt)) and internet; set
`VOICE_LANGUAGE` in [src/config.py](src/config.py) (e.g. `"bn-BD"` for Bangla).

## Install

Use **Python 3.10 – 3.12** (MediaPipe requirement).

```powershell
cd air-gesture-gravity
pip install -r requirements.txt
```

## Run

```powershell
python main.py
```

Stand in front of the webcam with good lighting. Detection is tuned to work
from a distance — if your hand is far away, keep the 'L' clear and steady.

## Project structure

```
main.py               entry point + state machine (SEARCH -> EXPAND -> ACTIVE)
src/config.py         all tunable settings (camera, thresholds, apps, gravity)
src/camera.py         threaded low-latency capture with auto-reconnect
src/hand_tracker.py   MediaPipe hand landmark detection (ML)
src/gestures.py       L-sign / pinch / point / scroll / fist recognition
src/physics.py        gravity logic: drops, bounces, falls, particles
src/ui.py             virtual screen, side panels, app card, cursor, HUD
src/webview.py        headless-browser webview (real sites in the middle)
src/actions.py        OS-level actions (scroll, open browser)
```

## Customize

Edit [src/config.py](src/config.py):

- `LEFT_ITEMS` / `RIGHT_ITEMS` — add or change apps (label, action key, BGR color).
  Add matching launch logic in [src/actions.py](src/actions.py).
- `CAM_INDEX` — change if you have multiple cameras.
- `L_HOLD_SECONDS`, `BOX_HOLD_SECONDS`, `PINCH_CLICK_RATIO`, `SCROLL_GAIN`, `GRAVITY` — feel tuning.

## Troubleshooting

- **Camera won't open** → change `CAM_INDEX` to 1 or 2.
- **mediapipe install fails** → your Python is too new/old; install Python 3.12 and
  run `py -3.12 -m pip install -r requirements.txt`, then `py -3.12 main.py`.
- **Box not detected / far away** → point clearly with BOTH index fingers (thumbs
  tucked) and pull the fingertips apart; or show a one-hand 'L' for full screen.
  Detection confidence can be lowered further in `src/config.py` (`DETECTION_CONFIDENCE`).
- **A web app (YouTube/Google/Gmail/Maps/Weather/News) shows a spinner** → `pip install selenium`
  and make sure Edge or Chrome is installed for the live in-screen webview.
- **Clicks too sensitive / not firing** → tune `PINCH_CLICK_RATIO` (lower = harder pinch).
