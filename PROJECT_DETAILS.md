# Project Details

## Project Name
**Air Gesture Gravity**

(directory/repo slug: `air-gesture-gravity`)

## Description
A webcam-only, hands-in-the-air control system for a virtual desktop. MediaPipe
tracks hand landmarks in real time; a gesture engine turns those landmarks into
a cursor, clicks, scroll, and app launches; a gravity-based physics layer drives
the drop/bounce/fall animations of the UI. No mouse, keyboard, or touch input is
required to operate the apps themselves.

## Type
Desktop Python application — OpenCV window UI, real-time webcam + ML pipeline,
optional embedded live web browsing.

## Tech Stack
| Layer | Library |
|---|---|
| Language | Python 3.10 – 3.12 |
| Computer vision / rendering | OpenCV (`opencv-python`) |
| Hand landmark ML | MediaPipe (`mediapipe`, legacy `solutions.hands` API) |
| Numeric | NumPy (pinned `<2` for MediaPipe compatibility) |
| OS-level scroll fallback | PyAutoGUI |
| Embedded live web pages | Selenium + headless Edge/Chrome |
| Voice input | SpeechRecognition + PyAudio |

## Entry Point
```
python main.py
```
State machine: `SEARCH -> EXPAND -> ACTIVE` (see `main.py`).

## Project Structure
```
main.py               entry point + state machine
src/config.py          all tunable settings (camera, thresholds, apps, gravity)
src/camera.py          threaded low-latency capture with auto-reconnect
src/hand_tracker.py    MediaPipe hand landmark detection (ML)
src/gestures.py        L-sign / pinch / point / scroll / fist recognition
src/physics.py         gravity logic: drops, bounces, falls, particles
src/ui.py              virtual screen, side panels, app card, cursor, HUD
src/webview.py         headless-browser webview (real sites in the middle)
src/actions.py         OS-level actions (scroll, open browser)
src/voice.py           speech-to-text for voice search / dictation
web/                   launcher.html/css/js (browser-side launcher assets)
```

## Apps Available In-UI
**Left panel** — YouTube, Google, Gmail, Maps, Weather, News
(live inside an embedded headless browser via `src/webview.py`, when Selenium
is installed; otherwise a local simulated view).

**Right panel** — Text Editor (with voice typing), Calculator, Paint
(pinch draws / open palm erases), Clock (stopwatch + countdown timer).

## Core Gesture Flow
1. Point with both index fingers → dashed box between fingertips (pull apart to
   resize, hold ~0.9s to set), **or** show an 'L' sign and hold ~0.8s → box
   expands full-screen.
2. Box locks into the virtual screen (side panels drop in with gravity).
3. Point with index finger → cursor; dwell ~1s or pinch → click; opens an app
   card in the middle of the screen.
4. Index + middle finger up, move hand up/down → scroll.
5. Pinch the card's red `[X]` → card falls away; both hands in fists for 1s
   (or `R` key) → whole screen resets; `ESC` → quit.

## Requirements (pinned, verified-working — `requirements.txt`)
```
opencv-python==4.10.0.84
mediapipe==0.10.14        (needs numpy<2)
numpy==1.26.4
pyautogui>=0.9.54,<1
selenium==4.45.0
SpeechRecognition==3.17.0
PyAudio==0.2.14
```
Newer `mediapipe` releases (e.g. 0.10.35) drop the legacy `mp.solutions` API
this project relies on — stick to the pinned version.

## Known Fixes Applied
- **MediaPipe/NumPy version mismatch** — a stray `.venv` had `mediapipe==0.10.35`
  + `numpy==2.4.6`, which removed `mp.solutions` and crashed on startup.
  Reinstalling the pinned `requirements.txt` versions fixed it.
- **Silent embedded-browser audio** — `src/webview.py` launched the headless
  browser with `--mute-audio`, so YouTube/etc. played with no sound. Removed
  the flag and added `--autoplay-policy=no-user-gesture-required` (the app's
  clicks are synthetic/JS-dispatched, so Chrome/Edge won't otherwise grant
  autoplay-with-sound without it).

## Customization Points (`src/config.py`)
- `LEFT_ITEMS` / `RIGHT_ITEMS` — add or change apps (label, action key, BGR color);
  pair with launch logic in `src/actions.py`.
- `CAM_INDEX` — select a different camera.
- `L_HOLD_SECONDS`, `BOX_HOLD_SECONDS`, `PINCH_CLICK_RATIO`, `SCROLL_GAIN`,
  `GRAVITY` — feel/tuning constants.
- `VOICE_LANGUAGE` — speech recognition locale (e.g. `"bn-BD"` for Bangla).
