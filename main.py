"""Air Gesture Gravity - control a virtual screen with your hands.

Gestures
--------
1. Point with BOTH index fingers (one per hand) -> box appears between the
   fingertips; pull them apart to EXPAND it, hold steady ~0.9 s to SET it
2. Show an 'L' sign (thumb + index), hold ~0.8 s
   -> the screen EXPANDS TO FULL SCREEN
3. Point with your index finger         -> cursor
4. PINCH (thumb + index tips together)  -> click: the app OPENS INSIDE the screen
5. Index + middle finger, move up/down  -> scroll the open app (or the OS page)
6. Both hands in fists (hold 1 s)       -> reset the virtual screen
7. ESC on keyboard                      -> quit   ([R] also resets)

Run:  python main.py
"""

import logging
import time

import cv2

from src import actions, config, gestures, ui
from src.camera import Camera
from src.hand_tracker import HandTracker
from src.physics import HollowPurple, ParticleSystem
from src.ui import VirtualScreen

WINDOW = "Air Gesture Gravity"
log = logging.getLogger("air-gesture")


def smooth_cursor(prev, raw):
    if raw is None:
        return None
    if prev is None:
        return (int(raw[0]), int(raw[1]))
    a = config.SMOOTHING
    return (int(prev[0] + (raw[0] - prev[0]) * a),
            int(prev[1] + (raw[1] - prev[1]) * a))


def pointer_raw(hand):
    """Cursor anchor: index tip, or the thumb-index midpoint while pinching
    (the index tip dives toward the thumb during a pinch, so the midpoint
    keeps the cursor steady on the click target)."""
    if hand is None:
        return None
    if gestures.pinch_ratio(hand) < config.PINCH_HOLD_RATIO:
        t = hand.lm[gestures.THUMB_TIP]
        i = hand.lm[gestures.INDEX_TIP]
        return ((t[0] + i[0]) / 2.0, (t[1] + i[1]) / 2.0)
    return hand.lm[gestures.INDEX_TIP]


def pick_pointer(hands, sticky_label, clicker):
    """Choose the pointing hand; sticky so the cursor doesn't hop between hands.

    A hand mid-pinch keeps the pointer even if the index finger curls -
    otherwise clicks get lost right before they register.
    """
    if sticky_label:
        for hand in hands:
            if hand.label == sticky_label:
                if (gestures.fingers_up(hand)[1] or clicker.down
                        or gestures.pinch_ratio(hand) < config.PINCH_HOLD_RATIO):
                    return hand, sticky_label
                break
    for hand in hands:
        if gestures.fingers_up(hand)[1]:
            return hand, hand.label
    return None, None


def main():
    logging.basicConfig(level=logging.INFO, datefmt="%H:%M:%S",
                        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    cv2.setUseOptimized(True)

    cam = Camera().start()
    if not cam.wait_open(8.0):
        log.error("could not open camera %d "
                  "(try another CAM_INDEX in src/config.py)", config.CAM_INDEX)
        cam.stop()
        return 1

    tracker = HandTracker()
    l_hold = gestures.HoldTimer(config.L_HOLD_SECONDS)
    steady = gestures.SteadyTimer(config.BOX_HOLD_SECONDS,
                                  config.BOX_STABILITY_TOL)
    clicker = gestures.ClickDetector()
    dweller = gestures.DwellClicker()
    scroller = gestures.ScrollDetector()
    fist_hold = gestures.HoldTimer(config.FIST_RESET_SECONDS)
    particles = ParticleSystem()

    screen = None            # VirtualScreen once the rectangle is locked
    hollow = None            # HollowPurple merge VFX while locking in
    pending_rect = None      # rectangle waiting for the VFX to finish
    expand = None            # (t0, from_rect, to_rect) expand animation
    cursor = None
    pointer_label = None
    active_since = 0.0       # when the screen locked (fist-reset grace)
    fps = 0.0
    prev_t = time.time()

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, config.FRAME_WIDTH, config.FRAME_HEIGHT)

    try:
        while True:
            ok, frame = cam.read(timeout=1.0)
            if not ok or frame is None:
                # camera reconnects in the background - keep the window alive
                log.warning("waiting for camera frame...")
                if cv2.waitKey(1) & 0xFF == 27:
                    break
                continue
            if config.FLIP_FRAME:
                frame = cv2.flip(frame, 1)

            now = time.time()
            dt = min(0.05, max(1e-4, now - prev_t))
            fps = fps * 0.9 + (1.0 / (now - prev_t + 1e-9)) * 0.1
            prev_t = now

            hands = tracker.process(frame)
            tracker.draw(frame)

            state_text, sub_text = "", ""
            pinch_val = None

            if screen is None and hollow is not None:
                # ---------------- HOLLOW PURPLE: merge VFX, then lock the screen
                cursor = None
                hollow.update(dt)
                hollow.draw(frame)
                state_text = "HOLLOW PURPLE!"
                sub_text = "Blue + Red = Purple"
                if hollow.done:
                    screen = VirtualScreen(pending_rect, frame.shape)
                    hollow = None
                    pending_rect = None
                    pointer_label = None
                    active_since = now
                    fist_hold.reset()
            elif screen is None and expand is not None:
                # ---------------- EXPAND: box grows to FULL SCREEN
                cursor = None
                t0, frm, to = expand
                k = min(1.0, (now - t0) / config.EXPAND_SECONDS)
                e = 1.0 - (1.0 - k) ** 3                 # ease-out cubic
                rect = tuple(f + (t - f) * e for f, t in zip(frm, to))
                ui.dashed_rect(frame, rect, ui.CLR_ACCENT, phase=now * 140.0)
                ui.draw_corners(frame, rect, ui.CLR_ACCENT)
                state_text = "EXPANDING TO FULL SCREEN"
                if k >= 1.0:
                    cy = int((to[1] + to[3]) // 2)
                    hollow = HollowPurple((int(to[0]), cy), (int(to[2]), cy),
                                          particles)
                    pending_rect = to
                    expand = None
            elif screen is None:
                # ---------------- SEARCH: two fingertips span the box;
                #                   a SINGLE hand 'L' sign = FULL SCREEN
                cursor = None
                l_hand = (hands[0] if len(hands) == 1
                          and gestures.is_l_shape(hands[0]) else None)
                progress = l_hold.update(l_hand is not None)
                if l_hand is not None:
                    # -------- EXTRA: L sign -> expand to FULL SCREEN
                    steady.reset()
                    ui.draw_hand_badge(frame, l_hand.lm[gestures.WRIST], True)
                    tip = l_hand.lm[gestures.INDEX_TIP]
                    ui.draw_progress(frame,
                                     (int(tip[0]), max(70, int(tip[1]) - 64)),
                                     progress, radius=28, label="FULL SCREEN")
                    state_text = "HOLD THE 'L' SIGN..."
                    sub_text = "Keep it up - the screen expands to FULL SCREEN"
                    if progress >= 1.0:
                        fh_, fw_ = frame.shape[:2]
                        frm = (float(tip[0] - 34), float(tip[1] - 34),
                               float(tip[0] + 34), float(tip[1] + 34))
                        to = (10.0, 56.0, float(fw_ - 10), float(fh_ - 44))
                        expand = (now, frm, to)
                        l_hold.reset()
                else:
                    # -------- two-hand fingertip box (your own shape)
                    rect, rect_status = gestures.frame_rect(hands, frame.shape)
                    tips = [h.lm[gestures.INDEX_TIP] for h in hands[:2]
                            if gestures.is_pointing(h)]
                    box_progress = steady.update(
                        rect if rect_status == "ok" else None)
                    if rect_status == "ok" and steady.ref is not None:
                        shown = steady.ref
                        ui.dashed_rect(frame, shown, ui.CLR_ACCENT,
                                       phase=now * 90.0)
                        ui.draw_corners(frame, shown, ui.CLR_ACCENT)
                        ui.draw_corner_handles(frame, tips)
                        center = (int((shown[0] + shown[2]) // 2),
                                  int((shown[1] + shown[3]) // 2))
                        ui.draw_progress(frame, center, box_progress,
                                         label="SETTING SCREEN")
                        state_text = "HOLD STEADY TO SET YOUR BOX"
                        sub_text = "The screen takes exactly this shape"
                        if box_progress >= 1.0:
                            cy = int((shown[1] + shown[3]) // 2)
                            hollow = HollowPurple((int(shown[0]), cy),
                                                  (int(shown[2]), cy),
                                                  particles)
                            pending_rect = shown
                            steady.reset()
                    elif rect_status == "small":
                        ui.dashed_rect(frame, rect, ui.CLR_DIM, phase=now * 90.0)
                        ui.draw_corner_handles(frame, tips)
                        state_text = "PULL YOUR FINGERTIPS APART TO EXPAND"
                        sub_text = ("Left + right index fingers are the box"
                                    " corners - stretch it diagonally")
                    elif rect_status == "shape":
                        ui.draw_corner_handles(frame, tips)
                        if any(gestures.is_l_shape(h) for h in hands[:2]):
                            state_text = "FULL SCREEN? SHOW ONLY THE 'L' HAND"
                            sub_text = ("Hide the other hand for full screen -"
                                        " or point BOTH index fingers for a box")
                        else:
                            state_text = "POINT WITH BOTH INDEX FINGERS"
                            sub_text = ("Each fingertip is a box corner - or"
                                        " ONE hand's 'L' sign = FULL SCREEN")
                    else:
                        state_text = "SHOW BOTH HANDS TO THE CAMERA"
                        sub_text = ("Point with both index fingers to make a"
                                    " box - or ONE hand's 'L' = FULL SCREEN")
            else:
                # ---------------- ACTIVE: point / pinch / scroll / reset
                if screen.fall is None:
                    pointer_hand, pointer_label = pick_pointer(hands, pointer_label,
                                                               clicker)
                    raw = pointer_raw(pointer_hand)
                    cursor = smooth_cursor(cursor, raw)
                    if pointer_hand is not None:
                        pinch_val = gestures.pinch_ratio(pointer_hand)

                    dy = scroller.update(pointer_hand)
                    if dy:
                        # app open -> scroll ITS content; otherwise the OS
                        if not screen.scroll_app(dy):
                            actions.system_scroll(dy)
                        screen.note_scroll(dy)

                    clicked = clicker.update(
                        pointer_hand if not scroller.active else None)
                    # a REAL scroll (pose + movement) blocks hover highlights
                    hover_pt = None if scroller.engaged else cursor
                    # OPEN PALM (5 fingers) = Paint eraser; it also pauses
                    # the auto-click so an open hand can rest safely
                    palm = (pointer_hand is not None
                            and gestures.is_open_palm(pointer_hand))
                    # hold the cursor ~1 s on any target -> AUTOMATIC click
                    # (paused while pinching, e.g. Paint drawing)
                    auto = dweller.update(
                        None if (clicker.down or palm)
                        else screen.target_at(hover_pt))
                    if clicked:
                        dweller.suppress()      # pinch already clicked this
                    elif auto:
                        clicked = True
                    screen.update_hover(hover_pt, dweller.progress)
                    screen.interact(hover_pt, clicker.down, palm)
                    if clicked and cursor is not None:
                        particles.burst(cursor[0], cursor[1], count=20)
                        result = screen.handle_click(cursor)
                        if result and not result.startswith("__"):
                            # open the app INSIDE the virtual screen
                            screen.open_card(result)

                    both_fists = (now - active_since > config.FIST_GRACE_SECONDS
                                  and len(hands) >= 2
                                  and all(gestures.is_fist(h) for h in hands[:2]))
                    rp = fist_hold.update(both_fists)
                    if 0.0 < rp < 1.0:
                        ui.draw_progress(frame, (frame.shape[1] // 2, 96), rp,
                                         radius=30, label="RESET")
                    elif rp >= 1.0:
                        screen.start_fall()
                        fist_hold.reset()
                    state_text = "HOLD THE CURSOR 1s ON AN OPTION TO CLICK"
                else:
                    cursor = None
                    state_text = "RESETTING..."

                screen.update(dt, frame.shape[0])
                screen.draw(frame)
                if screen.gone:
                    screen = None
                    steady.reset()
                    l_hold.reset()

            particles.update(dt)
            particles.draw(frame)

            if cursor is not None:
                ui.draw_cursor(frame, cursor, clicker.down, pinch_val,
                               dwell=dweller.progress)

            ui.draw_hud(frame, state_text, fps, sub_text)

            cv2.imshow(WINDOW, frame)
            key = cv2.waitKey(1) & 0xFF
            if key == 27:                                    # ESC -> quit
                break
            if key in (ord("r"), ord("R")) and screen is not None:
                screen.start_fall()                          # R -> reset
            try:
                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
            except cv2.error:
                break
    finally:
        cam.stop()
        tracker.close()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
