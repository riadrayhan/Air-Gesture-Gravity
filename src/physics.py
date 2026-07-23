"""Gravity based animation primitives - the "gravity logic" of the project."""

import math
import random

import cv2
import numpy as np


class GravityDrop:
    """A value that falls from `start` to `target` under gravity and bounces."""

    def __init__(self, start, target, gravity=3200.0, damping=0.45, delay=0.0):
        self.pos = float(start)
        self.target = float(target)
        self.gravity = float(gravity)
        self.damping = float(damping)
        self.delay = float(delay)
        self.vel = 0.0
        self.settled = False

    def update(self, dt):
        if self.settled:
            return self.pos
        if self.delay > 0.0:
            self.delay -= dt
            return self.pos
        self.vel += self.gravity * dt
        self.pos += self.vel * dt
        if self.pos >= self.target:
            self.pos = self.target
            self.vel = -self.vel * self.damping
            if abs(self.vel) < 40.0:
                self.vel = 0.0
                self.settled = True
        return self.pos

    def retarget(self, target):
        target = float(target)
        if target != self.target:
            self.target = target
            self.settled = False


class GravityFall:
    """A value that gets a small upward kick and then falls forever.

    Used to discard UI elements (cards / whole screen) with gravity.
    """

    def __init__(self, start, gravity=3200.0, kick=-300.0):
        self.pos = float(start)
        self.vel = float(kick)
        self.gravity = float(gravity)

    def update(self, dt):
        self.vel += self.gravity * dt
        self.pos += self.vel * dt
        return self.pos


class Particle:
    __slots__ = ("x", "y", "vx", "vy", "life", "ttl", "color", "size")


class ParticleSystem:
    """Click / lock feedback sparks that fall under gravity and fade out."""

    def __init__(self, gravity=2600.0):
        self.items = []
        self.gravity = float(gravity)

    def burst(self, x, y, color=(90, 210, 255), count=22):
        for _ in range(count):
            ang = random.uniform(0.0, math.tau)
            spd = random.uniform(120.0, 520.0)
            p = Particle()
            p.x, p.y = float(x), float(y)
            p.vx = math.cos(ang) * spd
            p.vy = math.sin(ang) * spd - 150.0
            p.ttl = random.uniform(0.35, 0.8)
            p.life = p.ttl
            p.color = color
            p.size = random.randint(2, 5)
            self.items.append(p)

    def update(self, dt):
        alive = []
        for p in self.items:
            p.life -= dt
            if p.life <= 0.0:
                continue
            p.vy += self.gravity * dt
            p.x += p.vx * dt
            p.y += p.vy * dt
            alive.append(p)
        self.items = alive

    def draw(self, frame):
        h, w = frame.shape[:2]
        for p in self.items:
            if 0 <= p.x < w and 0 <= p.y < h:
                k = p.life / p.ttl
                col = tuple(int(c * k) for c in p.color)
                cv2.circle(frame, (int(p.x), int(p.y)),
                           max(1, int(p.size * k + 0.5)), col, -1, cv2.LINE_AA)


HOLLOW_BLUE = (255, 150, 40)       # BGR - cursed technique: Blue (attracts)
HOLLOW_RED = (60, 70, 255)         # BGR - reversal: Red (repels)
HOLLOW_PURPLE = (255, 70, 190)     # BGR - imaginary mass: Hollow Purple


class HollowPurple:
    """'Hollow Purple' lock-in VFX: blue + red orbs merge into a purple blast.

    Timeline: CHARGE (orbs spiral toward the center, crackling) -> MERGE
    (white-hot purple core swells) -> BLAST (flash, shockwave rings, sparks,
    purple screen wash fading out). All drawing is additive, so it glows.
    """

    CHARGE, MERGE, BLAST = 0.62, 0.30, 0.70    # phase durations (s)

    def __init__(self, left_pt, right_pt, particles=None):
        self.a = (float(left_pt[0]), float(left_pt[1]))
        self.b = (float(right_pt[0]), float(right_pt[1]))
        self.cx = (self.a[0] + self.b[0]) / 2.0
        self.cy = (self.a[1] + self.b[1]) / 2.0
        self.particles = particles
        self.t = 0.0
        self.done = False
        self._blasted = False

    # ---------------------------------------------------------- timeline
    def _charge_k(self):
        return min(1.0, self.t / self.CHARGE) ** 2.0           # ease-in

    def _orb_pos(self, start, k, side):
        x = start[0] + (self.cx - start[0]) * k
        y = start[1] + (self.cy - start[1]) * k
        return x, y + math.sin(k * math.pi) * 46.0 * side      # swirl arc

    def update(self, dt):
        self.t += dt
        if self.t >= self.CHARGE + self.MERGE + self.BLAST:
            self.done = True
        if self.particles is None:
            return
        if self.t < self.CHARGE:                               # energy crackle
            k = self._charge_k()
            for start, col, side in ((self.a, HOLLOW_BLUE, 1),
                                     (self.b, HOLLOW_RED, -1)):
                x, y = self._orb_pos(start, k, side)
                self.particles.burst(x, y, color=col, count=1)
        elif not self._blasted:                                # one big blast
            self._blasted = True
            self.particles.burst(self.cx, self.cy, color=HOLLOW_PURPLE, count=64)
            self.particles.burst(self.cx, self.cy, color=(255, 225, 245), count=26)

    # ---------------------------------------------------------- drawing
    @staticmethod
    def _glow(canvas, x, y, radius, color, core=True):
        x, y, r = int(x), int(y), max(2, int(radius))
        for rr, kk in ((r * 3, 0.10), (r * 2, 0.22),
                       (int(r * 1.4), 0.45), (r, 0.95)):
            col = tuple(int(c * kk) for c in color)
            cv2.circle(canvas, (x, y), max(2, rr), col, -1, cv2.LINE_AA)
        if core:
            cv2.circle(canvas, (x, y), max(2, int(r * 0.45)),
                       (255, 255, 255), -1, cv2.LINE_AA)

    def draw(self, frame):
        glow = np.zeros_like(frame)
        cx, cy = int(self.cx), int(self.cy)
        t, tint = self.t, 0.0

        if t < self.CHARGE:
            k = self._charge_k()
            pulse = 1.0 + 0.12 * math.sin(t * 26.0)
            pa = self._orb_pos(self.a, k, 1)
            pb = self._orb_pos(self.b, k, -1)
            if k > 0.35:                                       # energy bridge
                col = tuple(int(c * 0.25 * k) for c in HOLLOW_PURPLE)
                cv2.line(glow, (int(pa[0]), int(pa[1])),
                         (int(pb[0]), int(pb[1])), col, 2, cv2.LINE_AA)
            for (x, y), col, side in ((pa, HOLLOW_BLUE, 1), (pb, HOLLOW_RED, -1)):
                r = (15.0 + 11.0 * k) * pulse
                self._glow(glow, x, y, r, col)
                for i in range(3):                             # orbiting sparks
                    ang = side * t * 9.0 + i * math.tau / 3.0
                    sx = x + math.cos(ang) * (r + 13.0)
                    sy = y + math.sin(ang) * (r + 13.0)
                    self._glow(glow, sx, sy, 3.5, col, core=False)
        elif t < self.CHARGE + self.MERGE:
            m = (t - self.CHARGE) / self.MERGE
            tint = 0.4 * m
            self._glow(glow, cx, cy, 18.0 + 34.0 * m, HOLLOW_PURPLE)
            cv2.circle(glow, (cx, cy), int(8 + 16 * m),
                       (255, 255, 255), -1, cv2.LINE_AA)
        else:
            b = min(1.0, (t - self.CHARGE - self.MERGE) / self.BLAST)
            tint = 0.45 * (1.0 - b) ** 2
            self._glow(glow, cx, cy, 6.0 + 26.0 * (1.0 - b), HOLLOW_PURPLE)
            if b < 0.18:                                       # detonation flash
                f = 1.0 - b / 0.18
                cv2.circle(glow, (cx, cy), int(24 + 60 * f),
                           (int(255 * f),) * 3, -1, cv2.LINE_AA)

        cv2.add(frame, glow, dst=frame)
        if tint > 0.0:                                         # purple wash
            cv2.add(frame, (int(74 * tint), int(16 * tint), int(52 * tint), 0),
                    dst=frame)
        if t >= self.CHARGE + self.MERGE:                      # shockwave rings
            elapsed = t - self.CHARGE - self.MERGE
            for i in range(3):
                kk = (elapsed - i * 0.09) / (self.BLAST * 0.8)
                if 0.0 < kk < 1.0:
                    fade = 1.0 - kk
                    col = tuple(int(c * fade) for c in HOLLOW_PURPLE)
                    cv2.circle(frame, (cx, cy), int(28 + 250 * kk ** 0.65),
                               col, max(1, int(6 * fade)), cv2.LINE_AA)
