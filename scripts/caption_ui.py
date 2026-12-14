"""Styled window for live_caption.py, based on the team's UI drafts (SE I):

    left : live video, with the caption overlay bar along the bottom
           ("ASL Captions" toolbar with pause / clear / opacity / close, then the
           caption text) and a LIVE / PAUSED badge in the corner
    right: control panel ("ASL Translation": status, ASL -> English, start/stop
           button, caption size, session info, top predictions)
    error: "No hands detected" card with quick fixes, shown over the video when
           no hands have been seen for a while

Static pieces are drawn once with Pillow (antialiased, real fonts) and cached;
only things that changed are redrawn, so the window stays at camera speed.
Everything is clickable as well as keyboard-controlled.
"""
from __future__ import annotations

import os
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# ---- theme (RGB) -------------------------------------------------------------
PANEL = (22, 25, 31)
CARD = (32, 36, 44)
CARD_HI = (44, 49, 60)
BORDER = (56, 62, 74)
TEXT = (238, 240, 243)
MUTED = (152, 159, 172)
DIM = (108, 115, 128)
GREEN = (34, 197, 94)
RED = (239, 68, 68)
AMBER = (245, 158, 11)
BLUE = (96, 165, 250)
YELLOW = (250, 204, 21)

def mix(a, b, t):
    """Opaque color t of the way from a to b (the panel is drawn without alpha)."""
    return tuple(int(round(x + (y - x) * t)) for x, y in zip(a, b))


CAPTION_SIZES = {"Small": 20, "Medium": 26, "Large": 34}
OPACITIES = [0.6, 0.8, 0.95]

FONT_FILES = {
    False: ["/System/Library/Fonts/Supplemental/Arial.ttf", "/Library/Fonts/Arial.ttf",
            "C:/Windows/Fonts/arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"],
    True: ["/System/Library/Fonts/Supplemental/Arial Bold.ttf", "/Library/Fonts/Arial Bold.ttf",
           "C:/Windows/Fonts/arialbd.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"],
}
_fonts: dict = {}


def font(size: int, bold: bool = False):
    key = (size, bold)
    if key not in _fonts:
        f = None
        for path in FONT_FILES[bold]:
            if os.path.exists(path):
                try:
                    f = ImageFont.truetype(path, size)
                    break
                except OSError:
                    pass
        if f is None:
            try:
                f = ImageFont.load_default(size=size)
            except TypeError:
                f = ImageFont.load_default()
        _fonts[key] = f
    return _fonts[key]


# ---- drawing helpers ---------------------------------------------------------
class Sketch:
    """Pillow drawing at 2x, downsampled once: smooth edges for cached layers."""

    def __init__(self, w, h, bg=(0, 0, 0, 0), ss=2):
        self.w, self.h, self.ss = int(w), int(h), ss
        self.img = Image.new("RGBA", (self.w * ss, self.h * ss), bg)
        self.d = ImageDraw.Draw(self.img)

    def _s(self, v):
        return int(round(v * self.ss))

    def rrect(self, x, y, w, h, r, fill=None, outline=None, width=1.0):
        self.d.rounded_rectangle([self._s(x), self._s(y), self._s(x + w) - 1, self._s(y + h) - 1],
                                 radius=self._s(r), fill=fill, outline=outline,
                                 width=self._s(width) if outline else 0)

    def circle(self, cx, cy, r, fill=None, outline=None, width=1.0):
        self.d.ellipse([self._s(cx - r), self._s(cy - r), self._s(cx + r), self._s(cy + r)],
                       fill=fill, outline=outline, width=self._s(width) if outline else 0)

    def line(self, pts, fill, width=1.0):
        self.d.line([(self._s(x), self._s(y)) for x, y in pts], fill=fill, width=self._s(width),
                    joint="curve")

    def poly(self, pts, fill):
        self.d.polygon([(self._s(x), self._s(y)) for x, y in pts], fill=fill)

    def text(self, x, y, txt, size, color, bold=False, anchor="lm"):
        self.d.text((self._s(x), self._s(y)), txt, font=font(self._s(size), bold), fill=color,
                    anchor=anchor)

    def tlen(self, txt, size, bold=False):
        return font(self._s(size), bold).getlength(txt) / self.ss

    def rgba(self) -> np.ndarray:
        return np.asarray(self.img.resize((self.w, self.h), Image.LANCZOS))

    # icons
    def chevron(self, cx, cy, color, s=4.0):
        self.line([(cx - s, cy - s / 2), (cx, cy + s / 2), (cx + s, cy - s / 2)], color, 1.6)

    def cross(self, cx, cy, color, s=5.0):
        self.line([(cx - s, cy - s), (cx + s, cy + s)], color, 1.8)
        self.line([(cx - s, cy + s), (cx + s, cy - s)], color, 1.8)

    def pause_icon(self, cx, cy, color, s=6.0):
        self.rrect(cx - s, cy - s, s * 0.7, 2 * s, 1, fill=color)
        self.rrect(cx + s * 0.3, cy - s, s * 0.7, 2 * s, 1, fill=color)

    def play_icon(self, cx, cy, color, s=6.0):
        self.poly([(cx - s * 0.7, cy - s), (cx - s * 0.7, cy + s), (cx + s, cy)], color)

    def stop_icon(self, cx, cy, color, s=5.5):
        self.rrect(cx - s, cy - s, 2 * s, 2 * s, 1.5, fill=color)

    def grip(self, x, cy, color):
        for dx in (0, 5):
            for dy in (-5, 0, 5):
                self.circle(x + dx, cy + dy, 1.4, fill=color)

    def hand(self, cx, cy, color, s=1.0, mirror=False):
        """Solid raised-hand silhouette: palm, four fingers and a thumb."""
        m = -1 if mirror else 1
        self.rrect(cx - 12 * s, cy - 6 * s, 24 * s, 24 * s, 7 * s, fill=color)
        for dx, h in [(-9, 15), (-3, 19), (3, 18), (9, 14)]:
            self.rrect(cx + dx * s - 2.6 * s, cy - 6 * s - h * s, 5.2 * s, h * s + 8 * s,
                       2.6 * s, fill=color)
        x0, y0 = cx - m * 10 * s, cy + 8 * s
        x1, y1 = cx - m * 21 * s, cy - 4 * s
        self.line([(x0, y0), (x1, y1)], color, 5.4 * s)
        self.circle(x1, y1, 2.7 * s, fill=color)


class Layer:
    """Pre-multiplied RGBA patch, blended onto the BGR canvas with OpenCV (uint8)."""

    def __init__(self, rgba: np.ndarray, x: int, y: int):
        a = rgba[..., 3:4].astype(np.uint16)
        bgr = rgba[..., 2::-1].astype(np.uint16)
        self.pre = ((bgr * a + 127) // 255).astype(np.uint8)
        self.inv = np.repeat(255 - rgba[..., 3:4], 3, axis=2).astype(np.uint8)
        self.x, self.y = int(x), int(y)
        self.h, self.w = rgba.shape[:2]

    def draw(self, canvas):
        roi = canvas[self.y:self.y + self.h, self.x:self.x + self.w]
        cv2.add(cv2.multiply(roi, self.inv, scale=1 / 255), self.pre, dst=roi)


def wrap(sk: Sketch, text: str, size: int, max_w: float, bold=False):
    lines, cur = [], ""
    for word in text.split():
        trial = f"{cur} {word}".strip()
        if cur and sk.tlen(trial, size, bold) > max_w:
            lines.append(cur)
            cur = word
        else:
            cur = trial
    if cur:
        lines.append(cur)
    return lines


# ---- the window --------------------------------------------------------------
class CaptionUI:
    WIN = "ASL Captions"
    PANEL_W = 340

    def __init__(self, display_h=560, model_name="", translator_name="Off", source="Webcam",
                 caption_size="Medium"):
        self.H = int(display_h)
        self.model_name, self.translator_name, self.source = model_name, translator_name, source
        self.size_names = list(CAPTION_SIZES)
        self.size_i = self.size_names.index(caption_size) if caption_size in CAPTION_SIZES else 1
        self.opacity_i = 1
        self.captions_visible = True
        self.vw = None
        self._cache: dict = {}
        self._clicks: list = []
        self._buttons: list = []      # (name, (x0, y0, x1, y1)) in canvas pixels
        self._badge_fps, self._badge_t = 0, 0.0
        self.headless = False

    # -- window / input ----------------------------------------------------
    def open(self):
        cv2.namedWindow(self.WIN, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(self.WIN, self._on_mouse)

    def _on_mouse(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONUP:
            self._clicks.append((x, y))

    def _register(self, name, x0, y0, x1, y1):
        self._buttons.append((name, (x0, y0, x1, y1)))

    def actions(self):
        out = []
        for x, y in self._clicks:
            for name, (x0, y0, x1, y1) in self._buttons:
                if x0 <= x <= x1 and y0 <= y <= y1:
                    out.append(name)
                    break
        self._clicks.clear()
        return out

    def apply(self, action):
        """UI-only actions. Returns True if handled here."""
        if action == "size":
            self.size_i = (self.size_i + 1) % len(self.size_names)
        elif action == "size_down":
            self.size_i = max(0, self.size_i - 1)
        elif action == "size_up":
            self.size_i = min(len(self.size_names) - 1, self.size_i + 1)
        elif action == "opacity":
            self.opacity_i = (self.opacity_i + 1) % len(OPACITIES)
        elif action == "hide":
            self.captions_visible = False
        elif action == "show":
            self.captions_visible = True
        elif action == "toggle_captions":
            self.captions_visible = not self.captions_visible
        else:
            return False
        return True

    def show(self, canvas) -> int:
        cv2.imshow(self.WIN, canvas)
        key = cv2.waitKey(1) & 0xFF
        try:
            if cv2.getWindowProperty(self.WIN, cv2.WND_PROP_VISIBLE) < 1:
                return ord("q")                 # window closed with the red button
        except cv2.error:
            return ord("q")
        return key

    def close(self):
        cv2.destroyAllWindows()

    def _cached(self, name, key, build):
        hit = self._cache.get(name)
        if hit is None or hit[0] != key:
            hit = (key, build())
            self._cache[name] = hit
        return hit[1]

    # -- main entry -------------------------------------------------------------
    def render(self, frame_bgr, st: dict) -> np.ndarray:
        """frame_bgr: mirrored display frame. st: fps, hand_l, hand_r, probs, vocab, debug,
        captions [(gloss_text, english|None)], current [glosses], translating, paused, no_hands."""
        h, w = frame_bgr.shape[:2]
        if self.vw is None:
            self.vw = int(round(w * self.H / h))
        vw, H = self.vw, self.H
        canvas = np.empty((H, vw + self.PANEL_W, 3), np.uint8)
        canvas[:, :vw] = cv2.resize(frame_bgr, (vw, H), interpolation=cv2.INTER_AREA)

        status = "paused" if st["paused"] else ("nohands" if st["no_hands"] else "translating")
        self._buttons = []
        panel = self._cached("panel", (status, self.size_i, H), lambda: self._build_panel(status))
        canvas[:, vw:] = panel
        self._register("toggle_pause", vw + 20, 188, vw + self.PANEL_W - 20, 228)
        self._register("size", vw + self.PANEL_W - 150, 242, vw + self.PANEL_W - 20, 272)

        # hands in view (cheap, every frame)
        for i, on in enumerate((st["hand_l"], st["hand_r"])):
            cx, cy = vw + self.PANEL_W - 70 + i * 34, 394
            col = (94, 197, 34) if on else (80, 74, 66)
            cv2.circle(canvas, (cx, cy), 6, col, -1, cv2.LINE_AA)

        # top predictions
        probs = st.get("probs")
        if st["paused"]:
            key = ("paused",)
        elif st.get("debug") and probs is not None:
            order = np.argsort(probs)[::-1][:3]
            key = tuple((st["vocab"][i], round(float(probs[i]), 2)) for i in order)
        else:
            key = ("off" if not st.get("debug") else "none",)
        patch = self._cached("preds", key, lambda: self._build_preds(key))
        canvas[420:420 + patch.shape[0], vw:vw + self.PANEL_W] = patch
        cv2.line(canvas, (vw, 0), (vw, H), (74, 62, 56), 1)

        # LIVE / PAUSED badge (fps refreshed twice a second)
        now = time.monotonic()
        if now - self._badge_t > 0.5:
            self._badge_fps, self._badge_t = int(round(st["fps"])), now
        badge = self._cached("badge", (st["paused"], self._badge_fps),
                             lambda: self._build_badge(st["paused"], self._badge_fps))
        badge.draw(canvas)

        # caption overlay
        if self.captions_visible:
            ckey = (tuple(st["captions"][-2:]), tuple(st["current"]), self.size_i, self.opacity_i,
                    st["translating"], st["paused"], vw, H)
            cap = self._cached("captions", ckey, lambda: self._build_captions(st))
            cap.draw(canvas)
            for name, (x0, y0, x1, y1) in self._cache["captions"][1].buttons.items():
                self._register(name, x0, y0, x1, y1)
        else:
            pill = self._cached("cc", (vw, H), self._build_cc_pill)
            pill.draw(canvas)
            self._register("show", pill.x, pill.y, pill.x + pill.w, pill.y + pill.h)

        if st["no_hands"] and not st["paused"]:
            self._cached("error", (vw, H), self._build_error).draw(canvas)
        return canvas

    # -- builders (only run when something changed) -----------------------------
    def _build_panel(self, status):
        W, H = self.PANEL_W, self.H
        sk = Sketch(W, H, bg=PANEL + (255,))
        sk.text(20, 30, "ASL Translation", 21, TEXT, bold=True)
        sk.text(20, 55, "Live ASL to English captions", 13, MUTED)
        sk.line([(20, 78), (W - 20, 78)], BORDER, 1)

        # status pill
        label, col = {"translating": ("Translating", GREEN), "paused": ("Paused", AMBER),
                      "nohands": ("No hands detected", RED)}[status]
        sk.rrect(20, 92, W - 40, 36, 18, fill=CARD, outline=BORDER)
        sk.circle(40, 110, 6, fill=col)
        if status == "translating":
            sk.circle(40, 110, 10, outline=mix(CARD, col, 0.35), width=2)
        sk.text(56, 110, label, 15, TEXT, bold=True)

        # ASL -> English
        y = 158
        for x, txt in ((20, "ASL"), (150, "English")):
            tw = sk.tlen(txt, 14, True) + 32
            sk.rrect(x, y - 16, tw, 32, 8, fill=CARD, outline=BORDER)
            sk.text(x + tw / 2, y, txt, 14, TEXT, bold=True, anchor="mm")
        sk.line([(84, y), (138, y)], MUTED, 2)
        sk.poly([(140, y), (131, y - 5), (131, y + 5)], MUTED)

        # start / stop
        paused = status == "paused"
        col = GREEN if paused else RED
        sk.rrect(20, 188, W - 40, 40, 10, fill=mix(PANEL, col, 0.16), outline=col, width=1.5)
        label = "Start translation" if paused else "Stop translation"
        tw = sk.tlen(label, 15, True)
        x0 = (W - tw) / 2 + 10
        (sk.play_icon if paused else sk.stop_icon)(x0 - 16, 208, col, 6)
        sk.text(x0, 208, label, 15, TEXT, bold=True)

        # caption size
        sk.text(20, 257, "Caption size", 14, MUTED)
        name = self.size_names[self.size_i]
        sk.rrect(W - 150, 242, 130, 30, 8, fill=CARD, outline=BORDER)
        sk.text(W - 138, 257, name, 14, TEXT, bold=True)
        sk.chevron(W - 36, 257, MUTED)

        # session card
        sk.rrect(20, 288, W - 40, 118, 12, fill=CARD, outline=BORDER)
        sk.text(36, 306, "SESSION", 11, DIM, bold=True)
        rows = [("Active signer", "You"), ("Source", self.source),
                ("Translator", self.translator_name), ("Hands in view", "")]
        for i, (k, v) in enumerate(rows):
            yy = 328 + i * 22
            sk.text(36, yy, k, 13, MUTED)
            if v:
                v = v if sk.tlen(v, 13, True) < 150 else v[:18] + "…"
                sk.text(W - 36, yy, v, 13, TEXT, bold=True, anchor="rm")
        sk.text(W - 84, 394, "L", 11, DIM, bold=True, anchor="rm")
        sk.text(W - 50, 394, "R", 11, DIM, bold=True, anchor="rm")

        # footer
        sk.text(20, H - 18, "space pause · c clear · +/- size · d debug · q quit", 11, DIM)
        return cv2.cvtColor(sk.rgba(), cv2.COLOR_RGBA2BGR)

    def _build_preds(self, key):
        W, h = self.PANEL_W, 96
        sk = Sketch(W, h, bg=PANEL + (255,))
        sk.text(20, 10, "TOP PREDICTIONS", 11, DIM, bold=True)
        if key[0] == "off":
            sk.text(20, 40, "Press D to show model predictions", 13, DIM)
        elif key[0] == "paused":
            sk.text(20, 40, "Paused", 13, DIM)
        elif key[0] == "none":
            sk.text(20, 40, "Waiting for hands…", 13, DIM)
        else:
            for i, (name, p) in enumerate(key):
                y = 34 + i * 24
                sk.rrect(20, y - 9, W - 40, 18, 5, fill=CARD)
                sk.rrect(20, y - 9, max(10, (W - 40) * p), 18, 5,
                         fill=(BLUE if i == 0 else BORDER) + (255,))
                sk.text(28, y, name, 12, TEXT, bold=i == 0)
                sk.text(W - 28, y, f"{p:.0%}", 12, TEXT, bold=i == 0, anchor="rm")
        return cv2.cvtColor(sk.rgba(), cv2.COLOR_RGBA2BGR)

    def _build_badge(self, paused, fps):
        txt = "PAUSED" if paused else "LIVE"
        tmp = Sketch(10, 10)
        w = 34 + tmp.tlen(txt, 12, True) + tmp.tlen(f"{fps} fps", 12) + 22
        sk = Sketch(w, 30)
        sk.rrect(0, 0, w, 30, 15, fill=(0, 0, 0, 150))
        sk.circle(16, 15, 5, fill=AMBER if paused else RED)
        sk.text(28, 15, txt, 12, TEXT, bold=True)
        sk.text(w - 12, 15, f"{fps} fps", 12, MUTED, anchor="rm")
        return Layer(sk.rgba(), 16, 16)

    def _build_cc_pill(self):
        sk = Sketch(150, 34)
        sk.rrect(0, 0, 150, 34, 17, fill=(0, 0, 0, 170))
        sk.rrect(12, 9, 26, 16, 3, outline=TEXT, width=1.4)
        sk.text(25, 17, "CC", 9, TEXT, bold=True, anchor="mm")
        sk.text(46, 17, "Show captions", 13, TEXT)
        return Layer(sk.rgba(), 16, self.H - 50)

    def _build_captions(self, st):
        vw, H = self.vw, self.H
        W = vw - 32
        size = CAPTION_SIZES[self.size_names[self.size_i]]
        alpha = int(255 * OPACITIES[self.opacity_i])
        tmp = Sketch(W, 10)
        max_w = W - 40

        lines = []      # (text, size, color, bold)
        for gl, en in st["captions"][-2:]:
            if en:
                for ln in wrap(tmp, f"\u201c{en}\u201d", size, max_w):
                    lines.append((ln, size, TEXT, False))
            else:
                for ln in wrap(tmp, gl, size, max_w):
                    lines.append((ln, size, MUTED, False))
        if st["current"]:
            small = int(size * 0.72)
            for ln in wrap(tmp, "Signing:  " + "  ".join(st["current"]), small, max_w, True):
                lines.append((ln, small, YELLOW, True))
        if not lines:
            msg = "Paused. Press space to resume." if st["paused"] else \
                "Captions will appear here when you sign."
            lines = [(msg, int(size * 0.72), DIM, False)]
        lines = lines[-4:]

        bar = 38
        body = 24 + sum(int(s * 1.45) for _, s, _, _ in lines)
        h = bar + body
        sk = Sketch(W, h)
        sk.rrect(0, 0, W, h, 14, fill=(18, 20, 26, alpha))
        sk.rrect(0, 0, W, bar + 14, 14, fill=(36, 40, 50, min(255, alpha + 30)))
        sk.d.rectangle([0, sk._s(bar), sk._s(W), sk._s(bar + 14)], fill=(18, 20, 26, alpha))
        sk.line([(0, bar), (W, bar)], (70, 76, 90, 255), 1)

        # toolbar: grip, title, pause/play, clear | translating..., opacity, close
        cy = bar / 2
        sk.grip(16, cy, MUTED)
        sk.text(34, cy, "ASL Captions", 14, TEXT, bold=True)
        x = 34 + sk.tlen("ASL Captions", 14, True) + 26
        (sk.play_icon if st["paused"] else sk.pause_icon)(x, cy, TEXT, 6)
        sk.stop_icon(x + 28, cy, MUTED, 5.5)
        buttons = {"toggle_pause": (x - 12, cy - 14, x + 12, cy + 14),
                   "clear": (x + 16, cy - 14, x + 40, cy + 14)}
        if st["translating"]:
            sk.text(x + 56, cy, "translating…", 12, AMBER)
        sk.cross(W - 22, cy, MUTED, 5.5)
        buttons["hide"] = (W - 38, cy - 14, W - 6, cy + 14)
        op = f"{int(OPACITIES[self.opacity_i] * 100)}%"
        pw = sk.tlen(op, 12, True) + 36
        px = W - 50 - pw
        sk.rrect(px, cy - 12, pw, 24, 6, fill=(0, 0, 0, 0), outline=(110, 118, 132, 255), width=1.2)
        sk.text(px + 10, cy, op, 12, TEXT, bold=True)
        sk.chevron(px + pw - 14, cy, MUTED, 3.5)
        buttons["opacity"] = (px, cy - 12, px + pw, cy + 12)

        # caption text
        y = bar + 12
        for txt, s, col, bold in lines:
            lh = int(s * 1.45)
            sk.text(20, y + lh / 2, txt, s, col, bold=bold)
            y += lh

        layer = Layer(sk.rgba(), 16, H - 16 - h)
        layer.buttons = {k: (16 + a, layer.y + b, 16 + c, layer.y + d)
                         for k, (a, b, c, d) in buttons.items()}
        return layer

    def _build_error(self):
        vw, H = self.vw, self.H
        W, h = 430, 292
        sk = Sketch(W, h)
        sk.rrect(0, 0, W, h, 16, fill=(18, 20, 26, 235), outline=(239, 68, 68, 140), width=1.5)
        sk.rrect(W / 2 - 58, 18, 116, 66, 12, outline=BORDER, width=1.5)
        sk.hand(W / 2 - 24, 56, TEXT, 0.95, mirror=True)
        sk.hand(W / 2 + 24, 56, TEXT, 0.95)
        sk.text(W / 2, 108, "No hands detected", 22, TEXT, bold=True, anchor="mm")
        sk.text(W / 2, 134, "We can't see any hands to translate.", 14, MUTED, anchor="mm")
        sk.rrect(24, 156, W - 48, 116, 12, fill=CARD + (255,), outline=BORDER)
        sk.text(42, 176, "QUICK FIXES", 11, DIM, bold=True)
        for i, tip in enumerate(["Try better lighting on your hands",
                                 "Keep both hands inside the frame",
                                 "Sit about an arm's length from the camera"]):
            yy = 202 + i * 24
            sk.circle(46, yy, 3, fill=BLUE)
            sk.text(58, yy, tip, 14, TEXT)
        x, y = (vw - W) // 2, max(10, (H - h) // 2 - 40)
        return Layer(sk.rgba(), x, y)
