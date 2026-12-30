"""
Air Canvas - draw digits in the air with your hand and let a CNN recognize them.

Controls (click the "Air Canvas" window first):
  index finger only ........ draw
  index + middle finger .... hover (move without drawing, point at a colour to pick it)
  fist held for 1 second ... clear the canvas
  R recognize   0-9 log the TRUE digit   C clear   S save   [ ] brush size
  K show/hide hand skeleton   H help   Q quit

Run:  python air_canvas.py        (camera 0)
      python air_canvas.py 1      (use camera 1 instead)
"""
import csv
import os
import sys
import time

import cv2
import mediapipe as mp
import numpy as np

def resource_path(name):
    """Find a bundled file, both when running the .py file and when running the packaged .exe."""
    base = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(base, name)


# ---------------- settings you can tune ----------------
CAMERA_INDEX = int(sys.argv[1]) if len(sys.argv) > 1 else 0   # or pass 1 / 2 on the command line
ALPHA = 0.5           # smoothing: higher = more responsive, lower = smoother
HOLD_SECONDS = 1.0    # how long a fist must be held to clear
MODEL_FILE = resource_path("digit_cnn.onnx")
# BGR colours; None = eraser
PALETTE = [(255, 0, 255), (255, 140, 0), (0, 200, 0), (0, 0, 255), (0, 200, 255), None]

net = cv2.dnn.readNetFromONNX(MODEL_FILE)


def preprocess(canvas):
    """Turn the big canvas drawing into a 28x28 MNIST-style image."""
    mask = (canvas.max(axis=2) > 0).astype(np.uint8) * 255
    ys, xs = np.where(mask > 0)
    if len(xs) < 20:
        return None
    digit = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = digit.shape
    side = max(h, w)
    k = max(3, side // 8)
    square = np.zeros((side + 2 * k, side + 2 * k), np.uint8)
    oy, ox = (side - h) // 2 + k, (side - w) // 2 + k
    square[oy:oy + h, ox:ox + w] = digit
    square = cv2.dilate(square, np.ones((k, k), np.uint8))
    small = cv2.resize(square, (20, 20), interpolation=cv2.INTER_AREA)
    img = np.zeros((28, 28), np.uint8)
    img[4:24, 4:24] = small
    return img


def predict(img):
    net.setInput((img.astype(np.float32) / 255.0).reshape(1, 1, 28, 28))
    scores = net.forward()[0]
    e = np.exp(scores - scores.max())
    probs = e / e.sum()
    d = int(probs.argmax())
    return d, float(probs[d])


def log_row(true, pred, conf):
    new = not os.path.exists("results.csv")
    with open("results.csv", "a", newline="") as f:
        wr = csv.writer(f)
        if new:
            wr.writerow(["true", "pred", "confidence"])
        wr.writerow([true, pred, round(conf, 3)])


# ---------------- small drawing helpers ----------------
def panel(img, x1, y1, x2, y2, alpha=0.55):
    """Darken a rectangle of the image (semi-transparent panel)."""
    x1, y1 = max(0, x1), max(0, y1)
    sub = img[y1:y2, x1:x2]
    if sub.size == 0:
        return
    img[y1:y2, x1:x2] = cv2.addWeighted(sub, 1 - alpha, np.zeros_like(sub), alpha, 0)


def text(img, s, org, scale=0.6, color=(255, 255, 255), th=1):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale * SC, color, th, cv2.LINE_AA)


def swatch_center(i):
    return (X0 + i * GAP, BAR_H // 2)


def swatch_at(x, y):
    for i in range(len(PALETTE)):
        cx, cy = swatch_center(i)
        if (x - cx) ** 2 + (y - cy) ** 2 <= (R + 8) ** 2:
            return i
    return None


# ---------------- hand tracking ----------------
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(max_num_hands=1,
                       min_detection_confidence=0.7,
                       min_tracking_confidence=0.7)

cap = cv2.VideoCapture(CAMERA_INDEX)
canvas = None
prev = None
smooth = None
color_idx = 0
brush = 6
fist_start = None
pending = None        # (prediction, confidence) waiting for the true label
model_img = None      # last 28x28 image given to the model
logged = 0
msg, msg_time = "", 0.0
show_help = False
show_skeleton = False
prev_time = time.time()
fps = 0.0

SC = 1.0
BAR_H = STATUS_H = R = GAP = X0 = 0

while True:
    ok, frame = cap.read()
    if not ok:
        print("Camera not working - check CAMERA_INDEX at the top of the file.")
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    if canvas is None:                       # first frame: set up sizes
        canvas = np.zeros_like(frame)
        SC = w / 640.0
        BAR_H, STATUS_H = int(70 * SC), int(44 * SC)
        R, GAP, X0 = int(24 * SC), int(70 * SC), int(45 * SC)

    result = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    mode = "NO HAND"
    cursor = None

    if result.multi_hand_landmarks:
        hand = result.multi_hand_landmarks[0]
        lm = hand.landmark
        tips = [8, 12, 16, 20]
        pips = [6, 10, 14, 18]
        up = [lm[t].y < lm[p].y for t, p in zip(tips, pips)]

        rx, ry = int(lm[8].x * w), int(lm[8].y * h)
        if smooth is None:
            smooth = (rx, ry)
        else:
            smooth = (int(ALPHA * rx + (1 - ALPHA) * smooth[0]),
                      int(ALPHA * ry + (1 - ALPHA) * smooth[1]))
        x, y = smooth
        cursor = (x, y)

        if not any(up):                                    # fist: hold to clear
            if fist_start is None:
                fist_start = time.time()
            held = time.time() - fist_start
            mode = f"HOLD TO CLEAR {max(0.0, HOLD_SECONDS - held):.1f}s"
            prev = None
            if held >= HOLD_SECONDS:
                canvas[:] = 0
                pending, model_img = None, None
                fist_start = time.time()
        else:
            fist_start = None
            in_canvas_area = BAR_H < y < h - STATUS_H
            if up == [True, False, False, False] and in_canvas_area:
                mode = "DRAW"
                col = PALETTE[color_idx]
                if prev is not None:
                    if col is None:
                        cv2.line(canvas, prev, (x, y), (0, 0, 0), 40, cv2.LINE_AA)
                    else:
                        cv2.line(canvas, prev, (x, y), col, brush, cv2.LINE_AA)
                prev = (x, y)
            elif up[0] and up[1]:
                mode = "HOVER"
                prev = None
                hit = swatch_at(x, y)
                if hit is not None:
                    color_idx = hit
            else:
                mode = "READY"
                prev = None

        if show_skeleton:
            mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)
    else:
        prev = None
        smooth = None
        fist_start = None

    # ---- put the drawing on top of the video ----
    m = canvas.max(axis=2) > 0
    frame[m] = canvas[m]

    # ---- pen cursor: a ring showing the brush size ----
    if cursor is not None:
        col = PALETTE[color_idx]
        ring = (210, 210, 210) if col is None else col
        rad = 20 if col is None else max(brush // 2 + 3, 6)
        cv2.circle(frame, cursor, rad, ring, 2, cv2.LINE_AA)
        if mode == "DRAW":
            cv2.circle(frame, cursor, 3, (255, 255, 255), -1, cv2.LINE_AA)

    # ---- top bar: colour palette + brush preview ----
    panel(frame, 0, 0, w, BAR_H)
    for i, col in enumerate(PALETTE):
        cx, cy = swatch_center(i)
        if col is None:
            cv2.circle(frame, (cx, cy), R, (70, 70, 70), -1, cv2.LINE_AA)
            text(frame, "E", (cx - int(8 * SC), cy + int(8 * SC)), 0.8, (255, 255, 255), 2)
        else:
            cv2.circle(frame, (cx, cy), R, col, -1, cv2.LINE_AA)
        if i == color_idx:
            cv2.circle(frame, (cx, cy), R + 5, (255, 255, 255), 2, cv2.LINE_AA)
    bx = w - int(60 * SC)
    bcol = PALETTE[color_idx] if PALETTE[color_idx] is not None else (200, 200, 200)
    cv2.circle(frame, (bx, BAR_H // 2), max(brush // 2, 2), bcol, -1, cv2.LINE_AA)
    text(frame, "brush", (bx - int(22 * SC), BAR_H - int(8 * SC)), 0.4, (190, 190, 190))

    # ---- bottom status bar ----
    now = time.time()
    fps = 0.9 * fps + 0.1 * (1 / max(now - prev_time, 1e-6))
    prev_time = now
    panel(frame, 0, h - STATUS_H, w, h, 0.65)
    mode_col = (0, 220, 0) if mode == "DRAW" else (0, 200, 255) if mode == "HOVER" else (255, 255, 255)
    text(frame, mode, (12, h - int(15 * SC)), 0.6, mode_col, 2)
    if time.time() - msg_time < 3:
        text(frame, msg, (int(210 * SC), h - int(15 * SC)), 0.5, (255, 255, 255))
    else:
        text(frame, "R recognize   H help", (int(210 * SC), h - int(15 * SC)), 0.5, (170, 170, 170))
    text(frame, f"FPS {int(fps)}  Logged {logged}", (w - int(150 * SC), h - int(15 * SC)), 0.5, (170, 170, 170))

    # ---- prediction card ----
    if pending is not None:
        d, conf = pending
        x1, x2 = 10, 10 + int(270 * SC)
        y2 = h - STATUS_H - 10
        y1 = y2 - int(120 * SC)
        panel(frame, x1, y1, x2, y2, 0.65)
        text(frame, "PREDICTION", (x1 + 12, y1 + int(22 * SC)), 0.45, (180, 180, 180))
        text(frame, str(d), (x1 + 14, y2 - int(14 * SC)), 3.0, (255, 255, 255), 4)
        conf_col = (0, 220, 0) if conf > 0.9 else (0, 200, 255)
        text(frame, f"{conf * 100:.0f}% sure", (x1 + int(95 * SC), y1 + int(55 * SC)), 0.7, conf_col, 2)
        bx1, bx2, by = x1 + int(95 * SC), x2 - 14, y1 + int(68 * SC)
        cv2.rectangle(frame, (bx1, by), (bx2, by + int(8 * SC)), (80, 80, 80), -1)
        cv2.rectangle(frame, (bx1, by), (bx1 + int((bx2 - bx1) * conf), by + int(8 * SC)), conf_col, -1)
        text(frame, "press the true digit", (x1 + int(95 * SC), y2 - int(30 * SC)), 0.4, (200, 200, 200))
        text(frame, "(0-9) to log it", (x1 + int(95 * SC), y2 - int(12 * SC)), 0.4, (200, 200, 200))

    # ---- what the model sees ----
    if model_img is not None:
        sz = int(112 * SC)
        big = cv2.cvtColor(cv2.resize(model_img, (sz, sz), interpolation=cv2.INTER_NEAREST),
                           cv2.COLOR_GRAY2BGR)
        px, py = w - sz - 12, h - STATUS_H - sz - 28
        cv2.rectangle(frame, (px - 2, py - 22), (px + sz + 2, py + sz + 2), (40, 40, 40), -1)
        text(frame, "model sees", (px + 4, py - 6), 0.45, (200, 200, 200))
        frame[py:py + sz, px:px + sz] = big

    # ---- help overlay ----
    if show_help:
        panel(frame, w // 8, h // 8, w - w // 8, h - h // 8, 0.8)
        lines = ["HOW TO USE",
                 "Index finger up ........ draw",
                 "Index + middle up ...... hover / pick colour",
                 "Fist held 1 second ..... clear",
                 "R ....... recognize the drawn digit",
                 "0-9 ..... log the TRUE digit (for accuracy tests)",
                 "C clear   S save   [ ] brush size",
                 "K skeleton on/off   H close help   Q quit"]
        for i, ln in enumerate(lines):
            text(frame, ln, (w // 8 + 20, h // 8 + int((36 + i * 30) * SC)), 0.55,
                 (0, 220, 255) if i == 0 else (255, 255, 255), 2 if i == 0 else 1)

    cv2.imshow("Air Canvas", frame)

    # ---- keyboard ----
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('c'):
        canvas[:] = 0
        pending, model_img = None, None
    elif key == ord('h'):
        show_help = not show_help
    elif key == ord('k'):
        show_skeleton = not show_skeleton
    elif key == ord('['):
        brush = max(2, brush - 2)
    elif key == ord(']'):
        brush = min(30, brush + 2)
    elif key == ord('s'):
        out = np.full_like(canvas, 255)
        mk = canvas.max(axis=2) > 0
        out[mk] = canvas[mk]
        name = f"drawing_{int(time.time())}.png"
        cv2.imwrite(name, out)
        msg, msg_time = f"Saved {name}", time.time()
    elif key == ord('r'):
        img = preprocess(canvas)
        if img is None:
            msg, msg_time = "Nothing drawn yet", time.time()
        else:
            pending = predict(img)
            model_img = img
    elif ord('0') <= key <= ord('9') and pending is not None:
        true = key - ord('0')
        log_row(true, pending[0], pending[1])
        logged += 1
        msg, msg_time = f"Logged: true {true}, predicted {pending[0]}", time.time()
        pending, model_img = None, None
        canvas[:] = 0

cap.release()
cv2.destroyAllWindows()
