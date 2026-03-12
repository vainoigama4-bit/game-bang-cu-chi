"""
╔══════════════════════════════════════════════════════╗
║   🐦  FLAPPY BIRD  — MOI CU CHI DEU BAY LEN!       ║
╠══════════════════════════════════════════════════════╣
║  Cai dat:                                            ║
║    pip install opencv-python mediapipe numpy         ║
╚══════════════════════════════════════════════════════╝
"""

import cv2
import numpy as np
import mediapipe as mp
import random, math, time, os, urllib.request, threading

# ======================================================
#  TU DONG TAI MODELS MEDIAPIPE TASKS
# ======================================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

HAND_MODEL = os.path.join(SCRIPT_DIR, "hand_landmarker.task")
FACE_MODEL = os.path.join(SCRIPT_DIR, "face_landmarker.task")

DOWNLOAD_LIST = {
    HAND_MODEL: "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
    FACE_MODEL: "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
}

for fpath, url in DOWNLOAD_LIST.items():
    if not os.path.exists(fpath):
        name = os.path.basename(fpath)
        print(f"  Dang tai {name} (~8-25MB)...")
        urllib.request.urlretrieve(url, fpath)
        print(f"  OK: {name}!")

from mediapipe.tasks import python as mp_tasks_python
from mediapipe.tasks.python import vision as mp_tasks_vision

# ======================================================
#  HANG SO GAME
# ======================================================
TARGET_FPS     = 60
GRAVITY        = 0.40
FLAP_FORCE     = -10.0
MAX_FALL       = 14.0
GROUND_RATIO   = 0.20
PIPE_GAP_RATIO = 0.28
PIPE_W_RATIO   = 0.075
PIPE_INTERVAL  = 90   # frames
PIPE_SPEED_BASE= 3.8

SKY_TOP   = (202, 193, 78)
SKY_BOT   = (235, 206, 135)
PIPE_BODY = (46, 191, 116)
PIPE_DARK = (31, 139, 85)
PIPE_CAP  = (22, 124, 74)
PIPE_LITE = (92, 214, 164)
GROUND_TOP= (149, 222, 222)
GROUND_MID= (107, 176, 200)
GROUND_SOIL=(62, 94, 139)

# ======================================================
#  GESTURE DETECTOR  (thread rieng)
#  Chi giu 4 cu chi: nháy mắt, ngón tay, há miệng, vỗ tay
# ======================================================
class GestureDetector:
    def __init__(self):
        self._lock           = threading.Lock()
        self._triggered      = False
        self._label          = "Cho cu chi..."
        self._debug_frame    = None
        self._cam_frame      = None
        self._running        = True

        # --- Trang thai nháy mắt ---
        self._eye_closed     = False   # mat dang nham
        self._blink_cooldown = 0       # khong cho trigger lien tuc

        # --- Trang thai ha mieng ---
        self._mouth_open     = False

        # --- Trang thai vo tay (motion burst) ---
        self._prev_gray      = None
        self._motion_buf     = []
        self._clap_cooldown  = 0

        # --- Trang thai ngon tay ---
        self._finger_cooldown = 0

        self._hand = mp_tasks_vision.HandLandmarker.create_from_options(
            mp_tasks_vision.HandLandmarkerOptions(
                base_options=mp_tasks_python.BaseOptions(model_asset_path=HAND_MODEL),
                running_mode=mp_tasks_vision.RunningMode.VIDEO,
                num_hands=2,
                min_hand_detection_confidence=0.50,
                min_hand_presence_confidence=0.45,
                min_tracking_confidence=0.45))

        self._face = mp_tasks_vision.FaceLandmarker.create_from_options(
            mp_tasks_vision.FaceLandmarkerOptions(
                base_options=mp_tasks_python.BaseOptions(model_asset_path=FACE_MODEL),
                running_mode=mp_tasks_vision.RunningMode.VIDEO,
                num_faces=1,
                output_face_blendshapes=True,
                min_face_detection_confidence=0.50,
                min_face_presence_confidence=0.45,
                min_tracking_confidence=0.45))

        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def feed(self, bgr):
        with self._lock:
            self._cam_frame = bgr.copy()

    def consume(self):
        with self._lock:
            v = self._triggered
            self._triggered = False
            return v

    @property
    def label(self):
        with self._lock:
            return self._label

    @property
    def debug_frame(self):
        with self._lock:
            return self._debug_frame.copy() if self._debug_frame is not None else None

    def stop(self):
        self._running = False

    def _trigger(self, label):
        # Chỉ trigger 1 lần mỗi khi gọi, không tự lặp
        self._triggered = True
        self._label     = label

    def _loop(self):
        ts_ms = 1
        HAND_CONN = [(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),
                     (5,9),(9,10),(10,11),(11,12),(9,13),(13,14),(14,15),
                     (15,16),(13,17),(17,18),(18,19),(19,20),(0,17)]

        while self._running:
            with self._lock:
                frame = self._cam_frame

            if frame is None:
                time.sleep(0.015)
                continue

            h, w = frame.shape[:2]
            rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            vis    = frame.copy()

            triggered_this = False
            lbl = None

            # Giam cooldown
            if self._blink_cooldown  > 0: self._blink_cooldown  -= 1
            if self._clap_cooldown   > 0: self._clap_cooldown   -= 1
            if self._finger_cooldown > 0: self._finger_cooldown -= 1

            # ============================================
            # A. VO TAY - phat hien qua optical flow / motion
            #    Vo tay = hai ban tay cham nhau -> burst motion manh
            # ============================================
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray = cv2.GaussianBlur(gray, (11, 11), 0)
            if self._prev_gray is not None and self._clap_cooldown == 0:
                diff  = cv2.absdiff(gray, self._prev_gray)
                score = float(np.mean(diff))
                self._motion_buf.append(score)
                if len(self._motion_buf) > 10:
                    self._motion_buf.pop(0)
                if len(self._motion_buf) >= 5:
                    recent   = self._motion_buf[-1]
                    baseline = sum(self._motion_buf[:-3]) / max(1, len(self._motion_buf) - 3)
                    # Nguong cao hon tranh nham: recent phai > 2.8x baseline va > 7.0
                    if recent > baseline * 2.8 and recent > 7.0:
                        triggered_this = True
                        lbl = "Vo tay!"
                        self._clap_cooldown = 18  # ~0.3s cooldown
                        self._motion_buf.clear()
            self._prev_gray = gray

            # ============================================
            # B. NGON TAY - chỉ đếm ngón tay giơ lên
            # ============================================
            try:
                hr = self._hand.detect_for_video(mp_img, ts_ms)
                if hr.hand_landmarks and self._finger_cooldown == 0:
                    for hlms in hr.hand_landmarks:
                        pts = [(int(lm.x * w), int(lm.y * h)) for lm in hlms]
                        for a, b in HAND_CONN:
                            cv2.line(vis, pts[a], pts[b], (0, 220, 100), 2)
                        for i, pt in enumerate(pts):
                            cv2.circle(vis, pt, 4 if i == 0 else 3,
                                       (0, 60, 255) if i == 0 else (0, 255, 150), -1)

                        # Dem ngon tay giang ra (tips cao hon pip)
                        tips = [8, 12, 16, 20]   # chi, giua, ap ut, ut
                        pips = [6, 10, 14, 18]
                        n = sum(1 for i in range(4) if hlms[tips[i]].y < hlms[pips[i]].y - 0.02)
                        if n >= 1:
                            triggered_this = True
                            lbl = f"Ngon tay! ({n} ngon)"
                            self._finger_cooldown = 15  # tranh lien tuc
                elif hr.hand_landmarks:
                    # Van ve skeleton khi cooldown
                    for hlms in hr.hand_landmarks:
                        pts = [(int(lm.x * w), int(lm.y * h)) for lm in hlms]
                        for a, b in HAND_CONN:
                            cv2.line(vis, pts[a], pts[b], (0, 220, 100), 2)
            except Exception:
                pass

            # ============================================
            # C. NHAY MAT & HA MIENG - blendshapes
            # ============================================
            try:
                fr = self._face.detect_for_video(mp_img, ts_ms)

                if fr.face_blendshapes:
                    bs = {s.category_name: s.score for s in fr.face_blendshapes[0]}

                    # -- Nháy mắt: detect canh DONG -> MO (rising edge) --
                    blink_score = max(bs.get("eyeBlinkLeft", 0), bs.get("eyeBlinkRight", 0))
                    eye_closed_now = blink_score > 0.55

                    if self._eye_closed and not eye_closed_now and self._blink_cooldown == 0:
                        # Mat vua mo lai sau khi nham -> trigger
                        triggered_this = True
                        lbl = "Nhay mat!"
                        self._blink_cooldown = 20  # ~0.33s, tranh double-trigger

                    self._eye_closed = eye_closed_now

                    # -- Ha mieng: detect rising edge DONG -> MO --
                    jaw = bs.get("jawOpen", 0)
                    mouth_open_now = jaw > 0.45

                    if mouth_open_now and not self._mouth_open:
                        triggered_this = True
                        lbl = "Ha mieng!"

                    self._mouth_open = mouth_open_now

                if fr.face_landmarks:
                    flms = fr.face_landmarks[0]
                    for lm in flms[::6]:
                        cv2.circle(vis, (int(lm.x * w), int(lm.y * h)), 1, (0, 180, 255), -1)
            except Exception:
                pass

            with self._lock:
                if triggered_this and lbl:
                    self._triggered = True
                    self._label     = lbl
                self._debug_frame = vis

            ts_ms += 33
            time.sleep(0.005)


# ======================================================
#  GRAPHICS HELPERS
# ======================================================
def lerp(a, b, t):
    t = max(0.0, min(1.0, t))
    return a + (b - a) * t

def lerp_color(c1, c2, t):
    return tuple(int(lerp(a, b, t)) for a, b in zip(c1, c2))

_sky_cache = {}
def get_sky(H, W):
    key = (H, W)
    if key in _sky_cache:
        return _sky_cache[key]
    sky = np.zeros((H, W, 3), np.uint8)
    for row in range(H):
        r = row / H
        c = lerp_color((202, 192, 78), (244, 242, 222), r)
        sky[row] = c
    _sky_cache[key] = sky
    return sky

_clouds = []
def init_clouds(W):
    global _clouds
    _clouds = []
    for _ in range(6):
        _clouds.append({
            'x': random.randint(0, W),
            'y': random.randint(30, 200),
            'spd': random.uniform(0.3, 0.8),
            'w': random.randint(70, 130),
            'h': random.randint(30, 50),
        })

def draw_cloud(img, cx, cy, cw, ch):
    ov = img.copy()
    cv2.ellipse(ov, (cx, cy + ch//4), (cw//2, ch//2), 0, 0, 360, (255, 255, 255), -1)
    cv2.ellipse(ov, (cx - cw//3, cy + ch//3), (cw//3, ch//3), 0, 0, 360, (255, 255, 255), -1)
    cv2.ellipse(ov, (cx + cw//3, cy + ch//3), (cw//4, ch//3), 0, 0, 360, (255, 255, 255), -1)
    cv2.addWeighted(ov, 0.88, img, 0.12, 0, img)

def draw_background(img, frame, W, H, GH):
    sky = get_sky(H - GH, W)
    img[:H - GH] = sky
    global _clouds
    for c in _clouds:
        c['x'] -= c['spd']
        if c['x'] < -c['w']:
            c['x'] = W + c['w']
        draw_cloud(img, int(c['x']), c['y'], c['w'], c['h'])

def draw_ground(img, frame, W, H, GH):
    gy = H - GH
    cv2.rectangle(img, (0, gy), (W, H), (107, 176, 200), -1)
    cv2.rectangle(img, (0, gy), (W, gy + int(GH * 0.22)), (85, 189, 110), -1)
    cv2.rectangle(img, (0, gy + int(GH * 0.22)), (W, gy + int(GH * 0.30)), (62, 150, 84), -1)
    off = int(frame * 2.5) % 24
    for tx in range(-24, W + 24, 24):
        ox = (tx + off) % (W + 24) - 24
        cv2.line(img, (ox, gy), (ox, gy + int(GH * 0.30)), (55, 165, 75), 1)
    cv2.rectangle(img, (0, gy + int(GH * 0.30)), (W, H), (62, 140, 185), -1)
    cv2.rectangle(img, (0, gy + int(GH * 0.30)), (W, gy + int(GH * 0.35)), (50, 110, 155), -1)
    for tx in range(-12, W + 12, 12):
        ox = (tx + off // 2) % (W + 12) - 12
        cv2.circle(img, (ox, gy + int(GH * 0.11)), 3, (100, 210, 130), -1)


# ======================================================
#  BIRD
# ======================================================
def draw_bird(img, x, y, vy, frame, invincible):
    cx, cy = int(x), int(y)
    rot_deg = max(-25.0, min(85.0, vy * 5.0))

    if invincible > 0 and (invincible // 4) % 2 == 0:
        return

    wing_offset = int(math.sin(frame * 0.35) * 6)

    sz = 34
    buf = np.zeros((sz * 2, sz * 2, 4), np.uint8)

    def fill_ellipse(bx, by, rx, ry, color, alpha=255):
        cv2.ellipse(buf, (sz + bx, sz + by), (rx, ry), 0, 0, 360,
                    (color[0], color[1], color[2], alpha), -1)

    def fill_poly(pts, color, alpha=255):
        pts_arr = np.array([[sz + p[0], sz + p[1]] for p in pts], np.int32)
        cv2.fillPoly(buf, [pts_arr], (color[0], color[1], color[2], alpha))

    cv2.ellipse(buf, (sz + 2, sz + 17), (16, 5), 0, 0, 360, (0, 0, 0, 50), -1)
    wing_pts = [(-14, -2 + wing_offset), (-4, -14 + wing_offset), (0, 2)]
    fill_poly(wing_pts, (0, 130, 210))
    fill_poly([(-13, -1 + wing_offset), (-5, -11 + wing_offset), (-1, 1)], (30, 170, 230))
    fill_ellipse(0, 0, 15, 13, (0, 120, 220))
    fill_ellipse(0, 0, 13, 11, (50, 195, 255))
    fill_ellipse(-2, -4, 9, 7, (120, 230, 255))
    fill_ellipse(-4, -5, 5, 4, (200, 245, 255))
    fill_ellipse(4, 4, 7, 6, (240, 250, 255), 200)
    fill_ellipse(8, -4, 7, 7, (255, 255, 255))
    fill_ellipse(9, -3, 4, 4, (20, 20, 20))
    fill_ellipse(11, -5, 2, 2, (255, 255, 255))
    fill_poly([(11, -3), (20, 1), (11, 5)], (0, 140, 255))
    fill_poly([(11, 1), (20, 1), (11, 4)], (0, 80, 200))

    M = cv2.getRotationMatrix2D((sz, sz), -rot_deg, 1.0)
    buf_rot = cv2.warpAffine(buf, M, (sz * 2, sz * 2), flags=cv2.INTER_LINEAR)

    rx1 = cx - sz; rx2 = cx + sz
    ry1 = cy - sz; ry2 = cy + sz
    ix1 = max(0, rx1); ix2 = min(img.shape[1], rx2)
    iy1 = max(0, ry1); iy2 = min(img.shape[0], ry2)
    bx1 = ix1 - rx1; bx2 = bx1 + (ix2 - ix1)
    by1 = iy1 - ry1; by2 = by1 + (iy2 - iy1)

    if ix2 > ix1 and iy2 > iy1:
        alpha_ch = buf_rot[by1:by2, bx1:bx2, 3:4].astype(np.float32) / 255.0
        rgb_ch   = buf_rot[by1:by2, bx1:bx2, :3].astype(np.float32)
        bg       = img[iy1:iy2, ix1:ix2].astype(np.float32)
        blended  = rgb_ch * alpha_ch + bg * (1.0 - alpha_ch)
        img[iy1:iy2, ix1:ix2] = blended.astype(np.uint8)


# ======================================================
#  PIPE
# ======================================================
def draw_pipe(img, x, top_h, bot_y, W, H, GH, PW):
    CAP_H  = max(24, PW // 2)

    def draw_segment(seg_y, seg_h, is_bot):
        if seg_h <= 0:
            return
        x_end = x + PW
        for col in range(max(0, x), min(img.shape[1], x_end)):
            r = (col - x) / PW
            if   r < 0.10: c = (22, 88,  48)
            elif r < 0.28: c = (38, 160, 82)
            elif r < 0.55: c = (56, 200, 100)
            elif r < 0.78: c = (38, 155, 78)
            else:          c = (20, 80,  42)
            y1 = max(0, seg_y)
            y2 = min(img.shape[0], seg_y + seg_h)
            if y2 > y1:
                img[y1:y2, col] = c

        lx = max(0, x + 6)
        if lx < img.shape[1]:
            y1 = max(0, seg_y); y2 = min(img.shape[0], seg_y + seg_h)
            img[y1:y2, lx:min(img.shape[1], lx + 6)] = \
                (img[y1:y2, lx:min(img.shape[1], lx + 6)].astype(np.int16) + [0, 40, 20]).clip(0, 255).astype(np.uint8)

        dx = x_end - 8
        if 0 <= dx < img.shape[1]:
            y1 = max(0, seg_y); y2 = min(img.shape[0], seg_y + seg_h)
            img[y1:y2, max(0, dx):min(img.shape[1], dx + 8)] = \
                (img[y1:y2, max(0, dx):min(img.shape[1], dx + 8)].astype(np.int16) - [0, 25, 12]).clip(0, 255).astype(np.uint8)

        if is_bot:
            cap_y = seg_y
        else:
            cap_y = seg_y + seg_h - CAP_H

        cap_x = max(0, x - 5)
        cap_x2 = min(img.shape[1], x + PW + 5)
        cy1 = max(0, cap_y)
        cy2 = min(img.shape[0], cap_y + CAP_H)
        if cy2 > cy1 and cap_x2 > cap_x:
            for col in range(cap_x, cap_x2):
                r = (col - cap_x) / max(1, cap_x2 - cap_x)
                if   r < 0.10: cc = (18, 72,  40)
                elif r < 0.30: cc = (34, 148, 74)
                elif r < 0.58: cc = (52, 190, 96)
                elif r < 0.80: cc = (34, 142, 70)
                else:          cc = (16, 68,  36)
                img[cy1:cy2, col] = cc
            cv2.line(img, (cap_x, cy1 + 3), (cap_x2, cy1 + 3), (110, 240, 145), 2)
            cv2.rectangle(img, (cap_x, cy1), (cap_x2, cy2), (15, 62, 32), 1)

    draw_segment(0, top_h, False)
    draw_segment(bot_y, H - GH - bot_y, True)


def pipe_collides(pipe_x, top_h, bird_x, bird_y, PW, PG):
    br = 11
    in_x  = bird_x + br > pipe_x + 3 and bird_x - br < pipe_x + PW - 3
    in_top = bird_y - br < top_h
    in_bot = bird_y + br > top_h + PG
    return in_x and (in_top or in_bot)


# ======================================================
#  PARTICLES
# ======================================================
class Particle:
    __slots__ = ['x','y','vx','vy','r','life','maxl','col']
    def __init__(self, x, y, col, fast=False):
        a        = random.uniform(0, math.tau)
        s        = random.uniform(2, 7) * (1.8 if fast else 1.0)
        self.x   = float(x); self.y = float(y)
        self.vx  = math.cos(a) * s; self.vy = math.sin(a) * s - 3.0
        self.r   = random.randint(3, 7)
        self.life= random.randint(20, 45); self.maxl = self.life
        self.col = col

    def update(self):
        self.x += self.vx; self.y += self.vy; self.vy += 0.25; self.life -= 1

    def draw(self, img):
        a = self.life / self.maxl
        r = max(1, int(self.r * a))
        cv2.circle(img, (int(self.x), int(self.y)), r,
                   tuple(int(v * a) for v in self.col), -1)


# ======================================================
#  SCORE DISPLAY
# ======================================================
DIGITS = {
    0: [(2,0,16,3),(0,2,3,14),(17,2,3,14),(2,14,16,3),(0,16,3,14),(17,16,3,14),(2,28,16,3)],
    1: [(17,2,3,14),(17,16,3,14)],
    2: [(2,0,16,3),(17,2,3,14),(2,14,16,3),(0,16,3,14),(2,28,16,3)],
    3: [(2,0,16,3),(17,2,3,14),(2,14,16,3),(17,16,3,14),(2,28,16,3)],
    4: [(0,2,3,14),(17,2,3,14),(2,14,16,3),(17,16,3,14)],
    5: [(2,0,16,3),(0,2,3,14),(2,14,16,3),(17,16,3,14),(2,28,16,3)],
    6: [(2,0,16,3),(0,2,3,14),(2,14,16,3),(0,16,3,14),(17,16,3,14),(2,28,16,3)],
    7: [(2,0,16,3),(17,2,3,14),(17,16,3,14)],
    8: [(2,0,16,3),(0,2,3,14),(17,2,3,14),(2,14,16,3),(0,16,3,14),(17,16,3,14),(2,28,16,3)],
    9: [(2,0,16,3),(0,2,3,14),(17,2,3,14),(2,14,16,3),(17,16,3,14),(2,28,16,3)],
}

def draw_digit(img, d, ox, oy, scale=1.0):
    segs = DIGITS.get(d, DIGITS[0])
    for (sx, sy, sw, sh) in segs:
        x1 = ox + int(sx * scale)
        y1 = oy + int(sy * scale)
        x2 = x1 + max(2, int(sw * scale))
        y2 = y1 + max(2, int(sh * scale))
        cv2.rectangle(img, (x1+2, y1+2), (x2+2, y2+2), (0, 0, 0), -1)
        cv2.rectangle(img, (x1, y1), (x2, y2), (255, 255, 255), -1)

def draw_score(img, score, W):
    digits = [int(c) for c in str(score)]
    dw = int(22 * 1.2)
    total_w = len(digits) * dw
    ox = (W - total_w) // 2
    for i, d in enumerate(digits):
        draw_digit(img, d, ox + i * dw, 30, 1.1)


# ======================================================
#  UI PANEL
# ======================================================
def draw_panel(img, x, y, w, h, bg=(12, 15, 38), border=(255, 210, 0), alpha=0.85):
    ov = img.copy()
    cv2.rectangle(ov, (x, y), (x + w, y + h), bg, -1)
    cv2.addWeighted(ov, alpha, img, 1 - alpha, 0, img)
    cv2.rectangle(img, (x, y), (x + w, y + h), border, 2)

def center_text(img, text, cy, scale, color, thick=2, font=cv2.FONT_HERSHEY_DUPLEX):
    W = img.shape[1]
    (tw, _), _ = cv2.getTextSize(text, font, scale, thick)
    cv2.putText(img, text, ((W - tw) // 2, cy), font, scale, color, thick)

def draw_start_screen(img, frame, W, H):
    ov = img.copy()
    cv2.rectangle(ov, (0, 0), (W, H), (0, 0, 0), -1)
    cv2.addWeighted(ov, 0.45, img, 0.55, 0, img)

    pw = int(W * 0.70); ph = int(H * 0.58)
    px = (W - pw) // 2;  py = int(H * 0.18)
    draw_panel(img, px, py, pw, ph, (8, 12, 28), (50, 210, 255), 0.88)

    center_text(img, "FLAPPY BIRD", py + int(ph * 0.14),
                W / 600 * 1.7, (50, 210, 255), 4)
    center_text(img, "4 CU CHI - BAY LEN!", py + int(ph * 0.27),
                W / 600 * 0.80, (100, 255, 150), 2)

    items = [
        ("Nhay mat    ->  Bay len!",  (80,  220, 255)),
        ("Chi ngon tay ->  Bay len!", (100, 240, 200)),
        ("Ha mieng    ->  Bay len!",  (60,  200, 255)),
        ("Vo tay       ->  Bay len!", (255, 200,  80)),
    ]
    for i, (txt, col) in enumerate(items):
        y_pos = py + int(ph * (0.40 + i * 0.12))
        cv2.putText(img, txt, (px + int(pw * 0.12), y_pos),
                    cv2.FONT_HERSHEY_SIMPLEX, W / 1600 * 1.05, col, 2)

    if int(frame / 18) % 2 == 0:
        center_text(img, "[ CU CHI BAT KY  hoac  SPACE  de bat dau! ]",
                    py + ph - 18, W / 1700 * 0.72, (0, 255, 180), 1)

def draw_death_screen(img, score, best, frame, W, H):
    ov = img.copy()
    cv2.rectangle(ov, (0, 0), (W, H), (0, 0, 0), -1)
    cv2.addWeighted(ov, 0.60, img, 0.40, 0, img)

    pw = int(W * 0.62); ph = int(H * 0.46)
    px = (W - pw) // 2;  py = (H - ph) // 2
    draw_panel(img, px, py, pw, ph, (20, 5, 30), (50, 50, 220), 0.90)

    center_text(img, "GAME OVER",      py + int(ph * 0.22), W / 600 * 1.55, (60, 60, 230), 4)
    center_text(img, f"DIEM: {score}", py + int(ph * 0.47), W / 600 * 1.0,  (255, 255, 255), 2)
    center_text(img, f"KY LUC: {best}",py + int(ph * 0.64), W / 600 * 0.8,  (0, 210, 255), 2)

    if score == best > 0:
        center_text(img, "** KY LUC MOI !! **",
                    py + int(ph * 0.79), W / 600 * 0.82, (0, 255, 200), 2)

    if int(frame / 18) % 2 == 0:
        center_text(img, "[ CU CHI  hoac  SPACE  de choi lai ]",
                    py + ph - 18, W / 1700 * 0.72, (0, 255, 180), 1)

def draw_gesture_hud(img, label, W, H, cam_prev):
    if label:
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.72, 2)
        bx = 14; by = H - 90
        cv2.rectangle(img, (bx - 6, by - th - 10), (bx + tw + 10, by + 10), (0, 0, 0), -1)
        cv2.rectangle(img, (bx - 6, by - th - 10), (bx + tw + 10, by + 10), (0, 200, 255), 1)
        cv2.putText(img, label, (bx, by), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 255, 200), 2)

    if cam_prev is not None:
        ch, cw2 = cam_prev.shape[:2]
        px = W - cw2 - 14; py = H - ch - 14
        cv2.rectangle(img, (px - 3, py - 3), (px + cw2 + 3, py + ch + 3), (0, 200, 255), 2)
        img[py:py + ch, px:px + cw2] = cam_prev
        cv2.putText(img, "CAMERA", (px + 5, py + ch - 7),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 220, 255), 1)


# ======================================================
#  MAIN
# ======================================================
def main():
    print("==============================================")
    print("  FLAPPY BIRD - 4 CU CHI: NHAY MAT / NGON TAY / HA MIENG / VO TAY")
    print("==============================================")
    print("Dang khoi dong AI...")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Khong mo duoc camera!"); return
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 60)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    WIN_NAME = "Flappy Bird  [Q = Thoat]"
    cv2.namedWindow(WIN_NAME, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(WIN_NAME, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    time.sleep(0.3)
    info = cv2.getWindowImageRect(WIN_NAME)
    W = info[2] if info[2] > 200 else 1280
    H = info[3] if info[3] > 200 else 720
    print(f"Man hinh full: {W}x{H}")

    GH = int(H * GROUND_RATIO)
    PW = int(W * PIPE_W_RATIO)
    PG = int(H * PIPE_GAP_RATIO)
    BR = int(H * 0.038)
    CW = int(W * 0.18)
    CH = int(CW * 0.75)

    init_clouds(W)

    detector = GestureDetector()

    # ── QUAN TRONG: doi AI warm-up 1.5s de tranh trigger gia ngay khi khoi dong ──
    print("Dang warm-up AI (1.5s)...")
    time.sleep(1.5)
    # Xa sach moi trigger tich luy trong thoi gian warm-up
    detector.consume()
    print("AI OK! Thuc hien bat ky cu chi nao de bat dau!")

    def make_bird():
        return {'x': float(int(W * 0.18)), 'y': float(H // 2),
                'vy': 0.0, 'alive': True, 'invincible': 60}

    bird       = make_bird()
    pipes      = []
    particles  = []
    score      = 0
    best       = 0
    frame      = 0
    ptimer     = 0
    state      = 'waiting'
    # ── FIX: khoi dong voi restart_cd = 0, khong bat dau dem xuong ──
    # Sau khi consume() warm-up, state=waiting se cho dung cu chi moi
    restart_cd = 0
    gesture_lbl= ""
    cam_frame  = None

    tick = 1.0 / TARGET_FPS
    t0   = time.perf_counter()

    while True:
        now = time.perf_counter()

        ret, raw = cap.read()
        if ret:
            cam_frame = raw
            detector.feed(raw)

        do_flap = detector.consume()
        if do_flap:
            gesture_lbl = detector.label

        dbg = detector.debug_frame
        src = cv2.flip(dbg if dbg is not None else
                       (cam_frame if cam_frame is not None else
                        np.zeros((CH, CW, 3), np.uint8)), 1)
        cam_prev = cv2.resize(src, (CW, CH))

        img = np.zeros((H, W, 3), np.uint8)
        draw_background(img, frame, W, H, GH)

        # ── GAME LOGIC ──
        if state == 'playing':
            if do_flap and bird['invincible'] <= 0:
                bird['vy'] = FLAP_FORCE

            bird['vy'] += GRAVITY
            bird['vy']  = min(bird['vy'], MAX_FALL)
            bird['y']  += bird['vy']
            if bird['invincible'] > 0:
                bird['invincible'] -= 1

            if bird['y'] < BR:
                bird['y'] = BR; bird['vy'] = 0
            if bird['y'] > H - GH - BR:
                bird['y'] = H - GH - BR
                bird['alive'] = False
                state = 'dead'; best = max(best, score); restart_cd = 80
                for _ in range(28):
                    col = random.choice([(50, 50, 220), (0, 130, 255), (0, 200, 255)])
                    particles.append(Particle(bird['x'], bird['y'], col, True))

            ptimer += 1
            if ptimer >= PIPE_INTERVAL:
                ptimer = 0
                mg = int(H * 0.11)
                th = random.randint(mg, H - GH - PG - mg)
                pipes.append({'x': float(W + 10), 'top_h': th, 'scored': False})

            spd = PIPE_SPEED_BASE + score * 0.08
            for p in pipes:
                p['x'] -= spd
                if pipe_collides(p['x'], p['top_h'], bird['x'], bird['y'], PW, PG):
                    if bird['alive'] and bird['invincible'] <= 0:
                        bird['alive'] = False
                        state = 'dead'; best = max(best, score); restart_cd = 80
                        for _ in range(28):
                            col = random.choice([(50, 50, 200), (0, 100, 220), (0, 200, 255)])
                            particles.append(Particle(bird['x'], bird['y'], col, True))
                if not p['scored'] and p['x'] + PW < bird['x']:
                    p['scored'] = True; score += 1; best = max(best, score)
                    for _ in range(10):
                        particles.append(Particle(bird['x'], bird['y'] - 30,
                                                  (255, 255, 255)))

            pipes = [p for p in pipes if p['x'] + PW > -10]

        # ── VE PIPES ──
        for p in pipes:
            draw_pipe(img, int(p['x']), p['top_h'], p['top_h'] + PG, W, H, GH, PW)

        # ── VE DAT ──
        draw_ground(img, frame if state == 'playing' else 0, W, H, GH)

        # ── VE PARTICLES ──
        for pt in particles:
            pt.update(); pt.draw(img)
        particles = [p for p in particles if p.life > 0]

        # ── VE BIRD ──
        draw_bird(img, bird['x'], bird['y'], bird['vy'], frame, bird['invincible'])

        # ── DIEM ──
        if state in ('playing', 'dead'):
            draw_score(img, score, W)

        draw_gesture_hud(img, gesture_lbl, W, H, cam_prev)

        # ── OVERLAY MAN HINH ──
        if state == 'waiting':
            draw_start_screen(img, frame, W, H)
            # FIX: chi bat dau khi co cu chi THAT SU (do_flap=True trong frame nay)
            # Khong dung restart_cd dem xuong lien tuc - tranh tu dong bat dau
            if do_flap:
                state = 'playing'; bird = make_bird()
                pipes = []; particles = []; score = 0; frame = 0; ptimer = 0

        elif state == 'dead':
            draw_death_screen(img, score, best, frame, W, H)
            if restart_cd > 0:
                restart_cd -= 1
            elif do_flap:
                state = 'playing'; bird = make_bird()
                pipes = []; particles = []; score = 0; frame = 0; ptimer = 0

        # FPS counter
        dt = time.perf_counter() - now
        fps_v = int(1.0 / max(dt, 0.001))
        cv2.putText(img, f"FPS:{fps_v}", (14, H - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (80, 200, 80), 1)

        cv2.imshow(WIN_NAME, img)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), 27):
            break
        if key == ord(' '):
            if state == 'playing':
                bird['vy'] = FLAP_FORCE
                gesture_lbl = "SPACE - Bay len!"
            elif state == 'waiting':
                state = 'playing'; bird = make_bird()
                pipes = []; particles = []; score = 0; frame = 0; ptimer = 0
                restart_cd = 0
            elif state == 'dead' and restart_cd <= 0:
                state = 'playing'; bird = make_bird()
                pipes = []; particles = []; score = 0; frame = 0; ptimer = 0
                restart_cd = 0

        frame += 1
        elapsed = time.perf_counter() - now
        wait = tick - elapsed
        if wait > 0:
            time.sleep(wait)
        t0 = time.perf_counter()

    detector.stop()
    cap.release()
    cv2.destroyAllWindows()
    print(f"\nKy luc cua ban: {best} diem!")

if __name__ == "__main__":
    main()