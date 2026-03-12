"""
╔══════════════════════════════════════════════════════╗
║   🍉  FRUIT NINJA  —  CHÉM HOA QUẢ BẰNG TAY!       ║
╠══════════════════════════════════════════════════════╣
║  Cài đặt:  pip install opencv-python mediapipe numpy ║
╠══════════════════════════════════════════════════════╣
║  LUẬT:                                               ║
║  - Di chuyển tay/ngón = chém                        ║
║  - Hoa quả chém trúng = +điểm                       ║
║  - Hoa quả tung lên rồi RƠI XUỐNG ĐẤT = -1 mạng   ║
║  - Bom chém trúng = -1 mạng                         ║
║  - Bom rơi xuống đất = KHÔNG trừ mạng               ║
║  - SPACE để bắt đầu / chơi lại                      ║
╚══════════════════════════════════════════════════════╝
"""

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_tasks_python
from mediapipe.tasks.python import vision as mp_tasks_vision
import math, random, time, os, urllib.request, threading, collections

# ══════════════════════════════════════════════════════
#  TỰ ĐỘNG TẢI MODEL
# ══════════════════════════════════════════════════════
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
HAND_MODEL = os.path.join(SCRIPT_DIR, "hand_landmarker.task")
if not os.path.exists(HAND_MODEL):
    print("Dang tai hand_landmarker.task...")
    urllib.request.urlretrieve(
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
        HAND_MODEL)
    print("OK!")

# ══════════════════════════════════════════════════════
#  HẰNG SỐ
# ══════════════════════════════════════════════════════
TARGET_FPS    = 60
MAX_LIVES     = 3
FRUIT_RADIUS  = 44
BOMB_RADIUS   = 40
SLASH_LEN     = 22
SLASH_THRESH  = 18
WARMUP_FRAMES = 90

FRUITS_DATA = [
    {"name":"Dua Hau",  "body":(34,139,34),   "shine":(80,220,80),   "stripe":(20,100,20)},
    {"name":"Cam",      "body":(0,130,255),    "shine":(60,200,255),  "stripe":(0,90,200)},
    {"name":"Tao Do",   "body":(20,20,200),    "shine":(80,80,255),   "stripe":(10,10,140)},
    {"name":"Kiwi",     "body":(15,110,25),    "shine":(50,180,50),   "stripe":(8,70,15)},
    {"name":"Dao",      "body":(80,130,255),   "shine":(180,210,255), "stripe":(50,90,200)},
    {"name":"Xoai",     "body":(0,165,255),    "shine":(40,220,255),  "stripe":(0,120,200)},
    {"name":"Nho",      "body":(160,40,120),   "shine":(220,100,200), "stripe":(110,20,80)},
    {"name":"Chuoi",    "body":(0,200,240),    "shine":(80,240,255),  "stripe":(0,150,190)},
]

# ══════════════════════════════════════════════════════
#  BACKGROUND — Phong cảnh đêm Nhật Bản
# ══════════════════════════════════════════════════════
def make_background(H, W):
    bg = np.zeros((H, W, 3), np.uint8)

    # Bầu trời gradient — xanh tím đêm
    for row in range(H):
        t = row / H
        b = int(55  - t * 20)
        g = int(15  + t * 10)
        r = int(8   + t * 5)
        bg[row] = (b, g, r)

    # Mặt trăng
    moon_cx = int(W * 0.80)
    moon_cy = int(H * 0.17)
    moon_r  = int(min(H, W) * 0.072)
    # Vầng sáng
    for gr in range(moon_r + 55, moon_r, -5):
        a = 0.035 * (1 - (gr - moon_r) / 55)
        ov = bg.copy()
        cv2.circle(ov, (moon_cx, moon_cy), gr, (220, 235, 255), -1)
        cv2.addWeighted(ov, a, bg, 1-a, 0, bg)
    cv2.circle(bg, (moon_cx, moon_cy), moon_r, (245, 248, 255), -1)
    cv2.circle(bg, (moon_cx - moon_r//4, moon_cy - moon_r//4),
               moon_r//3, (230, 238, 252), -1)
    cv2.circle(bg, (moon_cx + moon_r//3, moon_cy + moon_r//5),
               moon_r//5, (225, 232, 248), -1)
    cv2.circle(bg, (moon_cx, moon_cy), moon_r, (200, 215, 240), 1)

    # Sao
    rng = random.Random(99)
    for _ in range(140):
        sx = rng.randint(0, W)
        sy = rng.randint(0, int(H * 0.62))
        sr = rng.choices([1,1,2], [6,3,1])[0]
        br = rng.randint(140, 255)
        cv2.circle(bg, (sx, sy), sr, (br, br, br), -1)

    # Núi xa — silhouette tím tối
    m_far_pts = [
        (0, H), (0, int(H*0.60)),
        (int(W*0.10), int(H*0.36)), (int(W*0.22), int(H*0.50)),
        (int(W*0.35), int(H*0.28)), (int(W*0.48), int(H*0.46)),
        (int(W*0.60), int(H*0.32)), (int(W*0.73), int(H*0.48)),
        (int(W*0.85), int(H*0.38)), (int(W*0.95), int(H*0.52)),
        (W, int(H*0.44)), (W, H),
    ]
    cv2.fillPoly(bg, [np.array(m_far_pts, np.int32)], (32, 20, 50))

    # Núi gần — xanh tối hơn
    m_near_pts = [
        (0, H), (0, int(H*0.70)),
        (int(W*0.07), int(H*0.54)), (int(W*0.16), int(H*0.63)),
        (int(W*0.28), int(H*0.47)), (int(W*0.40), int(H*0.58)),
        (int(W*0.52), int(H*0.44)), (int(W*0.65), int(H*0.56)),
        (int(W*0.78), int(H*0.43)), (int(W*0.90), int(H*0.55)),
        (W, int(H*0.48)), (W, H),
    ]
    cv2.fillPoly(bg, [np.array(m_near_pts, np.int32)], (18, 38, 25))

    # Mặt đất
    ground_y = int(H * 0.83)
    cv2.rectangle(bg, (0, ground_y), (W, H), (10, 28, 14), -1)
    # Viền cỏ
    cv2.rectangle(bg, (0, ground_y), (W, ground_y + int(H*0.025)), (16, 52, 22), -1)
    cv2.rectangle(bg, (0, ground_y - 2), (W, ground_y + 3), (25, 75, 30), -1)

    # Cây tre
    def draw_bamboo(bx, bh, thick, base_y):
        top_y = base_y - bh
        node_col = (12, 62, 18)
        # Thân chính
        for col_off in range(-thick//2, thick//2+1):
            shade = max(5, 18 - abs(col_off) * 3)
            cv2.line(bg, (bx+col_off, base_y), (bx+col_off, top_y),
                     (shade, shade+40, shade+5), 1)
        # Đốt
        seg = bh // 6
        for s in range(1, 6):
            ny = base_y - s * seg
            cv2.ellipse(bg, (bx, ny), (thick+4, 6), 0, 0, 180, node_col, 2)
            cv2.line(bg, (bx-thick-4, ny), (bx+thick+4, ny), node_col, 2)
        # Lá
        leaf_col = (10, 55, 15)
        leaves = [(-22, top_y+15,-35), (20, top_y+8, 30),
                  (-16, top_y+45,-22), (18, top_y+38, 25),
                  (-28, top_y+72,-40), (24, top_y+65, 38)]
        for lx, ly, la in leaves:
            cv2.ellipse(bg, (bx+lx, ly), (20, 7), la, 0, 360, leaf_col, -1)
            cv2.ellipse(bg, (bx+lx, ly), (20, 7), la, 0, 360, (8,45,12), 1)

    bamboo_specs = [
        (int(W*0.03), int(H*0.56), 7),
        (int(W*0.08), int(H*0.50), 6),
        (int(W*0.13), int(H*0.48), 5),
        (int(W*0.87), int(H*0.52), 6),
        (int(W*0.92), int(H*0.58), 7),
        (int(W*0.97), int(H*0.46), 5),
    ]
    for bx, bh, bt in bamboo_specs:
        draw_bamboo(bx, bh, bt, ground_y)

    # Ánh trăng phản chiếu
    ov = bg.copy()
    cv2.ellipse(ov, (moon_cx, ground_y+4), (int(W*0.07), int(H*0.018)),
                0, 0, 360, (180, 210, 255), -1)
    cv2.addWeighted(ov, 0.08, bg, 0.92, 0, bg)

    # Lớp sương mờ dưới đất
    fog = bg.copy()
    cv2.rectangle(fog, (0, ground_y - int(H*0.04)), (W, ground_y + int(H*0.05)),
                  (30, 60, 40), -1)
    cv2.addWeighted(fog, 0.12, bg, 0.88, 0, bg)

    return bg, ground_y


# ══════════════════════════════════════════════════════
#  HAND TRACKER
# ══════════════════════════════════════════════════════
class HandTracker:
    def __init__(self):
        self._lock      = threading.Lock()
        self._cam_frame = None
        self._points    = []
        self._running   = True
        self._start_ms  = int(time.monotonic() * 1000)
        self._warmup    = WARMUP_FRAMES
        self._debug_vis = None

        self._det = mp_tasks_vision.HandLandmarker.create_from_options(
            mp_tasks_vision.HandLandmarkerOptions(
                base_options=mp_tasks_python.BaseOptions(model_asset_path=HAND_MODEL),
                running_mode=mp_tasks_vision.RunningMode.VIDEO,
                num_hands=2,
                min_hand_detection_confidence=0.55,
                min_hand_presence_confidence=0.50,
                min_tracking_confidence=0.50))

        threading.Thread(target=self._loop, daemon=True).start()

    def feed(self, bgr):
        with self._lock: self._cam_frame = bgr.copy()

    @property
    def points(self):
        with self._lock: return list(self._points)

    @property
    def is_warming_up(self):
        with self._lock: return self._warmup > 0

    @property
    def warmup_progress(self):
        with self._lock: return 1.0 - self._warmup / WARMUP_FRAMES

    @property
    def debug_vis(self):
        with self._lock:
            return self._debug_vis.copy() if self._debug_vis is not None else None

    def stop(self): self._running = False

    def _loop(self):
        CONN = [(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),
                (5,9),(9,10),(10,11),(11,12),(9,13),(13,14),(14,15),
                (15,16),(13,17),(17,18),(18,19),(19,20),(0,17)]
        while self._running:
            with self._lock: frame = self._cam_frame
            if frame is None: time.sleep(0.012); continue
            h, w  = frame.shape[:2]
            rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            ts_ms  = int(time.monotonic()*1000) - self._start_ms + 1
            vis    = frame.copy()
            pts_all = []
            try:
                res = self._det.detect_for_video(mp_img, ts_ms)
                for hlms in res.hand_landmarks:
                    for lm in hlms: pts_all.append((lm.x, lm.y))
                    px = [(int(lm.x*w), int(lm.y*h)) for lm in hlms]
                    for a, b in CONN: cv2.line(vis, px[a], px[b], (0,220,120), 2)
                    for i, p in enumerate(px):
                        cv2.circle(vis, p, 5 if i in (4,8,12,16,20) else 3,
                                   (0,60,255) if i==0 else (0,255,150), -1)
            except Exception: pass
            with self._lock:
                if self._warmup > 0: self._warmup -= 1; self._points = []
                else: self._points = pts_all
                self._debug_vis = vis
            time.sleep(0.006)


# ══════════════════════════════════════════════════════
#  VẬT THỂ — HOA QUẢ / BOM
# ══════════════════════════════════════════════════════
class FruitObj:
    def __init__(self, W, H, ground_y, is_bomb=False):
        self.W = W; self.H = H; self.ground_y = ground_y
        self.is_bomb  = is_bomb
        self.radius   = BOMB_RADIUS if is_bomb else FRUIT_RADIUS
        self.sliced   = False
        self.alive    = True
        # went_up: đã từng bay lên (vy<0) rồi bắt đầu rơi -> nếu chạm đất = miss
        self.went_up  = False
        self.missed   = False   # chỉ set True cho hoa quả (không phải bom)

        margin = int(W * 0.12)
        self.x = float(random.randint(margin, W - margin))
        self.y = float(H + self.radius + 10)

        vy_frac    = random.uniform(0.020, 0.030)
        self.vx    = random.uniform(-4.0, 4.0)
        self.vy    = -H * vy_frac
        self.grav  = H * 0.00048
        self.rot   = random.uniform(0, 360)
        self.rsped = random.uniform(-5, 5)

        if is_bomb:
            self.data = None
        else:
            self.data = random.choice(FRUITS_DATA)

        self.pieces = []

    def update(self):
        self.vy   += self.grav
        self.x    += self.vx
        self.y    += self.vy
        self.rot  += self.rsped

        # Ghi nhận đã bay lên
        if self.vy < 0:
            self.went_up = True

        if self.sliced:
            for p in self.pieces:
                p['x'] += p['vx']; p['y'] += p['vy']
                p['vy'] += 0.45;   p['life'] -= 1
            self.pieces = [p for p in self.pieces if p['life'] > 0]
            if not self.pieces:
                self.alive = False
            return

        # Kiểm tra chạm đất sau khi đã lên cao:
        # -> Hoa quả: set missed=True (game sẽ trừ mạng)
        # -> Bom: chỉ set alive=False (không trừ mạng)
        if self.went_up and self.vy > 0:
            if self.y >= self.ground_y - self.radius * 0.5:
                if not self.is_bomb:
                    self.missed = True   # trừ mạng
                self.alive = False       # xóa khỏi danh sách
                return

        # Rơi ra ngoài viền màn hình
        if self.y > self.H + self.radius * 4:
            self.alive = False

    def draw(self, img):
        cx, cy = int(self.x), int(self.y)
        r = self.radius

        # Vẽ mảnh vỡ
        if self.sliced:
            for p in self.pieces:
                if p['life'] <= 0: continue
                al = p['life'] / p['max_life']
                off = np.array([int(p['x']), int(p['y'])], np.int32)
                pts_m = np.array(p['pts'], np.int32) + off
                ov = img.copy()
                cv2.fillPoly(ov, [pts_m], p['color'])
                cv2.addWeighted(ov, al*0.88, img, 1-al*0.88, 0, img)
            return

        if cy < -r-20 or cy > img.shape[0]+r+20: return

        # ── VẼ BOM ──
        if self.is_bomb:
            # Thân bom
            cv2.circle(img, (cx, cy), r, (18, 18, 18), -1)
            cv2.circle(img, (cx, cy), r, (75, 75, 75), 2)
            # Highlight
            cv2.circle(img, (cx-r//3, cy-r//3), r//3, (50, 50, 50), -1)
            cv2.circle(img, (cx-r//3-3, cy-r//3-3), r//8, (80, 80, 80), -1)
            # Ngòi
            fx = cx + r - 4; fy = cy - r + 4
            cv2.line(img, (fx, fy), (fx+14, fy-18), (55, 90, 150), 3)
            cv2.line(img, (fx+14, fy-18), (fx+20, fy-12), (55, 90, 150), 3)
            # Lửa ngòi
            sx = fx+20; sy = fy-12
            cv2.circle(img, (sx, sy), 7, (0,130,255), -1)
            cv2.circle(img, (sx, sy), 4, (0,220,255), -1)
            for sa in range(0, 360, 45):
                ex = int(sx + math.cos(math.radians(sa))*10)
                ey = int(sy + math.sin(math.radians(sa))*10)
                cv2.line(img, (sx,sy),(ex,ey),(0,160,255),1)
            cv2.putText(img,"BOMB",(cx-26,cy+7),cv2.FONT_HERSHEY_SIMPLEX,0.50,(25,25,255),2)
            return

        # ── VẼ HOA QUẢ ──
        body   = self.data["body"]
        shine  = self.data["shine"]
        stripe = self.data["stripe"]

        cv2.circle(img, (cx, cy), r, body, -1)

        # Vân xoay
        ar = math.radians(self.rot)
        for i in range(3):
            a2 = ar + i * (math.pi*2/3)
            ex = int(cx + math.cos(a2)*r*0.82)
            ey = int(cy + math.sin(a2)*r*0.82)
            cv2.line(img, (cx,cy),(ex,ey), stripe, 2)

        # Highlight
        hx = cx - r//3; hy = cy - r//3
        cv2.circle(img, (hx, hy), r//3, shine, -1)
        cv2.circle(img, (hx-3, hy-3), r//8, (245,255,255), -1)

        # Viền
        cv2.circle(img, (cx,cy), r, tuple(max(0,v-50) for v in body), 2)

        # Cuống
        stx = cx + int(math.cos(ar - math.pi/2)*r)
        sty = cy + int(math.sin(ar - math.pi/2)*r)
        cv2.line(img, (cx, cy-r), (stx, sty-8), (10,70,18), 2)

    def slice(self):
        self.sliced = True
        n = 7
        for i in range(n):
            ang = (360/n)*i + random.uniform(-20,20)
            rad = math.radians(ang)
            r   = self.radius
            pts = np.array([
                [0,0],
                [int(math.cos(rad)*r*1.2), int(math.sin(rad)*r*1.2)],
                [int(math.cos(rad+0.7)*r*0.9), int(math.sin(rad+0.7)*r*0.9)],
            ], np.int32)
            spd = random.uniform(4,10)
            col = (self.data["shine"] if self.data and i%2==0
                   else (self.data["body"] if self.data else (80,80,80)))
            self.pieces.append({
                'pts': pts, 'x': self.x, 'y': self.y,
                'vx': math.cos(rad)*spd + self.vx*0.4,
                'vy': math.sin(rad)*spd + self.vy*0.2 - 2,
                'color': col,
                'life': random.randint(25,45), 'max_life': 38,
            })

    def check_slash(self, trail_px):
        if self.sliced or not self.alive: return False
        if len(trail_px) < 2: return False
        cx, cy = self.x, self.y
        r = self.radius * 0.88
        for i in range(len(trail_px)-1):
            x1,y1 = trail_px[i]; x2,y2 = trail_px[i+1]
            dx = x2-x1; dy = y2-y1
            if dx==0 and dy==0:
                d = math.hypot(x1-cx, y1-cy)
            else:
                t = max(0,min(1,((cx-x1)*dx+(cy-y1)*dy)/(dx*dx+dy*dy)))
                d = math.hypot(x1+t*dx-cx, y1+t*dy-cy)
            if d < r: return True
        return False


# ══════════════════════════════════════════════════════
#  PARTICLES
# ══════════════════════════════════════════════════════
class Particle:
    __slots__ = ['x','y','vx','vy','r','life','maxl','col']
    def __init__(self, x, y, col):
        a = random.uniform(0,math.tau); s = random.uniform(3,10)
        self.x=float(x); self.y=float(y)
        self.vx=math.cos(a)*s; self.vy=math.sin(a)*s-5
        self.r=random.randint(4,9)
        self.life=random.randint(25,50); self.maxl=self.life; self.col=col
    def update(self): self.x+=self.vx; self.y+=self.vy; self.vy+=0.35; self.life-=1
    def draw(self, img):
        a=self.life/self.maxl; r2=max(1,int(self.r*a))
        cv2.circle(img,(int(self.x),int(self.y)),r2,tuple(int(v*a) for v in self.col),-1)


# ══════════════════════════════════════════════════════
#  SCORE POPUP
# ══════════════════════════════════════════════════════
class ScorePopup:
    def __init__(self,x,y,text,color):
        self.x=float(x); self.y=float(y)
        self.text=text; self.color=color
        self.life=55; self.maxl=55; self.vy=-2.2
    def update(self): self.y+=self.vy; self.vy*=0.93; self.life-=1
    def draw(self, img):
        a=self.life/self.maxl; c=tuple(int(v*a) for v in self.color)
        sc=0.85+a*0.55
        (tw,_),_=cv2.getTextSize(self.text,cv2.FONT_HERSHEY_DUPLEX,sc,2)
        cv2.putText(img,self.text,(int(self.x-tw//2)+2,int(self.y)+2),
                    cv2.FONT_HERSHEY_DUPLEX,sc,(0,0,0),3)
        cv2.putText(img,self.text,(int(self.x-tw//2),int(self.y)),
                    cv2.FONT_HERSHEY_DUPLEX,sc,c,2)


# ══════════════════════════════════════════════════════
#  VẼ TRAIL CHÉM
# ══════════════════════════════════════════════════════
def draw_slash_trail(img, trail):
    if len(trail) < 2: return
    n = len(trail)
    for i in range(1, n):
        a   = i / n
        t0  = trail[i-1]; t1 = trail[i]
        thk = max(1, int(a*9))
        # Lớp ngoài xanh mờ
        cv2.line(img,(int(t0[0]),int(t0[1])),(int(t1[0]),int(t1[1])),
                 (int(80*a),int(160*a),int(255*a)), thk+6)
        # Lõi trắng sáng
        cv2.line(img,(int(t0[0]),int(t0[1])),(int(t1[0]),int(t1[1])),
                 (int(220*a),int(240*a),int(255*a)), thk)
    if trail:
        tx,ty = int(trail[-1][0]),int(trail[-1][1])
        cv2.circle(img,(tx,ty),12,(100,180,255),-1)
        cv2.circle(img,(tx,ty),8,(200,230,255),-1)
        cv2.circle(img,(tx,ty),4,(255,255,255),-1)


# ══════════════════════════════════════════════════════
#  VẼ MẠNG SỐNG
# ══════════════════════════════════════════════════════
def draw_lives(img, lives, W):
    for i in range(MAX_LIVES):
        cx = W - 54 - i*56
        cy = 44
        filled = i < lives
        r = 13
        c_out = (0,55,185) if filled else (45,45,45)
        c_in  = (0,85,255) if filled else (65,65,65)
        c_hi  = (70,155,255) if filled else (85,85,85)
        cv2.circle(img,(cx-r+2,cy-4),r,c_out,-1)
        cv2.circle(img,(cx+r-2,cy-4),r,c_out,-1)
        cv2.fillPoly(img,[np.array([[cx-r*2+2,cy],[cx,cy+r*2],[cx+r*2-2,cy],[cx,cy-r]],np.int32)],c_out)
        cv2.circle(img,(cx-r+2,cy-4),r-2,c_in,-1)
        cv2.circle(img,(cx+r-2,cy-4),r-2,c_in,-1)
        cv2.fillPoly(img,[np.array([[cx-r*2+4,cy+1],[cx,cy+r*2-1],[cx+r*2-4,cy+1],[cx,cy-r+2]],np.int32)],c_in)
        if filled:
            cv2.circle(img,(cx-r//2,cy-7),r//3,c_hi,-1)


# ══════════════════════════════════════════════════════
#  VẼ ĐIỂM SỐ
# ══════════════════════════════════════════════════════
def draw_score_ui(img, score, combo, W):
    txt = str(score)
    (tw,_),_ = cv2.getTextSize(txt,cv2.FONT_HERSHEY_DUPLEX,2.4,3)
    sx = (W-tw)//2
    cv2.putText(img,txt,(sx+3,80),cv2.FONT_HERSHEY_DUPLEX,2.4,(0,0,0),7)
    cv2.putText(img,txt,(sx,77),cv2.FONT_HERSHEY_DUPLEX,2.4,(255,255,255),3)
    if combo >= 2:
        ctxt = f"COMBO x{combo}!"
        col  = (0,200,255) if combo<5 else (0,80,255)
        (cw,_),_=cv2.getTextSize(ctxt,cv2.FONT_HERSHEY_DUPLEX,1.1,2)
        cv2.putText(img,ctxt,((W-cw)//2+2,118),cv2.FONT_HERSHEY_DUPLEX,1.1,(0,0,0),4)
        cv2.putText(img,ctxt,((W-cw)//2,115),cv2.FONT_HERSHEY_DUPLEX,1.1,col,2)


# ══════════════════════════════════════════════════════
#  MÀN HÌNH CHỜ
# ══════════════════════════════════════════════════════
def draw_start_screen(img, W, H, fn, warming_up, warmup_prog, best):
    ov=img.copy(); cv2.rectangle(ov,(0,0),(W,H),(0,0,0),-1)
    cv2.addWeighted(ov,0.48,img,0.52,0,img)

    pw=int(W*0.65); ph=int(H*0.60)
    px=(W-pw)//2;   py=(H-ph)//2
    ov2=img.copy()
    cv2.rectangle(ov2,(px,py),(px+pw,py+ph),(8,5,18),-1)
    cv2.addWeighted(ov2,0.88,img,0.12,0,img)
    cv2.rectangle(img,(px,py),(px+pw,py+ph),(0,160,255),2)
    cv2.rectangle(img,(px+2,py+2),(px+pw-2,py+ph-2),(0,70,130),1)

    title="FRUIT NINJA"
    (tw,_),_=cv2.getTextSize(title,cv2.FONT_HERSHEY_DUPLEX,2.2,3)
    cv2.putText(img,title,((W-tw)//2+3,py+int(ph*0.20)+3),cv2.FONT_HERSHEY_DUPLEX,2.2,(0,0,0),6)
    cv2.putText(img,title,((W-tw)//2,py+int(ph*0.20)),cv2.FONT_HERSHEY_DUPLEX,2.2,(0,180,255),3)

    sub="DI CHUYEN TAY DE CHEM HOA QUA!"
    (sw,_),_=cv2.getTextSize(sub,cv2.FONT_HERSHEY_SIMPLEX,0.78,2)
    cv2.putText(img,sub,((W-sw)//2,py+int(ph*0.36)),cv2.FONT_HERSHEY_SIMPLEX,0.78,(0,255,180),2)

    rules = [
        ("Chem trung hoa qua   =  +diem",    (80,230,80)),
        ("Chem trung BOMB      =  -1 mang!", (80,80,255)),
        ("Hoa qua roi xuong dat =  -1 mang!",(100,200,255)),
        ("BOMB roi xuong dat   =  an toan!", (140,140,140)),
    ]
    for i,(rtxt,rcol) in enumerate(rules):
        ry = py+int(ph*(0.48+i*0.10))
        # Dot màu
        dot_col = rcol
        cv2.circle(img,(px+int(pw*0.09), ry-5), 5, dot_col, -1)
        cv2.putText(img,rtxt,(px+int(pw*0.12),ry),cv2.FONT_HERSHEY_SIMPLEX,0.60,rcol,1)

    if best>0:
        btxt=f"KY LUC: {best}"
        (bw,_),_=cv2.getTextSize(btxt,cv2.FONT_HERSHEY_SIMPLEX,0.75,2)
        cv2.putText(img,btxt,((W-bw)//2,py+int(ph*0.90)),cv2.FONT_HERSHEY_SIMPLEX,0.75,(255,210,0),2)

    if warming_up:
        bx=px+int(pw*0.08); bw2=int(pw*0.84); bh2=22; by=py+ph-38
        cv2.rectangle(img,(bx,by),(bx+bw2,by+bh2),(14,12,32),-1)
        cv2.rectangle(img,(bx,by),(bx+bw2,by+bh2),(0,130,200),1)
        fw=int(bw2*min(warmup_prog,1.0))
        if fw>2: cv2.rectangle(img,(bx,by),(bx+fw,by+bh2),(0,195,105),-1)
        cv2.putText(img,f"Dang khoi dong AI... {int(warmup_prog*100)}%",
                    (bx+8,by+bh2-5),cv2.FONT_HERSHEY_SIMPLEX,0.50,(175,255,205),1)
    else:
        if (fn//20)%2==0:
            ht="[ SPACE hoac DI CHUYEN TAY de bat dau ]"
            (hw,_),_=cv2.getTextSize(ht,cv2.FONT_HERSHEY_SIMPLEX,0.60,1)
            cv2.putText(img,ht,((W-hw)//2,py+ph-12),cv2.FONT_HERSHEY_SIMPLEX,0.60,(0,255,170),1)


# ══════════════════════════════════════════════════════
#  MÀN HÌNH GAME OVER
# ══════════════════════════════════════════════════════
def draw_gameover(img, W, H, score, best, fn):
    ov=img.copy(); cv2.rectangle(ov,(0,0),(W,H),(0,0,0),-1)
    cv2.addWeighted(ov,0.68,img,0.32,0,img)

    pw=int(W*0.58); ph=int(H*0.50)
    px=(W-pw)//2;   py=(H-ph)//2
    ov2=img.copy()
    cv2.rectangle(ov2,(px,py),(px+pw,py+ph),(15,4,25),-1)
    cv2.addWeighted(ov2,0.92,img,0.08,0,img)
    cv2.rectangle(img,(px,py),(px+pw,py+ph),(0,0,200),2)
    cv2.rectangle(img,(px+2,py+2),(px+pw-2,py+ph-2),(28,0,75),1)

    go="GAME OVER"
    (gw,_),_=cv2.getTextSize(go,cv2.FONT_HERSHEY_DUPLEX,2.2,3)
    cv2.putText(img,go,((W-gw)//2+3,py+int(ph*0.26)+3),cv2.FONT_HERSHEY_DUPLEX,2.2,(0,0,0),7)
    cv2.putText(img,go,((W-gw)//2,py+int(ph*0.26)),cv2.FONT_HERSHEY_DUPLEX,2.2,(28,28,225),3)

    st=f"DIEM: {score}"
    (sw,_),_=cv2.getTextSize(st,cv2.FONT_HERSHEY_DUPLEX,1.3,2)
    cv2.putText(img,st,((W-sw)//2,py+int(ph*0.52)),cv2.FONT_HERSHEY_DUPLEX,1.3,(255,255,255),2)

    bt=f"KY LUC: {best}"
    (bw,_),_=cv2.getTextSize(bt,cv2.FONT_HERSHEY_DUPLEX,0.92,2)
    cv2.putText(img,bt,((W-bw)//2,py+int(ph*0.70)),cv2.FONT_HERSHEY_DUPLEX,0.92,(0,210,255),2)

    if score==best and best>0:
        nt="** KY LUC MOI !! **"
        (nw,_),_=cv2.getTextSize(nt,cv2.FONT_HERSHEY_SIMPLEX,0.90,2)
        cv2.putText(img,nt,((W-nw)//2,py+int(ph*0.85)),cv2.FONT_HERSHEY_SIMPLEX,0.90,(0,255,200),2)

    if (fn//22)%2==0:
        rt="[ SPACE de choi lai ]"
        (rw,_),_=cv2.getTextSize(rt,cv2.FONT_HERSHEY_SIMPLEX,0.68,1)
        cv2.putText(img,rt,((W-rw)//2,py+ph-14),cv2.FONT_HERSHEY_SIMPLEX,0.68,(0,255,170),1)


# ══════════════════════════════════════════════════════
#  CAMERA PREVIEW
# ══════════════════════════════════════════════════════
def draw_cam(img, vis, W, H):
    if vis is None: return
    ph=int(H*0.19); pw=int(ph*4//3)
    r=cv2.resize(vis,(pw,ph)); r=cv2.flip(r,1)
    x=W-pw-10; y=H-ph-10
    ov=img.copy()
    cv2.rectangle(ov,(x-5,y-5),(x+pw+5,y+ph+5),(0,0,0),-1)
    cv2.addWeighted(ov,0.45,img,0.55,0,img)
    img[y:y+ph, x:x+pw] = r
    cv2.rectangle(img,(x-2,y-2),(x+pw+2,y+ph+2),(0,175,255),2)
    cv2.putText(img,"CAM",(x+5,y+ph-6),cv2.FONT_HERSHEY_SIMPLEX,0.38,(0,200,255),1)


# ══════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════
def main():
    print("=" * 52)
    print("  FRUIT NINJA — DI CHUYEN TAY DE CHEM!")
    print("=" * 52)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened(): print("Khong mo duoc camera!"); return
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 60)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    WIN = "Fruit Ninja  [Q = Thoat]"
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(WIN, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    time.sleep(0.3)
    info = cv2.getWindowImageRect(WIN)
    W = info[2] if info[2] > 200 else 1280
    H = info[3] if info[3] > 200 else 720
    print(f"Man hinh: {W}x{H}")

    bg, ground_y = make_background(H, W)
    tracker = HandTracker()

    def reset():
        return {
            'score': 0, 'lives': MAX_LIVES,
            'fruits': [], 'particles': [], 'popups': [],
            'spawn_t': 0, 'spawn_i': 58,
            'combo': 0, 'combo_t': 0, 'frame': 0,
        }

    G        = reset()
    state    = 'waiting'
    best     = 0
    frame_ui = 0
    slash    = collections.deque(maxlen=SLASH_LEN)
    tick     = 1.0 / TARGET_FPS

    while True:
        t0 = time.perf_counter()

        ret, raw = cap.read()
        if ret: tracker.feed(raw)

        # Tính trail chém từ đầu ngón tay
        pts_norm = tracker.points
        pts_px   = [(int((1-nx)*W), int(ny*H)) for nx,ny in pts_norm]

        tips_now = []
        for hi in range(len(pts_norm)//21):
            base = hi * 21
            for ti in [4, 8, 12, 16, 20]:
                idx = base + ti
                if idx < len(pts_px): tips_now.append(pts_px[idx])

        if tips_now:
            ax = int(sum(p[0] for p in tips_now)/len(tips_now))
            ay = int(sum(p[1] for p in tips_now)/len(tips_now))
            if slash:
                dist = math.hypot(ax-slash[-1][0], ay-slash[-1][1])
                if dist >= SLASH_THRESH:
                    slash.append((ax,ay))
                elif dist < 4:
                    slash.popleft()
            else:
                slash.append((ax,ay))
        else:
            if slash: slash.popleft()

        img   = bg.copy()
        trail = list(slash)

        # ══ PLAYING ══
        if state == 'playing':
            G['frame'] += 1
            G['combo_t'] = max(0, G['combo_t']-1)
            if G['combo_t'] == 0: G['combo'] = 0

            # Spawn
            G['spawn_t'] += 1
            if G['spawn_t'] >= G['spawn_i']:
                G['spawn_t'] = 0
                n = random.choices([1,2,3], weights=[50,35,15])[0]
                for _ in range(n):
                    G['fruits'].append(FruitObj(W,H,ground_y, is_bomb=random.random()<0.14))
                G['spawn_i'] = max(28, 58-G['score']//3)

            # Update + kiểm tra
            next_fruits = []
            for f in G['fruits']:
                f.update()

                # Chém
                if not f.sliced and f.alive and f.check_slash(trail):
                    f.slice()
                    if f.is_bomb:
                        # Bom bị chém -> -1 mạng
                        G['lives'] = max(0, G['lives']-1)
                        G['combo'] = 0; G['combo_t'] = 0
                        G['popups'].append(ScorePopup(int(f.x),int(f.y)-45,
                                                       "-1 MANG!", (35,35,250)))
                        for _ in range(28):
                            G['particles'].append(Particle(f.x,f.y,(35,35,200)))
                            G['particles'].append(Particle(f.x,f.y,(0,90,255)))
                    else:
                        # Hoa quả -> +điểm
                        G['combo'] += 1; G['combo_t'] = 50
                        pts = G['combo'] if G['combo']>=2 else 1
                        G['score'] += pts; best = max(best,G['score'])
                        lbl = f"+{pts}" if pts==1 else f"+{pts} COMBO!"
                        col = (0,200,255) if pts>1 else (80,255,80)
                        G['popups'].append(ScorePopup(int(f.x),int(f.y)-45,lbl,col))
                        for _ in range(15):
                            G['particles'].append(Particle(f.x,f.y,f.data["shine"]))
                            G['particles'].append(Particle(f.x,f.y,f.data["body"]))

                # Hoa quả rơi xuống đất (missed=True) -> -1 mạng
                if f.missed:
                    G['lives'] = max(0, G['lives']-1)
                    G['popups'].append(ScorePopup(int(f.x), ground_y-35,
                                                   "ROI MAT!", (100,200,255)))
                    # Hiệu ứng nhỏ
                    for _ in range(6):
                        G['particles'].append(Particle(f.x, ground_y, f.data["body"]))

                if f.alive:
                    next_fruits.append(f)

            G['fruits'] = next_fruits

            for p in G['particles']: p.update()
            G['particles'] = [p for p in G['particles'] if p.life>0]
            for p in G['popups']:    p.update()
            G['popups'] = [p for p in G['popups'] if p.life>0]

            # Vẽ đất
            cv2.line(img,(0,ground_y),(W,ground_y),(35,90,45),2)

            for f in G['fruits']:    f.draw(img)
            for p in G['particles']: p.draw(img)
            for p in G['popups']:    p.draw(img)

            draw_slash_trail(img, trail)
            draw_score_ui(img, G['score'], G['combo'], W)
            draw_lives(img, G['lives'], W)

            fps_v = int(1.0/max(time.perf_counter()-t0,0.001))
            cv2.putText(img,f"FPS:{fps_v}",(14,H-12),
                        cv2.FONT_HERSHEY_SIMPLEX,0.50,(55,195,55),1)

            if G['lives'] <= 0:
                state='dead'; best=max(best,G['score'])

        # ══ WAITING ══
        elif state == 'waiting':
            wup  = tracker.is_warming_up
            prog = tracker.warmup_progress
            draw_start_screen(img, W, H, frame_ui, wup, prog, best)
            if not wup and tips_now and len(slash) >= 3:
                state='playing'; G=reset(); slash.clear()

        # ══ DEAD ══
        elif state == 'dead':
            cv2.line(img,(0,ground_y),(W,ground_y),(35,90,45),2)
            for f in G['fruits']:    f.update(); f.draw(img)
            for p in G['particles']: p.update(); p.draw(img)
            G['particles'] = [p for p in G['particles'] if p.life>0]
            draw_gameover(img, W, H, G['score'], best, frame_ui)

        draw_cam(img, tracker.debug_vis, W, H)
        cv2.imshow(WIN, img)
        frame_ui += 1

        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'),27): break
        if key == ord(' '):
            if state=='waiting' and not tracker.is_warming_up:
                state='playing'; G=reset(); slash.clear()
            elif state=='dead':
                state='playing'; G=reset(); slash.clear()

        wt = tick - (time.perf_counter()-t0)
        if wt > 0: time.sleep(wt)

    tracker.stop()
    cap.release()
    cv2.destroyAllWindows()
    print(f"\nKy luc: {best} diem!")

if __name__ == "__main__":
    main()