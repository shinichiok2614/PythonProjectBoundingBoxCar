import cv2
import torch
import numpy as np
from ultralytics import YOLO

# =========================
# LOAD YOLO
# =========================
yolo = YOLO("yolov8n.pt")

# =========================
# LOAD MiDaS (DEPTH)
# =========================
device = "cuda" if torch.cuda.is_available() else "cpu"

midas = torch.hub.load(
    "intel-isl/MiDaS",
    "MiDaS_small",
    trust_repo=True
)
midas.to(device)
midas.eval()

transforms = torch.hub.load("intel-isl/MiDaS", "transforms", trust_repo=True)
transform = transforms.small_transform

# =========================
# DRAW 3D BOX (FIXED)
# =========================
def draw_3d_box(frame, box, depth_map):
    x1, y1, x2, y2 = box
    h, w = frame.shape[:2]

    # =========================
    # 🎯 CHỈ LẤY CHÂN XE (FIX LỖI)
    # =========================
    foot_h = int((y2 - y1) * 0.25)

    bx1 = x1
    bx2 = x2
    by1 = y2 - foot_h
    by2 = y2

    # =========================
    # 📏 LẤY DEPTH TẠI CHÂN XE
    # =========================
    cx = int((bx1 + bx2) / 2)
    cy = by2

    if cx >= w or cy >= h:
        return

    d = depth_map[cy, cx]

    # tránh lỗi chia 0
    d = np.clip(d, 0.05, 1.0)

    # =========================
    # 📐 TÍNH CHIỀU CAO
    # =========================
    height = int(120 * (1.0 / d))

    # clamp cho đẹp
    height = np.clip(height, 20, 200)

    # =========================
    # 📦 4 ĐIỂM ĐÁY (CHỈ CHÂN XE)
    # =========================
    p1 = (bx1, by1)
    p2 = (bx2, by1)
    p3 = (bx2, by2)
    p4 = (bx1, by2)

    # =========================
    # 📦 4 ĐIỂM ĐỈNH
    # =========================
    p1_t = (p1[0], p1[1] - height)
    p2_t = (p2[0], p2[1] - height)
    p3_t = (p3[0], p3[1] - height)
    p4_t = (p4[0], p4[1] - height)

    color = (0, 255, 0)

    # đáy
    cv2.polylines(frame, [np.array([p1, p2, p3, p4])], True, color, 2)

    # đỉnh
    cv2.polylines(frame, [np.array([p1_t, p2_t, p3_t, p4_t])], True, color, 2)

    # nối cạnh
    for a, b in zip([p1, p2, p3, p4], [p1_t, p2_t, p3_t, p4_t]):
        cv2.line(frame, a, b, color, 2)


# =========================
# CAMERA
# =========================
cap = cv2.VideoCapture(0)

print("🚀 Running (GPU nếu có)... ESC để thoát")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # =========================
    # DEPTH
    # =========================
    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    inp = transform(img).to(device)

    with torch.no_grad():
        depth = midas(inp)
        depth = torch.nn.functional.interpolate(
            depth.unsqueeze(1),
            size=frame.shape[:2],
            mode="bicubic",
            align_corners=False
        ).squeeze()

    depth_map = depth.cpu().numpy()

    # normalize
    depth_map = (depth_map - depth_map.min()) / (depth_map.max() - depth_map.min() + 1e-6)

    # =========================
    # DETECT XE
    # =========================
    results = yolo(frame, conf=0.3, verbose=False)

    for r in results:
        if r.boxes is None:
            continue

        for box in r.boxes:
            if int(box.cls[0]) != 2:
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0])

            # vẽ 3D box
            draw_3d_box(frame, (x1, y1, x2, y2), depth_map)

    cv2.imshow("🚗 3D Ground Locked Box", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()