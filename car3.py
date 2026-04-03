import cv2
import numpy as np
from ultralytics import YOLO

# =========================
# CONFIG
# =========================
# kích thước xe thật (m)
CAR_LENGTH = 4.5
CAR_WIDTH = 1.8
CAR_HEIGHT = 1.5

# =========================
# LOAD MODEL
# =========================
model = YOLO("yolov8n.pt")
cap = cv2.VideoCapture(0)

# =========================
# GROUND (GIẢ ĐỊNH / chỉnh tay)
# =========================
src_pts = np.float32([
    [200, 400],
    [440, 400],
    [300, 250],
    [180, 250]
])

dst_pts = np.float32([
    [0, 300],
    [300, 300],
    [300, 0],
    [0, 0]
])

M = cv2.getPerspectiveTransform(src_pts, dst_pts)
M_inv = cv2.getPerspectiveTransform(dst_pts, src_pts)

# =========================
# DRAW 3D REAL SIZE
# =========================
def draw_real_3d_box(frame, box):
    x1, y1, x2, y2 = box

    # 4 điểm đáy trong ảnh
    bottom = np.float32([
        [x1, y2],
        [x2, y2],
        [x2, y1],
        [x1, y1]
    ]).reshape(-1,1,2)

    # sang top view
    top_view = cv2.perspectiveTransform(bottom, M)

    pts = top_view.reshape(-1,2)

    # chiều dài pixel trên ground
    pixel_length = np.linalg.norm(pts[0] - pts[1])
    pixel_width = np.linalg.norm(pts[1] - pts[2])

    # scale từ pixel → mét
    scale = pixel_length / CAR_LENGTH

    # chiều cao theo tỷ lệ thật
    height_pixels = int(CAR_HEIGHT * scale)

    # tạo đỉnh
    top_view_3d = top_view.copy()
    top_view_3d[:, :, 1] -= height_pixels

    # map ngược
    bottom_back = cv2.perspectiveTransform(top_view, M_inv)
    top_back = cv2.perspectiveTransform(top_view_3d, M_inv)

    bottom_back = bottom_back.reshape(-1,2).astype(int)
    top_back = top_back.reshape(-1,2).astype(int)

    color = (0,255,0)

    # đáy
    cv2.polylines(frame, [bottom_back], True, color, 2)

    # đỉnh
    cv2.polylines(frame, [top_back], True, color, 2)

    # nối cạnh
    for i in range(4):
        cv2.line(frame,
                 tuple(bottom_back[i]),
                 tuple(top_back[i]),
                 color, 2)

# =========================
# MAIN LOOP
# =========================
print("🚀 Real-size 3D box running... ESC to exit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame, conf=0.3, verbose=False)

    for r in results:
        if r.boxes is None:
            continue

        for box in r.boxes:
            if int(box.cls[0]) != 2:
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0])

            draw_real_3d_box(frame, (x1,y1,x2,y2))

    # debug ground
    cv2.polylines(frame, [src_pts.astype(int)], True, (255,255,0), 2)

    cv2.imshow("Real Size 3D Box", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()