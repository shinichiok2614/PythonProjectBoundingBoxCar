import cv2
import numpy as np
from ultralytics import YOLO

# =========================
# CONFIG
# =========================
MODEL_PATH = "yolov8n.pt"
CAMERA_INDEX = 0
CONF_THRESHOLD = 0.3

# độ mở perspective (càng lớn càng loe ra)
EXPAND_RATIO = 0.6
GROUND_HEIGHT = 120

# =========================
# LOAD MODEL
# =========================
model = YOLO(MODEL_PATH)

cap = cv2.VideoCapture(CAMERA_INDEX)

if not cap.isOpened():
    print("❌ Không mở được camera")
    exit()

print("✅ Running... ESC để thoát")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    h, w, _ = frame.shape

    results = model(frame, conf=CONF_THRESHOLD, verbose=False)

    overlay = frame.copy()

    for r in results:
        if r.boxes is None:
            continue

        for box in r.boxes:
            cls = int(box.cls[0])

            # chỉ lấy car
            if cls != 2:
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0])

            # =========================
            # 🟩 VẼ XE
            # =========================
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)

            # =========================
            # 🟥 TÍNH POLYGON MẶT ĐẤT
            # =========================

            car_width = x2 - x1
            expand = int(car_width * EXPAND_RATIO)

            # 4 điểm polygon (hình thang)
            p1 = (x1, y2)  # trái trên
            p2 = (x2, y2)  # phải trên

            p3 = (min(w, x2 + expand), min(h, y2 + GROUND_HEIGHT))  # phải dưới
            p4 = (max(0, x1 - expand), min(h, y2 + GROUND_HEIGHT))  # trái dưới

            polygon = np.array([p1, p2, p3, p4], dtype=np.int32)

            # =========================
            # 🟥 VẼ MẶT ĐẤT
            # =========================
            cv2.fillPoly(overlay, [polygon], (0, 0, 255))

    # =========================
    # BLEND (trong suốt)
    # =========================
    alpha = 0.3
    frame = cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0)

    cv2.imshow("Ground Perspective", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()