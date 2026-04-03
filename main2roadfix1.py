import cv2
import numpy as np
from ultralytics import YOLO

# =========================
# CONFIG
# =========================
MODEL_PATH = "yolov8n-seg.pt"
CONF_THRESHOLD = 0.3

# =========================
# LOAD MODEL
# =========================
model = YOLO(MODEL_PATH)

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("❌ Không mở được camera")
    exit()

print("✅ Running segmentation... ESC để thoát")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    h, w, _ = frame.shape

    results = model(frame, conf=CONF_THRESHOLD, verbose=False)

    overlay = frame.copy()

    for r in results:
        boxes = r.boxes
        masks = r.masks

        if boxes is None or masks is None:
            continue

        mask_data = masks.data.cpu().numpy()

        for i, box in enumerate(boxes):
            cls = int(box.cls[0])

            # chỉ lấy xe
            if cls != 2:
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0])

            # =========================
            # 🟩 VẼ XE
            # =========================
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)

            # =========================
            # 🧠 LẤY MASK LIÊN QUAN
            # =========================
            mask = mask_data[i]  # mask của object đó
            mask = (mask > 0.5).astype(np.uint8)

            # resize mask về đúng size frame
            mask = cv2.resize(mask, (w, h))

            # =========================
            # 🎯 CHỈ LẤY PHẦN DƯỚI XE
            # =========================
            ground_mask = np.zeros_like(mask)

            # vùng quan tâm: dưới đáy xe
            roi_y1 = y2
            roi_y2 = min(h, y2 + 150)

            ground_mask[roi_y1:roi_y2, x1:x2] = mask[roi_y1:roi_y2, x1:x2]

            # =========================
            # 🟥 VẼ GROUND THẬT
            # =========================
            overlay[ground_mask > 0] = (0, 0, 255)

    # blend
    alpha = 0.4
    frame = cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0)

    cv2.imshow("AI Ground Segmentation", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()