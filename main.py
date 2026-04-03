import cv2
from ultralytics import YOLO

# =========================
# CONFIG
# =========================
MODEL_PATH = "yolov8n.pt"   # tự download lần đầu
CAMERA_INDEX = 0            # 0 = webcam
GROUND_HEIGHT = 40          # độ dày vùng đất
CONF_THRESHOLD = 0.3        # độ tin cậy tối thiểu

# =========================
# LOAD MODEL
# =========================
model = YOLO(MODEL_PATH)

# =========================
# OPEN CAMERA
# =========================
cap = cv2.VideoCapture(CAMERA_INDEX)

if not cap.isOpened():
    print("❌ Không mở được camera")
    exit()

print("✅ Đang chạy... Nhấn ESC để thoát")

# =========================
# MAIN LOOP
# =========================
while True:
    ret, frame = cap.read()
    if not ret:
        print("❌ Không đọc được frame")
        break

    # =========================
    # DETECT OBJECT
    # =========================
    results = model(frame, conf=CONF_THRESHOLD, verbose=False)

    # =========================
    # DRAW RESULT
    # =========================
    for r in results:
        if r.boxes is None:
            continue

        for box in r.boxes:
            cls = int(box.cls[0])
            conf = float(box.conf[0])

            # class 2 = car
            if cls == 2:
                x1, y1, x2, y2 = map(int, box.xyxy[0])

                # 🟩 Vẽ bounding box
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

                # 🏷 label
                label = f"Car {conf:.2f}"
                cv2.putText(frame, label, (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                            (0, 255, 0), 2)

                # 🟥 Vẽ mặt đất dưới xe (overlay cho đẹp)
                overlay = frame.copy()

                ground_y1 = y2
                ground_y2 = min(y2 + GROUND_HEIGHT, frame.shape[0])

                cv2.rectangle(
                    overlay,
                    (x1, ground_y1),
                    (x2, ground_y2),
                    (0, 0, 255),
                    -1
                )

                # blend (làm trong suốt)
                alpha = 0.3
                frame = cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0)

    # =========================
    # SHOW
    # =========================
    cv2.imshow("Car Detection - Simple", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == 27:  # ESC
        break

# =========================
# CLEANUP
# =========================
cap.release()
cv2.destroyAllWindows()