import cv2
from ultralytics import YOLO

# =========================
# LOAD MODEL
# =========================
model = YOLO("yolov8n.pt")

# =========================
# DRAW 3D BOX FUNCTION
# =========================
def draw_3d_box(frame, x1, y1, x2, y2):
    h, w = frame.shape[:2]

    # depth theo perspective (xe gần → lớn hơn)
    depth = int((y2 / h) * 80)

    # đáy
    p1 = (x1, y1)
    p2 = (x2, y1)
    p3 = (x2, y2)
    p4 = (x1, y2)

    # đỉnh (dịch lên + vào trong)
    p1_top = (x1 + depth, y1 - depth)
    p2_top = (x2 + depth, y1 - depth)
    p3_top = (x2 + depth, y2 - depth)
    p4_top = (x1 + depth, y2 - depth)

    color = (0, 255, 0)

    # đáy
    cv2.line(frame, p1, p2, color, 2)
    cv2.line(frame, p2, p3, color, 2)
    cv2.line(frame, p3, p4, color, 2)
    cv2.line(frame, p4, p1, color, 2)

    # đỉnh
    cv2.line(frame, p1_top, p2_top, color, 2)
    cv2.line(frame, p2_top, p3_top, color, 2)
    cv2.line(frame, p3_top, p4_top, color, 2)
    cv2.line(frame, p4_top, p1_top, color, 2)

    # nối cạnh
    cv2.line(frame, p1, p1_top, color, 2)
    cv2.line(frame, p2, p2_top, color, 2)
    cv2.line(frame, p3, p3_top, color, 2)
    cv2.line(frame, p4, p4_top, color, 2)


# =========================
# CAMERA
# =========================
cap = cv2.VideoCapture(0)

print("🚀 Running... ESC để thoát")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # detect
    results = model(frame, conf=0.3, verbose=False)

    for r in results:
        if r.boxes is None:
            continue

        for box in r.boxes:
            cls = int(box.cls[0])

            # chỉ lấy xe (class 2)
            if cls != 2:
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0])

            # vẽ hộp 3D
            draw_3d_box(frame, x1, y1, x2, y2)

            # label
            conf = float(box.conf[0])
            cv2.putText(frame, f"Car {conf:.2f}", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (0,255,0), 2)

    cv2.imshow("3D Car Box", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()