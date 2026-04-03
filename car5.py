import cv2
import numpy as np
from ultralytics import YOLO
import easyocr

# =========================
# CONFIG
# =========================
CAR_LENGTH = 4.5
CAR_WIDTH = 1.8
CAR_HEIGHT = 1.5

# =========================
# LOAD MODEL
# =========================
model = YOLO("yolov8n.pt")
reader = easyocr.Reader(['en'])  # OCR

cap = cv2.VideoCapture(0)

# =========================
# GROUND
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
# DRAW 3D BOX
# =========================
def draw_real_3d_box(frame, box):
    x1, y1, x2, y2 = box

    bottom = np.float32([
        [x1, y2],
        [x2, y2],
        [x2, y1],
        [x1, y1]
    ]).reshape(-1,1,2)

    top_view = cv2.perspectiveTransform(bottom, M)
    pts = top_view.reshape(-1,2)

    pixel_length = np.linalg.norm(pts[0] - pts[1])
    scale = pixel_length / CAR_LENGTH
    height_pixels = int(CAR_HEIGHT * scale)

    top_view_3d = top_view.copy()
    top_view_3d[:, :, 1] -= height_pixels

    bottom_back = cv2.perspectiveTransform(top_view, M_inv)
    top_back = cv2.perspectiveTransform(top_view_3d, M_inv)

    bottom_back = bottom_back.reshape(-1,2).astype(int)
    top_back = top_back.reshape(-1,2).astype(int)

    color = (0,255,0)

    cv2.polylines(frame, [bottom_back], True, color, 2)
    cv2.polylines(frame, [top_back], True, color, 2)

    for i in range(4):
        cv2.line(frame, tuple(bottom_back[i]), tuple(top_back[i]), color, 2)


# =========================
# DETECT LICENSE PLATE
# =========================
def read_plate(frame, box):
    x1, y1, x2, y2 = box

    # lấy vùng dưới xe (biển số thường ở đây)
    plate_y1 = int(y1 + (y2 - y1) * 0.6)
    plate_y2 = y2

    plate = frame[plate_y1:plate_y2, x1:x2]

    if plate.size == 0:
        return ""

    # xử lý ảnh
    gray = cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY)
    gray = cv2.bilateralFilter(gray, 11, 17, 17)

    # OCR
    results = reader.readtext(gray)

    if len(results) > 0:
        text = results[0][1]
        return text

    return ""


# =========================
# MAIN LOOP
# =========================
print("🚀 Car + 3D box + Plate OCR... ESC to exit")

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

            # vẽ 3D box
            draw_real_3d_box(frame, (x1,y1,x2,y2))

            # đọc biển số
            plate_text = read_plate(frame, (x1,y1,x2,y2))

            if plate_text:
                cv2.putText(frame, plate_text, (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7, (0,255,255), 2)

    # debug ground
    cv2.polylines(frame, [src_pts.astype(int)], True, (255,255,0), 2)

    cv2.imshow("🚗 3D Box + Plate OCR", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()