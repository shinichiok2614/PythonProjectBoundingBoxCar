import cv2
import torch
import numpy as np
from ultralytics import YOLO

# =========================
# LOAD YOLO
# =========================
yolo = YOLO("yolov8n.pt")

# =========================
# LOAD DEPTH (MiDaS)
# =========================
midas = torch.hub.load("intel-isl/MiDaS", "MiDaS_small")
midas.eval()

transforms = torch.hub.load("intel-isl/MiDaS", "transforms")
transform = transforms.small_transform

device = "cuda" if torch.cuda.is_available() else "cpu"
midas.to(device)

# =========================
# CAMERA
# =========================
cap = cv2.VideoCapture(0)

print("🚀 Ground-locked 3D box running...")

def draw_box(frame, box, depth_map):
    x1,y1,x2,y2 = box

    # lấy depth tại chân xe
    foot_y = y2
    foot_x = (x1 + x2)//2

    d = depth_map[foot_y, foot_x]

    # scale theo depth
    scale = 1.0 / (d + 1e-6)

    height = int(120 * scale)

    # đáy
    p1 = (x1,y2)
    p2 = (x2,y2)
    p3 = (x2,y1)
    p4 = (x1,y1)

    # đỉnh (dịch lên theo depth)
    p1_t = (x1, y2 - height)
    p2_t = (x2, y2 - height)
    p3_t = (x2, y1 - height)
    p4_t = (x1, y1 - height)

    color = (0,255,0)

    # đáy
    cv2.polylines(frame, [np.array([p1,p2,p3,p4])], True, color, 2)

    # đỉnh
    cv2.polylines(frame, [np.array([p1_t,p2_t,p3_t,p4_t])], True, color, 2)

    # nối
    for a,b in zip([p1,p2,p3,p4],[p1_t,p2_t,p3_t,p4_t]):
        cv2.line(frame,a,b,color,2)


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
    depth_map = (depth_map - depth_map.min()) / (depth_map.max() - depth_map.min())

    # =========================
    # DETECT
    # =========================
    results = yolo(frame, conf=0.3, verbose=False)

    for r in results:
        if r.boxes is None:
            continue

        for box in r.boxes:
            if int(box.cls[0]) != 2:
                continue

            x1,y1,x2,y2 = map(int, box.xyxy[0])

            draw_box(frame, (x1,y1,x2,y2), depth_map)

    cv2.imshow("3D Ground Locked", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()