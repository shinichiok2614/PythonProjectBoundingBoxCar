import cv2
import torch
import numpy as np
from ultralytics import YOLO
from torchvision import models, transforms

# =========================
# CONFIG
# =========================
CONF_THRESHOLD = 0.3
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# =========================
# LOAD YOLO (detect xe)
# =========================
yolo_model = YOLO("yolov8n.pt")

# =========================
# LOAD DEEPLAB (segment road)
# =========================
deeplab = models.segmentation.deeplabv3_resnet101(pretrained=True).to(DEVICE)
deeplab.eval()

# =========================
# PREPROCESS
# =========================
transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((520, 520)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# class road trong COCO-stuff ~ label 0–20
# nhưng DeepLab pretrained thường:
# 0 = background, 15 = person...
# 👉 road thường nằm trong "background-like"
# nên ta sẽ lấy vùng "flat area" bằng threshold

def get_road_mask(frame):
    h, w, _ = frame.shape

    input_tensor = transform(frame).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        output = deeplab(input_tensor)["out"][0]

    output = torch.argmax(output, dim=0).cpu().numpy()

    # resize về ảnh gốc
    output = cv2.resize(output.astype(np.uint8), (w, h))

    # =========================
    # 🎯 LỌC ROAD (heuristic)
    # =========================
    # road thường là vùng lớn + dưới ảnh
    mask = np.zeros_like(output, dtype=np.uint8)

    # lấy vùng dưới 60% ảnh
    mask[int(h*0.4):h, :] = 1

    # AND với segmentation (loại object lớn như người)
    road_mask = (output == 0).astype(np.uint8) * mask

    return road_mask


# =========================
# CAMERA
# =========================
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("❌ Không mở được camera")
    exit()

print(f"✅ Running PRO mode ({DEVICE})... ESC để thoát")

# =========================
# MAIN LOOP
# =========================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    h, w, _ = frame.shape

    # =========================
    # 🧠 ROAD SEGMENTATION
    # =========================
    road_mask = get_road_mask(frame)

    # =========================
    # 🚗 DETECT XE
    # =========================
    results = yolo_model(frame, conf=CONF_THRESHOLD, verbose=False)

    overlay = frame.copy()

    for r in results:
        if r.boxes is None:
            continue

        for box in r.boxes:
            cls = int(box.cls[0])

            if cls != 2:  # car
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0])

            # 🟩 vẽ xe
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)

            # =========================
            # 🎯 LẤY GROUND THẬT
            # =========================
            roi_y1 = y2
            roi_y2 = min(h, y2 + 200)

            car_region = np.zeros_like(road_mask)
            car_region[roi_y1:roi_y2, x1:x2] = 1

            ground = road_mask * car_region

            # =========================
            # 🟥 VẼ GROUND
            # =========================
            overlay[ground > 0] = (0, 0, 255)

    # blend
    frame = cv2.addWeighted(overlay, 0.4, frame, 0.6, 0)

    cv2.imshow("PRO - Real Ground Detection", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()