import cv2
import torch
import numpy as np
from ultralytics import YOLO
from torchvision import models, transforms

# =========================
# CONFIG
# =========================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CONF = 0.3
FRAME_SKIP = 3        # giảm tải
RESIZE_W = 640

# =========================
# LOAD MODELS
# =========================
yolo = YOLO("yolov8n.pt")

deeplab = models.segmentation.deeplabv3_mobilenet_v3_large(pretrained=True).to(DEVICE)
deeplab.eval()

transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((256, 256)),   # giảm size cho nhanh
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

# =========================
# ROAD SEGMENTATION
# =========================
def get_road_mask(frame):
    h, w, _ = frame.shape

    inp = transform(frame).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        out = deeplab(inp)["out"][0]

    out = torch.argmax(out, dim=0).cpu().numpy()
    out = cv2.resize(out.astype(np.uint8), (w, h))

    # 🎯 heuristic ground
    mask_bottom = np.zeros_like(out)
    mask_bottom[int(h*0.5):h, :] = 1

    object_classes = [7, 15]  # car, person
    object_mask = np.isin(out, object_classes).astype(np.uint8)

    road = mask_bottom * (1 - object_mask)

    return road

# =========================
# FIND POLYGON
# =========================
def find_ground_polygon(mask):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    c = max(contours, key=cv2.contourArea)

    epsilon = 0.02 * cv2.arcLength(c, True)
    approx = cv2.approxPolyDP(c, epsilon, True)

    if len(approx) < 4:
        x,y,w,h = cv2.boundingRect(c)
        return np.float32([
            [x, y+h],
            [x+w, y+h],
            [x+w, y],
            [x, y]
        ])

    pts = approx.reshape(-1,2)
    pts = pts[np.argsort(pts[:,1])]

    top = pts[:2]
    bottom = pts[-2:]

    top = top[np.argsort(top[:,0])]
    bottom = bottom[np.argsort(bottom[:,0])]

    return np.float32([bottom[0], bottom[1], top[1], top[0]])

# =========================
# CAMERA
# =========================
cap = cv2.VideoCapture(0)

frame_count = 0
road_mask = None
polygon = None

print(f"🚀 Running on {DEVICE}... ESC to exit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # resize cho nhanh
    h0, w0 = frame.shape[:2]
    scale = RESIZE_W / w0
    frame = cv2.resize(frame, (RESIZE_W, int(h0*scale)))
    h, w = frame.shape[:2]

    frame_count += 1

    # =========================
    # 🛣 ROAD (skip frame)
    # =========================
    if frame_count % FRAME_SKIP == 0:
        road_mask = get_road_mask(frame)
        polygon = find_ground_polygon(road_mask)

    overlay = frame.copy()

    # =========================
    # 🚗 DETECT CAR
    # =========================
    results = yolo(frame, conf=CONF, verbose=False)

    for r in results:
        if r.boxes is None:
            continue

        for box in r.boxes:
            if int(box.cls[0]) != 2:
                continue

            x1,y1,x2,y2 = map(int, box.xyxy[0])

            # vẽ xe
            cv2.rectangle(frame, (x1,y1),(x2,y2),(0,255,0),2)

            # =========================
            # 🎯 GROUND = road ∩ dưới xe
            # =========================
            if road_mask is not None:
                roi = np.zeros_like(road_mask)
                roi[y2:min(h,y2+200), x1:x2] = 1

                ground = road_mask * roi
                overlay[ground > 0] = (0,0,255)

    # =========================
    # 📐 PERSPECTIVE
    # =========================
    if polygon is not None:
        dst = np.float32([
            [0,300],
            [300,300],
            [300,0],
            [0,0]
        ])

        M = cv2.getPerspectiveTransform(polygon, dst)
        M_inv = cv2.getPerspectiveTransform(dst, polygon)

        top = cv2.warpPerspective(frame, M, (300,300))

        # vẽ mặt phẳng (giống Panda3D)
        ground_plane = top.copy()
        cv2.rectangle(ground_plane,(0,0),(300,300),(0,0,255),-1)

        back = cv2.warpPerspective(ground_plane, M_inv, (w,h))

        mask = back[:,:,2] > 100
        overlay[mask] = back[mask]

        cv2.polylines(frame, [polygon.astype(int)], True, (255,255,0), 2)

    # blend
    frame = cv2.addWeighted(overlay, 0.4, frame, 0.6, 0)

    cv2.imshow("🚗 PRO Ground AI", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()