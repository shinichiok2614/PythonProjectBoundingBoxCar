import cv2
import torch
import numpy as np
from torchvision import models, transforms

# =========================
# LOAD DEEPLAB
# =========================
device = "cuda" if torch.cuda.is_available() else "cpu"
print(torch.cuda.is_available())
model = models.segmentation.deeplabv3_resnet101(pretrained=True).to(device)
model.eval()

transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((520, 520)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# =========================
# GET ROAD MASK
# =========================
def get_road_mask(frame):
    h, w, _ = frame.shape

    input_tensor = transform(frame).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(input_tensor)["out"][0]

    output = torch.argmax(output, dim=0).cpu().numpy()
    output = cv2.resize(output.astype(np.uint8), (w, h))

    # =========================
    # 🎯 FIX: lấy vùng "có khả năng là ground"
    # =========================

    # 1. chỉ lấy phần dưới ảnh
    mask_bottom = np.zeros_like(output)
    mask_bottom[int(h*0.5):h, :] = 1

    # 2. loại bỏ object lớn (xe, người)
    # các class object thường: 15 (person), 7 (car)...
    object_classes = [7, 15]

    object_mask = np.isin(output, object_classes).astype(np.uint8)

    # 3. ground = bottom AND NOT object
    road = mask_bottom * (1 - object_mask)

    return road

# =========================
# AUTO FIND GROUND POLYGON
# =========================
def find_ground_polygon(road_mask):
    h, w = road_mask.shape

    # tìm contour lớn nhất
    contours, _ = cv2.findContours(road_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return None

    largest = max(contours, key=cv2.contourArea)

    # approx polygon
    epsilon = 0.02 * cv2.arcLength(largest, True)
    approx = cv2.approxPolyDP(largest, epsilon, True)

    # nếu chưa đủ 4 điểm → dùng bounding box
    if len(approx) < 4:
        x, y, ww, hh = cv2.boundingRect(largest)
        return np.float32([
            [x, y+hh],
            [x+ww, y+hh],
            [x+ww, y],
            [x, y]
        ])

    pts = approx.reshape(-1, 2)

    # lấy 4 điểm ngoài cùng
    pts = pts[np.argsort(pts[:,1])]  # sort theo y

    top = pts[:2]
    bottom = pts[-2:]

    top = top[np.argsort(top[:,0])]
    bottom = bottom[np.argsort(bottom[:,0])]

    return np.float32([
        bottom[0],  # trái dưới
        bottom[1],  # phải dưới
        top[1],     # phải trên
        top[0]      # trái trên
    ])

# =========================
# CAMERA
# =========================
cap = cv2.VideoCapture(0)

print("✅ AUTO ground detection running... ESC để thoát")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    h, w, _ = frame.shape

    # =========================
    # 🧠 SEGMENT ROAD
    # =========================
    road_mask = get_road_mask(frame)

    # =========================
    # 🎯 FIND GROUND
    # =========================
    polygon = find_ground_polygon(road_mask)

    overlay = frame.copy()

    if polygon is not None:
        # =========================
        # 🔄 HOMOGRAPHY AUTO
        # =========================
        dst = np.float32([
            [0, 300],
            [300, 300],
            [300, 0],
            [0, 0]
        ])

        M = cv2.getPerspectiveTransform(polygon, dst)
        M_inv = cv2.getPerspectiveTransform(dst, polygon)

        # warp
        top = cv2.warpPerspective(frame, M, (300, 300))

        # vẽ mặt đất như Panda3D
        ground = top.copy()
        cv2.rectangle(ground, (0,0), (300,300), (0,0,255), -1)

        # map ngược
        ground_back = cv2.warpPerspective(ground, M_inv, (w, h))

        mask = (ground_back[:,:,2] > 100)
        overlay[mask] = ground_back[mask]

        # vẽ polygon debug
        cv2.polylines(frame, [polygon.astype(int)], True, (0,255,0), 2)

    # blend
    frame = cv2.addWeighted(overlay, 0.4, frame, 0.6, 0)
    cv2.imshow("road_mask", road_mask * 255)
    cv2.imshow("AUTO Ground (AI + Perspective)", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()