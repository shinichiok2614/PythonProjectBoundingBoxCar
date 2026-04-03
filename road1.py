import cv2
import numpy as np

cap = cv2.VideoCapture(0)

# 👇 CHỌN 4 ĐIỂM MẶT ĐẤT (phải chỉnh theo camera của bạn)
src_pts = np.float32([
    [200, 400],   # trái dưới
    [440, 400],   # phải dưới
    [300, 250],   # phải trên
    [180, 250]    # trái trên
])

# 👇 mặt phẳng chuẩn (bird-eye)
dst_pts = np.float32([
    [0, 300],
    [300, 300],
    [300, 0],
    [0, 0]
])

# ma trận biến đổi
M = cv2.getPerspectiveTransform(src_pts, dst_pts)
M_inv = cv2.getPerspectiveTransform(dst_pts, src_pts)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    h, w, _ = frame.shape

    # =========================
    # 🔄 BIẾN THÀNH TOP VIEW
    # =========================
    top_view = cv2.warpPerspective(frame, M, (300, 300))

    # =========================
    # 🟥 VẼ MẶT ĐẤT TRÊN "MẶT PHẲNG"
    # =========================
    ground = top_view.copy()

    # vẽ như Panda3D (mặt phẳng thật)
    cv2.rectangle(ground, (0, 0), (300, 300), (0, 0, 255), -1)

    # =========================
    # 🔙 MAP NGƯỢC LẠI CAMERA
    # =========================
    ground_back = cv2.warpPerspective(ground, M_inv, (w, h))

    # =========================
    # 🎯 OVERLAY
    # =========================
    mask = (ground_back[:, :, 2] > 100)

    frame[mask] = cv2.addWeighted(frame, 0.5, ground_back, 0.5, 0)[mask]

    # =========================
    # DEBUG: vẽ vùng chọn
    # =========================
    cv2.polylines(frame, [src_pts.astype(int)], True, (0,255,0), 2)

    cv2.imshow("Ground like Panda3D", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()