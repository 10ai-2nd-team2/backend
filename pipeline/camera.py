"""02: 단일 이미지 + 방 치수 → 카메라 파라미터 복원 (정면 구도 전용)."""
import numpy as np
import cv2
from PIL import Image

from pipeline.geometry import extract_floor_mask, build_intrinsics


# ============================================================
# 모델 로딩 (앱 시작 시 1회, 전역 로드)
# ============================================================

def load_models():
    """무거운 모델들을 로드해서 반환. 앱 시작 시 1회 호출."""
    from transformers import pipeline as hf_pipeline
    from perspective2d import PerspectiveFields

    seg_model = hf_pipeline(
        task="image-segmentation",
        model="facebook/mask2former-swin-large-ade-semantic",
        device=0,
    )
    pf_model = PerspectiveFields('Paramnet-360Cities-edina-centered').eval().cuda()
    return {"seg": seg_model, "pf": pf_model}


# ============================================================
# 내부 헬퍼
# ============================================================

def _line_intersection(d1, p1, d2, p2):
    A = np.array([d1, -d2]).T
    b = p2 - p1
    t = np.linalg.solve(A, b)
    return p1 + t[0] * d1 


def _find_inner_corners(floor_mask):
    """안쪽 벽 라인 ∩ 좌/우 벽 라인 교차점 = 코너 (프레임 밖이어도 OK)."""
    mask_bin = floor_mask.astype(np.uint8)
    contours, _ = cv2.findContours(mask_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    floor_contour = max(contours, key=cv2.contourArea).reshape(-1, 2)

    # 각 열의 최상단 y = 바닥 상단 경계선
    W_img = mask_bin.shape[1]
    ys, xs = np.where(mask_bin > 0)
    top_y = np.full(W_img, np.iinfo(np.int64).max, dtype=np.int64)
    np.minimum.at(top_y, xs, ys)
    valid = np.where(top_y < np.iinfo(np.int64).max)[0]
    xs_v, ys_v = valid, top_y[valid]

    # 중앙 40%로 안쪽 벽 라인 피팅
    n = len(xs_v)
    mid = slice(int(n * 0.3), int(n * 0.7))

    def fit(px, py):
        pts = np.stack([px, py], axis=1).astype(np.float32)
        vx, vy, x0, y0 = cv2.fitLine(pts, cv2.DIST_L2, 0, 0.01, 0.01).flatten()
        return np.array([vx, vy]), np.array([x0, y0])

    d_mid, p_mid = fit(xs_v[mid], ys_v[mid])

    slope = d_mid[1] / d_mid[0]
    y_pred = p_mid[1] + slope * (xs_v - p_mid[0])
    dev = ys_v - y_pred
    mid_std = dev[mid].std()
    threshold = max(3 * mid_std, 6.0)

    center_idx = int(n * 0.5)
    off_line = dev > threshold

    # mid 범위 밖에서, "연속 10점 이상" 벗어난 첫 지점부터를 좌/우 벽으로 인정
    def find_break(idx_range):
        run = 0
        for i in idx_range:
            if off_line[i]:
                run += 1
                if run >= 10:
                    return i - 9
            else:
                run = 0
        return None

    left_break = find_break(range(mid.start - 1, -1, -1))
    right_break = find_break(range(mid.stop, n))

    if left_break is None or right_break is None:
        raise ValueError("좌/우 벽 라인을 찾지 못했습니다.")

    left_side = slice(0, left_break)
    right_side = slice(right_break, n)

    # print(f"[corners] threshold={threshold:.2f}, left_break_x={xs_v[left_break]}, "
    #       f"right_break_x={xs_v[right_break]}")

    d_l, p_l = fit(xs_v[left_side], ys_v[left_side])
    d_r, p_r = fit(xs_v[right_side], ys_v[right_side])

    inner_left = _line_intersection(d_mid, p_mid, d_l, p_l)
    inner_right = _line_intersection(d_mid, p_mid, d_r, p_r)
    return floor_contour, inner_left, inner_right


def _collect_wall_pts(contour, corner, side, bottom_cut):
    """corner에서 아래로 내려가는 벽-바닥 경계 점 수집."""
    sel = []
    for p in contour:
        if p[1] >= bottom_cut:
            continue
        if p[1] < corner[1] - 5:
            continue
        if side == 'left' and p[0] <= corner[0] + 30:
            sel.append(p)
        if side == 'right' and p[0] >= corner[0] - 30:
            sel.append(p)
    return np.array(sel)


def _fit_line(points):
    vx, vy, x0, y0 = cv2.fitLine(points.astype(np.float32), cv2.DIST_L2, 0, 0.01, 0.01).flatten()
    return np.array([vx, vy]), np.array([x0, y0])


def _pixel_ray(px, py, K_inv):
    r = K_inv @ np.array([px, py, 1.0])
    return r / np.linalg.norm(r)


def _ray_floor_hit(ray, normal, cam_height):
    t = cam_height / np.dot(normal, ray)
    return ray * t


# ============================================================
# 메인 함수
# ============================================================

def estimate_camera(image, room_width, room_depth, models):
    """
    이미지 + 방 치수 → 카메라 파라미터 dict.

    image: PIL.Image (RGB) 또는 경로
    room_width, room_depth: 방 실제 가로/깊이 (m)
    models: load_models() 결과
    반환: cam_params dict
    """
    if isinstance(image, str):
        image = Image.open(image).convert('RGB')
    W, H = image.size
    img_np = np.array(image)

    # 1) 바닥 마스크
    segments = models["seg"](image)
    floor_mask = extract_floor_mask(segments)
    if floor_mask is None:
        raise ValueError("바닥 라벨을 찾지 못했습니다.")

    # 2) 카메라 intrinsics (PerspectiveFields → vfov → K)
    pred = models["pf"].inference(img_bgr=img_np[:, :, ::-1])
    vfov_deg = float(pred['pred_vfov'])
    K, fx, fy, cx, cy = build_intrinsics(vfov_deg, W, H)
    K_inv = np.linalg.inv(K)

    # 3) 안쪽 코너 + 좌우 벽선 → 깊이 소실점
    floor_contour, inner_left, inner_right = _find_inner_corners(floor_mask)
    bottom_cut = H - 8
    left_pts = _collect_wall_pts(floor_contour, inner_left, 'left', bottom_cut)
    right_pts = _collect_wall_pts(floor_contour, inner_right, 'right', bottom_cut)
    # print(f"[wall_pts] left={len(left_pts)}, right={len(right_pts)}")
    left_dir, left_pt = _fit_line(left_pts)
    right_dir, right_pt = _fit_line(right_pts)
    vp_depth = _line_intersection(left_dir, left_pt, right_dir, right_pt)

    # ── 디버그 1) 바닥 마스크 단독 ──
    # _fm = img_np.copy()
    # _fm[floor_mask] = (_fm[floor_mask] * 0.5 + np.array([0, 128, 0]) * 0.5).astype(np.uint8)
    # Image.fromarray(_fm).save('debug/1_floor_mask.png')

    # ── 디버그 2) 좌/우 벽선 + 소실점 + 안쪽 코너 ──
    # dbg = img_np.copy()
    # for _d, _p, _c in [(left_dir, left_pt, (255, 128, 0)),
    #                    (right_dir, right_pt, (0, 128, 255))]:
    #     pa = (int(_p[0] - 2000 * _d[0]), int(_p[1] - 2000 * _d[1]))
    #     pb = (int(_p[0] + 2000 * _d[0]), int(_p[1] + 2000 * _d[1]))
    #     cv2.line(dbg, pa, pb, _c, 3)
    # _vx, _vy = int(vp_depth[0]), int(vp_depth[1])
    # if 0 <= _vx < W and 0 <= _vy < H:
    #     cv2.circle(dbg, (_vx, _vy), 14, (255, 0, 255), -1)
    # for pt, col in [(inner_left, (255, 0, 0)), (inner_right, (0, 0, 255))]:
    #     x, y = int(pt[0]), int(pt[1])
    #     if 0 <= x < W and 0 <= y < H:
    #         cv2.circle(dbg, (x, y), 15, col, -1)
    # Image.fromarray(dbg).save('debug/2_vanishing.png')

    # 4) 소실점 → 깊이축 (카메라 좌표계)
    depth_axis = K_inv @ np.array([vp_depth[0], vp_depth[1], 1.0])
    depth_axis /= np.linalg.norm(depth_axis)
    if depth_axis[2] < 0:
        depth_axis = -depth_axis

    # 5) 안쪽 코너 역투영 → 가로축, 직교화
    ray_L = _pixel_ray(inner_left[0], inner_left[1], K_inv)
    ray_R = _pixel_ray(inner_right[0], inner_right[1], K_inv)
    horiz_axis = (ray_R - ray_L)
    horiz_axis /= np.linalg.norm(horiz_axis)
    horiz_ortho = horiz_axis - np.dot(horiz_axis, depth_axis) * depth_axis
    horiz_ortho /= np.linalg.norm(horiz_ortho)

    # 6) 바닥 법선
    normal = np.cross(depth_axis, horiz_ortho)
    normal /= np.linalg.norm(normal)
    if normal[1] < 0:
        normal = -normal

    # 7) cam_height: 안쪽 코너 거리 = room_width가 되도록 스케일
    pL = _ray_floor_hit(ray_L, normal, 1.0)
    pR = _ray_floor_hit(ray_R, normal, 1.0)
    dist_unit = np.linalg.norm(pR - pL)
    cam_height = room_width / dist_unit

    # 8) 바닥 원점 (안쪽 좌측 코너)
    oL = _ray_floor_hit(ray_L, normal, cam_height)

    # ── 디버그 3) 바닥 격자 ──
    # grid = img_np.copy()
    # hx, dz = horiz_ortho, -np.array(depth_axis)

    # def _project(P):
    #     if P[2] <= 1e-6:
    #         return None
    #     uvw = K @ P
    #     return int(uvw[0] / uvw[2]), int(uvw[1] / uvw[2])

    # step = 0.5
    # nw, nd = int(room_width / step), int(room_depth / step)
    # for j in range(nd + 1):
    #     prev = None
    #     for i in range(nw + 1):
    #         px = _project(oL + (i * step) * hx + (j * step) * dz)
    #         if prev and px:
    #             cv2.line(grid, prev, px, (0, 255, 255), 1)
    #         prev = px
    # for i in range(nw + 1):
    #     prev = None
    #     for j in range(nd + 1):
    #         px = _project(oL + (i * step) * hx + (j * step) * dz)
    #         if prev and px:
    #             cv2.line(grid, prev, px, (0, 255, 255), 1)
    #         prev = px
    # Image.fromarray(grid).save('debug/3_floor_grid.png')

    return {
        "W": W, "H": H,
        "fx": float(fx), "fy": float(fy), "cx": float(cx), "cy": float(cy),
        "cam_height": float(cam_height),
        "depth_axis": depth_axis.tolist(),
        "horiz_axis": horiz_ortho.tolist(),
        "normal": normal.tolist(),
        "oL": oL.tolist(),
        "inner_left": inner_left.tolist(),
        "inner_right": inner_right.tolist(),
        "room_width": room_width, "room_depth": room_depth,
    }