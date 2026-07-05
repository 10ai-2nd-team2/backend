"""공유 기하 함수: 카메라 intrinsics, projection, 메시 배치, 바닥 마스크."""
import numpy as np


# ============================================================
# 카메라 intrinsics / projection
# ============================================================

def build_intrinsics(vfov_deg, W, H):
    """세로 FOV + 해상도로 K 행렬 구성 (정사각 픽셀, 주점 중앙)."""
    fy = (H / 2) / np.tan(np.radians(vfov_deg / 2))
    fx = fy
    cx, cy = W / 2, H / 2
    K = np.array([
        [fx, 0,  cx],
        [0,  fy, cy],
        [0,  0,  1]
    ], dtype=np.float64)
    return K, fx, fy, cx, cy


def build_projection(fx, fy, cx, cy, W, H, near=1.0, far=20.0):
    """K → OpenGL projection matrix (nvdiffrast clip space용)."""
    return np.array([
        [2*fx/W, 0,      1 - 2*cx/W,             0],
        [0,      2*fy/H, 2*cy/H - 1,             0],
        [0,      0,      -(far+near)/(far-near), -2*far*near/(far-near)],
        [0,      0,      -1,                     0]
    ], dtype=np.float32)


# ============================================================
# 가구 메시 배치
# ============================================================

def align_to_origin(mesh):
    """메시를 좌우/깊이 중심 + 바닥(y=0) 기준으로 정렬."""
    m = mesh.copy()
    bmin, bmax = m.bounds
    center = (bmin + bmax) / 2
    m.apply_translation([-center[0], -bmin[1], -center[2]])
    return m


# ============================================================
# 바닥 마스크 → 라벨 추출
# ============================================================

def extract_floor_mask(segments, labels=('floor', 'flooring')):
    """세그멘테이션 결과에서 바닥 라벨 마스크 추출."""
    for s in segments:
        if s['label'].lower() in labels:
            return np.array(s['mask']) > 0
    return None