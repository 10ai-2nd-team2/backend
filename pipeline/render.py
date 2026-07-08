"""04: 카메라 + 배치 → 가구 렌더 + 그림자 + 합성."""
import os
import numpy as np
import torch
import cv2
import trimesh
from PIL import Image

from pipeline.geometry import align_to_origin, build_projection


# ============================================================
# 렌더 컨텍스트 (앱 시작 시 1회 로드)
# ============================================================

def load_render_context():
    """nvdiffrast CUDA context 생성. 앱 시작 시 1회."""
    os.environ.setdefault('CUDA_HOME', os.environ.get('CONDA_PREFIX', ''))
    os.environ['PATH'] = os.environ['CUDA_HOME'] + '/bin:' + os.environ['PATH']
    os.environ['TORCH_CUDA_ARCH_LIST'] = '7.5'
    import nvdiffrast.torch as dr
    return {"dr": dr, "glctx": dr.RasterizeCudaContext()}


# ============================================================
# 내부 헬퍼
# ============================================================

def align_axes(mesh):
    """GLB 축(x=깊이, z=가로)을 표준(x=가로, z=깊이)으로 회전."""
    m = mesh.copy()
    R = trimesh.transformations.rotation_matrix(np.radians(-90), [0, 1, 0])
    m.apply_transform(R)
    return m


def _furniture_yaw(deg):
    r = np.radians(deg)
    c, s = np.cos(r), np.sin(r)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def _snap_to_walls(furn, item, room_w, room_d, wall_gap=0.02, snap_dist=0.35):
    """실제 GLB bbox 기준으로 벽에 스냅. Gemini 좌표계 오차 보정."""
    # 렌더에 실제 적용되는 회전을 bbox에 적용해서 footprint 계산
    R = _furniture_yaw(item['rot_deg'])
    corners = trimesh.bounds.corners(furn.bounds) @ R.T
    half_w = (corners[:, 0].max() - corners[:, 0].min()) / 2
    half_d = (corners[:, 2].max() - corners[:, 2].min()) / 2

    pos_w, pos_d = item['pos_w'], item['pos_d']

    # 왼쪽/오른쪽 벽 스냅
    if pos_w - half_w < snap_dist:
        pos_w = half_w + wall_gap
    elif (room_w - pos_w) - half_w < snap_dist:
        pos_w = room_w - half_w - wall_gap
    # 안쪽 벽 스냅
    if abs(pos_d) + half_d > room_d - snap_dist:
        pos_d = -(room_d - half_d - wall_gap)
    return pos_w, pos_d


def _place_and_render(item, ctx, cam, glb_dir):
    """가구 1개 배치 + 텍스처 렌더."""
    dr, glctx = ctx["dr"], ctx["glctx"]
    mesh = trimesh.load(f"{glb_dir}/{item['glb']}", force='mesh')
    mesh = align_axes(mesh)
    furn = align_to_origin(mesh)

    pos_w, pos_d = _snap_to_walls(furn, item, cam['room_w'], cam['room_d'])
    place_origin = cam['oL'] + pos_w * cam['horiz_axis'] + pos_d * cam['depth_axis']

    verts_local = np.asarray(furn.vertices, dtype=np.float64)
    verts_cam = (verts_local @ _furniture_yaw(item['rot_deg']).T) @ cam['R_place'].T + place_origin
    faces = np.asarray(furn.faces, dtype=np.int32)

    vh = np.concatenate([verts_cam, np.ones((len(verts_cam), 1))], axis=1).astype(np.float32)
    clip = vh @ cam['view_flip'].T @ cam['proj'].T
    clip_t = torch.from_numpy(clip).cuda().unsqueeze(0)
    faces_t = torch.from_numpy(faces).cuda()

    uv = np.asarray(furn.visual.uv, dtype=np.float32).copy()
    uv[:, 1] = 1.0 - uv[:, 1]
    tex = np.asarray(furn.visual.material.baseColorTexture, dtype=np.float32) / 255.0
    uv_t = torch.from_numpy(uv).cuda().contiguous()
    tex_t = torch.from_numpy(tex).cuda().contiguous()

    rast, _ = dr.rasterize(glctx, clip_t, faces_t, resolution=[cam['H'], cam['W']])
    texc, _ = dr.interpolate(uv_t[None, ...], rast, faces_t)
    color = dr.texture(tex_t[None, ...], texc, filter_mode='linear')
    mask = (rast[..., 3:4] > 0).float()
    color = color * mask

    render = (color[0].cpu().numpy() * 255).astype(np.uint8)
    mask_np = (mask[0, :, :, 0].cpu().numpy() * 255).astype(np.uint8)
    depth_repr = np.linalg.norm(place_origin)

    return {"render": render, "mask": mask_np, "depth": depth_repr,
            "verts_cam": verts_cam, "faces": faces}


def _estimate_light(room_img_np, cam):
    """방 이미지에서 광원 방향 추정."""
    gray = cv2.cvtColor(room_img_np, cv2.COLOR_RGB2GRAY).astype(np.float32)
    blur = cv2.GaussianBlur(gray, (51, 51), 0)
    upper = blur.copy(); upper[int(cam['cy']):, :] = 0
    thresh = np.percentile(upper[upper > 0], 98)
    ys, xs = np.where(upper >= thresh)
    light_px = np.array([xs.mean(), ys.mean()])

    K = np.array([[cam['fx'], 0, cam['cx']], [0, cam['fy'], cam['cy']], [0, 0, 1]])
    ray = np.linalg.inv(K) @ np.array([light_px[0], light_px[1], 1.0])
    ray /= np.linalg.norm(ray)
    up_dir = -cam['normal']
    side = ray - np.dot(ray, up_dir) * up_dir
    side = side / np.linalg.norm(side) if np.linalg.norm(side) > 1e-6 else cam['depth_axis']
    light_dir = up_dir * 1.0 + side * 0.45
    return light_dir / np.linalg.norm(light_dir)


def _render_shadow_mask(verts_cam, faces, ctx, cam, light_dir):
    dr, glctx = ctx["dr"], ctx["glctx"]
    shadow_dir = -light_dir
    denom = np.dot(shadow_dir, cam['normal'])
    t = (cam['cam_height'] - verts_cam @ cam['normal']) / denom
    sv = verts_cam + t[:, None] * shadow_dir
    sv_h = np.concatenate([sv, np.ones((len(sv), 1))], axis=1).astype(np.float32)
    sclip = sv_h @ cam['view_flip'].T @ cam['proj'].T
    sclip_t = torch.from_numpy(sclip).cuda().unsqueeze(0)
    faces_t = torch.from_numpy(faces).cuda()
    rast_s, _ = dr.rasterize(glctx, sclip_t, faces_t, resolution=[cam['H'], cam['W']])
    return (rast_s[0, :, :, 3] > 0).cpu().numpy().astype(np.float32)


# ============================================================
# 메인 함수
# ============================================================

def render_composite(room_image, cam_params, furniture_list, ctx, glb_dir, shadow_strength=0.4):
    """
    방 이미지 + 카메라 + 배치 → 합성 이미지 (PIL.Image).

    room_image: PIL.Image (RGB)
    cam_params: estimate_camera() 결과
    furniture_list: smart_placement() 배치 리스트
    ctx: load_render_context() 결과
    glb_dir: GLB 파일 디렉토리
    """
    # cam_params(dict) → 렌더용 배열/행렬로 전개
    cam = {
        'W': cam_params['W'], 'H': cam_params['H'],
        'fx': cam_params['fx'], 'fy': cam_params['fy'],
        'cx': cam_params['cx'], 'cy': cam_params['cy'],
        'cam_height': cam_params['cam_height'],
        'depth_axis': np.array(cam_params['depth_axis']),
        'horiz_axis': np.array(cam_params['horiz_axis']),
        'normal': np.array(cam_params['normal']),
        'oL': np.array(cam_params['oL']),
        'room_w': cam_params['room_width'],
        'room_d': cam_params['room_depth'],
    }
    cam['R_place'] = np.column_stack([cam['horiz_axis'], -cam['normal'], -cam['depth_axis']])
    cam['view_flip'] = np.diag([1, 1, -1, 1]).astype(np.float32)
    cam['proj'] = build_projection(cam['fx'], cam['fy'], cam['cx'], cam['cy'],
                                   cam['W'], cam['H'], near=1.0, far=20.0)

    room_np = np.array(room_image.convert('RGB')).astype(np.float32)

    # 1) 가구 렌더 (깊이순 정렬)
    results = [_place_and_render(item, ctx, cam, glb_dir) for item in furniture_list]
    results.sort(key=lambda r: r['depth'], reverse=True)

    # ── 디버그 1) 모든 가구를 한 캔버스에 합친 렌더 + 마스크 ──
    # _canvas = np.zeros((cam['H'], cam['W'], 3), dtype=np.uint8)
    # _mask_all = np.zeros((cam['H'], cam['W']), dtype=np.uint8)
    # for r in results:  # 이미 깊이순(먼 것부터) 정렬됨 → 가까운 게 덮음
    #     m = r['mask'] > 0
    #     _canvas[m] = r['render'][m]
    #     _mask_all[m] = 255
    # Image.fromarray(_canvas).save('debug/renders_all.png')      # 가구 전부 합친 렌더
    # Image.fromarray(_mask_all).save('debug/masks_all.png')      # 가구 전부 합친 마스크

    # 2) 광원 추정 + 그림자
    light_dir = _estimate_light(np.array(room_image.convert('RGB')), cam)
    shadow_acc = np.zeros((cam['H'], cam['W']), np.float32)
    for r in results:
        shadow_acc = np.maximum(shadow_acc, _render_shadow_mask(r['verts_cam'], r['faces'], ctx, cam, light_dir))
    
    # ── 디버그 3a) 그림자 마스크 (블러 전) ──
    # Image.fromarray((shadow_acc * 255).astype(np.uint8)).save('debug/shadow_raw.png')

    shadow_soft = cv2.GaussianBlur(shadow_acc, (35, 35), 0)
    if shadow_soft.max() > 0:
        shadow_soft /= shadow_soft.max()

    # ── 디버그 3b) 그림자 마스크 (블러 후) ──
    # Image.fromarray((shadow_soft * 255).astype(np.uint8)).save('debug/shadow_soft.png')

    # ── 디버그 5a) 원본 ──
    # Image.fromarray(room_np.astype(np.uint8)).save('debug/comp_1_original.png')

    comp = room_np * (1 - shadow_soft[..., None] * shadow_strength)

    # ── 디버그 5b) 그림자만 곱한 상태 ──
    # Image.fromarray(np.clip(comp, 0, 255).astype(np.uint8)).save('debug/comp_2_shadow.png')

    # 3) 가구 덮기 (깊이순)
    for r in results:
        m = r['mask'] > 0
        comp[m] = r['render'][m].astype(np.float32)

    comp = np.clip(comp, 0, 255).astype(np.uint8)

    # ── 디버그 5c) 가구까지 덮은 최종 ──
    # Image.fromarray(comp).save('debug/comp_3_final.png')

    return Image.fromarray(comp), [r['mask'] for r in results]