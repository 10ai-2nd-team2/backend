"""3D 씬 데이터 구성: cam_params + 배치 → Three.js용 JSON (계산만, 재호출 없음)."""

BLOB_BASE = "https://10ai2ndteam2storage.blob.core.windows.net/outputs"


def _to_url(glb_rel):
    """GLB 상대경로 → Azure Blob 웹 URL."""
    rel = str(glb_rel).replace("\\", "/").lstrip("/")
    if rel.startswith("outputs/"):
        rel = rel[len("outputs/"):]
    return f"{BLOB_BASE}/{rel}"


def build_scene(cam_params, furniture_list, furniture_spec, wall_height=2.4):
    """
    3D 뷰어용 씬 데이터 생성.

    Three.js 좌표계 (오른손, y-up):
      x = 방 가로  (0 ~ room_w, 왼쪽→오른쪽)
      y = 높이     (0 = 바닥)
      z = 방 깊이  (0 = 안쪽 벽, +가 카메라 쪽)

    배치 좌표 매핑:
      x = pos_w
      z = -pos_d   (pos_d는 0 ~ -room_d 음수라 부호 반전)
      rotation = rot_deg (y축)
    """
    room_w = cam_params['room_width']
    room_d = cam_params['room_depth']
    glb_map = {s['name']: s for s in furniture_spec}

    items = []
    for f in furniture_list:
        spec = glb_map.get(f.get('name'), {})
        items.append({
            "name": f.get('name'),
            "glb_url": _to_url(f['glb']),
            "position": [f['pos_w'], 0.0, -f['pos_d']],
            "rotation_deg": f['rot_deg'] - 90,
            "size_m": spec.get('size_m'),
        })

    return {
        "room": {"width": room_w, "depth": room_d, "height": wall_height},
        "furniture": items,
    }