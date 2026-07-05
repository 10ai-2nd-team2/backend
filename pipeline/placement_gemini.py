"""03: 이미지 + 방 정보 → 가구 배치 (Gemini)."""
import os
import re
import json


def load_placement_model():
    """Gemini 모델 로드. 앱 시작 시 1회."""
    import google.generativeai as genai
    genai.configure(api_key=os.environ['GEMINI_API_KEY1'])
    return genai.GenerativeModel('models/gemini-robotics-er-1.6-preview')


def _build_prompt(room_w, room_d, furniture_spec):
    spec_str = json.dumps(
        [{'name': s['name'], 'size_m': s['size_m']} for s in furniture_spec],
        ensure_ascii=False
    )
    d_near = room_d * 0.7
    d_mid = room_d * 0.55
    return f"""당신은 원룸/다목적 공간 인테리어 배치 전문가입니다. 빈 방 사진을 보고 주어진 가구들을 자연스럽고 실용적으로 배치하세요.
이 방은 침대, 소파 등이 함께 놓이는 다목적 공간(원룸)입니다.

[방 정보]
- 방 크기: 가로 {room_w}m, 깊이 {room_d}m
- 사진을 보고 창문, 문, 벽, 콘센트, 빈 공간의 위치를 직접 파악하세요.

[좌표계]
- pos_w: 가로 위치(m). 0 = 왼쪽 벽, {room_w} = 오른쪽 벽
- pos_d: 깊이 위치(m). 0 = 안쪽 벽(가장 먼 벽), -{room_d} = 카메라 바로 앞. 범위 0 ~ -{room_d}
- rot_deg: 0=카메라 봄(앞모습), 90=오른쪽 벽 봄, 180=안쪽 벽 봄(뒷모습), 270=왼쪽 벽 봄

[배치 방향 가이드]
- 왼쪽 벽 가구는 중심(오른쪽) 보도록 rot_deg=90.
- 오른쪽 벽 가구는 중심(왼쪽) 보도록 rot_deg=270.
- 안쪽 벽 가구는 카메라 쪽 보도록 rot_deg=0.
- rot_deg=180(뒷모습)은 피하세요.

[배치할 가구] (가로 x 깊이 x 높이, 미터)
{spec_str}

[원룸 배치 원칙 - 매우 중요]
- 이 방은 원룸입니다. 침대 구역과 생활(소파) 구역을 좌우 또는 앞뒤로 나누어 서로 겹치지 않게 배치하세요.
- 침대: 벽에 붙여(헤드를 벽에) 안정감 있게. 보통 방의 한쪽 구역(안쪽이나 한쪽 벽)에 둡니다. 창문을 완전히 막지 마세요.
- 소파: 침대와 떨어진 다른 구역에. 벽을 등지고 방 중심을 보게.
- 수납장/서랍(cabinet): 벽에 붙여서. 침대나 소파 구역 근처 빈 벽에.
- 테이블: 소파 앞에 짝지어.
- 각 가구는 자기 구역을 차지하며, 서로의 공간을 침범하지 마세요.

[매우 중요 - 좌표 규칙 (반드시 지킬 것)]

■ 겹침 금지 (가장 중요)
- 모든 가구는 서로 겹치지 않아야 합니다. 두 가구의 pos_w 간격 또는 pos_d 간격이 (두 가구 크기 합의 절반 + 0.6m) 이상 되도록 하세요.
- 배치 후 각 가구의 차지 범위가 겹치는지 반드시 확인하세요.

■ 벽에 붙이기 (회전에 따라 다름)
- rot_deg=90 또는 270 (세로): 벽 쪽 면은 "가구의 깊이".
  · 왼쪽 벽: pos_w = (가구 깊이 ÷ 2)
  · 오른쪽 벽: pos_w = {room_w} - (가구 깊이 ÷ 2)
- rot_deg=0 또는 180 (가로): 벽 쪽 면은 "가구의 가로".
  · 왼쪽 벽: pos_w = (가구 가로 ÷ 2)
  · 오른쪽 벽: pos_w = {room_w} - (가구 가로 ÷ 2)
  · 안쪽 벽: pos_d = -(가구 깊이 ÷ 2)

■ pos_d 하한
큰 가구는 pos_d를 -0.3 ~ -{d_mid:.1f} 사이에. -{d_near:.1f}보다 작게(카메라 앞) 두지 마세요.

■ 테이블 위치
소파가 바라보는 방향 앞에 두세요. 소파 rot 90이면 테이블은 소파 오른쪽, rot 270이면 왼쪽. pos_d는 소파와 같게.

[배치 원칙]
1. 창문과 문을 가리지 마세요.
2. 사람이 다닐 동선을 확보하세요.
3. 가구끼리 최소 0.6m 간격.

[출력 형식] 먼저 JSON 배열, 그 다음 "---", 그 다음 배치 이유(한국어)를 가이드나 계산 관련은 제외하고 설명.
[
  {{"name": "가구이름", "pos_w": 0.0, "pos_d": -1.0, "rot_deg": 0}}
]
"""


def _parse_response(text, furniture_spec):
    """응답 → (furniture_list, 배치 이유)."""
    m = re.search(r'\[\s*\{.*?\}\s*\]', text, re.DOTALL)
    if not m:
        raise ValueError("JSON 배열을 찾지 못함")
    placement = json.loads(m.group(0))

    after = text[m.end():].strip()
    reason = after.lstrip('-').strip() if after else ""

    glb_map = {s['name']: s['glb'] for s in furniture_spec}
    furniture_list = [
        {"name": p['name'], "glb": glb_map[p['name']],
         "pos_w": p['pos_w'], "pos_d": p['pos_d'], "rot_deg": p['rot_deg']}
        for p in placement
    ]
    return furniture_list, reason


def smart_placement(image, cam_params, furniture_spec, model):
    """
    이미지 + 카메라 파라미터 + 가구 목록 → (배치 리스트, 배치 이유).

    image: PIL.Image (RGB)
    cam_params: estimate_camera() 결과
    furniture_spec: [{name, glb, size_m}, ...]
    model: load_placement_model() 결과
    """
    room_w = cam_params['room_width']
    room_d = cam_params['room_depth']

    prompt = _build_prompt(room_w, room_d, furniture_spec)
    resp = model.generate_content([prompt, image])
    return _parse_response(resp.text, furniture_spec)