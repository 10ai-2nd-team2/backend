"""03: 이미지 + 방 정보 → 가구 배치 (Azure GPT-4o, RAG 없이 1회 호출)."""
import os
import re
import json
import io
import base64


def load_placement_model():
    """Azure OpenAI 클라이언트 로드. 앱 시작 시 1회."""
    from openai import AzureOpenAI
    client = AzureOpenAI(
        azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
        api_key=os.environ["AZURE_OPENAI_API_KEY"],
        api_version="2025-01-01-preview",
    )
    return {"client": client, "deployment": "gpt-4o"}


def _encode_image(image, max_w=1024):
    if image.width > max_w:
        ratio = max_w / image.width
        image = image.resize((max_w, int(image.height * ratio)))
    buf = io.BytesIO()
    image.save(buf, format='JPEG', quality=90)
    return base64.b64encode(buf.getvalue()).decode('ascii')


def _build_prompt(room_w, room_d, furniture_spec):
    print('gpt: 스마트 배치')
    spec_str = json.dumps(
        [{'name': s['name'], 'size_m': s['size_m']} for s in furniture_spec],
        ensure_ascii=False
    )
    d_near = room_d * 0.7   # 이보다 앞(더 음수)은 금지
    d_mid = room_d * 0.55
    return f"""당신은 인테리어 배치 전문가입니다. 빈 방 사진을 보고 주어진 가구들을 자연스럽고 실용적으로 배치하세요.

[방 정보]
- 방 크기: 가로 {room_w}m, 깊이 {room_d}m
- 사진을 보고 창문, 문, 벽, 콘센트, 빈 공간의 위치를 직접 파악하세요.

[좌표계]
- pos_w: 가로 위치(m). 0 = 왼쪽 벽, {room_w} = 오른쪽 벽
- pos_d: 깊이 위치(m). 0 = 안쪽 벽(사진에서 가장 먼 벽), -{room_d} = 카메라 바로 앞. 범위 0 ~ -{room_d}
- rot_deg: 0=카메라 봄(앞모습), 90=오른쪽 벽 봄, 180=안쪽 벽 봄(뒷모습), 270=왼쪽 벽 봄

[배치 방향 가이드]
- 왼쪽 벽 가구는 중심(오른쪽) 보도록 rot_deg=90.
- 오른쪽 벽 가구는 중심(왼쪽) 보도록 rot_deg=270.
- 안쪽 벽 가구는 카메라 쪽 보도록 rot_deg=0.
- rot_deg=180(뒷모습)은 피하세요.

[배치할 가구] (가로 x 깊이 x 높이, 미터)
{spec_str}

[매우 중요 - 좌표 규칙 (반드시 지킬 것)]

■ 벽에 붙이기 (회전에 따라 띄우는 값이 다름!)
가구를 회전(rot_deg)하면 벽 쪽으로 향하는 면의 크기가 바뀝니다.
- rot_deg=90 또는 270 (세로로 세움): 벽 쪽 면은 "가구의 깊이"입니다.
  · 왼쪽 벽: pos_w = (가구 깊이 ÷ 2)
  · 오른쪽 벽: pos_w = {room_w} - (가구 깊이 ÷ 2)
- rot_deg=0 또는 180 (가로로 놓음): 벽 쪽 면은 "가구의 가로"입니다.
  · 왼쪽 벽: pos_w = (가구 가로 ÷ 2)
  · 오른쪽 벽: pos_w = {room_w} - (가구 가로 ÷ 2)
  · 안쪽 벽: pos_d = -(가구 깊이 ÷ 2)

예시: 소파(가로 2.68, 깊이 0.95)를 왼쪽 벽에 rot_deg=90으로 붙이면,
      세로로 서니까 벽 쪽 면은 깊이(0.95). pos_w = 0.95 ÷ 2 = 0.475.
      (가로 2.68로 계산하면 안 됩니다!)

■ pos_d 하한
큰 가구는 pos_d를 -0.3 ~ -{d_mid:.1f} 사이에 두세요.
절대 pos_d를 -{d_near:.1f}보다 작게(카메라에 가깝게) 두지 마세요. 화면에서 잘립니다.

■ 테이블 위치 (좌석이 보는 방향 옆에!)
테이블은 소파가 "바라보는 방향"의 앞에 둡니다. 소파의 rot_deg에 따라:
- 소파 rot_deg=90 (오른쪽 봄): 테이블은 소파의 오른쪽.
  · 테이블 pos_w = 소파 pos_w + (소파 깊이÷2 + 0.5 + 테이블 가로÷2)
  · 테이블 pos_d = 소파 pos_d (같은 깊이), 테이블 rot_deg = 90
- 소파 rot_deg=270 (왼쪽 봄): 테이블은 소파의 왼쪽.
  · 테이블 pos_w = 소파 pos_w - (소파 깊이÷2 + 0.5 + 테이블 가로÷2)
  · 테이블 pos_d = 소파 pos_d, 테이블 rot_deg = 270
반드시 테이블을 소파와 겹치지 않게, 소파가 보는 쪽에 두세요.

[거실 배치 구도]
- 소파와 TV장은 서로 마주보게 배치합니다.
- 안쪽 벽에 창문이 있으면 그 벽은 비우고, 소파는 좌우 벽 중 한쪽, TV장은 맞은편 벽에.
- 소파를 방 중앙에 두거나 창문 앞을 막지 마세요.

[배치 원칙]
1. 창문과 문을 가리지 마세요. 특히 안쪽 벽 창문 앞은 비우세요.
2. 용도에 맞게 (좌석류는 벽 등지고 중심 향하게, 테이블류는 좌석 앞, 수납류는 벽에 붙여서).
3. 가구끼리 최소 0.6m 간격.
4. 동선 확보.

[출력 형식] 먼저 JSON 배열, 그 다음 "---", 그 다음 배치 이유(한국어).
[
  {{"name": "가구이름", "pos_w": 0.0, "pos_d": -1.0, "rot_deg": 0}}
]
"""


def _parse_response(text, furniture_spec):
    m = re.search(r'\[\s*\{.*?\}\s*\]', text, re.DOTALL)
    if not m:
        raise ValueError("JSON 배열을 찾지 못함")
    placement = json.loads(m.group(0))

    after = text[m.end():].strip()
    reason = after.lstrip('-').strip() if after else ""

    glb_map = {s['name']: s['glb'] for s in furniture_spec}
    furniture_list = [
        {"glb": glb_map[p['name']], "pos_w": p['pos_w'], "pos_d": p['pos_d'], "rot_deg": p['rot_deg']}
        for p in placement
    ]
    return furniture_list, reason


def smart_placement(image, cam_params, furniture_spec, model):
    """이미지 + 카메라 + 가구 → (배치 리스트, 배치 이유). GPT 1회 호출 (RAG 없음)."""
    room_w = cam_params['room_width']
    room_d = cam_params['room_depth']
    client = model["client"]
    deployment = model["deployment"]

    prompt = _build_prompt(room_w, room_d, furniture_spec)
    img_b64 = _encode_image(image)

    completion = client.chat.completions.create(
        model=deployment,
        messages=[{"role": "user", "content": [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}", "detail": "high"}}
        ]}],
        max_tokens=1500,
        temperature=0.2,
    )
    resp_text = completion.choices[0].message.content
    return _parse_response(resp_text, furniture_spec)