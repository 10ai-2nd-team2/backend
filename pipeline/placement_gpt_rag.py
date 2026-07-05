"""03: 이미지 + 방 정보 → 가구 배치 (Azure GPT-4o + RAG, 2단계)."""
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
    return {
        "client": client,
        "deployment": "gpt-4o",
        "search_endpoint": os.environ["AZURE_SEARCH_ENDPOINT"],
        "search_key": os.environ["AZURE_SEARCH_KEY"],
        "search_index": os.environ.get("AZURE_SEARCH_INDEX", "10ai-2nd-team2-rag"),
        "semantic_config": "10ai-2nd-team2-rag-semantic-configuration",
    }


def _encode_image(image, max_w=1024):
    if image.width > max_w:
        ratio = max_w / image.width
        image = image.resize((max_w, int(image.height * ratio)))
    buf = io.BytesIO()
    image.save(buf, format='JPEG', quality=90)
    return base64.b64encode(buf.getvalue()).decode('ascii')


def _build_structure_prompt(room_w, room_d):
    print('gpt-rag: 빈 방 사진 분석')
    return f"""이 빈 방 사진을 분석해서 가구 배치에 필요한 공간 정보를 좌표로 알려주세요.

[방 좌표계]
- 방 크기: 가로 {room_w}m, 깊이 {room_d}m
- pos_w: 0=왼쪽 벽, {room_w}=오른쪽 벽
- pos_d: 0=안쪽 벽(가장 먼 벽), -{room_d}=카메라(앞)쪽

다음을 사진을 보고 정확한 좌표 범위로 알려주세요:
1. 창문: 어느 벽에, 어느 구간에, "전면창(바닥까지 내려오는 큰 창)"인지 "일반창(벽 중간 높이)"인지 구분
2. 문: 위치 (없으면 "없음")
3. 콘센트: 위치
4. 붙박이장/특이 구조물: 위치

[keep_clear 규칙]
- keep_clear에는 "가구로 막으면 안 되는 공간"만 넣으세요.
- 전면창 앞 → 포함. 일반창 → 넣지 마세요(낮은 가구는 그 아래 가능).
- 콘센트 → 넣지 마세요. 문 앞 → 포함.

JSON으로 출력:
{{
  "window": {{"wall": "...", "range": "...", "type": "전면창/일반창", "note": "..."}},
  "door": {{"wall": "...", "range": "...", "note": "..."}},
  "outlets": ["..."],
  "builtin": "...",
  "keep_clear": ["..."]
}}
"""


def _build_placement_prompt(room_w, room_d, furniture_spec):
    print('gpt-rag: 스마트 배치')
    spec_str = json.dumps(
        [{'name': s['name'], 'size_m': s['size_m']} for s in furniture_spec],
        ensure_ascii=False
    )
    d_near = room_d * 0.7
    d_mid = room_d * 0.55
    return f"""당신은 인테리어 배치 전문가입니다. 주어진 가구들을 자연스럽고 실용적으로 배치하세요.

[방 정보]
- 방 크기: 가로 {room_w}m, 깊이 {room_d}m

[좌표계]
- pos_w: 0 = 왼쪽 벽, {room_w} = 오른쪽 벽
- pos_d: 0 = 안쪽 벽(가장 먼 벽), -{room_d} = 카메라 바로 앞. 범위 0 ~ -{room_d}
- rot_deg: 0=카메라 봄(앞모습), 90=오른쪽 벽 봄, 180=안쪽 벽 봄(뒷모습), 270=왼쪽 벽 봄

[배치 방향 가이드]
- 왼쪽 벽 가구는 중심(오른쪽) 보도록 rot_deg=90.
- 오른쪽 벽 가구는 중심(왼쪽) 보도록 rot_deg=270.
- 안쪽 벽 가구는 카메라 쪽 보도록 rot_deg=0.
- rot_deg=180(뒷모습)은 피하세요.

[배치할 가구] (가로 x 깊이 x 높이, 미터)
{spec_str}

[거실 배치 구도 - 매우 중요]
- 소파와 TV장(수납류)은 서로 마주보게 배치합니다.
- 안쪽 벽에 창문이 있으면 그 벽은 비우고, 소파는 좌우 벽 중 한쪽, TV장은 맞은편 벽에 두세요.
- 소파를 방 중앙에 두거나 창문 앞을 막지 마세요. 등받이 높은 소파로 창문을 절대 가리지 마세요.
- 권장 구도: 소파를 왼쪽 벽(rot_deg=90), TV장을 오른쪽 벽(rot_deg=270)에 서로 마주보게. 또는 좌우 반대로.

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
큰 가구는 pos_d를 -0.3 ~ -{d_mid:.1f} 사이에. -{d_near:.1f}보다 작게(카메라 앞) 금지.

■ 테이블 위치 (좌석이 보는 방향 옆에!)
테이블은 소파가 "바라보는 방향"의 앞에 둡니다. 소파의 rot_deg에 따라:
- 소파 rot_deg=90 (오른쪽 봄): 테이블은 소파의 오른쪽. 
  · 테이블 pos_w = 소파 pos_w + (소파 깊이÷2 + 0.5 + 테이블 가로÷2)
  · 테이블 pos_d = 소파 pos_d (같은 깊이), 테이블 rot_deg = 90
- 소파 rot_deg=270 (왼쪽 봄): 테이블은 소파의 왼쪽.
  · 테이블 pos_w = 소파 pos_w - (소파 깊이÷2 + 0.5 + 테이블 가로÷2)
  · 테이블 pos_d = 소파 pos_d, 테이블 rot_deg = 270
반드시 테이블을 소파와 겹치지 않게, 소파가 보는 쪽에 두세요.

[배치 원칙]
1. 창문과 문을 가리지 마세요. keep_clear 구역은 반드시 비우세요.
2. 용도에 맞게 (좌석류는 벽 등지고 중심 향하게, 테이블류는 좌석 앞, 수납류는 벽에).
3. 가구끼리 최소 0.6m 간격.
4. 테이블은 좌석 정면 0.4~0.6m 앞, 같은 rot_deg.
5. 동선 확보.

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
    """이미지 + 카메라 + 가구 → (배치 리스트, 배치 이유). GPT + RAG 2단계."""
    room_w = cam_params['room_width']
    room_d = cam_params['room_depth']
    client = model["client"]
    deployment = model["deployment"]

    # 1단계: 이미지 → 방 구조 (RAG 없이)
    img_b64 = _encode_image(image)
    structure = client.chat.completions.create(
        model=deployment,
        messages=[{"role": "user", "content": [
            {"type": "text", "text": _build_structure_prompt(room_w, room_d)},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}", "detail": "high"}}
        ]}],
        max_tokens=500, temperature=0.2,
    ).choices[0].message.content

    # 2단계: 방 구조 + 프롬프트 → RAG 배치 (이미지 없이)
    prompt = _build_placement_prompt(room_w, room_d, furniture_spec)
    full_prompt = prompt + f"\n\n[사진에서 파악한 방 구조]\n{structure}\n\n위 구조를 반영하고, keep_clear는 비우세요."

    completion = client.chat.completions.create(
        model=deployment,
        messages=[
            {"role": "system", "content": "당신은 인테리어 배치 전문가입니다. 3D-FRONT 참고 데이터를 활용해 배치하세요."},
            {"role": "user", "content": full_prompt}
        ],
        max_tokens=1500, temperature=0.2,
        extra_body={"data_sources": [{
            "type": "azure_search",
            "parameters": {
                "endpoint": model["search_endpoint"],
                "index_name": model["search_index"],
                "semantic_configuration": model["semantic_config"],
                "query_type": "semantic",
                "in_scope": False,
                "strictness": 3,
                "top_n_documents": 5,
                "authentication": {"type": "api_key", "key": model["search_key"]}
            }
        }]}
    )
    resp_text = completion.choices[0].message.content
    return _parse_response(resp_text, furniture_spec)