"""05: 합성 이미지 → gpt-image-2 장식 추가 (edit + 가구 픽셀 복원)."""
import os
import io
import base64
import numpy as np
import cv2
from openai import AzureOpenAI
from PIL import Image

DEFAULT_PROMPT = (
    "이 방 사진에 인테리어 소품만 자연스럽게 추가해줘. "
    "배경과 가구는 절대 바꾸지 마. 기존 가구, 벽, 창문, 바닥, 조명, "
    "방 구조와 색감은 그대로 유지해. "
    "소품은 방의 밝고 미니멀한 분위기에 맞춰줘. "
    "배치 규칙: "
    "① 수납장이나 협탁처럼 윗면이 평평한 가구 위에는 그 윗면 중앙에 "
    "소품(작은 램프, 화병, 책, 디퓨저 등)을 안정적으로 올려놔. "
    "가구 위에 걸치거나 넘치지 않게, 가구 면 안쪽에 반듯이 놓아줘. "
    "② 모든 소품은 카메라에서 잘 보이는 위치에 둬. "
    "침대나 소파, 다른 가구 뒤에 가려지는 곳에는 소품을 놓지 마. "
    "③ 빈 벽에는 액자를, 빈 바닥 구석에는 화분이나 플로어 조명을 배치해줘. "
    "소품끼리 겹치지 않게 적당한 간격을 둬."
)

# gpt-image-2 지원 해상도
_SUPPORTED_SIZES = [(1024, 1024), (1536, 1024), (1024, 1536)]


def load_decorate_client():
    return AzureOpenAI(
      api_version="2025-04-01-preview",   # curl의 버전에 맞춤
      azure_endpoint="https://10ai0-mr4cdejt-swedencentral.cognitiveservices.azure.com/",
      api_key=os.environ["AZURE_OPENAI_IMAGE_API_KEY"],
    )


def _closest_size(orig_size):
    """원본 종횡비에 가장 가까운 지원 해상도 선택."""
    ratio = orig_size[0] / orig_size[1]
    return min(_SUPPORTED_SIZES, key=lambda s: abs(s[0] / s[1] - ratio))


def _protected_mask(size, furniture_masks, dilate_px=25, feather_px=12):
    W, H = size
    protected = np.zeros((H, W), dtype=np.uint8)
    for m in furniture_masks:
        protected |= (m > 0).astype(np.uint8)
    protected = cv2.dilate(protected, np.ones((dilate_px, dilate_px), np.uint8))
    # 경계 페더링: 0~1 부드러운 알파
    alpha = cv2.GaussianBlur(protected.astype(np.float32), (0, 0), feather_px)
    return alpha[..., None]  # (H, W, 1), 0.0~1.0


def decorate(composite, furniture_masks, client, prompt=None):
    """gpt-image-2 edit로 방 전체를 장식·리터치한 결과 반환. (순수 생성물)"""
    orig = composite.convert("RGB")
    req_w, req_h = _closest_size(orig.size)

    buf = io.BytesIO()
    orig.save(buf, format="PNG")
    buf.seek(0)
    buf.name = "image.png"

    result = client.images.edit(
        model="gpt-image-2",
        image=buf,
        prompt=prompt or DEFAULT_PROMPT,
        size=f"{req_w}x{req_h}",
        quality="low",
        n=1,
    )

    out = Image.open(io.BytesIO(base64.b64decode(result.data[0].b64_json))).convert("RGB")
    print(f"[decorate] 요청 {req_w}x{req_h}, 반환 {out.size}, 원본 {orig.size}")

    if out.size != orig.size:
        out = out.resize(orig.size, Image.LANCZOS)

    # ── 디버그 저장 ──
    dbg_dir = "./debug"
    os.makedirs(dbg_dir, exist_ok=True)
    orig.save(f"{dbg_dir}/1_before.png")     # 데코 전 (합성본)
    out.save(f"{dbg_dir}/2_generated.png")   # 데코 후 (순수 생성물, 최종)

    return out