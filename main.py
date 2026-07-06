from pathlib import Path
from dotenv import load_dotenv
load_dotenv(dotenv_path=Path(__file__).resolve().parent / ".env")
import os

from sqlalchemy.orm import Session
from database import get_db
from models import Furniture

import json
import base64
import httpx
from pydantic import BaseModel

import io
import asyncio
from contextlib import asynccontextmanager

from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Depends, Body
from fastapi.responses import Response, JSONResponse
from PIL import Image


from pipeline.camera import load_models, estimate_camera
from pipeline.placement_gemini import load_placement_model, smart_placement
from pipeline.render import load_render_context, render_composite
from pipeline.decorate import load_decorate_client, decorate
from pipeline.scene import build_scene

from fastapi.middleware.cors import CORSMiddleware

# ============================================================
# 설정 (나중에 config.py나 DB로 분리 가능)
# ============================================================

GLB_DIR = "/home/azureuser/image"  # 사전 생성된 GLB 디렉토리

# 배치할 가구 (하드코딩 → 나중에 DB 조회로 교체)
FURNITURE_SPEC = [
    {"name": "sofa",      "glb": "sofa_scaled.glb",      "size_m": [2.68, 0.95, 0.89]},
    {"name": "sofaTable", "glb": "sofaTable_scaled.glb", "size_m": [1.20, 0.55, 0.37]},
    {"name": "tvStand",   "glb": "tvStand_scaled.glb",   "size_m": [1.96, 0.41, 0.50]},
]


# ============================================================
# 전역 모델 (앱 시작 시 1회 로드)
# ============================================================

STATE = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    # 앱 시작: 무거운 모델들 로드
    print("모델 로딩 중...")
    STATE["camera_models"] = load_models()          # mask2former + PerspectiveFields
    STATE["placement_model"] = load_placement_model()  # Gemini
    STATE["render_ctx"] = load_render_context()     # nvdiffrast
    STATE["decorate_client"] = load_decorate_client() # gpt 이미지 불러오기
    print("모델 로딩 완료")
    yield
    # 앱 종료: 정리 (필요 시)
    STATE.clear()

app = FastAPI(lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://nice-dune-074965000.7.azurestaticapps.net",
        "http://localhost:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def root():
    return {
        "message": "FastAPI Test Success!"
    }

@app.get("/query")
def get_furnitures(db: Session = Depends(get_db)):
    furnitures = db.query(Furniture).all()
    return furnitures

@app.get("/query/{furniture_id}")
def get_furniture(furniture_id: str, db: Session = Depends(get_db)):
    furniture = db.query(Furniture).filter(Furniture.id == furniture_id).first()

    if furniture is None:
        return {
            "message": "Furniture not found"
        }

    return furniture

@app.post("/render")
async def render(
    room_image: UploadFile = File(...),
    request: str = Form(...),
    db: Session = Depends(get_db),
):
    """
    React 웹앱 연결 테스트용 render API.

    현재는 진짜 가구 합성 대신,
    업로드한 빈방 사진을 그대로 base64로 다시 반환한다.

    React 쪽에서는 result_base64를 받아서 결과 이미지 영역에 표시한다.
    """

    # 1. React에서 보낸 request JSON 파싱
    try:
        request_data = json.loads(request)
    except json.JSONDecodeError:
        return {
            "message": "Invalid request JSON"
        }

    # 2. 요청 값 확인
    theme = request_data.get("theme")
    furniture_types = request_data.get("furniture_types", [])
    room_width_m = request_data.get("room_width_m")
    room_depth_m = request_data.get("room_depth_m")

    # 3. DB에서 선택한 테마/가구 종류에 맞는 가구 조회
    #    지금은 연결 테스트용이라 조회 결과만 같이 반환한다.
    query = db.query(Furniture)

    if theme:
        query = query.filter(Furniture.theme == theme)

    if furniture_types:
        query = query.filter(Furniture.category.in_(furniture_types))

    furnitures = query.all()

    furniture_result = []

    for item in furnitures:
        furniture_result.append(
            {
                "id": item.id,
                "name": item.name,
                "image_url": item.image_url,
                "glb_url": item.glb_url,
                "scaled_glb_url": item.scaled_glb_url,
                "width_m": item.width_m,
                "depth_m": item.depth_m,
                "height_m": item.height_m,
                "price": item.price,
                "category": item.category,
                "theme": item.theme,
                "product_url": item.product_url,
            }
        )

    # 4. 업로드한 이미지를 그대로 base64로 변환
    image_bytes = await room_image.read()
    encoded_image = base64.b64encode(image_bytes).decode("utf-8")

    result_base64 = (
        f"data:{room_image.content_type};base64,{encoded_image}"
    )

    # 5. React가 인식할 수 있는 형태로 반환
    return {
        "message": "render test success",
        "room": {
            "width_m": room_width_m,
            "depth_m": room_depth_m,
        },
        "theme": theme,
        "furniture_types": furniture_types,
        "matched_furniture_count": len(furniture_result),
        "matched_furnitures": furniture_result,
        "result_base64": result_base64,
    }

# ============================================================
# 파이프라인 실행 (동기 함수 — 스레드에서 실행)
# ============================================================

def run_pipeline(image: Image.Image, room_w: float, room_d: float):
    """전체 파이프라인 (동기, GPU 작업). 스레드풀에서 실행됨."""
    # 02: 카메라 복원
    cam_params = estimate_camera(image, room_w, room_d, STATE["camera_models"])

    # ->>

    # 03: 스마트 배치
    furniture_list, reason = smart_placement(
        image, cam_params, FURNITURE_SPEC, STATE["placement_model"]
    )

    # 04: 렌더 + 합성
    composite = render_composite(
        image, cam_params, furniture_list, STATE["render_ctx"], GLB_DIR
    )

    return composite, furniture_list, reason


# ============================================================
# 엔드포인트
# ============================================================
from urllib.parse import urlparse, unquote
from pathlib import Path


CATEGORY_NAME_MAP = {
    "bed": "bed",
    "sofa": "sofa",
    "sofa_table": "sofaTable",
    "sofaTable": "sofaTable",
    "cabinet": "cabinet",
}


def parse_furniture_types(value: str):
    """
    React에서 furniture_types=bed,sofa_table,sofa,cabinet 형태로 넘어온 값을
    리스트로 변환한다.
    """
    if not value:
        return []

    return [
        item.strip()
        for item in value.split(",")
        if item.strip()
    ]


def glb_path_from_db(value: str | None):
    """
    DB 경로를 실제 서버의 GLB 상대경로로 변환한다.

    GLB_DIR = /home/azureuser/image

    예:
    DB: /outputs/scaled_glb/cabinet5.glb
    실제: /home/azureuser/image/scaled_glb/cabinet5_scaled.glb
    반환: scaled_glb/cabinet5_scaled.glb
    """
    if not value:
        return None

    value = str(value).strip().replace("\\", "/")

    if not value:
        return None

    parsed = urlparse(value)

    if parsed.scheme in ("http", "https"):
        value = unquote(parsed.path)

    if value.startswith("/outputs/"):
        rel = value.removeprefix("/outputs/")
    elif value.startswith("outputs/"):
        rel = value.removeprefix("outputs/")
    elif value.startswith("/home/azureuser/image/"):
        rel = value.removeprefix("/home/azureuser/image/")
    else:
        rel = value.lstrip("/")

    root = Path("/home/azureuser/image")
    rel_path = Path(rel)

    # 1. DB에 적힌 경로 그대로 존재하면 사용
    candidate = root / rel
    if candidate.exists():
        return rel

    # 2. scaled_glb/xxx.glb -> scaled_glb/xxx_scaled.glb
    stem = rel_path.stem
    suffix = rel_path.suffix or ".glb"

    if not stem.endswith("_scaled"):
        scaled_rel = str(
            rel_path.with_name(f"{stem}_scaled{suffix}")
        ).replace("\\", "/")

        scaled_candidate = root / scaled_rel

        if scaled_candidate.exists():
            return scaled_rel

    # 3. 혹시 DB가 glb/xxx.glb인데 scaled_glb에만 있는 경우
    scaled_folder_rel = f"scaled_glb/{stem}_scaled{suffix}"
    if (root / scaled_folder_rel).exists():
        return scaled_folder_rel

    # 4. 원본 glb 폴더 fallback
    original_glb_rel = f"glb/{rel_path.name}"
    if (root / original_glb_rel).exists():
        return original_glb_rel

    # 5. 원본 glb 폴더에서도 _scaled fallback
    original_scaled_glb_rel = f"glb/{stem}_scaled{suffix}"
    if (root / original_scaled_glb_rel).exists():
        return original_scaled_glb_rel

    # 못 찾으면 에러 확인을 위해 변환된 rel 반환
    return rel

def furniture_rows_to_pipeline_spec(furniture_rows):
    """
    DB에서 가져온 Furniture row들을 pipeline용 FURNITURE_SPEC 형식으로 변환한다.

    중요:
    기존처럼 basename만 추출하지 않고,
    DB의 scaled_glb_url / glb_url 값을 그대로 glb 필드에 넣는다.
    """
    specs = []

    for item in furniture_rows:
        category = item.category
        pipeline_name = CATEGORY_NAME_MAP.get(category, category)

        glb_path = (
            glb_path_from_db(item.scaled_glb_url)
            or glb_path_from_db(item.glb_url)
        )

        if not glb_path:
            continue

        specs.append(
            {
                "name": pipeline_name,
                "glb": glb_path,
                "size_m": [
                    float(item.width_m),
                    float(item.depth_m),
                    float(item.height_m),
                ],
                "db_id": item.id,
                "brand": item.brand,
                "theme": item.theme,
                "category": item.category,
                "image_url": item.image_url,
                "product_url": item.product_url,
                "price": item.price,
            }
        )

    return specs


def get_selected_furniture_from_db(
    db: Session,
    brand: str,
    theme: str,
    furniture_types: list[str],
):
    """
    선택한 브랜드/테마/가구종류에 맞는 가구를 DB에서 가져온다.

    현재 DB에는 조합별로 1개씩 있다고 했으므로
    category마다 first() 하나씩 가져온다.
    """
    selected = []

    for category in furniture_types:
        item = (
            db.query(Furniture)
            .filter(Furniture.brand == brand)
            .filter(Furniture.theme == theme)
            .filter(Furniture.category == category)
            .first()
        )

        if item:
            selected.append(item)

    return selected


def run_pipeline_with_furniture_spec(
    image: Image.Image,
    room_w: float,
    room_d: float,
    furniture_spec: list[dict],
):
    """
    기존 run_pipeline은 전역 FURNITURE_SPEC만 사용하므로,
    DB에서 가져온 furniture_spec을 사용할 수 있는 별도 함수.
    """
    cam_params = estimate_camera(
        image,
        room_w,
        room_d,
        STATE["camera_models"],
    )

    furniture_list, reason = smart_placement(
        image,
        cam_params,
        furniture_spec,
        STATE["placement_model"],
    )

    composite, furniture_masks = render_composite(
        image,
        cam_params,
        furniture_list,
        STATE["render_ctx"],
        GLB_DIR,
    )

    try:
        decorated = decorate(composite, furniture_masks, STATE["decorate_client"])  
    except Exception as e:
        print(f"[decorate] 실패, 원본 반환: {e}")
        decorated = composite

    # 같은 배치로 3D 씬 데이터 생성 (Gemini 재호출 없음)
    scene_data = build_scene(cam_params, furniture_list, furniture_spec)

    return composite, decorated, furniture_list, reason, scene_data


@app.post("/style-room")
async def style_room(
    image: UploadFile = File(...),
    room_w: float = Form(...),
    room_d: float = Form(...),
    theme: str = Form(...),
    brand: str = Form(...),
    furniture_types: str = Form(...),
    db: Session = Depends(get_db),
):
    """
    웹에서 받은 값:
    - image: 빈방 사진
    - room_w: 방 가로 길이(m)
    - room_d: 방 세로 길이(m)
    - theme: white / wood
    - brand: hanssem / dongsuh
    - furniture_types: bed,sofa_table,sofa,cabinet

    처리:
    1. DB에서 선택 조건에 맞는 가구 조회
    2. pipeline용 furniture_spec으로 변환
    3. 자동 배치 + GLB 렌더 합성
    4. 결과 이미지를 base64로 반환
    """

    try:
        img_bytes = await image.read()
        room_image = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    except Exception:
        raise HTTPException(
            status_code=400,
            detail="이미지를 읽을 수 없습니다.",
        )

    selected_categories = parse_furniture_types(furniture_types)

    if not selected_categories:
        raise HTTPException(
            status_code=400,
            detail="선택된 가구가 없습니다.",
        )

    furniture_rows = get_selected_furniture_from_db(
        db=db,
        brand=brand,
        theme=theme,
        furniture_types=selected_categories,
    )

    if not furniture_rows:
        raise HTTPException(
            status_code=404,
            detail="선택한 조건에 맞는 가구를 DB에서 찾지 못했습니다.",
        )

    furniture_spec = furniture_rows_to_pipeline_spec(furniture_rows)

    print("DB 기반 furniture_spec:")
    for spec in furniture_spec:
        print(spec)

    if not furniture_spec:
        raise HTTPException(
            status_code=404,
            detail="사용 가능한 GLB 파일 정보가 없습니다.",
        )

    try:
        composite, decorated, placement, reason, scene_data = await asyncio.to_thread(
            run_pipeline_with_furniture_spec,
            room_image,
            room_w,
            room_d,
            furniture_spec,
        )
    except ValueError as e:
        raise HTTPException(
            status_code=422,
            detail=str(e),
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"처리 중 오류: {e}",
        )

    buf = io.BytesIO()
    decorated.save(buf, format="PNG")
    img_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

    selected_furnitures = []

    for item in furniture_rows:
        selected_furnitures.append(
            {
                "id": item.id,
                "brand": item.brand,
                "name": item.name,
                "category": item.category,
                "theme": item.theme,
                "image_url": item.image_url,
                "glb_url": item.glb_url,
                "scaled_glb_url": item.scaled_glb_url,
                "width_m": item.width_m,
                "depth_m": item.depth_m,
                "height_m": item.height_m,
                "price": item.price,
                "product_url": item.product_url,
            }
        )

    return JSONResponse(
        {
            "message": "style-room success",
            "room": {
                "width_m": room_w,
                "depth_m": room_d,
            },
            "brand": brand,
            "theme": theme,
            "requested_furniture_types": selected_categories,
            "selected_furnitures": selected_furnitures,
            "placement": placement,
            "reason": reason,
            "composite_image": f"data:image/png;base64,{img_b64}",
            "scene": scene_data, 
        }
    )

@app.get("/health")
async def health():
    """
    모델 로딩 상태 확인용.
    """
    ready = all(
        k in STATE
        for k in [
            "camera_models",
            "placement_model",
            "render_ctx",
        ]
    )

    return {
        "status": "ok" if ready else "loading",
        "models_loaded": ready,
    }

# ============================================================
# 음성 api
# ============================================================

class TtsRequest(BaseModel):
    text: str
    voice: str = "ko-KR-SunHiNeural"


def build_ssml(text: str, voice: str) -> str:
    safe = (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
        .replace("'", "&apos;")
    )
    return (
        f'<speak version="1.0" xmlns="http://www.w3.org/2001/10/synthesis" '
        f'xml:lang="ko-KR">'
        f'<voice name="{voice}">{safe}</voice>'
        f"</speak>"
    )


@app.post("/tts")
async def synthesize(req: TtsRequest):
    text = req.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="text가 비어 있습니다.")

    voice = (req.voice or "ko-KR-SunHiNeural").strip()
    ssml = build_ssml(text, voice)

    key = os.environ["AZURE_SPEECH_KEY"]
    region = os.environ["AZURE_SPEECH_REGION"]  # koreacentral
    endpoint = f"https://{region}.tts.speech.microsoft.com/cognitiveservices/v1"

    # 방어: 키/리전 비었는지 즉시 확인
    if not key:
        raise HTTPException(status_code=500, detail="AZURE_SPEECH_KEY가 비어 있습니다.")
    if not region:
        raise HTTPException(status_code=500, detail="AZURE_SPEECH_REGION이 비어 있습니다.")

    headers = {
        "Ocp-Apim-Subscription-Key": key,
        "Content-Type": "application/ssml+xml",
        "X-Microsoft-OutputFormat": "audio-24khz-96kbitrate-mono-mp3",  
        "User-Agent": "chewojwo-holmes-server",
    }

    async with httpx.AsyncClient(timeout=30.0) as client:
        res = await client.post(endpoint, headers=headers, content=ssml.encode("utf-8"))

    if res.status_code != 200:
        raise HTTPException(status_code=502, detail=f"Azure TTS 실패: {res.status_code} {res.text[:300]}")

    audio = res.content
    if not audio or len(audio) < 100:
        raise HTTPException(status_code=502, detail="빈 오디오 응답")

    # mp3 시그니처 확인 (WAV의 RIFF 체크가 아니라 이걸로!)
    is_mp3 = audio[:3] == b"ID3" or (audio[0] == 0xFF and (audio[1] & 0xE0) == 0xE0)
    if not is_mp3:
        raise HTTPException(status_code=502, detail=f"mp3가 아닌 응답: {audio[:60]!r}")

    return Response(
        content=audio,
        media_type="audio/mpeg",   # audio/wav 아니라 audio/mpeg
        headers={
            "Content-Disposition": 'inline; filename="tts.mp3"',   # .mp3
            "Cache-Control": "no-store",
            "Accept-Ranges": "bytes",
        },
    )