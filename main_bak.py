from sqlalchemy.orm import Session
from database import get_db
from models import Furniture

import json
import base64

import io
import asyncio
from contextlib import asynccontextmanager

from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Depends
from fastapi.responses import Response, JSONResponse
from PIL import Image

from dotenv import load_dotenv
load_dotenv() 

from pipeline.camera import load_models, estimate_camera
from pipeline.placement_gemini import load_placement_model, smart_placement
from pipeline.render import load_render_context, render_composite

from fastapi.middleware.cors import CORSMiddleware

# ============================================================
# 설정 (나중에 config.py나 DB로 분리 가능)
# ============================================================

GLB_DIR = "../project/sk/service/image/GLB"   # 사전 생성된 GLB 디렉토리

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
    """이미지 + 방 치수 → 배치 정보 + 이유 + 합성이미지(base64) JSON 반환."""
    import base64

    try:
        img_bytes = await image.read()
        room_image = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="이미지를 읽을 수 없습니다.")

    try:
        composite, furniture_list, reason = await asyncio.to_thread(
            run_pipeline, room_image, room_w, room_d
        )
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"처리 중 오류: {e}")

    buf = io.BytesIO()
    composite.save(buf, format="PNG")
    img_b64 = base64.b64encode(buf.getvalue()).decode()

    return JSONResponse({
        "placement": furniture_list,
        "reason": reason,
        "composite_image": f"data:image/png;base64,{img_b64}",
    })


@app.get("/health")
async def health():
    """모델 로드 상태 확인."""
    ready = all(k in STATE for k in ["camera_models", "placement_model", "render_ctx"])
    return {"status": "ok" if ready else "loading", "models_loaded": ready}