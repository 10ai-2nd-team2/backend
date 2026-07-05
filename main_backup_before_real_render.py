from fastapi import FastAPI, Depends, File, UploadFile, Form
from sqlalchemy.orm import Session
from database import get_db
from models import Furniture

import json
import base64


app = FastAPI()


@app.get("/")
def root():
    return {
        "message": "FastAPI Test Success!"
    }


@app.get("/hello")
def hello():
    return {
        "message": "Hello, FastAPI!"
    }


@app.get("/add")
def add(a: int, b: int):
    return {
        "a": a,
        "b": b,
        "result": a + b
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

    
    try:
        request_data = json.loads(request)
    except json.JSONDecodeError:
        return {
            "message": "Invalid request JSON"
        }

    
    theme = request_data.get("theme")
    furniture_types = request_data.get("furniture_types", [])
    room_width_m = request_data.get("room_width_m")
    room_depth_m = request_data.get("room_depth_m")

    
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

    
    image_bytes = await room_image.read()
    encoded_image = base64.b64encode(image_bytes).decode("utf-8")

    result_base64 = (
        f"data:{room_image.content_type};base64,{encoded_image}"
    )

    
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