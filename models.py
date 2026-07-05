from sqlalchemy import Column, String, Float, Integer
from database import Base


class Furniture(Base):
    __tablename__ = "furnitures"

    id = Column(String, primary_key=True, index=True)

    brand = Column(String, index=True)
    name = Column(String)
    image_url = Column(String)
    glb_url = Column(String)
    scaled_glb_url = Column(String)

    width_m = Column(Float)
    depth_m = Column(Float)
    height_m = Column(Float)

    price = Column(Integer)
    category = Column(String, index=True)
    theme = Column(String, index=True)
    product_url = Column(String)
