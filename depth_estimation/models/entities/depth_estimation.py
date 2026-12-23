from pydantic import BaseModel


class DepthEstimation(BaseModel):
    width: int
    height: int
    depth_map: list[list[float]]
    unit: str = "m"
