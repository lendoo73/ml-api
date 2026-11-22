from pydantic import BaseModel


class SemanticSegmentation(BaseModel):
    width: int
    height: int
    class_map: list[list[int]]
    class_names: dict[int, str]
