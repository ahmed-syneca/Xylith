"""Single-image upload, visual search, and image-file routes."""

from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import FileResponse

from image_search import image_search
from schemas import ImageQuery


router = APIRouter()


@router.post("/api/images")
async def upload_image(file: UploadFile = File(...)):
    if not (file.content_type or "").startswith("image/"):
        raise HTTPException(status_code=415, detail="Upload an image.")
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="The image is empty.")
    if len(data) > 15 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Image must be under 15 MB.")
    try:
        return image_search.add_image(file.filename or "image", data)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post("/api/images/search")
def search_images(request: ImageQuery):
    results = image_search.search(request.query, request.limit)
    for result in results:
        result["image_url"] = f"/api/images/{result['image_id']}/file"
    return {"query": request.query, "results": results}


@router.get("/api/images/{image_id}/file")
def get_image_file(image_id: str):
    if not image_id.replace("-", "").isalnum():
        raise HTTPException(status_code=400, detail="Invalid image ID.")
    path = (image_search.image_dir / f"{image_id}.jpg").resolve()
    if path.parent != image_search.image_dir.resolve() or not path.is_file():
        raise HTTPException(status_code=404, detail="Image not found.")
    return FileResponse(path, media_type="image/jpeg")
