from fastapi import APIRouter, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from app.services.context_constructor import context_constructor

router = APIRouter()


class ChatRequest(BaseModel):
    question: str = Field(min_length=2, max_length=2000)


@router.get("/health")
def health():
    return {"status": "ok", **context_constructor.status()}


@router.get("/documents")
def documents():
    return {"documents": context_constructor.list_documents()}


@router.post("/documents")
async def upload_document(file: UploadFile = File(...)):
    filename = file.filename or "upload.pdf"
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=415, detail="Upload a PDF file.")
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="The uploaded PDF is empty.")
    if len(data) > 25 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="PDFs must be smaller than 25 MB.")
    try:
        return context_constructor.ingest_pdf(filename, data)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.post("/chat")
async def chat(request: ChatRequest):
    try:
        return await context_constructor.answer(request.question)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
