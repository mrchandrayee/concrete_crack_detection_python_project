from pathlib import Path
import shutil, uuid
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from .processing import process_image, process_video

BASE = Path(__file__).resolve().parent.parent
UPLOADS, OUTPUTS = BASE / "uploads", BASE / "outputs"
UPLOADS.mkdir(exist_ok=True); OUTPUTS.mkdir(exist_ok=True)
app = FastAPI(title="Concrete Crack Detection")
app.mount("/static", StaticFiles(directory=str(BASE/"app"/"static")), name="static")

@app.get("/", response_class=HTMLResponse)
def home():
    return (BASE/"app"/"static"/"index.html").read_text(encoding="utf-8")

@app.post("/api/analyze")
async def analyze(file: UploadFile = File(...)):
    ext = Path(file.filename or "").suffix.lower()
    image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    video_exts = {".mp4", ".avi", ".mov", ".mkv"}
    if ext not in image_exts | video_exts:
        raise HTTPException(400, "Upload JPG/PNG/BMP/TIFF or MP4/AVI/MOV/MKV.")
    job = uuid.uuid4().hex[:12]
    source = UPLOADS / f"{job}{ext}"
    target_ext = ".jpg" if ext in image_exts else ".mp4"
    output = OUTPUTS / f"{job}_annotated{target_ext}"
    with source.open("wb") as dst:
        shutil.copyfileobj(file.file, dst)
    try:
        if ext in image_exts:
            details = process_image(source, output)
        else:
            details = process_video(source, output)
        return {"job_id": job, "kind": "image" if ext in image_exts else "video",
                "details": details, "result_url": f"/api/result/{job}{target_ext}"}
    except Exception as exc:
        raise HTTPException(500, str(exc)) from exc
    finally:
        source.unlink(missing_ok=True)

@app.get("/api/result/{filename}")
def result(filename: str):
    path = OUTPUTS / filename
    if not path.exists() or path.parent != OUTPUTS:
        raise HTTPException(404, "Result not found")
    media = "image/jpeg" if path.suffix == ".jpg" else "video/mp4"
    return FileResponse(path, media_type=media, filename=filename)
