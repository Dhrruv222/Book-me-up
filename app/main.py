"""FastAPI server for Book Me Up — serves the 3-page frontend and automated pipeline API."""

from __future__ import annotations

import shutil
import uuid
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from app.config import Settings, load_settings
from app.services.pdf_exporter import export_illustrated_pdf
from app.services.pipeline import BookIllustrationPipeline
from app.storage import ProjectStore

ALLOWED_EXTENSIONS = {".txt", ".md", ".markdown", ".epub", ".pdf"}


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or load_settings()
    store = ProjectStore(cfg.projects_dir)
    pipeline = BookIllustrationPipeline(cfg, store)

    app = FastAPI(title="Book Me Up", version="1.0.0")
    app.state.settings = cfg
    app.state.store = store
    app.state.pipeline = pipeline

    if cfg.static_dir.exists():
        app.mount("/static", StaticFiles(directory=str(cfg.static_dir)), name="static")

    def _serve_index() -> HTMLResponse:
        index_path = cfg.static_dir / "index.html"
        if not index_path.exists():
            return HTMLResponse("<h1>Book Me Up frontend not built yet.</h1>", status_code=404)
        return HTMLResponse(index_path.read_text(encoding="utf-8"))

    # Exact 3-page routes (all handled seamlessly by the clean 3-view vanilla JS app)
    @app.get("/", response_class=HTMLResponse)
    def page_upload() -> HTMLResponse:
        return _serve_index()

    @app.get("/book/{project_id}/characters", response_class=HTMLResponse)
    def page_characters(project_id: str) -> HTMLResponse:
        return _serve_index()

    @app.get("/book/{project_id}/reader", response_class=HTMLResponse)
    def page_reader(project_id: str) -> HTMLResponse:
        return _serve_index()

    # System status (never exposes secrets!)
    @app.get("/api/system/status")
    def system_status() -> dict:
        return {
            "effective_mode": cfg.effective_mode,
            "configured_mode": cfg.mode,
            "paid_calls_authorized": cfg.allow_paid_api_calls,
            "nvidia_key_present": bool(cfg.nvidia_api_key.strip()),
            "openai_key_present": bool(cfg.openai_api_key.strip()),
            "nemotron_model": cfg.nemotron_model,
            "nemotron_vl_model": cfg.nemotron_vl_model,
            "openai_image_model": cfg.openai_image_model,
            "cv_backend": pipeline.geometry.backend_name,
            "max_book_cost_usd": cfg.max_book_cost_usd,
        }

    @app.get("/api/projects")
    def list_projects() -> dict:
        return {"projects": store.list_projects()}

    @app.post("/api/projects/upload")
    async def upload_book(file: UploadFile = File(...)) -> dict:
        filename = file.filename or "book.txt"
        ext = Path(filename).suffix.lower()
        if ext not in ALLOWED_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file type '{ext}'. Please upload .txt, .md, .epub, or .pdf.",
            )

        project_id = uuid.uuid4().hex[:12]
        pdir = store.project_dir(project_id)
        raw_path = pdir / f"source{ext}"
        content = await file.read()
        if not content:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")
        raw_path.write_bytes(content)

        try:
            project = pipeline.create_and_start_project(
                project_id=project_id,
                source_file_path=raw_path,
                original_filename=filename,
                run_async=True,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        return {
            "project_id": project.project_id,
            "title": project.title,
            "author": project.author,
            "chapter_count": len(project.chapters),
            "word_count": project.total_word_count,
            "stage": project.progress.stage.value,
        }

    @app.post("/api/projects/sample")
    def start_sample_book() -> dict:
        sample_file = cfg.samples_dir / "lantern_of_aethelgard.txt"
        if not sample_file.exists():
            raise HTTPException(status_code=404, detail="Sample book file not found.")

        project_id = uuid.uuid4().hex[:12]
        pdir = store.project_dir(project_id)
        copied = pdir / "source.txt"
        shutil.copyfile(sample_file, copied)

        project = pipeline.create_and_start_project(
            project_id=project_id,
            source_file_path=copied,
            original_filename="The_Lantern_of_Aethelgard.txt",
            run_async=True,
        )
        return {
            "project_id": project.project_id,
            "title": project.title,
            "author": project.author,
            "chapter_count": len(project.chapters),
            "stage": project.progress.stage.value,
        }

    @app.get("/api/projects/{project_id}")
    def get_project(project_id: str) -> dict:
        project = store.load(project_id)
        if project is None:
            raise HTTPException(status_code=404, detail="Book project not found.")
        return project.model_dump()

    @app.get("/api/projects/{project_id}/assets/{asset_path:path}")
    def get_asset(project_id: str, asset_path: str) -> FileResponse:
        try:
            resolved = store.resolve_asset_path(project_id, asset_path)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not resolved.exists() or not resolved.is_file():
            raise HTTPException(status_code=404, detail="Asset not found.")
        return FileResponse(path=str(resolved))

    @app.get("/api/projects/{project_id}/export/pdf")
    def download_pdf(project_id: str) -> FileResponse:
        project = store.load(project_id)
        if project is None:
            raise HTTPException(status_code=404, detail="Book project not found.")
        safe_name = "".join(c if c.isalnum() or c in " -_" else "" for c in project.title).strip() or "Book"
        out_path = cfg.exports_dir / f"{project_id}_illustrated.pdf"
        export_illustrated_pdf(
            project=project,
            project_dir=store.project_dir(project_id),
            output_pdf_path=out_path,
        )
        return FileResponse(
            path=str(out_path),
            media_type="application/pdf",
            filename=f"{safe_name} - Illustrated Edition.pdf",
        )

    return app


app = create_app()
