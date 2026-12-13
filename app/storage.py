"""Lightweight JSON & filesystem persistence for Book Me Up (no external database)."""

from __future__ import annotations

import json
import threading
from pathlib import Path

from app.models import BookProject


class ProjectStore:
    """Thread-safe JSON persistence for book projects and visual assets."""

    def __init__(self, projects_dir: Path) -> None:
        self.projects_dir = projects_dir
        self.projects_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()

    def project_dir(self, project_id: str) -> Path:
        path = self.projects_dir / project_id
        path.mkdir(parents=True, exist_ok=True)
        return path

    def assets_dir(self, project_id: str, subdir: str) -> Path:
        path = self.project_dir(project_id) / subdir
        path.mkdir(parents=True, exist_ok=True)
        return path

    def project_file(self, project_id: str) -> Path:
        return self.project_dir(project_id) / "project.json"

    def save(self, project: BookProject) -> None:
        with self._lock:
            target = self.project_file(project.project_id)
            tmp = target.with_suffix(".json.tmp")
            tmp.write_text(project.model_dump_json(indent=2), encoding="utf-8")
            tmp.replace(target)

    def load(self, project_id: str) -> BookProject | None:
        with self._lock:
            target = self.project_file(project_id)
            if not target.exists():
                return None
            return BookProject.model_validate_json(target.read_text(encoding="utf-8"))

    def list_projects(self) -> list[dict]:
        with self._lock:
            items: list[dict] = []
            for pdir in sorted(self.projects_dir.iterdir(), reverse=True):
                if not pdir.is_dir():
                    continue
                pfile = pdir / "project.json"
                if not pfile.exists():
                    continue
                try:
                    data = json.loads(pfile.read_text(encoding="utf-8"))
                    items.append(
                        {
                            "project_id": data.get("project_id"),
                            "title": data.get("title", "Untitled"),
                            "author": data.get("author", "Unknown Author"),
                            "created_at": data.get("created_at"),
                            "stage": data.get("progress", {}).get("stage", "queued"),
                            "percent": data.get("progress", {}).get("percent", 0),
                            "chapter_count": len(data.get("chapters", [])),
                            "character_count": len(data.get("characters", [])),
                            "scene_count": len(data.get("scenes", [])),
                        }
                    )
                except Exception:
                    continue
            items.sort(key=lambda x: x.get("created_at") or "", reverse=True)
            return items

    def resolve_asset_path(self, project_id: str, relative_path: str) -> Path:
        base = self.project_dir(project_id).resolve()
        candidate = (base / relative_path).resolve()
        if not str(candidate).startswith(str(base)):
            raise ValueError("Invalid asset path outside project directory.")
        return candidate
