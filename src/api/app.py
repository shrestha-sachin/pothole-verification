"""Starlette ASGI application serving RoadLens API and built React frontend."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from starlette.applications import Starlette
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, HTMLResponse, JSONResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from src.api.annotation_service import AnnotationService
from src.api.jobs import InspectionJobManager
from src.api.routes import build_api_routes
from src.database import Database


def create_app(
    *,
    project_root: Optional[Path] = None,
    db_path: Optional[Path] = None,
    settings_path: Optional[Path] = None,
    frontend_dist: Optional[Path] = None,
) -> Starlette:
    root = Path(project_root or Path(__file__).resolve().parents[2]).resolve()
    resolved_db = Path(db_path or (root / "results" / "pothole_verification.db"))
    resolved_settings = Path(settings_path or (root / "configs" / "dashboard_settings.json"))
    resolved_dist = Path(frontend_dist or (root / "frontend" / "dist"))

    db = Database(resolved_db)
    jobs = InspectionJobManager(
        db=db,
        project_root=root,
        evidence_root=root / "results" / "evaluations",
        annotated_dir=root / "results" / "predictions",
    )
    annotations = AnnotationService(project_root=root, db=db)

    routes = build_api_routes()

    if resolved_dist.is_dir():
        assets_dir = resolved_dist / "assets"
        if assets_dir.is_dir():
            routes.append(Mount("/assets", app=StaticFiles(directory=str(assets_dir)), name="assets"))

    async def spa_fallback(request: Request):
        if request.url.path.startswith("/api/"):
            return JSONResponse({"error": "Endpoint not found."}, status_code=404)
        index_html = resolved_dist / "index.html"
        if index_html.is_file():
            return FileResponse(str(index_html), media_type="text/html")
        return HTMLResponse(
            "<h1>RoadLens Municipal API Running</h1>"
            "<p>Frontend bundle not found at frontend/dist. Run <code>cd frontend && npm run build</code>.</p>",
            status_code=200,
        )

    routes.append(Route("/", spa_fallback, methods=["GET"]))
    routes.append(Route("/{path:path}", spa_fallback, methods=["GET"]))

    app = Starlette(debug=False, routes=routes)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://127.0.0.1:5173", "http://localhost:5173", "http://127.0.0.1:8000", "http://localhost:8000"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.state.project_root = root
    app.state.db = db
    app.state.jobs = jobs
    app.state.annotations = annotations
    app.state.settings_path = resolved_settings
    app.state.frontend_dist = resolved_dist
    return app


app = create_app()
