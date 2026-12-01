"""REST API endpoints for the RoadLens Municipal Infrastructure Intelligence Platform."""
from __future__ import annotations

import csv
import hashlib
import html
import io
import json
import mimetypes
import os
import re
import uuid
from pathlib import Path
from typing import Any, Optional

from starlette.requests import Request
from starlette.responses import FileResponse, HTMLResponse, JSONResponse, Response, StreamingResponse
from starlette.routing import Route

from dashboard.preferences import DEFAULT_SETTINGS, load_settings, save_settings, validate_settings
from dashboard.reports import REVIEW_LABELS, _safe_technical_csv, _spreadsheet_text, build_crop_manifest_csv, build_report_csv
from src.api.annotation_service import AnnotationService, ProtectedSplitError, RevisionConflictError
from src.api.jobs import InspectionJobManager, auto_device, resolve_checkpoint_preprocessing
from src.api.security import (
    ROLE_CAPABILITIES,
    get_security_posture,
    get_workspace_role,
    require_capability,
    resolve_safe_path,
    safe_filename,
    validate_upload_file,
)
from src.data.validation import validate_detector_processed
from src.database import Database
from src.detector.video_sampler import get_video_metadata
from src.evaluation.matcher import evaluate_event_detections, load_video_ground_truth, parse_ground_truth_csv, run_sensitivity_analysis
from src.utils.config import load_checkpoint_metadata, load_yaml_config


def _ctx(request: Request):
    return request.app.state


def _range_file_response(path: Path, request: Request, media_type: str) -> Response:
    """Serve video/media with HTTP 206 Range support for smooth browser scrubbing."""
    file_size = path.stat().st_size
    range_header = request.headers.get("range")
    if not range_header:
        return FileResponse(str(path), media_type=media_type, headers={"Accept-Ranges": "bytes"})
    m = re.match(r"bytes=(\d+)-(\d*)", range_header.strip())
    if not m:
        return FileResponse(str(path), media_type=media_type, headers={"Accept-Ranges": "bytes"})
    start = int(m.group(1))
    end = int(m.group(2)) if m.group(2) else min(file_size - 1, start + 2 * 1024 * 1024 - 1)
    end = min(end, file_size - 1)
    if start >= file_size or start > end:
        return Response(status_code=416, headers={"Content-Range": f"bytes */{file_size}"})
    chunk_len = end - start + 1

    def _iter_range():
        with path.open("rb") as fh:
            fh.seek(start)
            remaining = chunk_len
            while remaining > 0:
                buf = fh.read(min(65536, remaining))
                if not buf:
                    break
                remaining -= len(buf)
                yield buf

    return StreamingResponse(
        _iter_range(),
        status_code=206,
        media_type=media_type,
        headers={
            "Content-Range": f"bytes {start}-{end}/{file_size}",
            "Accept-Ranges": "bytes",
            "Content-Length": str(chunk_len),
        },
    )


async def api_health(request: Request) -> JSONResponse:
    ctx = _ctx(request)
    return JSONResponse({"status": "ok", "service": "roadlens-municipal", "project_root": str(ctx.project_root)})


async def api_workspace(request: Request) -> JSONResponse:
    ctx = _ctx(request)
    role = get_workspace_role(request)
    settings = load_settings(ctx.settings_path)
    # List local videos available on disk
    local_videos = []
    for base in (ctx.project_root / "data" / "raw" / "local_video", ctx.project_root / "data" / "raw" / "local"):
        if base.is_dir():
            for p in sorted(base.rglob("*")):
                if p.is_file() and p.suffix.lower() in {".mp4", ".mov", ".avi"}:
                    rel = p.relative_to(ctx.project_root).as_posix()
                    meta = get_video_metadata(str(p))
                    local_videos.append({
                        "filename": p.name,
                        "filepath": rel,
                        "duration_sec": meta.get("duration_sec", 0),
                        "width": meta.get("width", 0),
                        "height": meta.get("height", 0),
                        "file_size_mb": meta.get("file_size_mb", 0),
                    })
    det_raw = str(settings.get("detector_path") or "").replace("\\", "/")
    det_path = Path(det_raw) if Path(det_raw).is_absolute() else (ctx.project_root / det_raw)
    ver_raw = str(settings.get("verifier_path") or "").replace("\\", "/")
    ver_path = (Path(ver_raw) if Path(ver_raw).is_absolute() else (ctx.project_root / ver_raw)) if ver_raw else None
    det_meta, _, det_tiled, det_prep_note = resolve_checkpoint_preprocessing(det_path)

    return JSONResponse({
        "role": role,
        "capabilities": sorted(ROLE_CAPABILITIES.get(role, set())),
        "prototype_notice": "Local prototype workspace switcher (not cryptographic production auth).",
        "settings": settings if "view_operations" in ROLE_CAPABILITIES.get(role, set()) else {"research_tools": False},
        "local_videos": local_videos if "view_operations" in ROLE_CAPABILITIES.get(role, set()) else [],
        "device": auto_device(),
        "model_status": {
            "detector_path": det_raw,
            "detector_present_locally": det_path.is_file(),
            "detector_profile": det_meta.get("experiment_profile", "exp_c_tiled_90_10" if "exp_c" in det_raw else "custom"),
            "detector_preprocessing": det_meta.get("preprocessing_profile", "roi_tiled" if "exp_c" in det_raw else "full_frame"),
            "detector_tiled": bool(det_tiled or "exp_c" in det_raw),
            "detector_imgsz": int(det_meta.get("input_imgsz") or settings.get("imgsz", 960)),
            "preprocessing_note": det_prep_note,
            "verifier_path": ver_raw,
            "verifier_present_locally": bool(ver_path and ver_path.is_file()),
        },
        "security_posture": get_security_posture(),
    })


async def api_overview(request: Request) -> JSONResponse:
    denied = require_capability(request, "view_operations")
    if denied:
        return denied
    ctx = _ctx(request)
    db: Database = ctx.db
    overview = db.get_platform_overview()
    events = db.get_events_with_lifecycle()
    inspections = db.get_inspections()
    videos = db.get_videos()
    jobs = db.get_jobs(limit=10)

    area_filter = (request.query_params.get("area") or "all").strip()
    date_from = (request.query_params.get("date_from") or "").strip()
    date_to = (request.query_params.get("date_to") or "").strip()

    areas = sorted({
        e.get("road_segment_id") or (e.get("inspection") or {}).get("road_name") or ""
        for e in events
        if (e.get("road_segment_id") or "") not in ("", "seg_001")
    } | {i["road_name"] for i in inspections if i.get("road_name")})

    filtered_events = []
    for e in events:
        road = e.get("road_segment_id") or (e.get("inspection") or {}).get("road_name") or ""
        if area_filter != "all" and road != area_filter:
            continue
        day = str(e.get("created_at") or "")[:10]
        if date_from and day and day < date_from:
            continue
        if date_to and day and day > date_to:
            continue
        filtered_events.append(e)

    pending_queue = [
        {
            "event_id": e["event_id"],
            "video_id": e["video_id"],
            "road_name": e.get("road_segment_id") if e.get("road_segment_id") not in (None, "", "seg_001") else "Not specified",
            "detector_conf_max": e.get("detector_conf_max"),
            "policy_c_score": e.get("policy_c_score"),
            "rep_timestamp_ms": e.get("rep_timestamp_ms") or e.get("first_timestamp_ms"),
            "has_crop": bool(e.get("crop_path") and Path(e["crop_path"]).is_file()),
            "has_frame": bool(e.get("full_frame_path") and Path(e["full_frame_path"]).is_file()),
            "priority": (e.get("lifecycle") or {}).get("priority", "unassigned"),
        }
        for e in filtered_events
        if (e.get("review") or {}).get("decision", "unreviewed") == "unreviewed"
    ][:8]

    recent_evidence = [
        {
            "event_id": e["event_id"],
            "video_id": e["video_id"],
            "road_name": e.get("road_segment_id") if e.get("road_segment_id") not in (None, "", "seg_001") else "Not specified",
            "decision": (e.get("review") or {}).get("decision", "unreviewed"),
            "detector_conf_max": e.get("detector_conf_max"),
            "has_crop": bool(e.get("crop_path") and Path(e["crop_path"]).is_file()),
            "has_frame": bool(e.get("full_frame_path") and Path(e["full_frame_path"]).is_file()),
            "created_at": e.get("created_at"),
        }
        for e in sorted(filtered_events, key=lambda x: x.get("created_at") or "", reverse=True)
        if (e.get("crop_path") and Path(e["crop_path"]).is_file()) or (e.get("full_frame_path") and Path(e["full_frame_path"]).is_file())
    ][:8]

    # Map points from geolocated events
    map_markers = []
    for e in filtered_events:
        lc = e.get("lifecycle") or {}
        if lc.get("gps_latitude") is not None and lc.get("gps_longitude") is not None:
            map_markers.append({
                "event_id": e["event_id"],
                "lat": lc["gps_latitude"],
                "lon": lc["gps_longitude"],
                "provenance": lc.get("location_provenance", "unknown"),
                "decision": (e.get("review") or {}).get("decision", "unreviewed"),
                "road_name": e.get("road_segment_id") or "Not specified",
            })

    return JSONResponse({
        "overview": overview,
        "areas": areas,
        "recent_inspections": inspections[:8],
        "recent_videos": videos[:8],
        "recent_jobs": jobs,
        "pending_queue": pending_queue,
        "recent_evidence": recent_evidence,
        "map_markers": map_markers,
    })


async def api_inspections_list(request: Request) -> JSONResponse:
    denied = require_capability(request, "view_operations")
    if denied:
        return denied
    ctx = _ctx(request)
    return JSONResponse({
        "inspections": ctx.db.get_inspections(),
        "jobs": ctx.db.get_jobs(limit=30),
        "annotated_videos": ctx.db.get_annotated_videos(),
    })


async def api_inspections_create(request: Request) -> JSONResponse:
    denied = require_capability(request, "create_inspection")
    if denied:
        return denied
    ctx = _ctx(request)
    body = await request.json()
    title = str(body.get("title") or "").strip()
    road_name = str(body.get("road_name") or "").strip()
    if not title or not road_name:
        return JSONResponse({"error": "Inspection name and road/area name are required."}, status_code=400)

    raw_filepath = str(body.get("filepath") or "").strip()
    if not raw_filepath:
        return JSONResponse({"error": "Select or upload a road footage file."}, status_code=400)
    candidate = Path(raw_filepath) if Path(raw_filepath).is_absolute() else (ctx.project_root / raw_filepath)
    try:
        resolved = resolve_safe_path(
            candidate,
            [
                ctx.project_root / "data" / "raw" / "local",
                ctx.project_root / "data" / "raw" / "local_video",
                ctx.project_root / "results" / "uploads",
            ],
        )
    except (ValueError, PermissionError) as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    if not resolved.is_file():
        return JSONResponse({"error": "Selected footage file does not exist."}, status_code=404)

    lat = body.get("gps_latitude")
    lon = body.get("gps_longitude")
    provenance = str(body.get("location_provenance") or "unknown")
    if lat is not None and lon is not None:
        try:
            lat, lon = float(lat), float(lon)
            if not (-90 <= lat <= 90 and -180 <= lon <= 180):
                raise ValueError("Coordinates out of geographic range.")
        except (TypeError, ValueError) as exc:
            return JSONResponse({"error": f"Invalid coordinates: {exc}"}, status_code=400)
        if provenance == "unknown":
            provenance = "manual_entry"
    else:
        lat, lon = None, None

    insp_id = f"insp_{uuid.uuid4().hex[:10]}"
    video_id = resolved.stem.replace(" ", "_")
    rec = ctx.db.save_inspection({
        "inspection_id": insp_id,
        "title": title,
        "inspection_date": str(body.get("inspection_date") or ""),
        "road_name": road_name,
        "footage_source": str(body.get("footage_source") or "dashcam"),
        "camera_type": str(body.get("camera_type") or ""),
        "video_id": video_id,
        "filepath": resolved.relative_to(ctx.project_root).as_posix(),
        "gps_latitude": lat,
        "gps_longitude": lon,
        "location_provenance": provenance,
        "location_notes": str(body.get("location_notes") or ""),
        "notes": str(body.get("notes") or ""),
        "created_by_role": get_workspace_role(request),
    })
    ctx.db.log_audit(get_workspace_role(request), "inspection_created", "inspection", insp_id, {"road_name": road_name})
    return JSONResponse({"inspection": rec}, status_code=201)


async def api_inspections_upload(request: Request) -> JSONResponse:
    denied = require_capability(request, "create_inspection")
    if denied:
        return denied
    ctx = _ctx(request)
    form = await request.form()
    upload = form.get("file")
    if upload is None or not hasattr(upload, "read"):
        return JSONResponse({"error": "No file uploaded."}, status_code=400)
    content = await upload.read()
    filename = safe_filename(getattr(upload, "filename", "inspection_footage.mp4"))
    ext = Path(filename).suffix.lower()
    kind = "image" if ext in {".jpg", ".jpeg", ".png", ".webp"} else "video"
    try:
        ext, info = validate_upload_file(filename, content, kind)
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)

    upload_dir = ctx.project_root / "results" / "uploads" / "inspections"
    upload_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(content).hexdigest()[:12]
    dest = upload_dir / f"{Path(filename).stem}_{digest}{ext}"
    if not dest.exists():
        dest.write_bytes(content)

    if kind == "video":
        vmeta = get_video_metadata(str(dest))
        if vmeta.get("error") or not vmeta.get("duration_sec", 0) > 0:
            dest.unlink(missing_ok=True)
            return JSONResponse({"error": "Uploaded video could not be decoded by OpenCV."}, status_code=400)
        info.update({
            "duration_sec": vmeta.get("duration_sec", 0),
            "width": vmeta.get("width", 0),
            "height": vmeta.get("height", 0),
            "fps": vmeta.get("fps", 0),
        })

    ctx.db.log_audit(get_workspace_role(request), "inspection_footage_uploaded", kind, dest.name, info)
    return JSONResponse({
        "filename": dest.name,
        "filepath": dest.relative_to(ctx.project_root).as_posix(),
        "kind": kind,
        "metadata": info,
    }, status_code=201)


async def api_inspections_start_job(request: Request) -> JSONResponse:
    denied = require_capability(request, "run_inspection_job")
    if denied:
        return denied
    ctx = _ctx(request)
    insp_id = request.path_params["inspection_id"]
    insp = ctx.db.get_inspection(insp_id)
    if not insp:
        return JSONResponse({"error": "Inspection not found."}, status_code=404)
    body = await request.json()
    mode = str(body.get("mode") or "review_events")
    if mode not in ("review_events", "marked_video"):
        return JSONResponse({"error": "Invalid job mode."}, status_code=400)
    preset = str(body.get("preset") or "standard")
    settings = load_settings(ctx.settings_path)

    if preset == "high_sensitivity":
        settings["detector_conf"] = max(0.15, float(settings["detector_conf"]) - 0.10)
    elif preset == "standard":
        pass

    # Allow explicit technical overrides ONLY for research_admin
    role = get_workspace_role(request)
    if role == "research_admin" and isinstance(body.get("overrides"), dict):
        merged = {**settings, **body["overrides"]}
        try:
            settings = validate_settings(merged)
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)

    model_path = Path(settings["detector_path"])
    if not model_path.is_absolute():
        model_path = ctx.project_root / model_path
    if not model_path.is_file():
        return JSONResponse({
            "error": (
                f"Configured detector weights file '{settings['detector_path']}' is unavailable on this workstation. "
                "Update the approved model checkpoint in Administration > Model Configuration before running inference."
            )
        }, status_code=400)

    verifier_path = Path(settings["verifier_path"]) if settings.get("verifier_path") else None
    if verifier_path and not verifier_path.is_absolute():
        verifier_path = ctx.project_root / verifier_path

    video_path = ctx.project_root / insp["filepath"]
    if not video_path.is_file():
        return JSONResponse({"error": "Source video file missing from disk."}, status_code=404)

    job, duplicate = ctx.jobs.submit_job(
        inspection_id=insp_id,
        video_id=insp["video_id"],
        video_path=video_path,
        road_name=insp["road_name"],
        mode=mode,
        preset=preset,
        model_path=model_path,
        verifier_path=verifier_path,
        config=settings,
        gps_latitude=insp.get("gps_latitude"),
        gps_longitude=insp.get("gps_longitude"),
        location_provenance=insp.get("location_provenance") or "unknown",
        location_notes=insp.get("location_notes") or "",
    )
    ctx.db.log_audit(role, "inspection_job_submitted", "job", job["job_id"], {"inspection_id": insp_id, "duplicate": duplicate})
    return JSONResponse({"job": job, "duplicate_prevented": duplicate}, status_code=200 if duplicate else 202)


async def api_job_detail(request: Request) -> JSONResponse:
    denied = require_capability(request, "view_operations")
    if denied:
        return denied
    ctx = _ctx(request)
    job = ctx.db.get_job(request.path_params["job_id"])
    if not job:
        return JSONResponse({"error": "Job not found."}, status_code=404)
    return JSONResponse({"job": job})


async def api_job_cancel(request: Request) -> JSONResponse:
    denied = require_capability(request, "run_inspection_job")
    if denied:
        return denied
    ctx = _ctx(request)
    job = ctx.jobs.cancel_job(request.path_params["job_id"])
    if not job:
        return JSONResponse({"error": "Job not found."}, status_code=404)
    return JSONResponse({"job": job})


def _serialize_report_row(ev: dict[str, Any], role: str) -> dict[str, Any]:
    review = ev.get("review") or {}
    lc = ev.get("lifecycle") or {}
    video = ev.get("video") or {}
    insp = ev.get("inspection") or {}
    road = ev.get("road_segment_id")
    if road in (None, "", "seg_001"):
        road = insp.get("road_name") or "Not recorded"
    crop_ok = bool(ev.get("crop_path") and Path(ev["crop_path"]).is_file())
    frame_ok = bool(ev.get("full_frame_path") and Path(ev["full_frame_path"]).is_file())
    clip_ok = bool(ev.get("clip_path") and Path(ev["clip_path"]).is_file())

    out = {
        "event_id": ev["event_id"],
        "video_id": ev["video_id"],
        "video_name": video.get("filename") or Path(video.get("filepath") or ev["video_id"]).name,
        "road_name": road,
        "inspection_title": insp.get("title") or "",
        "first_timestamp_ms": ev.get("first_timestamp_ms"),
        "last_timestamp_ms": ev.get("last_timestamp_ms"),
        "rep_timestamp_ms": ev.get("rep_timestamp_ms") or ev.get("first_timestamp_ms"),
        "observation_count": ev.get("observation_count", 0),
        "detector_conf_max": ev.get("detector_conf_max"),
        "detector_conf_mean": ev.get("detector_conf_mean"),
        "policy_a_retained": bool(ev.get("policy_a_retained")),
        "policy_b_retained": bool(ev.get("policy_b_retained")),
        "policy_c_score": ev.get("policy_c_score"),
        "policy_c_retained": ev.get("policy_c_retained"),
        "rep_box": {
            "x1": ev.get("rep_x1"), "y1": ev.get("rep_y1"),
            "x2": ev.get("rep_x2"), "y2": ev.get("rep_y2"),
        },
        "has_crop": crop_ok,
        "has_frame": frame_ok,
        "has_clip": clip_ok,
        "review_status": review.get("decision", "unreviewed"),
        "rejection_reason": review.get("fp_category") or "",
        "reviewer_notes": review.get("reviewer_notes") or "",
        "reviewed_at": review.get("reviewed_at") or "",
        "maintenance_status": lc.get("maintenance_status", "not_scheduled"),
        "priority": lc.get("priority", "unassigned"),
        "assigned_reviewer": lc.get("assigned_reviewer", ""),
        "assigned_crew": lc.get("assigned_crew", ""),
        "gps_latitude": lc.get("gps_latitude"),
        "gps_longitude": lc.get("gps_longitude"),
        "location_provenance": lc.get("location_provenance", "unknown"),
        "location_notes": lc.get("location_notes", ""),
        "created_at": ev.get("created_at"),
    }
    if role == "public_contributor":
        # Hide internal model tuning/paths from public views
        out.pop("detector_conf_mean", None)
    return out


async def api_reports_list(request: Request) -> JSONResponse:
    denied = require_capability(request, "view_operations")
    if denied:
        return denied
    ctx = _ctx(request)
    role = get_workspace_role(request)
    events = ctx.db.get_events_with_lifecycle()
    rows = [_serialize_report_row(e, role) for e in events]

    status_f = (request.query_params.get("status") or "all").strip().lower()
    maint_f = (request.query_params.get("maintenance") or "all").strip().lower()
    prio_f = (request.query_params.get("priority") or "all").strip().lower()
    video_f = (request.query_params.get("video_id") or "all").strip()
    road_f = (request.query_params.get("road") or "all").strip()
    search = (request.query_params.get("search") or "").strip().lower()
    sort_by = (request.query_params.get("sort") or "newest").strip()
    page = max(1, int(request.query_params.get("page") or 1))
    page_size = min(100, max(5, int(request.query_params.get("page_size") or 25)))

    filtered = []
    for r in rows:
        if status_f != "all" and r["review_status"] != status_f:
            continue
        if maint_f != "all" and r["maintenance_status"] != maint_f:
            continue
        if prio_f != "all" and r["priority"] != prio_f:
            continue
        if video_f != "all" and r["video_id"] != video_f:
            continue
        if road_f != "all" and r["road_name"] != road_f:
            continue
        if search:
            hay = f"{r['event_id']} {r['video_name']} {r['road_name']} {r['reviewer_notes']}".lower()
            if search not in hay:
                continue
        filtered.append(r)

    if sort_by == "conf_desc":
        filtered.sort(key=lambda x: float(x.get("detector_conf_max") or 0.0), reverse=True)
    elif sort_by == "timestamp_asc":
        filtered.sort(key=lambda x: (x["video_id"], x.get("rep_timestamp_ms") or 0))
    else:
        filtered.sort(key=lambda x: str(x.get("created_at") or ""), reverse=True)

    total = len(filtered)
    start = (page - 1) * page_size
    return JSONResponse({
        "items": filtered[start:start + page_size],
        "total": total,
        "page": page,
        "page_size": page_size,
        "roads": sorted({r["road_name"] for r in rows if r["road_name"]}),
        "videos": [{"video_id": v["video_id"], "filename": v.get("filename") or v["video_id"]} for v in ctx.db.get_videos()],
    })


async def api_report_detail(request: Request) -> JSONResponse:
    denied = require_capability(request, "view_operations")
    if denied:
        return denied
    ctx = _ctx(request)
    eid = request.path_params["event_id"]
    ev = ctx.db.get_event(eid)
    if not ev:
        return JSONResponse({"error": "Report not found."}, status_code=404)
    all_with_lc = ctx.db.get_events_with_lifecycle(video_id=ev["video_id"])
    match = next((x for x in all_with_lc if x["event_id"] == eid), ev)
    row = _serialize_report_row(match, get_workspace_role(request))
    history = ctx.db.get_review_history(eid)
    video = ctx.db.get_video(ev["video_id"]) or {}

    # Find adjacent video frames in data/processed/video_frames if extracted
    adjacent_frames = []
    ts_ms = int(ev.get("rep_timestamp_ms") or ev.get("first_timestamp_ms") or 0)
    vdir = ctx.project_root / "data" / "processed" / "video_frames" / ev["video_id"]
    if vdir.is_dir():
        for fp in sorted(vdir.glob("*.jpg")):
            m = re.search(r"_t(\d+)\.jpg$", fp.name)
            if m and abs(int(m.group(1)) - ts_ms) <= 4500:
                adjacent_frames.append({"filename": fp.name, "timestamp_ms": int(m.group(1)), "filepath": fp.relative_to(ctx.project_root).as_posix()})

    return JSONResponse({
        "report": row,
        "observations": ev.get("observations", []),
        "review_history": history,
        "video": {
            "video_id": video.get("video_id"),
            "filename": video.get("filename"),
            "filepath": video.get("filepath") if video.get("filepath") and Path(video["filepath"]).is_file() else "",
            "duration_sec": video.get("duration_sec"),
        },
        "adjacent_frames": adjacent_frames[:6],
    })


async def api_report_review(request: Request) -> JSONResponse:
    denied = require_capability(request, "review_reports")
    if denied:
        return denied
    ctx = _ctx(request)
    eid = request.path_params["event_id"]
    ev = ctx.db.get_event(eid)
    if not ev:
        return JSONResponse({"error": "Report not found."}, status_code=404)
    body = await request.json()
    decision = str(body.get("decision") or "").strip()
    if decision not in ("confirmed", "rejected", "uncertain", "flag_grouping", "unreviewed"):
        return JSONResponse({"error": f"Invalid review decision: {decision}"}, status_code=400)
    reason = str(body.get("rejection_reason") or "").strip() or None
    notes = str(body.get("notes") or "")
    actor_role = get_workspace_role(request)
    actor_name = str(body.get("actor_name") or ("Research Admin" if actor_role == "research_admin" else "Municipal Inspector"))

    if decision == "unreviewed":
        ctx.db.delete_review(eid)
    else:
        if decision == "rejected" and not reason:
            reason = "other"
        ctx.db.save_review(eid, decision, reason, notes, actor_role=actor_role, actor_name=actor_name)
        if decision == "rejected" and body.get("stage_hard_negative", True):
            ctx.db.stage_hard_negative_candidate(
                candidate_id=f"hn_{eid}",
                event_id=eid,
                video_id=ev["video_id"],
                crop_path=ev.get("crop_path"),
                full_frame_path=ev.get("full_frame_path"),
                fp_category=reason or "other",
                source_split=str(body.get("source_split") or "unknown"),
                notes=notes,
                reviewed_by=actor_name,
            )

    ctx.db.log_audit(actor_role, "report_reviewed", "event", eid, {"decision": decision, "reason": reason})
    return await api_report_detail(request)


async def api_reports_bulk_review(request: Request) -> JSONResponse:
    denied = require_capability(request, "review_reports")
    if denied:
        return denied
    ctx = _ctx(request)
    body = await request.json()
    event_ids = [str(x) for x in (body.get("event_ids") or [])]
    decision = str(body.get("decision") or "").strip()
    reason = str(body.get("rejection_reason") or "").strip() or None
    notes = str(body.get("notes") or "")
    if not event_ids or decision not in ("confirmed", "rejected", "uncertain", "flag_grouping"):
        return JSONResponse({"error": "Select one or more reports and a valid decision."}, status_code=400)
    actor_role = get_workspace_role(request)
    updated = 0
    for eid in event_ids:
        if ctx.db.get_event(eid):
            ctx.db.save_review(eid, decision, reason if decision == "rejected" else None, notes, actor_role=actor_role, actor_name="Bulk Review")
            updated += 1
    ctx.db.log_audit(actor_role, "reports_bulk_reviewed", "event", ",".join(event_ids[:10]), {"count": updated, "decision": decision})
    return JSONResponse({"updated": updated})


async def api_report_lifecycle(request: Request) -> JSONResponse:
    denied = require_capability(request, "manage_lifecycle")
    if denied:
        return denied
    ctx = _ctx(request)
    eid = request.path_params["event_id"]
    body = await request.json()
    actor_role = get_workspace_role(request)
    try:
        lc = ctx.db.update_report_lifecycle(
            eid,
            maintenance_status=body.get("maintenance_status"),
            priority=body.get("priority"),
            assigned_reviewer=body.get("assigned_reviewer"),
            assigned_crew=body.get("assigned_crew"),
            gps_latitude=body.get("gps_latitude"),
            gps_longitude=body.get("gps_longitude"),
            location_provenance=body.get("location_provenance"),
            location_notes=body.get("location_notes"),
            actor_role=actor_role,
        )
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    ctx.db.log_audit(actor_role, "report_lifecycle_updated", "event", eid, body)
    return JSONResponse({"lifecycle": lc, "review_history": ctx.db.get_review_history(eid)})


async def api_reports_export_csv(request: Request) -> Response:
    denied = require_capability(request, "export_operational_reports")
    if denied:
        return denied
    ctx = _ctx(request)
    decisions = set((request.query_params.get("decisions") or "confirmed").split(","))
    events = ctx.db.get_events_with_lifecycle()
    videos = ctx.db.get_videos()
    selected = [e for e in events if (e.get("review") or {}).get("decision", "unreviewed") in decisions]
    # Keep municipal report free of internal ML debugging fields
    csv_text = build_report_csv(selected, videos)
    ctx.db.log_audit(get_workspace_role(request), "export_operational_csv", "report", "csv", {"count": len(selected)})
    return Response(
        content=csv_text.encode("utf-8-sig"),
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="municipal_pothole_reports.csv"'},
    )


async def api_reports_export_geojson(request: Request) -> Response:
    denied = require_capability(request, "export_operational_reports")
    if denied:
        return denied
    ctx = _ctx(request)
    role = get_workspace_role(request)
    events = ctx.db.get_events_with_lifecycle()
    features = []
    for e in events:
        lc = e.get("lifecycle") or {}
        if lc.get("gps_latitude") is None or lc.get("gps_longitude") is None:
            continue
        row = _serialize_report_row(e, role)
        features.append({
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": [lc["gps_longitude"], lc["gps_latitude"]]},
            "properties": {
                "event_id": row["event_id"],
                "road_name": row["road_name"],
                "review_status": row["review_status"],
                "maintenance_status": row["maintenance_status"],
                "priority": row["priority"],
                "location_provenance": row["location_provenance"],
                "rep_timestamp_ms": row["rep_timestamp_ms"],
            },
        })
    geojson = {"type": "FeatureCollection", "features": features}
    return Response(
        content=json.dumps(geojson, indent=2),
        media_type="application/geo+json",
        headers={"Content-Disposition": 'attachment; filename="pothole_reports.geojson"'},
    )


async def api_reports_export_print(request: Request) -> HTMLResponse:
    denied = require_capability(request, "export_operational_reports")
    if denied:
        return denied
    ctx = _ctx(request)
    events = ctx.db.get_events_with_lifecycle()
    confirmed = [e for e in events if (e.get("review") or {}).get("decision") == "confirmed"]
    rows_html = []
    for e in confirmed:
        row = _serialize_report_row(e, "municipal_inspector")
        rows_html.append(
            f"<tr><td>{html.escape(row['event_id'])}</td><td>{html.escape(row['road_name'])}</td>"
            f"<td>{html.escape(row['maintenance_status'].replace('_', ' ').title())}</td>"
            f"<td>{html.escape(row['priority'].title())}</td>"
            f"<td>{html.escape(row['location_provenance'].replace('_', ' '))}</td>"
            f"<td>{html.escape(row['reviewer_notes'] or '-')}</td></tr>"
        )
    doc = f"""<!doctype html><html><head><meta charset="utf-8"><title>Municipal Road Inspection Summary</title>
    <style>body{{font-family:system-ui,sans-serif;color:#172033;margin:32px}}h1{{font-size:20px;color:#142B45}}
    table{{width:100%;border-collapse:collapse;margin-top:16px}}th,td{{border:1px solid #cbd5e1;padding:8px;text-align:left;font-size:13px}}
    th{{background:#f1f5f9}}</style></head><body>
    <h1>Municipal Road Defect Inspection Summary</h1>
    <p>Confirmed pothole reports reviewed by municipal staff: {len(confirmed)}. Note: Model confidence is not a physical depth or severity measurement.</p>
    <table><thead><tr><th>Report ID</th><th>Road / Area</th><th>Maintenance</th><th>Priority</th><th>Location Provenance</th><th>Notes</th></tr></thead>
    <tbody>{''.join(rows_html) or '<tr><td colspan="6">No confirmed pothole reports available.</td></tr>'}</tbody></table>
    <script>if(location.search.includes('autoprint=1'))window.print();</script></body></html>"""
    return HTMLResponse(doc)


async def api_map_features(request: Request) -> JSONResponse:
    denied = require_capability(request, "view_public_map")
    if denied:
        return denied
    ctx = _ctx(request)
    role = get_workspace_role(request)
    events = ctx.db.get_events_with_lifecycle()
    inspections = ctx.db.get_inspections()

    features = []
    unlocated_count = 0
    for e in events:
        dec = (e.get("review") or {}).get("decision", "unreviewed")
        # Public contributors only see confirmed municipal reports, never unreviewed raw detections
        if role == "public_contributor" and dec != "confirmed":
            continue
        lc = e.get("lifecycle") or {}
        if lc.get("gps_latitude") is None or lc.get("gps_longitude") is None:
            unlocated_count += 1
            continue
        features.append({
            "event_id": e["event_id"],
            "road_name": e.get("road_segment_id") if e.get("road_segment_id") not in (None, "", "seg_001") else "Not specified",
            "lat": lc["gps_latitude"],
            "lon": lc["gps_longitude"],
            "location_provenance": lc.get("location_provenance", "unknown"),
            "location_notes": lc.get("location_notes", ""),
            "review_status": dec,
            "maintenance_status": lc.get("maintenance_status", "not_scheduled"),
            "priority": lc.get("priority", "unassigned"),
            "has_crop": bool(e.get("crop_path") and Path(e["crop_path"]).is_file()),
        })

    # Never expose raw contributor GPS travel trails publicly
    routes = []
    if role != "public_contributor":
        for insp in inspections:
            if insp.get("gps_latitude") is not None and insp.get("gps_longitude") is not None:
                routes.append({
                    "inspection_id": insp["inspection_id"],
                    "title": insp["title"],
                    "road_name": insp["road_name"],
                    "lat": insp["gps_latitude"],
                    "lon": insp["gps_longitude"],
                    "location_provenance": insp.get("location_provenance", "unknown"),
                    "inspection_date": insp.get("inspection_date"),
                })

    return JSONResponse({
        "features": features,
        "inspection_anchors": routes,
        "unlocated_reports_count": unlocated_count,
        "gps_integrity_notice": (
            "Coordinates are never fabricated. Vehicle-recorded dashcam coordinates indicate "
            "approximate camera position at capture time, not surveyed pavement coordinates."
        ),
    })


async def api_annotations_queue(request: Request) -> JSONResponse:
    denied = require_capability(request, "annotate_studio")
    if denied:
        return denied
    ctx = _ctx(request)
    role = get_workspace_role(request)
    include_test = (request.query_params.get("include_test_readonly") == "1") and (role == "research_admin")
    res = ctx.annotations.query_queue(
        source=request.query_params.get("source") or "all",
        segment=request.query_params.get("segment") or "all",
        city_state=request.query_params.get("city_state") or "all",
        annotation_source=request.query_params.get("annotation_source") or "all",
        status=request.query_params.get("status") or "all",
        eligibility=request.query_params.get("eligibility") or "all",
        triage=request.query_params.get("triage") or "all",
        search=request.query_params.get("search") or "",
        diversify=request.query_params.get("diversify", "1") != "0",
        include_test_readonly=include_test,
        page=max(1, int(request.query_params.get("page") or 1)),
        page_size=min(100, max(5, int(request.query_params.get("page_size") or 40))),
    )
    return JSONResponse(res)


async def api_annotations_item_get(request: Request) -> JSONResponse:
    denied = require_capability(request, "annotate_studio")
    if denied:
        return denied
    ctx = _ctx(request)
    role = get_workspace_role(request)
    include_test = (request.query_params.get("include_test_readonly") == "1") and (role == "research_admin")
    try:
        detail = ctx.annotations.get_item_detail(request.path_params["image_id"], include_test_readonly=include_test)
        return JSONResponse(detail)
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    except KeyError:
        return JSONResponse({"error": "Annotation image not found."}, status_code=404)
    except ProtectedSplitError as exc:
        return JSONResponse({"error": str(exc)}, status_code=403)


async def api_annotations_item_put(request: Request) -> JSONResponse:
    denied = require_capability(request, "annotate_studio")
    if denied:
        return denied
    ctx = _ctx(request)
    body = await request.json()
    try:
        res = ctx.annotations.save_boxes(
            request.path_params["image_id"],
            boxes=body.get("boxes") or [],
            expected_revision=body.get("expected_revision"),
            actor_role=get_workspace_role(request),
        )
        return JSONResponse(res)
    except KeyError:
        return JSONResponse({"error": "Annotation image not found."}, status_code=404)
    except ProtectedSplitError as exc:
        return JSONResponse({"error": str(exc)}, status_code=403)
    except RevisionConflictError as exc:
        return JSONResponse({"error": str(exc)}, status_code=409)
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)


async def api_annotations_item_draft(request: Request) -> JSONResponse:
    denied = require_capability(request, "annotate_studio")
    if denied:
        return denied
    ctx = _ctx(request)
    body = await request.json()
    try:
        res = ctx.annotations.save_draft(
            request.path_params["image_id"],
            boxes=body.get("boxes") or [],
            revision=int(body.get("revision") or 1),
            notes=str(body.get("notes") or ""),
        )
        return JSONResponse({"draft": res})
    except (KeyError, ValueError) as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    except ProtectedSplitError as exc:
        return JSONResponse({"error": str(exc)}, status_code=403)


async def api_annotations_item_review(request: Request) -> JSONResponse:
    denied = require_capability(request, "annotate_studio")
    if denied:
        return denied
    ctx = _ctx(request)
    body = await request.json()
    ts_raw = body.get("timestamp_ms")
    ts_val = int(ts_raw) if ts_raw not in (None, "") else None
    try:
        res = ctx.annotations.save_review(
            request.path_params["image_id"],
            review_status=str(body.get("review_status") or "reviewed"),
            notes=str(body.get("notes") or ""),
            shadows_present=bool(body.get("shadows_present", False)),
            patches_present=bool(body.get("patches_present", False)),
            manholes_present=bool(body.get("manholes_present", False)),
            negative_subcategory=str(body.get("negative_subcategory") or ""),
            unsuitable=bool(body.get("unsuitable", False)),
            unsuitable_reason=str(body.get("unsuitable_reason") or ""),
            video_id=str(body.get("video_id") or ""),
            timestamp_ms=ts_val,
            ground_truth_verified=bool(body.get("ground_truth_verified", False)),
            boxes=body.get("boxes"),
            expected_revision=body.get("expected_revision"),
            actor_role=get_workspace_role(request),
        )
        return JSONResponse(res)
    except KeyError:
        return JSONResponse({"error": "Annotation image not found."}, status_code=404)
    except ProtectedSplitError as exc:
        return JSONResponse({"error": str(exc)}, status_code=403)
    except RevisionConflictError as exc:
        return JSONResponse({"error": str(exc)}, status_code=409)
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)


async def api_annotations_item_ai_suggest(request: Request) -> JSONResponse:
    denied = require_capability(request, "annotate_studio")
    if denied:
        return denied
    ctx = _ctx(request)
    settings = load_settings(ctx.settings_path)
    model_path = Path(settings["detector_path"])
    if not model_path.is_absolute():
        model_path = ctx.project_root / model_path
    try:
        res = ctx.annotations.run_on_demand_ai_suggest(request.path_params["image_id"], model_path)
        return JSONResponse(res)
    except ProtectedSplitError as exc:
        return JSONResponse({"error": str(exc)}, status_code=403)
    except FileNotFoundError as exc:
        return JSONResponse({"error": str(exc), "available": False}, status_code=400)
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)


async def api_annotations_item_roi_preview(request: Request) -> Response:
    denied = require_capability(request, "annotate_studio")
    if denied:
        return denied
    ctx = _ctx(request)
    role = get_workspace_role(request)
    include_test = (request.query_params.get("include_test_readonly") == "1") and (role == "research_admin")
    try:
        ctx.annotations.get_image_path_for_id(request.path_params["image_id"], include_test_readonly=include_test)
        out_p = ctx.annotations.get_roi_preview_path(request.path_params["image_id"])
        return FileResponse(str(out_p), media_type="image/jpeg")
    except ProtectedSplitError as exc:
        return JSONResponse({"error": str(exc)}, status_code=403)
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    except FileNotFoundError as exc:
        return JSONResponse({"error": str(exc)}, status_code=404)


async def api_annotations_videos(request: Request) -> JSONResponse:
    denied = require_capability(request, "annotate_studio")
    if denied:
        return denied
    ctx = _ctx(request)
    return JSONResponse({"videos": ctx.annotations.list_video_annotation_sources()})


async def api_annotations_video_frames(request: Request) -> JSONResponse:
    denied = require_capability(request, "annotate_studio")
    if denied:
        return denied
    ctx = _ctx(request)
    return JSONResponse(ctx.annotations.get_video_frames(request.path_params["video_key"]))


async def api_redaction_get(request: Request) -> JSONResponse:
    role = get_workspace_role(request)
    if role == "public_contributor":
        denied = require_capability(request, "redact_own_contribution")
    else:
        denied = require_capability(request, "manage_privacy")
    if denied:
        return denied
    ctx = _ctx(request)
    tid = request.path_params["target_id"]
    rec = ctx.db.get_privacy_redaction(tid)
    return JSONResponse({"redaction": rec or {"target_id": tid, "masks": [], "reviewed": False, "redacted_filepath": ""}})


async def api_redaction_save(request: Request) -> JSONResponse:
    role = get_workspace_role(request)
    if role == "public_contributor":
        denied = require_capability(request, "redact_own_contribution")
    else:
        denied = require_capability(request, "manage_privacy")
    if denied:
        return denied
    ctx = _ctx(request)
    tid = request.path_params["target_id"]
    body = await request.json()
    target_type = str(body.get("target_type") or "annotation_image")
    if target_type == "contribution":
        contrib = ctx.db.get_contribution(tid)
        if not contrib:
            return JSONResponse({"error": "Contribution not found."}, status_code=404)
        src_path = ctx.project_root / contrib["raw_filepath"]
    else:
        src_path = ctx.annotations.get_image_path_for_id(tid)
        if not src_path:
            return JSONResponse({"error": "Source image unavailable on disk."}, status_code=404)
    try:
        saved = ctx.annotations.save_redaction(
            target_id=tid,
            target_type=target_type,
            source_path=src_path,
            masks=body.get("masks") or [],
            actor_role=role,
        )
        return JSONResponse({"redaction": saved})
    except (ValueError, FileNotFoundError) as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)


async def api_redaction_auto_detect(request: Request) -> JSONResponse:
    role = get_workspace_role(request)
    if role == "public_contributor":
        denied = require_capability(request, "redact_own_contribution")
    else:
        denied = require_capability(request, "manage_privacy")
    if denied:
        return denied
    ctx = _ctx(request)
    tid = request.path_params["target_id"]
    target_type = request.query_params.get("target_type") or "annotation_image"
    if target_type == "contribution":
        contrib = ctx.db.get_contribution(tid)
        src_path = (ctx.project_root / contrib["raw_filepath"]) if contrib else None
    else:
        src_path = ctx.annotations.get_image_path_for_id(tid)
    if not src_path or not src_path.is_file():
        return JSONResponse({"suggestions": [], "note": "Source file unavailable on disk."})
    suggestions = ctx.annotations.detect_plate_candidates(src_path)
    return JSONResponse({
        "suggestions": suggestions,
        "note": "Automated suggestions require human verification before export.",
    })


async def api_contributions_list(request: Request) -> JSONResponse:
    role = get_workspace_role(request)
    if role == "public_contributor":
        denied = require_capability(request, "view_own_contributions")
    else:
        denied = require_capability(request, "review_contributions")
    if denied:
        return denied
    ctx = _ctx(request)
    status = request.query_params.get("status")
    items = ctx.db.get_contributions(status=status if status and status != "all" else None)
    return JSONResponse({
        "contributions": items,
        "isolation_notice": (
            "Public contributions are staged separately in data/contributions_staging and never "
            "enter municipal reports or model training splits without authorized review."
        ),
    })


async def api_contributions_upload(request: Request) -> JSONResponse:
    denied = require_capability(request, "submit_contribution")
    if denied:
        return denied
    ctx = _ctx(request)
    form = await request.form()
    consent = str(form.get("consent_accepted") or "").lower() in {"1", "true", "yes", "on"}
    if not consent:
        return JSONResponse({"error": "Privacy and data-usage consent must be acknowledged before uploading."}, status_code=400)
    title = str(form.get("title") or "").strip()
    road_name = str(form.get("road_name") or "").strip()
    if not title or not road_name:
        return JSONResponse({"error": "Submission title and road/area description are required."}, status_code=400)
    upload = form.get("file")
    if upload is None or not hasattr(upload, "read"):
        return JSONResponse({"error": "Attach an image or short road video."}, status_code=400)
    content = await upload.read()
    filename = safe_filename(getattr(upload, "filename", "road_photo.jpg"))
    ext = Path(filename).suffix.lower()
    kind = "image" if ext in {".jpg", ".jpeg", ".png", ".webp"} else "video"
    try:
        ext, _meta = validate_upload_file(filename, content, kind)
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)

    cid = f"contrib_{uuid.uuid4().hex[:10]}"
    stage_dir = ctx.project_root / "results" / "contributions_staging" / cid
    stage_dir.mkdir(parents=True, exist_ok=True)
    raw_path = stage_dir / f"raw_{filename}"
    raw_path.write_bytes(content)

    lat_raw, lon_raw = form.get("gps_latitude"), form.get("gps_longitude")
    lat = float(lat_raw) if lat_raw not in (None, "") else None
    lon = float(lon_raw) if lon_raw not in (None, "") else None
    prov = "manual_entry" if (lat is not None and lon is not None) else "unknown"

    rec = ctx.db.create_contribution({
        "contribution_id": cid,
        "contributor_label": str(form.get("contributor_label") or "Public Contributor"),
        "title": title,
        "road_name": road_name,
        "media_type": kind,
        "raw_filepath": raw_path.relative_to(ctx.project_root).as_posix(),
        "consent_accepted": True,
        "retention_days": int(form.get("retention_days") or 90),
        "gps_latitude": lat,
        "gps_longitude": lon,
        "location_provenance": prov,
        "notes": str(form.get("notes") or ""),
        "status": "draft",
    })
    ctx.db.log_audit(get_workspace_role(request), "contribution_uploaded", "contribution", cid, {"media_type": kind})
    return JSONResponse({"contribution": ctx.db.get_contribution(cid) or rec}, status_code=201)


async def api_contributions_annotate(request: Request) -> JSONResponse:
    denied = require_capability(request, "annotate_own_contribution")
    if denied:
        return denied
    ctx = _ctx(request)
    cid = request.path_params["contribution_id"]
    cur = ctx.db.get_contribution(cid)
    if not cur:
        return JSONResponse({"error": "Contribution not found."}, status_code=404)
    body = await request.json()
    boxes = body.get("boxes") or []
    pothole_boxes = [b for b in boxes if b.get("category") == "pothole"]
    neg_regions = [{**b, "subtype": b.get("category")} for b in boxes if b.get("category") != "pothole"]
    updated = ctx.db.update_contribution(
        cid,
        contributor_boxes=pothole_boxes,
        negative_regions=neg_regions,
        uncertain=bool(body.get("uncertain", False)),
        unsuitable=bool(body.get("unsuitable", False)),
        notes=str(body.get("notes", cur.get("notes", ""))),
    )
    return JSONResponse({"contribution": updated})


async def api_contributions_submit(request: Request) -> JSONResponse:
    denied = require_capability(request, "submit_contribution")
    if denied:
        return denied
    ctx = _ctx(request)
    cid = request.path_params["contribution_id"]
    cur = ctx.db.get_contribution(cid)
    if not cur:
        return JSONResponse({"error": "Contribution not found."}, status_code=404)
    updated = ctx.db.update_contribution(cid, status="submitted")
    ctx.db.log_audit(get_workspace_role(request), "contribution_submitted", "contribution", cid)
    return JSONResponse({"contribution": updated})


async def api_contributions_review(request: Request) -> JSONResponse:
    denied = require_capability(request, "review_contributions")
    if denied:
        return denied
    ctx = _ctx(request)
    cid = request.path_params["contribution_id"]
    cur = ctx.db.get_contribution(cid)
    if not cur:
        return JSONResponse({"error": "Contribution not found."}, status_code=404)
    body = await request.json()
    new_status = str(body.get("status") or "").strip()
    if new_status not in ("approved", "returned", "rejected", "in_review"):
        return JSONResponse({"error": "Invalid review disposition."}, status_code=400)
    role = get_workspace_role(request)
    updated = ctx.db.update_contribution(
        cid,
        status=new_status,
        reviewer_feedback=str(body.get("reviewer_feedback") or ""),
        reviewed_by="Research Admin" if role == "research_admin" else "Municipal Inspector",
        reviewed_at=ctx.db._now(),
    )
    ctx.db.log_audit(role, "contribution_reviewed", "contribution", cid, {"status": new_status})
    return JSONResponse({"contribution": updated})


async def api_contributions_delete(request: Request) -> JSONResponse:
    role = get_workspace_role(request)
    if role == "public_contributor":
        denied = require_capability(request, "submit_contribution")
    else:
        denied = require_capability(request, "review_contributions")
    if denied:
        return denied
    ctx = _ctx(request)
    cid = request.path_params["contribution_id"]
    cur = ctx.db.get_contribution(cid)
    if not cur:
        return JSONResponse({"error": "Contribution not found."}, status_code=404)
    if role == "public_contributor" and cur.get("status") == "approved":
        return JSONResponse({"error": "Approved municipal archive items require administrator removal."}, status_code=403)
    ctx.db.delete_contribution(cid)
    ctx.db.log_audit(role, "contribution_deleted", "contribution", cid)
    return JSONResponse({"deleted": True, "contribution_id": cid})


async def api_research_dataset(request: Request) -> JSONResponse:
    denied = require_capability(request, "view_research")
    if denied:
        return denied
    ctx = _ctx(request)
    summary_p = ctx.project_root / "data" / "splits" / "dataset_summary.json"
    summary = json.loads(summary_p.read_text(encoding="utf-8")) if summary_p.is_file() else {}
    hist_p = ctx.project_root / "data" / "splits" / "historical_v5_summary.json"
    hist = json.loads(hist_p.read_text(encoding="utf-8")) if hist_p.is_file() else {}
    q_md_p = ctx.project_root / "results" / "reports" / "dataset_quality_report.md"
    q_md = q_md_p.read_text(encoding="utf-8") if q_md_p.is_file() else ""
    manifests = []
    m_dir = ctx.project_root / "data" / "manifests"
    if m_dir.is_dir():
        for p in sorted(m_dir.glob("curated_*_summary.json")):
            try:
                doc = json.loads(p.read_text(encoding="utf-8"))
                manifests.append({
                    "file": p.name,
                    "dataset_version": doc.get("dataset_version"),
                    "experiment_profile": doc.get("experiment_profile"),
                    "preprocessing_mode": doc.get("preprocessing_mode"),
                    "tile_wide_roi": doc.get("tile_wide_roi"),
                    "splits": doc.get("splits"),
                    "manifest_sha256": (doc.get("frozen_manifests") or {}).get("manifest_sha256"),
                })
            except Exception:
                continue
    return JSONResponse({
        "dataset_summary": summary,
        "historical_v5": hist,
        "quality_report_md": q_md,
        "frozen_versions": manifests,
    })


async def api_research_models(request: Request) -> JSONResponse:
    denied = require_capability(request, "view_research")
    if denied:
        return denied
    ctx = _ctx(request)
    models = []
    det_dir = ctx.project_root / "models" / "detector"
    if det_dir.is_dir():
        for mp in sorted(det_dir.glob("*.meta.json")):
            try:
                meta = json.loads(mp.read_text(encoding="utf-8"))
            except Exception:
                continue
            ckpt_rel = str(meta.get("checkpoint") or f"models/detector/{mp.name.removesuffix('.meta.json')}.pt").replace("\\", "/")
            ckpt_abs = ctx.project_root / ckpt_rel
            prof = meta.get("experiment_profile") or mp.name
            if "exp_c" in prof:
                status = "Approved for internal demonstration"
            elif "legacy" in prof or "v5" in mp.name:
                status = "Archived"
            else:
                status = "Experimental"
            models.append({
                "id": mp.name.removesuffix(".meta.json"),
                "meta_file": mp.name,
                "checkpoint_rel": ckpt_rel,
                "weights_present_locally": ckpt_abs.is_file(),
                "size_mb": round(ckpt_abs.stat().st_size / (1024 * 1024), 2) if ckpt_abs.is_file() else None,
                "architecture": meta.get("architecture", "yolo11n"),
                "dataset_version": meta.get("dataset_version", "unknown"),
                "input_imgsz": meta.get("input_imgsz", 960),
                "preprocessing_profile": meta.get("preprocessing_profile", "full_frame"),
                "tile_wide_roi": bool(meta.get("tile_wide_roi", False)),
                "experiment_profile": meta.get("experiment_profile", "unknown"),
                "status": status,
                "metadata": meta,
            })
    ver_dir = ctx.project_root / "models" / "verifier"
    verifier_files = [p.name for p in ver_dir.glob("*.pt")] if ver_dir.is_dir() else []
    return JSONResponse({
        "detector_models": models,
        "verifier_models": verifier_files,
        "production_notice": "All checkpoints are research/development models for capstone demonstration, not certified municipal production models.",
    })


async def api_research_experiments(request: Request) -> JSONResponse:
    denied = require_capability(request, "view_research")
    if denied:
        return denied
    ctx = _ctx(request)
    exp_p = ctx.project_root / "results" / "reports" / "experiment_comparison.json"
    exp_data = json.loads(exp_p.read_text(encoding="utf-8")) if exp_p.is_file() else {"evaluated": [], "defined_experiments": {}}
    snap_p = ctx.project_root / "results" / "reports" / "validation_metrics_snapshot.json"
    snap_data = json.loads(snap_p.read_text(encoding="utf-8")) if snap_p.is_file() else {}
    return JSONResponse({"comparison": exp_data, "snapshot": snap_data})


async def api_research_evaluate_policy(request: Request) -> JSONResponse:
    denied = require_capability(request, "evaluate_models")
    if denied:
        return denied
    ctx = _ctx(request)
    body = await request.json()
    video_id = str(body.get("video_id") or "").strip()
    if not video_id:
        return JSONResponse({"error": "Select a processed video to evaluate."}, status_code=400)
    iou_thresh = float(body.get("iou_threshold", 0.50))
    temporal_tol = int(body.get("temporal_tolerance_ms", 0))
    csv_text = body.get("gt_csv_text")
    try:
        if csv_text:
            gt = parse_ground_truth_csv(str(csv_text), default_video_id=video_id)
        else:
            gt = load_video_ground_truth(video_id, project_root=ctx.project_root)
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    if not gt:
        return JSONResponse({"error": "No verified ground truth annotations (with gt_event_id and ground_truth_verified=true) found for this video."}, status_code=404)

    vmeta = ctx.db.get_video(video_id) or {}
    dur = float(vmeta.get("duration_sec") or 0.0)
    if dur <= 0:
        return JSONResponse({"error": "Video duration missing or zero; reprocess video first."}, status_code=400)
    dur_min = dur / 60.0

    all_events = [ctx.db.get_event(e["event_id"]) for e in ctx.db.get_events(video_id=video_id, include_reviews=False)]
    events_a = [e for e in all_events if e and e.get("policy_a_retained")]
    events_b = [e for e in all_events if e and e.get("policy_b_retained")]
    events_c = [e for e in all_events if e and e.get("policy_c_retained")]

    res_a = evaluate_event_detections(events_a, gt, video_duration_min=dur_min, iou_threshold=iou_thresh, temporal_tolerance_ms=temporal_tol)
    res_b = evaluate_event_detections(events_b, gt, video_duration_min=dur_min, iou_threshold=iou_thresh, temporal_tolerance_ms=temporal_tol)
    scored_c = sum(1 for e in all_events if e and e.get("policy_c_score") is not None)
    has_c = bool(all_events) and scored_c == len(all_events)
    res_c = evaluate_event_detections(events_c, gt, video_duration_min=dur_min, iou_threshold=iou_thresh, temporal_tolerance_ms=temporal_tol) if has_c else None

    def _m(r):
        if r is None:
            return None
        return {
            "total_reports": r.total_reports,
            "total_gt_potholes": r.total_gt_potholes,
            "true_positives": r.true_positives,
            "false_positives": r.false_positives,
            "duplicate_reports": r.duplicate_reports,
            "missed_potholes": r.missed_potholes,
            "event_recall": round(r.event_recall, 4),
            "report_precision": round(r.report_precision, 4),
            "false_reports_per_minute": round(r.false_reports_per_minute, 3),
            "lookalike_breakdown": r.lookalike_breakdown,
        }

    sens = run_sensitivity_analysis(events_b, gt, video_duration_min=dur_min, thresholds=(0.5, 0.3), temporal_tolerance_ms=temporal_tol)
    return JSONResponse({
        "policy_a": _m(res_a),
        "policy_b": _m(res_b),
        "policy_c": _m(res_c),
        "verifier_coverage": {"scored": scored_c, "total": len(all_events), "available": has_c},
        "sensitivity": {str(k): _m(v) for k, v in sens.items()},
    })


async def api_research_hard_negatives(request: Request) -> JSONResponse:
    denied = require_capability(request, "view_research")
    if denied:
        return denied
    ctx = _ctx(request)
    return JSONResponse({"candidates": ctx.db.get_hard_negative_candidates()})


async def api_settings_get(request: Request) -> JSONResponse:
    denied = require_capability(request, "manage_system_settings")
    if denied:
        return denied
    ctx = _ctx(request)
    return JSONResponse({"settings": load_settings(ctx.settings_path), "defaults": DEFAULT_SETTINGS})


async def api_settings_put(request: Request) -> JSONResponse:
    denied = require_capability(request, "manage_system_settings")
    if denied:
        return denied
    ctx = _ctx(request)
    body = await request.json()
    try:
        validated = validate_settings(body)
        save_settings(ctx.settings_path, validated)
    except (ValueError, OSError) as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    ctx.db.log_audit(get_workspace_role(request), "settings_updated", "settings", "dashboard_settings.json")
    return JSONResponse({"settings": validated})


async def api_system_diagnostics(request: Request) -> JSONResponse:
    denied = require_capability(request, "manage_system_settings")
    if denied:
        return denied
    ctx = _ctx(request)
    import sys
    return JSONResponse({
        "python_version": sys.version.split()[0],
        "compute_device": auto_device(),
        "database_path": str(ctx.db.db_path),
        "database_size_kb": round(ctx.db.db_path.stat().st_size / 1024, 1) if ctx.db.db_path.exists() else 0,
        "security_posture": get_security_posture(),
    })


async def api_system_audit_log(request: Request) -> JSONResponse:
    denied = require_capability(request, "manage_system_settings")
    if denied:
        return denied
    ctx = _ctx(request)
    return JSONResponse({"logs": ctx.db.get_audit_logs(limit=150)})


async def api_system_validate_dataset(request: Request) -> JSONResponse:
    denied = require_capability(request, "manage_datasets")
    if denied:
        return denied
    ctx = _ctx(request)
    det_dir = ctx.project_root / "data" / "processed" / "detector"
    if not det_dir.exists():
        return JSONResponse({
            "valid": False,
            "missing_processed_dir": True,
            "note": "data/processed/detector is not generated on this machine yet. Run `python scripts/prepare_dataset.py` where raw imagery is available.",
        })
    return JSONResponse(validate_detector_processed(det_dir))


async def api_media_annotation(request: Request) -> Response:
    denied = require_capability(request, "annotate_studio")
    if denied:
        return denied
    ctx = _ctx(request)
    role = get_workspace_role(request)
    include_test = (request.query_params.get("include_test_readonly") == "1") and (role == "research_admin")
    img_id = request.path_params["image_id"]
    try:
        p = ctx.annotations.get_image_path_for_id(img_id, include_test_readonly=include_test)
    except ProtectedSplitError as exc:
        return JSONResponse({"error": str(exc)}, status_code=403)
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)

    if request.query_params.get("redacted") == "1":
        red = ctx.db.get_privacy_redaction(img_id)
        if red and red.get("redacted_filepath"):
            rp = ctx.project_root / str(red["redacted_filepath"]).replace("\\", "/")
            try:
                resolved_red = resolve_safe_path(rp, [ctx.project_root / "results"])
                if resolved_red.is_file():
                    return FileResponse(str(resolved_red), media_type="image/jpeg")
            except (ValueError, PermissionError):
                pass
    if request.query_params.get("thumb") == "1":
        tp = ctx.annotations.get_thumbnail_path(img_id)
        if tp and tp.is_file():
            return FileResponse(str(tp), media_type="image/jpeg")
    if not p:
        return JSONResponse({"error": "Image file not present on local disk."}, status_code=404)
    try:
        resolved = resolve_safe_path(p, [ctx.project_root / "data", ctx.project_root / "results"])
    except (ValueError, PermissionError) as exc:
        return JSONResponse({"error": str(exc)}, status_code=403)
    mime = mimetypes.guess_type(str(resolved))[0] or "image/jpeg"
    return FileResponse(str(resolved), media_type=mime, headers={"Cache-Control": "private, max-age=300"})


async def api_media_event(request: Request) -> Response:
    ctx = _ctx(request)
    role = get_workspace_role(request)
    ev = ctx.db.get_event(request.path_params["event_id"])
    if not ev:
        return JSONResponse({"error": "Event not found."}, status_code=404)
    if role == "public_contributor":
        dec = (ev.get("review") or {}).get("decision")
        if dec != "confirmed":
            return JSONResponse({"error": "Unconfirmed candidate media is restricted to municipal staff."}, status_code=403)
    else:
        denied = require_capability(request, "view_operations")
        if denied:
            return denied
    kind = request.path_params["kind"]
    field = {"crop": "crop_path", "frame": "full_frame_path", "clip": "clip_path"}.get(kind)
    if not field or not ev.get(field):
        return JSONResponse({"error": "Evidence media unavailable."}, status_code=404)
    raw = str(ev[field]).replace("\\", "/")
    p = Path(raw)
    if not p.is_absolute():
        p = ctx.project_root / p
    try:
        resolved = resolve_safe_path(p, [ctx.project_root / "results", ctx.project_root / "data"])
    except (ValueError, PermissionError) as exc:
        return JSONResponse({"error": str(exc)}, status_code=403)
    if not resolved.is_file():
        return JSONResponse({"error": "Media file missing."}, status_code=404)
    if kind == "clip":
        return _range_file_response(resolved, request, "video/mp4")
    return FileResponse(str(resolved), media_type="image/jpeg")


async def api_media_contribution(request: Request) -> Response:
    role = get_workspace_role(request)
    if role == "public_contributor":
        denied = require_capability(request, "view_own_contributions")
    else:
        denied = require_capability(request, "review_contributions")
    if denied:
        return denied
    ctx = _ctx(request)
    cid = request.path_params["contribution_id"]
    c = ctx.db.get_contribution(cid)
    if not c:
        return JSONResponse({"error": "Contribution not found."}, status_code=404)
    # Public viewers see redacted derivative once generated
    prefer_redacted = (request.query_params.get("redacted") == "1") or (role == "public_contributor")
    rel = c.get("redacted_filepath") if (prefer_redacted and c.get("redacted_filepath")) else c.get("raw_filepath")
    if not rel:
        return JSONResponse({"error": "Media unavailable."}, status_code=404)
    rel_norm = str(rel).replace("\\", "/")
    try:
        resolved = resolve_safe_path(ctx.project_root / rel_norm, [ctx.project_root / "results"])
    except (ValueError, PermissionError) as exc:
        return JSONResponse({"error": str(exc)}, status_code=403)
    if not resolved.is_file():
        return JSONResponse({"error": "File missing."}, status_code=404)
    mime = mimetypes.guess_type(str(resolved))[0] or "application/octet-stream"
    if mime.startswith("video/"):
        return _range_file_response(resolved, request, mime)
    return FileResponse(str(resolved), media_type=mime)


async def api_media_video(request: Request) -> Response:
    denied = require_capability(request, "view_operations")
    if denied:
        return denied
    ctx = _ctx(request)
    raw = (request.query_params.get("path") or "").strip().replace("\\", "/")
    if not raw:
        return JSONResponse({"error": "Missing video path."}, status_code=400)
    cand = Path(raw) if Path(raw).is_absolute() else (ctx.project_root / raw)
    try:
        resolved = resolve_safe_path(
            cand,
            [
                ctx.project_root / "data" / "raw" / "local_video",
                ctx.project_root / "data" / "raw" / "local",
                ctx.project_root / "results",
            ],
        )
    except (ValueError, PermissionError) as exc:
        return JSONResponse({"error": str(exc)}, status_code=403)
    if not resolved.is_file():
        return JSONResponse({"error": "Video file not found."}, status_code=404)
    mime = mimetypes.guess_type(str(resolved))[0] or "video/mp4"
    return _range_file_response(resolved, request, mime)


async def api_symposium_overview(request: Request) -> JSONResponse:
    """Read-only research overview payload for the symposium homepage (no model loading)."""
    ctx = _ctx(request)
    demo_dirs = [
        ctx.project_root / "results" / "symposium_demo",
        ctx.project_root / "frontend" / "public" / "symposium",
    ]

    def _find_asset(rel_name: str) -> Optional[Path]:
        for base in demo_dirs:
            cand = (base / rel_name).resolve()
            try:
                cand.relative_to(base.resolve())
            except ValueError:
                continue
            if cand.is_file():
                return cand
        return None

    video_keys = ["original.mp4", "processed.mp4", "combined.mp4", "detector_only.mp4", "verified.mp4"]
    videos: dict[str, dict[str, Any]] = {}
    for vk in video_keys:
        found = _find_asset(vk)
        videos[vk] = {
            "available": found is not None,
            "url": f"/api/symposium/media/{vk}" if found is not None else None,
            "size_mb": round(found.stat().st_size / (1024 * 1024), 2) if found is not None else None,
        }

    examples: dict[str, dict[str, Any]] = {}
    for ex_name in ["pothole", "shadow", "repaired_patch", "manhole_cover"]:
        found_ex: Optional[tuple[Path, str]] = None
        for ext in [".jpg", ".jpeg", ".png", ".webp"]:
            cand = _find_asset(f"examples/{ex_name}{ext}")
            if cand is not None:
                found_ex = (cand, f"examples/{ex_name}{ext}")
                break
        examples[ex_name] = {
            "available": found_ex is not None,
            "url": f"/api/symposium/media/{found_ex[1]}" if found_ex is not None else None,
        }

    # Read-only dataset summary & validation snapshot
    summary_p = ctx.project_root / "data" / "splits" / "dataset_summary.json"
    dataset_summary = json.loads(summary_p.read_text(encoding="utf-8")) if summary_p.is_file() else {}
    snap_p = ctx.project_root / "results" / "reports" / "validation_metrics_snapshot.json"
    snapshot = json.loads(snap_p.read_text(encoding="utf-8")) if snap_p.is_file() else {}
    exp_p = ctx.project_root / "results" / "reports" / "experiment_comparison.json"
    exp_data = json.loads(exp_p.read_text(encoding="utf-8")) if exp_p.is_file() else {}

    det_dir = ctx.project_root / "models" / "detector"
    det_weights = sorted(det_dir.glob("*.pt")) if det_dir.is_dir() else []
    ver_dir = ctx.project_root / "models" / "verifier"
    ver_weights = sorted(ver_dir.glob("*.pt")) if ver_dir.is_dir() else []
    samples_dir = ctx.project_root / "results" / "symposium_demo" / "samples"
    samples = []
    if samples_dir.is_dir():
        for sp in sorted(samples_dir.iterdir()):
            if sp.is_file() and sp.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
                samples.append({
                    "name": sp.name,
                    "url": f"/api/symposium/media/samples/{sp.name}",
                })
    crops_dir = ctx.project_root / "data" / "processed" / "verifier_crops"
    has_verifier_crops = any(
        p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        for p in (crops_dir.rglob("*") if crops_dir.is_dir() else [])
        if p.is_file()
    )
    eval_dir = ctx.project_root / "results" / "evaluations"
    eval_files = sorted(eval_dir.glob("*.json")) if eval_dir.is_dir() else []

    return JSONResponse({
        "demo_directory": "results/symposium_demo",
        "videos": videos,
        "examples": examples,
        "samples": samples,
        "available_detectors": [p.name for p in det_weights],
        "available_verifiers": [p.name for p in ver_weights],
        "dataset": {
            "dataset_version": dataset_summary.get("dataset_version") or snapshot.get("dataset_version"),
            "splits": dataset_summary.get("splits") or snapshot.get("splits") or {},
            "raw_audit_by_source": dataset_summary.get("raw_audit_by_source") or snapshot.get("raw_audit_by_source") or {},
            "by_source_and_split": dataset_summary.get("by_source_and_split") or snapshot.get("by_source_and_split") or {},
            "train_composition": dataset_summary.get("train_composition") or snapshot.get("train_composition") or {},
            "verifier_crops_available": has_verifier_crops,
        },
        "detector_experiments": {
            "split": "val",
            "evaluated": exp_data.get("evaluated") or [],
            "defined_experiments": exp_data.get("defined_experiments") or {},
        },
        "pipeline_status": {
            "detector_weights_available": len(det_weights) > 0,
            "verifier_weights_available": len(ver_weights) > 0,
            "event_evaluations_available": len(eval_files) > 0,
        },
    })


async def api_symposium_media(request: Request) -> Response:
    """Serve allowlisted symposium demonstration videos and example images with HTTP 206 Range support."""
    ctx = _ctx(request)
    rel = (request.path_params.get("asset_path") or "").strip().lstrip("/").replace("\\", "/")
    allowed_exact = {"original.mp4", "processed.mp4", "combined.mp4", "detector_only.mp4", "verified.mp4"}
    allowed_examples = {
        f"examples/{name}{ext}"
        for name in ("pothole", "shadow", "repaired_patch", "manhole_cover")
        for ext in (".jpg", ".jpeg", ".png", ".webp")
    }
    is_sample = (
        rel.startswith("samples/")
        and "/" not in rel[len("samples/"):]
        and Path(rel).suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    )
    if rel not in allowed_exact and rel not in allowed_examples and not is_sample:
        return JSONResponse({"error": "Asset not allowlisted."}, status_code=404)

    for base in (ctx.project_root / "results" / "symposium_demo", ctx.project_root / "frontend" / "public" / "symposium"):
        cand = (base / rel).resolve()
        try:
            cand.relative_to(base.resolve())
        except ValueError:
            continue
        if cand.is_file():
            mime = mimetypes.guess_type(str(cand))[0] or "application/octet-stream"
            if rel.endswith(".mp4"):
                return _range_file_response(cand, request, "video/mp4")
            return FileResponse(str(cand), media_type=mime)

    return JSONResponse({"error": "Demonstration asset not found."}, status_code=404)


async def api_symposium_predict(request: Request) -> JSONResponse:
    """Run on-demand trained detector (+ optional verifier) inference on an uploaded image or video."""
    import tempfile
    import time
    import cv2
    import numpy as np

    ctx = _ctx(request)
    det_dir = ctx.project_root / "models" / "detector"
    det_weights = sorted(det_dir.glob("*.pt")) if det_dir.is_dir() else []
    if not det_weights:
        return JSONResponse(
            {
                "error": "No trained detector checkpoint found in models/detector/. Place your trained .pt file (e.g. yolo11n_exp_c.pt) in models/detector/ to enable live model testing.",
                "available": False,
            },
            status_code=400,
        )

    settings = load_settings(ctx.settings_path)
    default_det = Path(settings.get("detector_path", ""))
    if not default_det.is_absolute():
        default_det = ctx.project_root / default_det

    form = await request.form()
    requested_model = str(form.get("model_name") or "").strip()
    if requested_model:
        model_path = (det_dir / Path(requested_model).name).resolve()
        if not model_path.is_file() or model_path.parent != det_dir.resolve():
            return JSONResponse({"error": f"Requested detector '{requested_model}' not found in models/detector/."}, status_code=400)
    elif default_det.is_file():
        model_path = default_det
    else:
        model_path = det_weights[0]

    upload = form.get("file")
    sample_rel = str(form.get("sample_path") or "").strip().lstrip("/").replace("\\", "/")

    is_video = False
    raw_bytes: Optional[bytes] = None
    upload_ext = ".jpg"
    bgr = None

    if upload is not None and hasattr(upload, "read"):
        fname = str(getattr(upload, "filename", "") or "").lower()
        ctype = str(getattr(upload, "content_type", "") or "").lower()
        upload_ext = Path(fname).suffix or ".bin"
        is_video = ctype.startswith("video/") or upload_ext in {".mp4", ".mov", ".avi", ".webm", ".mkv"}
        raw_bytes = await upload.read()
        limit_mb = 60 if is_video else 15
        if len(raw_bytes) > limit_mb * 1024 * 1024:
            return JSONResponse({"error": f"File exceeds {limit_mb} MB limit."}, status_code=400)
        if not is_video:
            arr = np.frombuffer(raw_bytes, dtype=np.uint8)
            bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    elif sample_rel:
        base_demo = (ctx.project_root / "results" / "symposium_demo").resolve()
        cand = (base_demo / sample_rel).resolve()
        try:
            cand.relative_to(base_demo)
        except ValueError:
            return JSONResponse({"error": "Invalid sample path."}, status_code=403)
        if cand.is_file():
            if cand.suffix.lower() in {".mp4", ".mov", ".avi", ".webm"}:
                is_video = True
                raw_bytes = cand.read_bytes()
                upload_ext = cand.suffix.lower()
            else:
                bgr = cv2.imread(str(cand))

    if not is_video and bgr is None:
        return JSONResponse({"error": "Please upload a valid image (JPG/PNG/WebP) or video (MP4/MOV/WebM)."}, status_code=400)

    from ultralytics import YOLO
    from src.detector.inference import predict_frame_detections
    from src.preprocessing.roi import DEFAULT_SOURCE_ROIS, SourceROI
    from src.verifier.interface import load_verifier
    from src.verifier.preprocessing import extract_padded_crop

    cache = getattr(request.app.state, "_symposium_cache", None)
    if cache is None:
        cache = {}
        request.app.state._symposium_cache = cache

    m_key = f"det:{model_path}"
    if m_key not in cache:
        cache[m_key] = YOLO(str(model_path))
    yolo_model = cache[m_key]

    meta = load_checkpoint_metadata(model_path)
    profile = str(meta.get("preprocessing_profile", "full_frame"))
    tile_wide = bool(meta.get("tile_wide_roi", False) or profile == "roi_tiled")
    roi = None
    if profile in {"roi", "roi_tiled"} or tile_wide:
        coords = (meta.get("source_rois") or {}).get("local_smartphone") or (meta.get("source_rois") or {}).get("local_dashcam")
        roi = SourceROI(*[float(v) for v in coords]) if isinstance(coords, (list, tuple)) and len(coords) == 4 else DEFAULT_SOURCE_ROIS["local_smartphone"]

    imgsz = int(meta.get("input_imgsz", 960))
    device = auto_device()

    ver_dir = ctx.project_root / "models" / "verifier"
    ver_weights = sorted(ver_dir.glob("*.pt")) if ver_dir.is_dir() else []
    default_ver = Path(settings.get("verifier_path", ""))
    if not default_ver.is_absolute():
        default_ver = ctx.project_root / default_ver
    ver_path = default_ver if default_ver.is_file() else (ver_weights[0] if ver_weights else None)

    verifier = None
    if ver_path is not None:
        v_key = f"ver:{ver_path}"
        if v_key not in cache:
            cache[v_key] = load_verifier(ver_path, threshold=float(settings.get("verifier_threshold", 0.5)), device=device)
        v_obj = cache[v_key]
        if v_obj.is_configured():
            verifier = v_obj

    def _infer_frame(frame_bgr: np.ndarray) -> list[dict[str, Any]]:
        preds = predict_frame_detections(
            yolo_model,
            frame_bgr,
            conf=0.15,
            iou=0.50,
            imgsz=imgsz,
            device=device,
            roi=roi,
            tile_wide_roi=tile_wide,
            target_class_id=0,
        )
        out = []
        for p in preds:
            x1, y1, x2, y2 = float(p["x1"]), float(p["y1"]), float(p["x2"]), float(p["y2"])
            ver_score = None
            ver_pass = None
            if verifier is not None:
                crop = extract_padded_crop(frame_bgr, (int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))), pad_frac=0.15)
                if crop is not None and crop.size > 0:
                    vres = verifier.score_crop(crop)
                    ver_score = round(float(vres.pothole_score), 4)
                    ver_pass = bool(vres.is_pothole)
            out.append({
                "x1": round(x1, 1),
                "y1": round(y1, 1),
                "x2": round(x2, 1),
                "y2": round(y2, 1),
                "conf": round(float(p["conf"]), 4),
                "verifier_score": ver_score,
                "verified_pothole": ver_pass,
            })
        return out

    t0 = time.perf_counter()

    if is_video and raw_bytes is not None:
        tmp_path: Optional[Path] = None
        try:
            with tempfile.NamedTemporaryFile(suffix=upload_ext, delete=False) as tf:
                tf.write(raw_bytes)
                tmp_path = Path(tf.name)
            cap = cv2.VideoCapture(str(tmp_path))
            if not cap.isOpened():
                return JSONResponse({"error": "Unable to decode uploaded video file."}, status_code=400)
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            max_samples = 12
            step = max(1, total_frames // max_samples) if total_frames > 0 else int(max(1, fps))
            frame_results = []
            idx = 0
            while len(frame_results) < max_samples:
                if total_frames > 0 and idx >= total_frames:
                    break
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                if w == 0 or h == 0:
                    h, w = frame.shape[:2]
                frame_results.append({
                    "t": round(idx / fps, 2),
                    "detections": _infer_frame(frame),
                })
                idx += step
            cap.release()
        finally:
            if tmp_path is not None and tmp_path.is_file():
                tmp_path.unlink(missing_ok=True)

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return JSONResponse({
            "media_type": "video",
            "model_used": model_path.name,
            "preprocessing": "roi_tiled" if tile_wide else profile,
            "verifier_used": ver_path.name if verifier is not None else None,
            "inference_ms": elapsed_ms,
            "image_width": int(w),
            "image_height": int(h),
            "detections": frame_results[0]["detections"] if frame_results else [],
            "frame_results": frame_results,
        })

    h, w = bgr.shape[:2]
    detections = _infer_frame(bgr)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    return JSONResponse({
        "media_type": "image",
        "model_used": model_path.name,
        "preprocessing": "roi_tiled" if tile_wide else profile,
        "verifier_used": ver_path.name if verifier is not None else None,
        "inference_ms": elapsed_ms,
        "image_width": int(w),
        "image_height": int(h),
        "detections": detections,
        "frame_results": [],
    })


def build_api_routes() -> list[Route]:
    return [
        Route("/api/health", api_health, methods=["GET"]),
        Route("/api/symposium/overview", api_symposium_overview, methods=["GET"]),
        Route("/api/symposium/media/{asset_path:path}", api_symposium_media, methods=["GET"]),
        Route("/api/symposium/predict", api_symposium_predict, methods=["POST"]),
        Route("/api/workspace", api_workspace, methods=["GET"]),
        Route("/api/overview", api_overview, methods=["GET"]),
        Route("/api/inspections", api_inspections_list, methods=["GET"]),
        Route("/api/inspections", api_inspections_create, methods=["POST"]),
        Route("/api/inspections/upload", api_inspections_upload, methods=["POST"]),
        Route("/api/inspections/{inspection_id}/jobs", api_inspections_start_job, methods=["POST"]),
        Route("/api/jobs/{job_id}", api_job_detail, methods=["GET"]),
        Route("/api/jobs/{job_id}/cancel", api_job_cancel, methods=["POST"]),
        Route("/api/reports", api_reports_list, methods=["GET"]),
        Route("/api/reports/bulk-review", api_reports_bulk_review, methods=["POST"]),
        Route("/api/reports/export/csv", api_reports_export_csv, methods=["GET"]),
        Route("/api/reports/export/geojson", api_reports_export_geojson, methods=["GET"]),
        Route("/api/reports/export/print", api_reports_export_print, methods=["GET"]),
        Route("/api/reports/{event_id}", api_report_detail, methods=["GET"]),
        Route("/api/reports/{event_id}/review", api_report_review, methods=["POST"]),
        Route("/api/reports/{event_id}/lifecycle", api_report_lifecycle, methods=["PATCH"]),
        Route("/api/map/features", api_map_features, methods=["GET"]),
        Route("/api/annotations/queue", api_annotations_queue, methods=["GET"]),
        Route("/api/annotations/videos", api_annotations_videos, methods=["GET"]),
        Route("/api/annotations/videos/{video_key}/frames", api_annotations_video_frames, methods=["GET"]),
        Route("/api/annotations/items/{image_id}", api_annotations_item_get, methods=["GET"]),
        Route("/api/annotations/items/{image_id}", api_annotations_item_put, methods=["PUT"]),
        Route("/api/annotations/items/{image_id}/draft", api_annotations_item_draft, methods=["POST"]),
        Route("/api/annotations/items/{image_id}/review", api_annotations_item_review, methods=["POST"]),
        Route("/api/annotations/items/{image_id}/ai-suggest", api_annotations_item_ai_suggest, methods=["POST"]),
        Route("/api/annotations/items/{image_id}/roi-preview", api_annotations_item_roi_preview, methods=["GET"]),
        Route("/api/redaction/{target_id}", api_redaction_get, methods=["GET"]),
        Route("/api/redaction/{target_id}", api_redaction_save, methods=["POST"]),
        Route("/api/redaction/{target_id}/auto-detect", api_redaction_auto_detect, methods=["POST"]),
        Route("/api/contributions", api_contributions_list, methods=["GET"]),
        Route("/api/contributions/upload", api_contributions_upload, methods=["POST"]),
        Route("/api/contributions/{contribution_id}/annotate", api_contributions_annotate, methods=["PUT"]),
        Route("/api/contributions/{contribution_id}/submit", api_contributions_submit, methods=["POST"]),
        Route("/api/contributions/{contribution_id}/review", api_contributions_review, methods=["POST"]),
        Route("/api/contributions/{contribution_id}", api_contributions_delete, methods=["DELETE"]),
        Route("/api/research/dataset", api_research_dataset, methods=["GET"]),
        Route("/api/research/models", api_research_models, methods=["GET"]),
        Route("/api/research/experiments", api_research_experiments, methods=["GET"]),
        Route("/api/research/evaluate-policy", api_research_evaluate_policy, methods=["POST"]),
        Route("/api/research/hard-negatives", api_research_hard_negatives, methods=["GET"]),
        Route("/api/settings", api_settings_get, methods=["GET"]),
        Route("/api/settings", api_settings_put, methods=["PUT"]),
        Route("/api/system/diagnostics", api_system_diagnostics, methods=["GET"]),
        Route("/api/system/audit-log", api_system_audit_log, methods=["GET"]),
        Route("/api/system/validate-dataset", api_system_validate_dataset, methods=["POST"]),
        Route("/api/media/annotation/{image_id}", api_media_annotation, methods=["GET"]),
        Route("/api/media/event/{event_id}/{kind}", api_media_event, methods=["GET"]),
        Route("/api/media/contribution/{contribution_id}", api_media_contribution, methods=["GET"]),
        Route("/api/media/video", api_media_video, methods=["GET"]),
    ]
