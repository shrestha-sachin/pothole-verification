"""Persistent background job manager for non-blocking road inspection analysis and video rendering."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import logging
import shutil
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Optional

import cv2

from src.database import Database
from src.detector.video_sampler import get_video_metadata, iter_frames
from src.evaluation.policies import PolicyConfig, apply_policies
from src.preprocessing.roi import DEFAULT_SOURCE_ROIS, SourceROI
from src.tracking.event_grouper import EventGrouper
from src.utils.config import load_checkpoint_metadata
from src.verifier.interface import load_verifier
from src.video.annotated_renderer import AnnotatedVideoRenderer, RenderProgress

logger = logging.getLogger(__name__)


class JobCancelledError(Exception):
    """Raised when an operator cancels a running inspection job."""


def auto_device() -> str:
    try:
        import torch
        if torch.backends.mps.is_available():
            return "mps"
        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    return "cpu"


def _file_sha256(path: Optional[Path]) -> Optional[str]:
    if not path or not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_checkpoint_preprocessing(
    model_path: Path,
    video_path: Optional[Path] = None,
) -> tuple[dict[str, Any], Optional[SourceROI], bool, str]:
    meta = load_checkpoint_metadata(model_path)
    profile = str(meta.get("preprocessing_profile", "full_frame"))
    tile_wide = bool(meta.get("tile_wide_roi", False) or profile == "roi_tiled")
    if profile not in {"roi", "roi_tiled"} and not tile_wide:
        return meta, None, False, "Full-frame preprocessing (no Road ROI crop)."

    if video_path is not None:
        vposix = video_path.as_posix().lower()
        if "_roi" in video_path.stem.lower() or "/processed/" in vposix:
            return meta, None, False, "Pre-cropped input detected; skipping Road ROI crop."

    src_key = "local_smartphone" if (video_path and "smartphone" in video_path.as_posix().lower()) else "local_dashcam"
    coords = (meta.get("source_rois") or {}).get(src_key)
    roi = SourceROI(*[float(v) for v in coords]) if isinstance(coords, (list, tuple)) and len(coords) == 4 else DEFAULT_SOURCE_ROIS[src_key]
    note = (
        f"Applying {src_key} Road ROI with 15% overlap horizontal tiling and NMS merge."
        if tile_wide
        else f"Applying {src_key} Road ROI crop to raw frames."
    )
    return meta, roi, tile_wide, note


class InspectionJobManager:
    """Single-worker queue executing YOLO/BoT-SORT/MobileNetV3 jobs without blocking API threads."""

    def __init__(
        self,
        db: Database,
        project_root: Path,
        evidence_root: Path,
        annotated_dir: Path,
    ) -> None:
        self.db = db
        self.project_root = project_root
        self.evidence_root = evidence_root
        self.annotated_dir = annotated_dir
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="roadlens-job")
        self._lock = threading.Lock()
        self._cancel_flags: set[str] = set()
        # Recover cleanly from any previously interrupted server session
        interrupted = self.db.mark_stale_jobs_interrupted()
        if interrupted:
            logger.warning("Marked %d stale running job(s) from prior session as interrupted.", interrupted)

    def submit_job(
        self,
        *,
        inspection_id: str,
        video_id: str,
        video_path: Path,
        road_name: str,
        mode: str,
        preset: str,
        model_path: Path,
        verifier_path: Optional[Path],
        config: dict[str, Any],
        gps_latitude: Optional[float] = None,
        gps_longitude: Optional[float] = None,
        location_provenance: str = "unknown",
        location_notes: str = "",
    ) -> tuple[dict[str, Any], bool]:
        """Queue a job, or return the already-active job for (video_id, mode) to prevent duplicates."""
        with self._lock:
            existing = self.db.get_active_job_for_video(video_id, mode)
            if existing is not None:
                return existing, True

            job_id = f"job_{uuid.uuid4().hex[:12]}"
            job = self.db.create_job(
                {
                    "job_id": job_id,
                    "inspection_id": inspection_id,
                    "video_id": video_id,
                    "mode": mode,
                    "preset": preset,
                    "status": "queued",
                    "stage": "Queued for inspection processing",
                    "config": {
                        **config,
                        "model_path": str(model_path),
                        "verifier_path": str(verifier_path) if verifier_path else "",
                        "road_name": road_name,
                    },
                }
            )
            self._executor.submit(
                self._execute,
                job_id=job_id,
                inspection_id=inspection_id,
                video_id=video_id,
                video_path=video_path,
                road_name=road_name,
                mode=mode,
                model_path=model_path,
                verifier_path=verifier_path,
                config=config,
                gps_latitude=gps_latitude,
                gps_longitude=gps_longitude,
                location_provenance=location_provenance,
                location_notes=location_notes,
            )
            return job, False

    def cancel_job(self, job_id: str) -> Optional[dict[str, Any]]:
        with self._lock:
            job = self.db.get_job(job_id)
            if not job:
                return None
            if job["status"] in ("completed", "failed", "cancelled"):
                return job
            self._cancel_flags.add(job_id)
            self.db.update_job(job_id, cancel_requested=1, stage="Cancelling after current frame...")
            if job["status"] == "queued":
                self.db.update_job(
                    job_id,
                    status="cancelled",
                    stage="Cancelled before start",
                    finished_at=self.db._now(),
                )
            return self.db.get_job(job_id)

    def _check_cancel(self, job_id: str) -> None:
        if job_id in self._cancel_flags:
            raise JobCancelledError("Cancelled by operator.")
        row = self.db.get_job(job_id)
        if row and row.get("cancel_requested"):
            raise JobCancelledError("Cancelled by operator.")

    def _execute(
        self,
        *,
        job_id: str,
        inspection_id: str,
        video_id: str,
        video_path: Path,
        road_name: str,
        mode: str,
        model_path: Path,
        verifier_path: Optional[Path],
        config: dict[str, Any],
        gps_latitude: Optional[float],
        gps_longitude: Optional[float],
        location_provenance: str,
        location_notes: str,
    ) -> None:
        t0 = time.time()
        attempt_root = self.evidence_root / "runs" / uuid.uuid4().hex
        try:
            self.db.update_job(
                job_id,
                status="running",
                stage="Validating video and model checkpoint",
                started_at=self.db._now(),
            )
            self._check_cancel(job_id)

            if not model_path.is_file():
                raise FileNotFoundError(f"Detector checkpoint not found: {model_path}")

            meta = get_video_metadata(str(video_path))
            try:
                meta["filepath"] = video_path.resolve().relative_to(self.project_root.resolve()).as_posix()
            except ValueError:
                meta["filepath"] = video_path.as_posix()
            meta["road_segment_id"] = road_name or "Not specified"
            if meta.get("error") or not meta.get("duration_sec", 0) > 0:
                raise ValueError(meta.get("error", "Video must report a positive duration."))

            ckpt_meta, roi, tile_wide, _ = resolve_checkpoint_preprocessing(model_path, video_path)
            device = auto_device()
            conf = float(config.get("detector_conf", 0.35))
            iou = float(config.get("detector_iou", 0.45))
            imgsz = int(ckpt_meta.get("input_imgsz") or config.get("imgsz", 960))

            if mode == "marked_video":
                self.db.update_job(
                    job_id,
                    stage="Rendering annotated inspection video",
                    total_frames=int(meta.get("frame_count") or 0),
                )
                renderer = AnnotatedVideoRenderer(output_dir=self.annotated_dir)

                def on_render(prog: RenderProgress) -> None:
                    self._check_cancel(job_id)
                    self.db.update_job(
                        job_id,
                        stage="Rendering annotated video frames",
                        frames_processed=prog.current_frame,
                        total_frames=prog.total_frames,
                        candidate_count=prog.detections_count,
                        elapsed_sec=round(time.time() - t0, 2),
                    )

                render_meta = renderer.render_annotated_video(
                    video_path=video_path,
                    model=model_path,
                    conf_threshold=conf,
                    iou_threshold=iou,
                    imgsz=imgsz,
                    device=device,
                    use_tracking=bool(config.get("tracking", True)),
                    progress_callback=on_render,
                    roi=roi,
                    preprocessing_profile=str(ckpt_meta.get("preprocessing_profile", "full_frame")),
                    tile_wide_roi=tile_wide,
                )
                self.db.save_annotated_video(render_meta)
                if not self.db.get_video(video_id):
                    self.db.register_video(video_id, meta)
                summary = {
                    "mode": "marked_video",
                    "annotated_job_id": render_meta.job_id,
                    "output_video_path": render_meta.output_video_path,
                    "total_detections_drawn": render_meta.total_detections_drawn,
                    "unique_tracks": len(render_meta.unique_track_ids),
                    "elapsed_sec": round(time.time() - t0, 2),
                }
                self.db.update_job(
                    job_id,
                    status="completed",
                    stage="Completed",
                    finished_at=self.db._now(),
                    elapsed_sec=round(time.time() - t0, 2),
                    candidate_count=render_meta.total_detections_drawn,
                    result_summary_json=json.dumps(summary),
                )
                return

            # Default mode: review_events (Detection + BoT-SORT tracking + Visual Verification)
            from ultralytics import YOLO

            sample_fps = float(config.get("sample_fps", 5.0))
            min_obs = int(config.get("min_obs", 2))
            temporal_window = int(config.get("temporal_window", 5))
            v_thresh = float(config.get("verifier_threshold", 0.50))
            generate_clips = bool(config.get("generate_clips", False))
            expected_frames = max(1, int((meta.get("duration_sec") or 0) * sample_fps))

            self.db.update_job(
                job_id,
                stage="Loading YOLO pothole detector",
                total_frames=expected_frames,
            )
            model = YOLO(str(model_path))
            grouper = EventGrouper(
                video_id=video_id,
                road_segment_id=road_name,
                policy_b_min_obs=min_obs,
                policy_b_window_frames=temporal_window,
            )
            grouper.validate_checkpoint(model)

            actual_frames = [0]

            def on_prog(fi: int, tot: int) -> None:
                self._check_cancel(job_id)
                actual_frames[0] = fi
                self.db.update_job(
                    job_id,
                    stage="Detecting and tracking road defect candidates",
                    frames_processed=fi,
                    total_frames=max(expected_frames, tot or fi),
                    elapsed_sec=round(time.time() - t0, 2),
                )

            frame_iter = iter_frames(str(video_path), target_fps=sample_fps)
            events = grouper.process_video_stream(
                frame_iter=frame_iter,
                model=model,
                conf=conf,
                iou=iou,
                imgsz=imgsz,
                device=device,
                evidence_root=attempt_root,
                video_path=video_path,
                generate_clips=generate_clips,
                total_expected_frames=expected_frames,
                progress_callback=on_prog,
                roi=roi,
                tile_wide_roi=tile_wide,
            )
            self._check_cancel(job_id)

            self.db.update_job(
                job_id,
                stage="Applying visual verification & reporting policies",
                frames_processed=actual_frames[0],
                candidate_count=len(events),
                elapsed_sec=round(time.time() - t0, 2),
            )
            verifier = load_verifier(verifier_path, threshold=v_thresh) if verifier_path else load_verifier(None)
            verifier_configured = verifier.is_configured()
            if verifier_configured:
                for ev in events:
                    if ev.crop_path and Path(ev.crop_path).exists():
                        cbgr = cv2.imread(ev.crop_path)
                        if cbgr is not None:
                            res = verifier.score_crop(cbgr)
                            ev.policy_c_score = res.pothole_score
                            ev.policy_c_retained = res.is_pothole
            else:
                for ev in events:
                    ev.policy_c_score = None
                    ev.policy_c_retained = None

            pcfg = PolicyConfig(
                conf_threshold=conf,
                min_obs=min_obs,
                temporal_window_frames=temporal_window,
                verifier_threshold=v_thresh,
                policy_c_requires_policy_b=False,
            )
            apply_policies(events, pcfg)

            run_config: dict[str, Any] = {
                "run_id": attempt_root.name,
                "inspection_id": inspection_id,
                "sample_fps": sample_fps,
                "model_path": str(model_path),
                "detector_conf": conf,
                "detector_iou": iou,
                "imgsz": imgsz,
                "min_obs": min_obs,
                "temporal_window_frames": temporal_window,
                "verifier_path": str(verifier_path) if verifier_path else None,
                "verifier_threshold": v_thresh,
                "preprocessing_profile": ckpt_meta.get("preprocessing_profile", "full_frame"),
                "tile_wide_roi": tile_wide,
                "applied_roi": list(roi.to_tuple()) if roi is not None else None,
                "detector_sha256": _file_sha256(model_path),
                "verifier_sha256": _file_sha256(verifier_path) if verifier_path and verifier_path.is_file() else None,
                "tracker": events[0].tracker_config if events else grouper._tracker_config_snapshot(),
                "packages": {},
                "status": "complete",
            }
            for pkg in ("ultralytics", "torch", "torchvision", "numpy"):
                try:
                    run_config["packages"][pkg] = importlib.metadata.version(pkg)
                except importlib.metadata.PackageNotFoundError:
                    run_config["packages"][pkg] = "not installed"

            self.db.update_job(job_id, stage="Publishing verified candidate records to database")
            transfer = self.db.replace_completed_run(
                video_id,
                meta,
                events,
                run_config,
                actual_frames[0],
                preserve_reviews=True,
            )
            # Propagate manual or extracted inspection GPS provenance onto new event lifecycles
            if gps_latitude is not None and gps_longitude is not None:
                for ev in events:
                    self.db.update_report_lifecycle(
                        ev.event_id,
                        gps_latitude=gps_latitude,
                        gps_longitude=gps_longitude,
                        location_provenance=location_provenance,
                        location_notes=location_notes,
                    )

            retained_b = sum(1 for e in events if e.policy_b_retained)
            retained_c = sum(1 for e in events if e.policy_c_retained is True)
            rejected_c = sum(1 for e in events if e.policy_c_retained is False)
            summary = {
                "mode": "review_events",
                "total_candidates": len(events),
                "policy_b_retained": retained_b,
                "verifier_configured": verifier_configured,
                "verifier_retained": retained_c if verifier_configured else None,
                "verifier_rejected": rejected_c if verifier_configured else None,
                "frames_processed": actual_frames[0],
                "reviews_transferred": transfer.get("transferred", 0),
                "elapsed_sec": round(time.time() - t0, 2),
                "notice": "Model-detected candidates require human verification before official reporting.",
            }
            self.db.update_job(
                job_id,
                status="completed",
                stage="Completed",
                frames_processed=actual_frames[0],
                candidate_count=len(events),
                finished_at=self.db._now(),
                elapsed_sec=round(time.time() - t0, 2),
                result_summary_json=json.dumps(summary),
            )
        except JobCancelledError as exc:
            shutil.rmtree(attempt_root, ignore_errors=True)
            self.db.update_job(
                job_id,
                status="cancelled",
                stage="Cancelled",
                finished_at=self.db._now(),
                elapsed_sec=round(time.time() - t0, 2),
                error_message=str(exc),
            )
        except Exception as exc:
            logger.exception("Inspection job %s failed", job_id)
            shutil.rmtree(attempt_root, ignore_errors=True)
            self.db.update_job(
                job_id,
                status="failed",
                stage="Failed",
                finished_at=self.db._now(),
                elapsed_sec=round(time.time() - t0, 2),
                error_message=str(exc),
            )
        finally:
            self._cancel_flags.discard(job_id)
