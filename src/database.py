"""SQLite persistence layer for the pothole verification dashboard.

Schema:
  videos       — registered video files
  events       — candidate pothole events (one row per CandidateEvent)
  detections   — individual frame-level detector observations per event
  reviews      — human review decisions (FK → events)

Design rules:
  - Video files, evidence images, and clips are stored as filesystem paths only.
  - Model predictions are never overwritten by human corrections; both are preserved.
  - All timestamps are stored in milliseconds (integer).
  - UUIDs are stored as TEXT.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Generator, Optional

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Schema DDL
# ---------------------------------------------------------------------------

_SCHEMA_SQL = """
PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS videos (
    video_id            TEXT PRIMARY KEY,
    filename            TEXT NOT NULL,
    filepath            TEXT NOT NULL,
    road_segment_id     TEXT NOT NULL DEFAULT 'seg_001',
    duration_sec        REAL,
    fps                 REAL,
    width               INTEGER,
    height              INTEGER,
    file_size_mb        REAL,
    registered_at       TEXT NOT NULL,
    processing_status   TEXT NOT NULL DEFAULT 'pending',
    processing_started  TEXT,
    processing_finished TEXT,
    processing_error    TEXT,
    sample_fps          REAL,
    model_path          TEXT,
    model_version       TEXT,
    detector_conf       REAL,
    detector_iou        REAL,
    total_frames_sampled INTEGER,
    notes               TEXT
);

CREATE TABLE IF NOT EXISTS events (
    event_id            TEXT PRIMARY KEY,
    video_id            TEXT NOT NULL REFERENCES videos(video_id),
    road_segment_id     TEXT NOT NULL DEFAULT 'seg_001',
    track_id            INTEGER,
    first_timestamp_ms  INTEGER NOT NULL,
    last_timestamp_ms   INTEGER NOT NULL,
    first_frame_index   INTEGER,
    last_frame_index    INTEGER,
    duration_ms         INTEGER,
    observation_count   INTEGER NOT NULL DEFAULT 0,
    detector_conf_max   REAL,
    detector_conf_mean  REAL,
    rep_x1              INTEGER,
    rep_y1              INTEGER,
    rep_x2              INTEGER,
    rep_y2              INTEGER,
    rep_timestamp_ms    INTEGER,
    rep_frame_index     INTEGER,
    full_frame_path     TEXT,
    crop_path           TEXT,
    clip_path           TEXT,
    tracker_config      TEXT,          -- JSON blob
    policy_a_retained   INTEGER NOT NULL DEFAULT 1,
    policy_b_retained   INTEGER NOT NULL DEFAULT 0,
    policy_c_score      REAL,
    policy_c_retained   INTEGER,
    created_at          TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS detections (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    event_id            TEXT NOT NULL REFERENCES events(event_id),
    video_id            TEXT NOT NULL,
    frame_index         INTEGER NOT NULL,
    timestamp_ms        INTEGER NOT NULL,
    x1                  INTEGER NOT NULL,
    y1                  INTEGER NOT NULL,
    x2                  INTEGER NOT NULL,
    y2                  INTEGER NOT NULL,
    conf                REAL NOT NULL,
    laplacian_var       REAL
);

CREATE TABLE IF NOT EXISTS reviews (
    review_id           INTEGER PRIMARY KEY AUTOINCREMENT,
    event_id            TEXT NOT NULL REFERENCES events(event_id),
    decision            TEXT NOT NULL,   -- confirmed | rejected | uncertain | flag_grouping
    fp_category         TEXT,            -- shadow | repaired_patch | manhole | ordinary_road | other
    reviewer_notes      TEXT,
    reviewed_at         TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_events_video_id ON events(video_id);
CREATE INDEX IF NOT EXISTS idx_events_first_ts ON events(first_timestamp_ms);
CREATE INDEX IF NOT EXISTS idx_detections_event_id ON detections(event_id);
CREATE INDEX IF NOT EXISTS idx_reviews_event_id ON reviews(event_id);

CREATE TABLE IF NOT EXISTS annotated_videos (
    job_id              TEXT PRIMARY KEY,
    video_id            TEXT NOT NULL,
    input_video_path    TEXT NOT NULL,
    output_video_path   TEXT NOT NULL,
    model_path          TEXT NOT NULL,
    model_checkpoint    TEXT NOT NULL,
    detector_conf       REAL NOT NULL,
    iou_threshold       REAL NOT NULL,
    imgsz               INTEGER NOT NULL,
    source_fps          REAL NOT NULL,
    source_frame_count  INTEGER NOT NULL,
    source_width        INTEGER,
    source_height       INTEGER,
    source_duration_sec REAL,
    processed_frame_count INTEGER NOT NULL,
    output_fps          REAL NOT NULL,
    output_frame_count  INTEGER NOT NULL,
    output_width        INTEGER NOT NULL,
    output_height       INTEGER NOT NULL,
    processing_duration REAL NOT NULL,
    effective_fps       REAL NOT NULL,
    total_detections    INTEGER NOT NULL DEFAULT 0,
    unique_tracks       INTEGER NOT NULL DEFAULT 0,
    status              TEXT NOT NULL DEFAULT 'completed',
    error_message       TEXT,
    ffmpeg_transcoded   INTEGER NOT NULL DEFAULT 0,
    created_at          TEXT NOT NULL,
    metadata_json       TEXT
);

CREATE INDEX IF NOT EXISTS idx_annotated_videos_video_id ON annotated_videos(video_id);
CREATE INDEX IF NOT EXISTS idx_annotated_videos_created ON annotated_videos(created_at);
"""

# ---------------------------------------------------------------------------
# Database connection manager
# ---------------------------------------------------------------------------

class Database:
    """Thin wrapper around a SQLite connection."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _init_schema(self) -> None:
        with self._conn() as conn:
            conn.executescript(_SCHEMA_SQL)
            conn.execute("CREATE TABLE IF NOT EXISTS run_archive (run_id TEXT PRIMARY KEY, video_id TEXT NOT NULL, archived_at TEXT NOT NULL, snapshot TEXT NOT NULL)")
            vcols = [r[1] for r in conn.execute("PRAGMA table_info(videos)")]
            if "run_config" not in vcols:
                conn.execute("ALTER TABLE videos ADD COLUMN run_config TEXT")
            # Add columns if migrating from earlier schema
            cols = [r[1] for r in conn.execute("PRAGMA table_info(events)").fetchall()]
            if "rep_timestamp_ms" not in cols:
                conn.execute("ALTER TABLE events ADD COLUMN rep_timestamp_ms INTEGER")
            if "rep_frame_index" not in cols:
                conn.execute("ALTER TABLE events ADD COLUMN rep_frame_index INTEGER")
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS inspections (
                    inspection_id       TEXT PRIMARY KEY,
                    title               TEXT NOT NULL,
                    inspection_date     TEXT NOT NULL,
                    road_name           TEXT NOT NULL,
                    footage_source      TEXT NOT NULL DEFAULT 'dashcam',
                    camera_type         TEXT DEFAULT '',
                    video_id            TEXT,
                    filepath            TEXT DEFAULT '',
                    gps_latitude        REAL,
                    gps_longitude       REAL,
                    location_provenance TEXT NOT NULL DEFAULT 'unknown',
                    location_notes      TEXT DEFAULT '',
                    notes               TEXT DEFAULT '',
                    created_by_role     TEXT NOT NULL DEFAULT 'municipal_inspector',
                    created_at          TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS inspection_jobs (
                    job_id              TEXT PRIMARY KEY,
                    inspection_id       TEXT,
                    video_id            TEXT NOT NULL,
                    mode                TEXT NOT NULL DEFAULT 'review_events',
                    preset              TEXT NOT NULL DEFAULT 'standard',
                    status              TEXT NOT NULL DEFAULT 'queued',
                    stage               TEXT DEFAULT 'queued',
                    frames_processed    INTEGER NOT NULL DEFAULT 0,
                    total_frames        INTEGER NOT NULL DEFAULT 0,
                    candidate_count     INTEGER NOT NULL DEFAULT 0,
                    started_at          TEXT,
                    finished_at         TEXT,
                    elapsed_sec         REAL NOT NULL DEFAULT 0.0,
                    error_message       TEXT,
                    config_json         TEXT,
                    result_summary_json TEXT,
                    cancel_requested    INTEGER NOT NULL DEFAULT 0,
                    created_at          TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS report_lifecycle (
                    event_id            TEXT PRIMARY KEY REFERENCES events(event_id),
                    maintenance_status  TEXT NOT NULL DEFAULT 'not_scheduled',
                    priority            TEXT NOT NULL DEFAULT 'unassigned',
                    assigned_reviewer   TEXT DEFAULT '',
                    assigned_crew       TEXT DEFAULT '',
                    gps_latitude        REAL,
                    gps_longitude       REAL,
                    location_provenance TEXT NOT NULL DEFAULT 'unknown',
                    location_notes      TEXT DEFAULT '',
                    updated_at          TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS review_history (
                    history_id          INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_id            TEXT NOT NULL,
                    actor_role          TEXT NOT NULL DEFAULT 'municipal_inspector',
                    actor_name          TEXT NOT NULL DEFAULT 'Local Reviewer',
                    action_type         TEXT NOT NULL,
                    previous_value      TEXT,
                    new_value           TEXT,
                    reason              TEXT,
                    notes               TEXT,
                    created_at          TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS hard_negative_candidates (
                    candidate_id        TEXT PRIMARY KEY,
                    event_id            TEXT NOT NULL,
                    video_id            TEXT NOT NULL,
                    crop_path           TEXT,
                    full_frame_path     TEXT,
                    fp_category         TEXT NOT NULL,
                    source_split        TEXT NOT NULL DEFAULT 'unknown',
                    eligibility_status  TEXT NOT NULL DEFAULT 'pending_eligibility_check',
                    reviewed_by         TEXT DEFAULT '',
                    notes               TEXT DEFAULT '',
                    created_at          TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS contributions (
                    contribution_id     TEXT PRIMARY KEY,
                    contributor_label   TEXT DEFAULT 'Public Contributor',
                    title               TEXT NOT NULL,
                    road_name           TEXT NOT NULL,
                    media_type          TEXT NOT NULL,
                    raw_filepath        TEXT NOT NULL,
                    redacted_filepath   TEXT DEFAULT '',
                    consent_accepted    INTEGER NOT NULL DEFAULT 0,
                    retention_days      INTEGER NOT NULL DEFAULT 90,
                    gps_latitude        REAL,
                    gps_longitude       REAL,
                    location_provenance TEXT NOT NULL DEFAULT 'unknown',
                    ai_draft_boxes_json TEXT DEFAULT '[]',
                    contributor_boxes_json TEXT DEFAULT '[]',
                    negative_regions_json TEXT DEFAULT '[]',
                    uncertain           INTEGER NOT NULL DEFAULT 0,
                    unsuitable          INTEGER NOT NULL DEFAULT 0,
                    notes               TEXT DEFAULT '',
                    status              TEXT NOT NULL DEFAULT 'draft',
                    reviewer_feedback   TEXT DEFAULT '',
                    reviewed_by         TEXT DEFAULT '',
                    reviewed_at         TEXT,
                    created_at          TEXT NOT NULL,
                    updated_at          TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS privacy_redactions (
                    target_id           TEXT PRIMARY KEY,
                    target_type         TEXT NOT NULL,
                    source_filepath     TEXT NOT NULL,
                    redacted_filepath   TEXT DEFAULT '',
                    masks_json          TEXT NOT NULL DEFAULT '[]',
                    auto_detected_count INTEGER NOT NULL DEFAULT 0,
                    reviewed            INTEGER NOT NULL DEFAULT 0,
                    updated_at          TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS audit_log (
                    audit_id            INTEGER PRIMARY KEY AUTOINCREMENT,
                    actor_role          TEXT NOT NULL,
                    action              TEXT NOT NULL,
                    target_type         TEXT DEFAULT '',
                    target_id           TEXT DEFAULT '',
                    details_json        TEXT DEFAULT '{}',
                    created_at          TEXT NOT NULL
                );
            """)

    @contextmanager
    def _conn(self) -> Generator[sqlite3.Connection, None, None]:
        if getattr(self, "_transaction", None) is not None:
            yield self._transaction
            return
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _now(self) -> str:
        return datetime.now(timezone.utc).isoformat()

    # ------------------------------------------------------------------
    # Video registration
    # ------------------------------------------------------------------

    def register_video(self, video_id: str, meta: dict) -> None:
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO videos
                  (video_id, filename, filepath, road_segment_id, duration_sec,
                   fps, width, height, file_size_mb, registered_at,
                   processing_status, notes)
                VALUES
                  (:video_id, :filename, :filepath, :road_segment_id, :duration_sec,
                   :fps, :width, :height, :file_size_mb, :registered_at,
                   :processing_status, :notes)
                ON CONFLICT(video_id) DO UPDATE SET
                    filename=excluded.filename, filepath=excluded.filepath,
                    road_segment_id=excluded.road_segment_id,
                    duration_sec=excluded.duration_sec, fps=excluded.fps,
                    width=excluded.width, height=excluded.height,
                    file_size_mb=excluded.file_size_mb
                """,
                {
                    "video_id": video_id,
                    "filename": meta.get("filename", ""),
                    "filepath": meta.get("filepath", ""),
                    "road_segment_id": meta.get("road_segment_id", "seg_001"),
                    "duration_sec": meta.get("duration_sec"),
                    "fps": meta.get("fps"),
                    "width": meta.get("width"),
                    "height": meta.get("height"),
                    "file_size_mb": meta.get("file_size_mb"),
                    "registered_at": self._now(),
                    "processing_status": "pending",
                    "notes": meta.get("notes", ""),
                },
            )

    def mark_processing_started(self, video_id: str, run_config: dict) -> None:
        with self._conn() as conn:
            conn.execute(
                """
                UPDATE videos SET
                    processing_status   = 'processing',
                    run_config          = :run_config,
                    processing_started  = :ts,
                    sample_fps          = :sample_fps,
                    model_path          = :model_path,
                    detector_conf       = :detector_conf,
                    detector_iou        = :detector_iou
                WHERE video_id = :video_id
                """,
                {
                    "video_id": video_id,
                    "ts": self._now(),
                    "run_config": json.dumps(run_config),
                    "sample_fps": run_config.get("sample_fps"),
                    "model_path": run_config.get("model_path"),
                    "detector_conf": run_config.get("detector_conf"),
                    "detector_iou": run_config.get("detector_iou"),
                },
            )

    def mark_processing_done(self, video_id: str, frames_sampled: int) -> None:
        with self._conn() as conn:
            conn.execute(
                """
                UPDATE videos SET
                    processing_status       = 'done',
                    processing_finished     = :ts,
                    total_frames_sampled    = :frames
                WHERE video_id = :video_id
                """,
                {"video_id": video_id, "ts": self._now(), "frames": frames_sampled},
            )

    def mark_processing_error(self, video_id: str, error: str) -> None:
        with self._conn() as conn:
            conn.execute(
                """
                UPDATE videos SET
                    processing_status = 'error',
                    processing_error  = :error,
                    processing_finished = :ts
                WHERE video_id = :video_id
                """,
                {"video_id": video_id, "error": error, "ts": self._now()},
            )

    # ------------------------------------------------------------------
    # Event persistence
    # ------------------------------------------------------------------

    def save_events(self, events: list) -> None:
        """Insert or replace CandidateEvent objects."""
        with self._conn() as conn:
            for ev in events:
                rep_ts = getattr(ev, "rep_timestamp_ms", ev.first_timestamp_ms)
                rep_fi = getattr(ev, "rep_frame_index", ev.first_frame_index)
                conn.execute(
                    """
                    INSERT OR REPLACE INTO events
                      (event_id, video_id, road_segment_id, track_id,
                       first_timestamp_ms, last_timestamp_ms,
                       first_frame_index, last_frame_index, duration_ms,
                       observation_count, detector_conf_max, detector_conf_mean,
                       rep_x1, rep_y1, rep_x2, rep_y2, rep_timestamp_ms, rep_frame_index,
                       full_frame_path, crop_path, clip_path,
                       tracker_config, policy_a_retained, policy_b_retained,
                       policy_c_score, policy_c_retained, created_at)
                    VALUES
                      (:event_id, :video_id, :road_segment_id, :track_id,
                       :first_timestamp_ms, :last_timestamp_ms,
                       :first_frame_index, :last_frame_index, :duration_ms,
                       :observation_count, :detector_conf_max, :detector_conf_mean,
                       :rep_x1, :rep_y1, :rep_x2, :rep_y2, :rep_timestamp_ms, :rep_frame_index,
                       :full_frame_path, :crop_path, :clip_path,
                       :tracker_config, :policy_a_retained, :policy_b_retained,
                       :policy_c_score, :policy_c_retained, :created_at)
                    """,
                    {
                        "event_id": ev.event_id,
                        "video_id": ev.video_id,
                        "road_segment_id": ev.road_segment_id,
                        "track_id": ev.track_id,
                        "first_timestamp_ms": ev.first_timestamp_ms,
                        "last_timestamp_ms": ev.last_timestamp_ms,
                        "first_frame_index": ev.first_frame_index,
                        "last_frame_index": ev.last_frame_index,
                        "duration_ms": ev.duration_ms,
                        "observation_count": ev.observation_count,
                        "detector_conf_max": ev.detector_conf_max,
                        "detector_conf_mean": ev.detector_conf_mean,
                        "rep_x1": ev.rep_x1,
                        "rep_y1": ev.rep_y1,
                        "rep_x2": ev.rep_x2,
                        "rep_y2": ev.rep_y2,
                        "rep_timestamp_ms": rep_ts,
                        "rep_frame_index": rep_fi,
                        "full_frame_path": ev.full_frame_path,
                        "crop_path": ev.crop_path,
                        "clip_path": ev.clip_path,
                        "tracker_config": json.dumps(ev.tracker_config),
                        "policy_a_retained": int(ev.policy_a_retained),
                        "policy_b_retained": int(ev.policy_b_retained),
                        "policy_c_score": ev.policy_c_score,
                        "policy_c_retained": (
                            int(ev.policy_c_retained)
                            if ev.policy_c_retained is not None else None
                        ),
                        "created_at": self._now(),
                    },
                )
                # Save individual observations
                for obs in getattr(ev, "observations", []):
                    conn.execute(
                        """
                        INSERT INTO detections
                          (event_id, video_id, frame_index, timestamp_ms,
                           x1, y1, x2, y2, conf, laplacian_var)
                        VALUES
                          (:event_id, :video_id, :frame_index, :timestamp_ms,
                           :x1, :y1, :x2, :y2, :conf, :laplacian_var)
                        """,
                        {
                            "event_id": ev.event_id,
                            "video_id": ev.video_id,
                            "frame_index": obs.frame_index,
                            "timestamp_ms": obs.timestamp_ms,
                            "x1": obs.x1, "y1": obs.y1,
                            "x2": obs.x2, "y2": obs.y2,
                            "conf": obs.conf,
                            "laplacian_var": obs.laplacian_var,
                        },
                    )

    # ------------------------------------------------------------------
    # Review persistence
    # ------------------------------------------------------------------

    def save_review(
        self,
        event_id: str,
        decision: str,
        fp_category: Optional[str] = None,
        notes: str = "",
        actor_role: str = "municipal_inspector",
        actor_name: str = "Local Reviewer",
    ) -> None:
        """Upsert a review decision.  Replaces any prior review for the same event."""
        with self._conn() as conn:
            prev = conn.execute("SELECT decision FROM reviews WHERE event_id = ?", (event_id,)).fetchone()
            prev_val = prev[0] if prev else "unreviewed"
            # Delete prior review for this event (single-reviewer workflow)
            conn.execute("DELETE FROM reviews WHERE event_id = ?", (event_id,))
            now = self._now()
            clean_fp = fp_category if decision == "rejected" else None
            conn.execute(
                """
                INSERT INTO reviews (event_id, decision, fp_category, reviewer_notes, reviewed_at)
                VALUES (:event_id, :decision, :fp_category, :notes, :ts)
                """,
                {
                    "event_id": event_id,
                    "decision": decision,
                    "fp_category": clean_fp,
                    "notes": notes,
                    "ts": now,
                },
            )
            conn.execute(
                """
                INSERT INTO review_history
                  (event_id, actor_role, actor_name, action_type, previous_value, new_value, reason, notes, created_at)
                VALUES (?, ?, ?, 'review_decision', ?, ?, ?, ?, ?)
                """,
                (event_id, actor_role, actor_name, prev_val, decision, clean_fp, notes, now),
            )

    def delete_review(self, event_id: str) -> None:
        with self._conn() as conn:
            prev = conn.execute("SELECT decision FROM reviews WHERE event_id = ?", (event_id,)).fetchone()
            conn.execute("DELETE FROM reviews WHERE event_id = ?", (event_id,))
            if prev:
                conn.execute(
                    """
                    INSERT INTO review_history
                      (event_id, actor_role, actor_name, action_type, previous_value, new_value, reason, notes, created_at)
                    VALUES (?, 'municipal_inspector', 'Local Reviewer', 'review_cleared', ?, 'unreviewed', NULL, '', ?)
                    """,
                    (event_id, prev[0], self._now()),
                )

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    def get_videos(self) -> list[dict]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM videos ORDER BY registered_at DESC"
            ).fetchall()
        return [dict(r) for r in rows]

    def get_video(self, video_id: str) -> Optional[dict]:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM videos WHERE video_id = ?", (video_id,)
            ).fetchone()
        return dict(row) if row else None

    def get_events(
        self,
        video_id: Optional[str] = None,
        include_reviews: bool = True,
    ) -> list[dict]:
        with self._conn() as conn:
            if video_id:
                rows = conn.execute(
                    "SELECT * FROM events WHERE video_id = ? ORDER BY first_timestamp_ms",
                    (video_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM events ORDER BY video_id, first_timestamp_ms"
                ).fetchall()

            events = [dict(r) for r in rows]

            if include_reviews:
                review_map = self._get_review_map(conn)
                for ev in events:
                    ev["review"] = review_map.get(ev["event_id"])

        return events

    def get_event(self, event_id: str) -> Optional[dict]:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM events WHERE event_id = ?", (event_id,)
            ).fetchone()
            if row is None:
                return None
            ev = dict(row)
            review_map = self._get_review_map(conn)
            ev["review"] = review_map.get(event_id)
            # Detections
            dets = conn.execute(
                "SELECT * FROM detections WHERE event_id = ? ORDER BY timestamp_ms",
                (event_id,),
            ).fetchall()
            ev["observations"] = [dict(d) for d in dets]
        return ev

    def _get_review_map(self, conn: sqlite3.Connection) -> dict[str, dict]:
        rows = conn.execute("SELECT * FROM reviews").fetchall()
        return {r["event_id"]: dict(r) for r in rows}

    def get_summary_stats(self) -> dict:
        with self._conn() as conn:
            total_videos = conn.execute(
                "SELECT COUNT(*) FROM videos WHERE processing_status = 'done'"
            ).fetchone()[0]
            total_events = conn.execute("SELECT COUNT(*) FROM events").fetchone()[0]
            policy_a = conn.execute(
                "SELECT COUNT(*) FROM events WHERE policy_a_retained = 1"
            ).fetchone()[0]
            policy_b = conn.execute(
                "SELECT COUNT(*) FROM events WHERE policy_b_retained = 1"
            ).fetchone()[0]
            policy_c = conn.execute(
                "SELECT COUNT(*) FROM events WHERE policy_c_retained = 1"
            ).fetchone()[0]
            policy_c_scored = conn.execute(
                "SELECT COUNT(*) FROM events WHERE policy_c_score IS NOT NULL"
            ).fetchone()[0]
            reviewed = conn.execute("SELECT COUNT(*) FROM reviews").fetchone()[0]
            confirmed = conn.execute(
                "SELECT COUNT(*) FROM reviews WHERE decision = 'confirmed'"
            ).fetchone()[0]
            rejected = conn.execute(
                "SELECT COUNT(*) FROM reviews WHERE decision = 'rejected'"
            ).fetchone()[0]
            uncertain = conn.execute(
                "SELECT COUNT(*) FROM reviews WHERE decision = 'uncertain'"
            ).fetchone()[0]
            flag_grouping = conn.execute(
                "SELECT COUNT(*) FROM reviews WHERE decision = 'flag_grouping'"
            ).fetchone()[0]
            total_detections = conn.execute(
                "SELECT COUNT(*) FROM detections"
            ).fetchone()[0]

        return {
            "total_videos": total_videos,
            "total_events": total_events,
            "policy_a_retained": policy_a,
            "policy_b_retained": policy_b,
            "policy_c_retained": policy_c,
            "policy_c_scored": policy_c_scored,
            "reviewed": reviewed,
            "confirmed": confirmed,
            "rejected": rejected,
            "uncertain": uncertain,
            "flag_grouping": flag_grouping,
            "total_detections": total_detections,
        }

    # ------------------------------------------------------------------
    # Export
    # ------------------------------------------------------------------

    def export_events_csv(self, video_id: Optional[str] = None) -> str:
        """Return a CSV string of all events with review decisions and model metadata."""
        import io, csv

        events = self.get_events(video_id=video_id, include_reviews=True)
        videos_meta = {v["video_id"]: v for v in self.get_videos()}

        fields = [
            "event_id", "video_id", "road_segment_id", "track_id",
            "first_timestamp_ms", "last_timestamp_ms", "duration_ms",
            "first_frame_index", "last_frame_index",
            "observation_count", "detector_conf_max", "detector_conf_mean",
            "rep_x1", "rep_y1", "rep_x2", "rep_y2",
            "rep_timestamp_ms", "rep_frame_index",
            "policy_a_retained", "policy_b_retained",
            "policy_c_score", "policy_c_retained",
            "full_frame_path", "crop_path", "clip_path",
            "review_decision", "fp_category", "reviewer_notes", "reviewed_at",
            "model_path", "model_version", "sample_fps", "detector_conf", "run_config", "created_at",
        ]

        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()

        for ev in events:
            review = ev.get("review") or {}
            vmeta = videos_meta.get(ev.get("video_id", ""), {})
            row = {
                **ev,
                "review_decision": review.get("decision", "unreviewed"),
                "fp_category": review.get("fp_category", ""),
                "reviewer_notes": review.get("reviewer_notes", ""),
                "reviewed_at": review.get("reviewed_at", ""),
                "run_config": vmeta.get("run_config", ""),
                "model_path": vmeta.get("model_path", ""),
                "model_version": vmeta.get("model_version", ""),
                "sample_fps": vmeta.get("sample_fps", ""),
                "detector_conf": vmeta.get("detector_conf", ""),
            }
            writer.writerow(row)

        return buf.getvalue()

    def delete_events_for_video(self, video_id: str, clear_reviews: bool = False) -> list[dict]:
        """Remove all events (and their detections/reviews) for a video.

        If clear_reviews is False, returns list of preserved review dictionaries
        so human review decisions can be matched and carried over to new events.
        """
        preserved_reviews = []
        with self._conn() as conn:
            event_ids = [
                r[0] for r in conn.execute(
                    "SELECT event_id FROM events WHERE video_id = ?", (video_id,)
                ).fetchall()
            ]
            if event_ids:
                if not clear_reviews:
                    rev_rows = conn.execute(
                        f"""
                        SELECT r.decision, r.fp_category, r.reviewer_notes, r.reviewed_at,
                               e.first_timestamp_ms, e.last_timestamp_ms,
                               e.rep_x1, e.rep_y1, e.rep_x2, e.rep_y2
                        FROM reviews r
                        JOIN events e ON r.event_id = e.event_id
                        WHERE e.video_id = ?
                        """,
                        (video_id,),
                    ).fetchall()
                    preserved_reviews = [dict(r) for r in rev_rows]

                placeholders = ",".join("?" * len(event_ids))
                conn.execute(
                    f"DELETE FROM report_lifecycle WHERE event_id IN ({placeholders})", event_ids
                )
                conn.execute(
                    f"DELETE FROM reviews WHERE event_id IN ({placeholders})", event_ids
                )
                conn.execute(
                    f"DELETE FROM detections WHERE event_id IN ({placeholders})", event_ids
                )
            conn.execute("DELETE FROM events WHERE video_id = ?", (video_id,))
        return preserved_reviews

    def reattach_preserved_reviews(self, video_id: str, preserved_reviews: list[dict], time_tolerance_ms: int = 2000) -> int:
        """Re-attach preserved human review decisions to newly generated events."""
        if not preserved_reviews:
            return 0
        reattached = 0
        new_events = self.get_events(video_id=video_id, include_reviews=False)
        used = set()
        from src.evaluation.matcher import box_iou
        for rev in preserved_reviews:
            r_ts = rev.get("first_timestamp_ms", 0)
            # Find best matching event within time_tolerance_ms
            best_ev = None
            best_diff = float("inf")
            for ev in new_events:
                if ev["event_id"] in used:
                    continue
                overlap = box_iou([rev.get(k, 0) for k in ("rep_x1", "rep_y1", "rep_x2", "rep_y2")],
                                  [ev.get(k, 0) for k in ("rep_x1", "rep_y1", "rep_x2", "rep_y2")])
                if overlap < 0.5:
                    continue
                diff = abs(ev["first_timestamp_ms"] - r_ts)
                if diff <= time_tolerance_ms and diff < best_diff:
                    best_diff = diff
                    best_ev = ev
            if best_ev is not None:
                self.save_review(
                    event_id=best_ev["event_id"],
                    decision=rev["decision"],
                    fp_category=rev.get("fp_category"),
                    notes=rev.get("reviewer_notes", ""),
                )
                used.add(best_ev["event_id"])
                reattached += 1
        return reattached

    def replace_completed_run(self, video_id, meta, events, config, frames, preserve_reviews=True):
        """Atomically publish a completed run; archive previous evidence references and reviews.

        Evidence must already exist in a unique run directory. Failure rolls back all
        database changes. Old evidence is deliberately retained for archived reviews.
        """
        import uuid
        if any(ev.video_id != video_id for ev in events):
            raise ValueError("Replacement events must belong to the selected video")
        with self._conn() as conn:
            conn.execute("BEGIN IMMEDIATE")
            self._transaction = conn
            try:
                old = self.get_events(video_id, include_reviews=True)
                previous = self.get_video(video_id)
                if previous:
                    for ev in old:
                        ev["observations"] = self.get_event(ev["event_id"])["observations"]
                    conn.execute("INSERT INTO run_archive VALUES (?, ?, ?, ?)",
                                 (str(uuid.uuid4()), video_id, self._now(),
                                  json.dumps({"video": previous, "events": old})))
                preserved = self.delete_events_for_video(video_id, clear_reviews=not preserve_reviews)
                self.register_video(video_id, meta)
                self.mark_processing_started(video_id, config)
                self.save_events(events)
                transferred = self.reattach_preserved_reviews(video_id, preserved)
                self.mark_processing_done(video_id, frames)
            finally:
                self._transaction = None
        return {"transferred": transferred, "unmatched": len(preserved) - transferred}

    def export_run_archive(self, video_id=None):
        with self._conn() as conn:
            rows = conn.execute("SELECT * FROM run_archive" +
                                (" WHERE video_id = ?" if video_id else ""),
                                (video_id,) if video_id else ()).fetchall()
        return json.dumps([dict(r) for r in rows], indent=2)

    def get_video_stats(self, video_id: str) -> dict:
        """Return event, detection, and review counts along with processing status for a video."""
        with self._conn() as conn:
            v_row = conn.execute(
                "SELECT processing_status FROM videos WHERE video_id = ?", (video_id,)
            ).fetchone()
            status = v_row[0] if v_row else "unknown"
            event_count = conn.execute(
                "SELECT COUNT(*) FROM events WHERE video_id = ?", (video_id,)
            ).fetchone()[0]
            detection_count = conn.execute(
                "SELECT COUNT(*) FROM detections WHERE video_id = ?", (video_id,)
            ).fetchone()[0]
            review_count = conn.execute(
                """
                SELECT COUNT(*) FROM reviews r
                JOIN events e ON r.event_id = e.event_id
                WHERE e.video_id = ?
                """,
                (video_id,),
            ).fetchone()[0]
        return {
            "status": status,
            "event_count": event_count,
            "detection_count": detection_count,
            "review_count": review_count,
        }

    def delete_video_data(self, video_id: str, clear_reviews: bool = True, reset_status: bool = True) -> int:
        """Remove events and detections (and reviews) for a video, optionally resetting status to 'pending'."""
        with self._conn() as conn:
            event_count = conn.execute(
                "SELECT COUNT(*) FROM events WHERE video_id = ?", (video_id,)
            ).fetchone()[0]
        self.delete_events_for_video(video_id, clear_reviews=clear_reviews)
        if reset_status:
            with self._conn() as conn:
                conn.execute(
                    """
                    UPDATE videos
                    SET processing_status = 'pending',
                        processing_started = NULL,
                        processing_finished = NULL,
                        processing_error = NULL,
                        total_frames_sampled = 0
                    WHERE video_id = ?
                    """,
                    (video_id,),
                )
        return event_count

    def delete_video(self, video_id: str, clear_reviews: bool = True) -> bool:
        """Remove a video completely from the database (metadata, events, detections, reviews)."""
        self.delete_video_data(video_id, clear_reviews=clear_reviews, reset_status=False)
        with self._conn() as conn:
            cur = conn.execute("DELETE FROM videos WHERE video_id = ?", (video_id,))
            return cur.rowcount > 0

    def purge_all_inference_data(self, clear_reviews: bool = True) -> dict:
        """Purge all events, detections, and reviews across all videos, resetting statuses to 'pending'."""
        with self._conn() as conn:
            n_events = conn.execute("SELECT COUNT(*) FROM events").fetchone()[0]
            n_detections = conn.execute("SELECT COUNT(*) FROM detections").fetchone()[0]
            n_reviews = conn.execute("SELECT COUNT(*) FROM reviews").fetchone()[0]
            conn.execute("DELETE FROM report_lifecycle")
            conn.execute("DELETE FROM reviews")
            conn.execute("DELETE FROM detections")
            conn.execute("DELETE FROM events")
            conn.execute(
                """
                UPDATE videos
                SET processing_status = 'pending',
                    processing_started = NULL,
                    processing_finished = NULL,
                    processing_error = NULL,
                    total_frames_sampled = 0
                """
            )
        return {
            "events_deleted": n_events,
            "detections_deleted": n_detections,
            "reviews_deleted": n_reviews,
        }

    # ------------------------------------------------------------------
    # Annotated Video Persistence
    # ------------------------------------------------------------------

    def save_annotated_video(self, meta: Any) -> None:
        """Persist an annotated video rendering job record."""
        d = meta if isinstance(meta, dict) else meta.to_dict()
        unique_tracks_count = len(d.get("unique_track_ids", []))
        json_str = json.dumps(d)
        with self._conn() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO annotated_videos (
                    job_id, video_id, input_video_path, output_video_path,
                    model_path, model_checkpoint, detector_conf, iou_threshold,
                    imgsz, source_fps, source_frame_count, source_width,
                    source_height, source_duration_sec, processed_frame_count,
                    output_fps, output_frame_count, output_width, output_height,
                    processing_duration, effective_fps, total_detections,
                    unique_tracks, status, error_message, ffmpeg_transcoded,
                    created_at, metadata_json
                ) VALUES (
                    :job_id, :video_id, :input_video_path, :output_video_path,
                    :model_path, :model_checkpoint, :detector_conf, :iou_threshold,
                    :imgsz, :source_fps, :source_frame_count, :source_width,
                    :source_height, :source_duration_sec, :processed_frame_count,
                    :output_fps, :output_frame_count, :output_width, :output_height,
                    :processing_duration, :effective_fps, :total_detections,
                    :unique_tracks, :status, :error_message, :ffmpeg_transcoded,
                    :created_at, :metadata_json
                )
                """,
                {
                    "job_id": d["job_id"],
                    "video_id": d["video_id"],
                    "input_video_path": d["input_video_path"],
                    "output_video_path": d["output_video_path"],
                    "model_path": d.get("model_path", ""),
                    "model_checkpoint": d.get("model_checkpoint", ""),
                    "detector_conf": float(d.get("detector_conf", 0.35)),
                    "iou_threshold": float(d.get("iou_threshold", 0.45)),
                    "imgsz": int(d.get("imgsz", 640)),
                    "source_fps": float(d.get("source_fps", 30.0)),
                    "source_frame_count": int(d.get("source_frame_count", 0)),
                    "source_width": int(d.get("source_width", 0)),
                    "source_height": int(d.get("source_height", 0)),
                    "source_duration_sec": float(d.get("source_duration_sec", 0.0)),
                    "processed_frame_count": int(d.get("processed_frame_count", 0)),
                    "output_fps": float(d.get("output_fps", 30.0)),
                    "output_frame_count": int(d.get("output_frame_count", 0)),
                    "output_width": int(d.get("output_width", 0)),
                    "output_height": int(d.get("output_height", 0)),
                    "processing_duration": float(d.get("processing_duration_sec", 0.0)),
                    "effective_fps": float(d.get("effective_inference_fps", 0.0)),
                    "total_detections": int(d.get("total_detections_drawn", 0)),
                    "unique_tracks": unique_tracks_count,
                    "status": d.get("status", "completed"),
                    "error_message": d.get("error_message"),
                    "ffmpeg_transcoded": 1 if d.get("ffmpeg_transcoded") else 0,
                    "created_at": d.get("created_at") or self._now(),
                    "metadata_json": json_str,
                },
            )

    def get_annotated_videos(self, video_id: Optional[str] = None) -> list[dict[str, Any]]:
        """Retrieve all completed annotated video records, newest first."""
        with self._conn() as conn:
            if video_id:
                rows = conn.execute(
                    "SELECT * FROM annotated_videos WHERE video_id = ? ORDER BY created_at DESC",
                    (video_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM annotated_videos ORDER BY created_at DESC"
                ).fetchall()
            return [dict(r) for r in rows]

    def get_annotated_video(self, job_id: str) -> Optional[dict[str, Any]]:
        """Retrieve a specific annotated video record by job_id."""
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM annotated_videos WHERE job_id = ?",
                (job_id,),
            ).fetchone()
            return dict(row) if row else None

    def delete_annotated_video(self, job_id: str) -> bool:
        """Delete an annotated video record from database."""
        with self._conn() as conn:
            cur = conn.execute(
                "DELETE FROM annotated_videos WHERE job_id = ?",
                (job_id,),
            )
            return cur.rowcount > 0

    # ------------------------------------------------------------------
    # Municipal Platform Extensions: Inspections, Jobs, Lifecycle, Contributions, Privacy
    # ------------------------------------------------------------------

    def get_events_with_lifecycle(self, video_id: Optional[str] = None) -> list[dict[str, Any]]:
        """Return events joined with review, lifecycle, and inspection metadata."""
        events = self.get_events(video_id=video_id, include_reviews=True)
        with self._conn() as conn:
            lc_rows = conn.execute("SELECT * FROM report_lifecycle").fetchall()
            lc_map = {r["event_id"]: dict(r) for r in lc_rows}
            insp_rows = conn.execute(
                "SELECT * FROM inspections WHERE video_id IS NOT NULL ORDER BY created_at DESC"
            ).fetchall()
            insp_map: dict[str, dict[str, Any]] = {}
            for ir in insp_rows:
                vid = ir["video_id"]
                if vid and vid not in insp_map:
                    insp_map[vid] = dict(ir)
            videos = {v["video_id"]: v for v in self.get_videos()}

        for ev in events:
            eid = ev["event_id"]
            lc = lc_map.get(eid) or {
                "event_id": eid,
                "maintenance_status": "not_scheduled",
                "priority": "unassigned",
                "assigned_reviewer": "",
                "assigned_crew": "",
                "gps_latitude": None,
                "gps_longitude": None,
                "location_provenance": "unknown",
                "location_notes": "",
            }
            insp = insp_map.get(ev["video_id"])
            if lc.get("gps_latitude") is None and insp and insp.get("gps_latitude") is not None:
                lc = {
                    **lc,
                    "gps_latitude": insp["gps_latitude"],
                    "gps_longitude": insp["gps_longitude"],
                    "location_provenance": insp.get("location_provenance") or "unknown",
                    "location_notes": insp.get("location_notes") or "",
                }
            ev["lifecycle"] = lc
            ev["video"] = videos.get(ev["video_id"], {"video_id": ev["video_id"]})
            ev["inspection"] = insp
        return events

    def update_report_lifecycle(
        self,
        event_id: str,
        *,
        maintenance_status: Optional[str] = None,
        priority: Optional[str] = None,
        assigned_reviewer: Optional[str] = None,
        assigned_crew: Optional[str] = None,
        gps_latitude: Optional[float] = None,
        gps_longitude: Optional[float] = None,
        location_provenance: Optional[str] = None,
        location_notes: Optional[str] = None,
        actor_role: str = "municipal_inspector",
        actor_name: str = "Local Inspector",
    ) -> dict[str, Any]:
        valid_maint = {
            "not_scheduled", "inspection_scheduled", "maintenance_scheduled",
            "in_progress", "resolved", "closed",
        }
        valid_prio = {"unassigned", "low", "moderate", "high", "urgent"}
        valid_prov = {"extracted_gps", "manual_entry", "vehicle_approximate", "estimated_defect", "unknown"}

        with self._conn() as conn:
            ev_row = conn.execute("SELECT event_id FROM events WHERE event_id = ?", (event_id,)).fetchone()
            if not ev_row:
                raise ValueError(f"Unknown report event_id: {event_id}")
            cur_row = conn.execute("SELECT * FROM report_lifecycle WHERE event_id = ?", (event_id,)).fetchone()
            cur = dict(cur_row) if cur_row else {
                "event_id": event_id,
                "maintenance_status": "not_scheduled",
                "priority": "unassigned",
                "assigned_reviewer": "",
                "assigned_crew": "",
                "gps_latitude": None,
                "gps_longitude": None,
                "location_provenance": "unknown",
                "location_notes": "",
            }
            if maintenance_status is not None:
                if maintenance_status not in valid_maint:
                    raise ValueError(f"Invalid maintenance_status: {maintenance_status}")
                if maintenance_status != cur["maintenance_status"]:
                    conn.execute(
                        "INSERT INTO review_history (event_id, actor_role, actor_name, action_type, previous_value, new_value, created_at) VALUES (?, ?, ?, 'maintenance_update', ?, ?, ?)",
                        (event_id, actor_role, actor_name, cur["maintenance_status"], maintenance_status, self._now()),
                    )
                cur["maintenance_status"] = maintenance_status
            if priority is not None:
                if priority not in valid_prio:
                    raise ValueError(f"Invalid priority: {priority}")
                if priority != cur["priority"]:
                    conn.execute(
                        "INSERT INTO review_history (event_id, actor_role, actor_name, action_type, previous_value, new_value, created_at) VALUES (?, ?, ?, 'priority_update', ?, ?, ?)",
                        (event_id, actor_role, actor_name, cur["priority"], priority, self._now()),
                    )
                cur["priority"] = priority
            if assigned_reviewer is not None:
                cur["assigned_reviewer"] = assigned_reviewer
            if assigned_crew is not None:
                cur["assigned_crew"] = assigned_crew
            if gps_latitude is not None or gps_longitude is not None:
                cur["gps_latitude"] = gps_latitude
                cur["gps_longitude"] = gps_longitude
                prov = location_provenance or "manual_entry"
                if prov not in valid_prov:
                    raise ValueError(f"Invalid location_provenance: {prov}")
                cur["location_provenance"] = prov
                if location_notes is not None:
                    cur["location_notes"] = location_notes
                conn.execute(
                    "INSERT INTO review_history (event_id, actor_role, actor_name, action_type, previous_value, new_value, notes, created_at) VALUES (?, ?, ?, 'location_update', '', ?, ?, ?)",
                    (event_id, actor_role, actor_name, f"{gps_latitude},{gps_longitude} ({prov})", cur["location_notes"], self._now()),
                )
            elif location_provenance is not None:
                if location_provenance not in valid_prov:
                    raise ValueError(f"Invalid location_provenance: {location_provenance}")
                cur["location_provenance"] = location_provenance
            if location_notes is not None:
                cur["location_notes"] = location_notes

            cur["updated_at"] = self._now()
            conn.execute(
                """
                INSERT OR REPLACE INTO report_lifecycle
                  (event_id, maintenance_status, priority, assigned_reviewer, assigned_crew,
                   gps_latitude, gps_longitude, location_provenance, location_notes, updated_at)
                VALUES
                  (:event_id, :maintenance_status, :priority, :assigned_reviewer, :assigned_crew,
                   :gps_latitude, :gps_longitude, :location_provenance, :location_notes, :updated_at)
                """,
                cur,
            )
            return cur

    def get_review_history(self, event_id: str) -> list[dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM review_history WHERE event_id = ? ORDER BY history_id DESC",
                (event_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def stage_hard_negative_candidate(
        self,
        *,
        candidate_id: str,
        event_id: str,
        video_id: str,
        crop_path: str | None,
        full_frame_path: str | None,
        fp_category: str,
        source_split: str = "unknown",
        notes: str = "",
        reviewed_by: str = "Local Inspector",
    ) -> dict[str, Any]:
        # Strictly prevent held-out test footage from entering training candidate queues.
        elig = "blocked_test_split" if source_split == "test" else "pending_eligibility_check"
        rec = {
            "candidate_id": candidate_id,
            "event_id": event_id,
            "video_id": video_id,
            "crop_path": crop_path or "",
            "full_frame_path": full_frame_path or "",
            "fp_category": fp_category,
            "source_split": source_split,
            "eligibility_status": elig,
            "reviewed_by": reviewed_by,
            "notes": notes,
            "created_at": self._now(),
        }
        with self._conn() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO hard_negative_candidates
                  (candidate_id, event_id, video_id, crop_path, full_frame_path,
                   fp_category, source_split, eligibility_status, reviewed_by, notes, created_at)
                VALUES
                  (:candidate_id, :event_id, :video_id, :crop_path, :full_frame_path,
                   :fp_category, :source_split, :eligibility_status, :reviewed_by, :notes, :created_at)
                """,
                rec,
            )
        return rec

    def get_hard_negative_candidates(self) -> list[dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM hard_negative_candidates ORDER BY created_at DESC"
            ).fetchall()
        return [dict(r) for r in rows]

    def save_inspection(self, data: dict[str, Any]) -> dict[str, Any]:
        rec = {
            "inspection_id": data["inspection_id"],
            "title": data["title"],
            "inspection_date": data.get("inspection_date") or self._now()[:10],
            "road_name": data["road_name"],
            "footage_source": data.get("footage_source", "dashcam"),
            "camera_type": data.get("camera_type", ""),
            "video_id": data.get("video_id", ""),
            "filepath": data.get("filepath", ""),
            "gps_latitude": data.get("gps_latitude"),
            "gps_longitude": data.get("gps_longitude"),
            "location_provenance": data.get("location_provenance", "unknown"),
            "location_notes": data.get("location_notes", ""),
            "notes": data.get("notes", ""),
            "created_by_role": data.get("created_by_role", "municipal_inspector"),
            "created_at": data.get("created_at") or self._now(),
        }
        with self._conn() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO inspections
                  (inspection_id, title, inspection_date, road_name, footage_source,
                   camera_type, video_id, filepath, gps_latitude, gps_longitude,
                   location_provenance, location_notes, notes, created_by_role, created_at)
                VALUES
                  (:inspection_id, :title, :inspection_date, :road_name, :footage_source,
                   :camera_type, :video_id, :filepath, :gps_latitude, :gps_longitude,
                   :location_provenance, :location_notes, :notes, :created_by_role, :created_at)
                """,
                rec,
            )
        return rec

    def get_inspections(self) -> list[dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute("SELECT * FROM inspections ORDER BY created_at DESC").fetchall()
            jobs = conn.execute("SELECT * FROM inspection_jobs ORDER BY created_at DESC").fetchall()
        jobs_by_insp: dict[str, list[dict[str, Any]]] = {}
        for jr in jobs:
            jd = dict(jr)
            iid = jd.get("inspection_id") or ""
            jobs_by_insp.setdefault(iid, []).append(jd)
        out = []
        for r in rows:
            d = dict(r)
            d["jobs"] = jobs_by_insp.get(d["inspection_id"], [])
            out.append(d)
        return out

    def get_inspection(self, inspection_id: str) -> Optional[dict[str, Any]]:
        with self._conn() as conn:
            row = conn.execute("SELECT * FROM inspections WHERE inspection_id = ?", (inspection_id,)).fetchone()
            if not row:
                return None
            jobs = conn.execute(
                "SELECT * FROM inspection_jobs WHERE inspection_id = ? ORDER BY created_at DESC",
                (inspection_id,),
            ).fetchall()
        d = dict(row)
        d["jobs"] = [dict(j) for j in jobs]
        return d

    def create_job(self, data: dict[str, Any]) -> dict[str, Any]:
        rec = {
            "job_id": data["job_id"],
            "inspection_id": data.get("inspection_id", ""),
            "video_id": data["video_id"],
            "mode": data.get("mode", "review_events"),
            "preset": data.get("preset", "standard"),
            "status": data.get("status", "queued"),
            "stage": data.get("stage", "queued"),
            "frames_processed": int(data.get("frames_processed", 0)),
            "total_frames": int(data.get("total_frames", 0)),
            "candidate_count": int(data.get("candidate_count", 0)),
            "started_at": data.get("started_at"),
            "finished_at": data.get("finished_at"),
            "elapsed_sec": float(data.get("elapsed_sec", 0.0)),
            "error_message": data.get("error_message"),
            "config_json": json.dumps(data.get("config") or {}),
            "result_summary_json": json.dumps(data.get("result_summary") or {}),
            "cancel_requested": 0,
            "created_at": data.get("created_at") or self._now(),
        }
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO inspection_jobs
                  (job_id, inspection_id, video_id, mode, preset, status, stage,
                   frames_processed, total_frames, candidate_count, started_at, finished_at,
                   elapsed_sec, error_message, config_json, result_summary_json,
                   cancel_requested, created_at)
                VALUES
                  (:job_id, :inspection_id, :video_id, :mode, :preset, :status, :stage,
                   :frames_processed, :total_frames, :candidate_count, :started_at, :finished_at,
                   :elapsed_sec, :error_message, :config_json, :result_summary_json,
                   :cancel_requested, :created_at)
                """,
                rec,
            )
        return rec

    def update_job(self, job_id: str, **fields: Any) -> None:
        if not fields:
            return
        allowed = {
            "status", "stage", "frames_processed", "total_frames", "candidate_count",
            "started_at", "finished_at", "elapsed_sec", "error_message",
            "result_summary_json", "cancel_requested",
        }
        updates = {k: v for k, v in fields.items() if k in allowed}
        if not updates:
            return
        assigns = ", ".join(f"{k} = :{k}" for k in updates)
        updates["job_id"] = job_id
        with self._conn() as conn:
            conn.execute(f"UPDATE inspection_jobs SET {assigns} WHERE job_id = :job_id", updates)

    def get_job(self, job_id: str) -> Optional[dict[str, Any]]:
        with self._conn() as conn:
            row = conn.execute("SELECT * FROM inspection_jobs WHERE job_id = ?", (job_id,)).fetchone()
        return dict(row) if row else None

    def get_jobs(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM inspection_jobs ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_active_job_for_video(self, video_id: str, mode: str) -> Optional[dict[str, Any]]:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM inspection_jobs WHERE video_id = ? AND mode = ? AND status IN ('queued', 'running') ORDER BY created_at DESC LIMIT 1",
                (video_id, mode),
            ).fetchone()
        return dict(row) if row else None

    def mark_stale_jobs_interrupted(self) -> int:
        with self._conn() as conn:
            cur = conn.execute(
                """
                UPDATE inspection_jobs
                SET status = 'failed',
                    stage = 'interrupted',
                    finished_at = ?,
                    error_message = 'Processing interrupted by session restart. Safe to retry without losing prior completed findings.'
                WHERE status IN ('queued', 'running')
                """,
                (self._now(),),
            )
            return cur.rowcount

    def create_contribution(self, data: dict[str, Any]) -> dict[str, Any]:
        now = self._now()
        rec = {
            "contribution_id": data["contribution_id"],
            "contributor_label": data.get("contributor_label", "Public Contributor"),
            "title": data["title"],
            "road_name": data["road_name"],
            "media_type": data["media_type"],
            "raw_filepath": data["raw_filepath"],
            "redacted_filepath": data.get("redacted_filepath", ""),
            "consent_accepted": int(bool(data.get("consent_accepted"))),
            "retention_days": int(data.get("retention_days", 90)),
            "gps_latitude": data.get("gps_latitude"),
            "gps_longitude": data.get("gps_longitude"),
            "location_provenance": data.get("location_provenance", "unknown"),
            "ai_draft_boxes_json": json.dumps(data.get("ai_draft_boxes") or []),
            "contributor_boxes_json": json.dumps(data.get("contributor_boxes") or []),
            "negative_regions_json": json.dumps(data.get("negative_regions") or []),
            "uncertain": int(bool(data.get("uncertain", False))),
            "unsuitable": int(bool(data.get("unsuitable", False))),
            "notes": data.get("notes", ""),
            "status": data.get("status", "draft"),
            "reviewer_feedback": "",
            "reviewed_by": "",
            "reviewed_at": None,
            "created_at": now,
            "updated_at": now,
        }
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO contributions
                  (contribution_id, contributor_label, title, road_name, media_type, raw_filepath,
                   redacted_filepath, consent_accepted, retention_days, gps_latitude, gps_longitude,
                   location_provenance, ai_draft_boxes_json, contributor_boxes_json, negative_regions_json,
                   uncertain, unsuitable, notes, status, reviewer_feedback, reviewed_by, reviewed_at,
                   created_at, updated_at)
                VALUES
                  (:contribution_id, :contributor_label, :title, :road_name, :media_type, :raw_filepath,
                   :redacted_filepath, :consent_accepted, :retention_days, :gps_latitude, :gps_longitude,
                   :location_provenance, :ai_draft_boxes_json, :contributor_boxes_json, :negative_regions_json,
                   :uncertain, :unsuitable, :notes, :status, :reviewer_feedback, :reviewed_by, :reviewed_at,
                   :created_at, :updated_at)
                """,
                rec,
            )
        return rec

    def get_contributions(self, status: Optional[str] = None) -> list[dict[str, Any]]:
        with self._conn() as conn:
            if status:
                rows = conn.execute(
                    "SELECT * FROM contributions WHERE status = ? ORDER BY updated_at DESC",
                    (status,),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM contributions ORDER BY updated_at DESC").fetchall()
        return [self._decode_contribution(dict(r)) for r in rows]

    def get_contribution(self, contribution_id: str) -> Optional[dict[str, Any]]:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM contributions WHERE contribution_id = ?",
                (contribution_id,),
            ).fetchone()
        return self._decode_contribution(dict(row)) if row else None

    @staticmethod
    def _decode_contribution(d: dict[str, Any]) -> dict[str, Any]:
        for src_k, dst_k in (
            ("ai_draft_boxes_json", "ai_draft_boxes"),
            ("contributor_boxes_json", "contributor_boxes"),
            ("negative_regions_json", "negative_regions"),
        ):
            try:
                d[dst_k] = json.loads(d.get(src_k) or "[]")
            except Exception:
                d[dst_k] = []
        d["consent_accepted"] = bool(d.get("consent_accepted"))
        d["uncertain"] = bool(d.get("uncertain"))
        d["unsuitable"] = bool(d.get("unsuitable"))
        return d

    def update_contribution(self, contribution_id: str, **fields: Any) -> Optional[dict[str, Any]]:
        updates: dict[str, Any] = {"updated_at": self._now(), "contribution_id": contribution_id}
        mapping = {
            "contributor_boxes": ("contributor_boxes_json", json.dumps),
            "negative_regions": ("negative_regions_json", json.dumps),
            "ai_draft_boxes": ("ai_draft_boxes_json", json.dumps),
            "uncertain": ("uncertain", lambda v: int(bool(v))),
            "unsuitable": ("unsuitable", lambda v: int(bool(v))),
            "notes": ("notes", str),
            "status": ("status", str),
            "redacted_filepath": ("redacted_filepath", str),
            "reviewer_feedback": ("reviewer_feedback", str),
            "reviewed_by": ("reviewed_by", str),
            "reviewed_at": ("reviewed_at", lambda v: v),
        }
        for key, val in fields.items():
            if key in mapping:
                col, conv = mapping[key]
                updates[col] = conv(val)
        assigns = ", ".join(f"{col} = :{col}" for col in updates if col != "contribution_id")
        with self._conn() as conn:
            conn.execute(f"UPDATE contributions SET {assigns} WHERE contribution_id = :contribution_id", updates)
        return self.get_contribution(contribution_id)

    def delete_contribution(self, contribution_id: str) -> bool:
        with self._conn() as conn:
            cur = conn.execute("DELETE FROM contributions WHERE contribution_id = ?", (contribution_id,))
            return cur.rowcount > 0

    def save_privacy_redaction(
        self,
        *,
        target_id: str,
        target_type: str,
        source_filepath: str,
        redacted_filepath: str,
        masks: list[dict[str, Any]],
        auto_detected_count: int = 0,
        reviewed: bool = True,
    ) -> dict[str, Any]:
        rec = {
            "target_id": target_id,
            "target_type": target_type,
            "source_filepath": source_filepath,
            "redacted_filepath": redacted_filepath,
            "masks_json": json.dumps(masks),
            "auto_detected_count": int(auto_detected_count),
            "reviewed": int(bool(reviewed)),
            "updated_at": self._now(),
        }
        with self._conn() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO privacy_redactions
                  (target_id, target_type, source_filepath, redacted_filepath,
                   masks_json, auto_detected_count, reviewed, updated_at)
                VALUES
                  (:target_id, :target_type, :source_filepath, :redacted_filepath,
                   :masks_json, :auto_detected_count, :reviewed, :updated_at)
                """,
                rec,
            )
        return {**rec, "masks": masks, "reviewed": bool(reviewed)}

    def get_privacy_redaction(self, target_id: str) -> Optional[dict[str, Any]]:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM privacy_redactions WHERE target_id = ?",
                (target_id,),
            ).fetchone()
        if not row:
            return None
        d = dict(row)
        try:
            d["masks"] = json.loads(d.get("masks_json") or "[]")
        except Exception:
            d["masks"] = []
        d["reviewed"] = bool(d.get("reviewed"))
        return d

    def log_audit(
        self,
        actor_role: str,
        action: str,
        target_type: str = "",
        target_id: str = "",
        details: Optional[dict[str, Any]] = None,
    ) -> None:
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO audit_log (actor_role, action, target_type, target_id, details_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (actor_role, action, target_type, target_id, json.dumps(details or {}), self._now()),
            )

    def get_audit_logs(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM audit_log ORDER BY audit_id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            try:
                d["details"] = json.loads(d.get("details_json") or "{}")
            except Exception:
                d["details"] = {}
            out.append(d)
        return out

    def get_platform_overview(self) -> dict[str, Any]:
        """Return strictly database-backed operational summary metrics."""
        base = self.get_summary_stats()
        events = self.get_events_with_lifecycle()
        inspections = self.get_inspections()
        videos = self.get_videos()
        annotated_videos = self.get_annotated_videos()
        contributions = self.get_contributions()

        maint_counts = {
            "not_scheduled": 0,
            "inspection_scheduled": 0,
            "maintenance_scheduled": 0,
            "in_progress": 0,
            "resolved": 0,
            "closed": 0,
        }
        fp_counts: dict[str, int] = {}
        geolocated = 0
        pending_review = 0
        confirmed_list = []

        for ev in events:
            rev = ev.get("review") or {}
            dec = rev.get("decision", "unreviewed")
            if dec == "unreviewed":
                pending_review += 1
            elif dec == "confirmed":
                confirmed_list.append(ev)
                ms = (ev.get("lifecycle") or {}).get("maintenance_status", "not_scheduled")
                if ms in maint_counts:
                    maint_counts[ms] += 1
            elif dec == "rejected":
                fp = rev.get("fp_category") or "other"
                fp_counts[fp] = fp_counts.get(fp, 0) + 1
            lc = ev.get("lifecycle") or {}
            if lc.get("gps_latitude") is not None and lc.get("gps_longitude") is not None:
                geolocated += 1

        open_maintenance = (
            maint_counts["not_scheduled"]
            + maint_counts["inspection_scheduled"]
            + maint_counts["maintenance_scheduled"]
            + maint_counts["in_progress"]
        )
        resolved_maintenance = maint_counts["resolved"] + maint_counts["closed"]

        # Real trend aggregation by UTC date from created_at
        trend_by_day: dict[str, dict[str, int]] = {}
        for ev in events:
            day = str(ev.get("created_at") or "")[:10]
            if not day:
                continue
            bucket = trend_by_day.setdefault(day, {"date": day, "candidates": 0, "confirmed": 0, "rejected": 0})
            bucket["candidates"] += 1
            dec = (ev.get("review") or {}).get("decision")
            if dec == "confirmed":
                bucket["confirmed"] += 1
            elif dec == "rejected":
                bucket["rejected"] += 1

        last_sync = None
        timestamps = [v.get("processing_finished") or v.get("registered_at") for v in videos if v.get("processing_finished") or v.get("registered_at")]
        if timestamps:
            last_sync = max(timestamps)

        return {
            **base,
            "pending_review": pending_review,
            "inspections_completed": len({v["video_id"] for v in videos if v.get("processing_status") == "done"} | {r["video_id"] for r in annotated_videos}),
            "inspections_registered": len(inspections),
            "videos_total": len(videos),
            "open_maintenance_reports": open_maintenance,
            "resolved_maintenance_reports": resolved_maintenance,
            "geolocated_reports": geolocated,
            "maintenance_breakdown": maint_counts,
            "rejection_reasons": fp_counts,
            "trends": [trend_by_day[k] for k in sorted(trend_by_day)],
            "contributions_total": len(contributions),
            "contributions_pending_review": sum(1 for c in contributions if c.get("status") in {"submitted", "in_review"}),
            "last_activity_at": last_sync,
        }

