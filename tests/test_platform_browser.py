"""Comprehensive Playwright E2E workflow & multi-viewport visual audit tests.

Exercises realistic Annotation Studio sessions (high-res zoom drawing, undo/redo,
Focus mode, autosave recovery, Save & Next, No Potholes, redaction persistence),
Municipal Public Works triage + CSV/GeoJSON exports, Public Contributor flow,
and responsive rendering across 1920x1080, 1440x900, 1280x800, 768x1024, and 390x844
against an isolated temp workspace.
"""
from __future__ import annotations

import csv
import io
import json
import os
import re
import shutil
import socket
import threading
import time
import urllib.request
from pathlib import Path

import pytest
import uvicorn
from PIL import Image

from src.api.app import create_app
from src.tracking.event_grouper import CandidateEvent


REPO_ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_SCREENSHOT_DIR = Path(
    os.environ.get(
        "ROADLENS_SCREENSHOT_DIR",
        "/Users/sachinshrestha/.gemini/antigravity/brain/fd223b31-87d9-4edf-bf40-078217c7993a",
    )
)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _make_road_jpg(path: Path, width: int = 960, height: int = 540, color: str = "#475569") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (width, height), color).save(path, format="JPEG", quality=88)


def _seed_isolated_workspace(tmp_path: Path) -> tuple[Path, Path, Path]:
    root = tmp_path / "workspace"
    for rel in [
        "configs",
        "results/evaluations/sample_run",
        "results/predictions",
        "data/annotated/local/smartphone/images",
        "data/annotated/local/smartphone/labels",
        "data/annotated/local/smartphone/metadata",
        "data/manifests",
        "data/splits",
        "models/detector",
        "results/reports",
    ]:
        (root / rel).mkdir(parents=True, exist_ok=True)

    for src_glob, dst_rel in [
        (REPO_ROOT / "data/splits/dataset_summary.json", "data/splits/dataset_summary.json"),
        (REPO_ROOT / "results/reports/experiment_comparison.json", "results/reports/experiment_comparison.json"),
        (REPO_ROOT / "results/reports/dataset_quality_report.md", "results/reports/dataset_quality_report.md"),
    ]:
        if src_glob.is_file():
            shutil.copy2(src_glob, root / dst_rel)

    for mp in (REPO_ROOT / "models/detector").glob("*.meta.json"):
        shutil.copy2(mp, root / "models/detector" / mp.name)
    for mf in (REPO_ROOT / "data/manifests").glob("curated_*_summary.json"):
        shutil.copy2(mf, root / "data/manifests" / mf.name)

    real_imgs = sorted((REPO_ROOT / "data/processed/video_frames/Green_Bay_Road_5_min").glob("*.jpg"))
    ann_rows = []
    # Seed 3 sequential frames in one road video (`gb_seq_01`) so adjacent_frames, Save & Next, and No Potholes work E2E
    for idx, img_id in enumerate(["gb_demo_001", "gb_demo_002", "gb_demo_003"]):
        img_dest = root / "data/annotated/local/smartphone/images" / f"{img_id}.jpg"
        if idx < len(real_imgs):
            shutil.copy2(real_imgs[idx], img_dest)
            with Image.open(img_dest) as im:
                iw, ih = im.size
        else:
            _make_road_jpg(img_dest, 1280, 720)
            iw, ih = 1280, 720

        doc = {
            "image_id": img_id,
            "image_width": iw,
            "image_height": ih,
            "video_id": "gb_seq_01",
            "timestamp_ms": (idx + 1) * 1500,
            "pothole_boxes": [{"x": 180, "y": 240, "w": 110, "h": 75, "gt_event_id": "gb_ph_01"}] if idx == 0 else [],
            "negative_regions": [{"x": 420, "y": 260, "w": 90, "h": 60, "subtype": "shadow"}],
            "draft_ai_boxes": [{"id": f"ai_{img_id}_0", "category": "pothole", "x": 320, "y": 290, "w": 95, "h": 65, "confidence": 0.72}] if idx == 0 else [],
            "review_status": "reviewed" if idx == 1 else "unreviewed",
            "shadows_present": True,
            "patches_present": False,
            "manholes_present": False,
            "negative_subcategory": "",
            "notes": "",
            "_revision": 1,
            "unsuitable": False,
        }
        (root / "data/annotated/local/smartphone/metadata" / f"{img_id}.json").write_text(json.dumps(doc), encoding="utf-8")
        (root / "data/annotated/local/smartphone/labels" / f"{img_id}.txt").write_text(
            "0 0.25 0.50 0.12 0.14\n" if idx == 0 else "",
            encoding="utf-8",
        )
        ann_rows.append({
            "image_id": img_id,
            "split": "train",
            "review_status": doc["review_status"],
            "source": "local_smartphone",
            "parent_video": "gb_seq_01",
            "timestamp_ms": str(doc["timestamp_ms"]),
        })

    with (root / "data/annotated/local/smartphone/metadata/annotations.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["image_id", "split", "review_status", "source", "parent_video", "timestamp_ms"])
        w.writeheader()
        w.writerows(ann_rows)

    db_path = root / "results/test_platform.db"
    settings_path = root / "configs/dashboard_settings.json"
    return root, db_path, settings_path


def _launch_chrome(playwright_mod):
    chrome_path = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
    try:
        return playwright_mod.chromium.launch(headless=True)
    except Exception:
        if chrome_path.exists():
            return playwright_mod.chromium.launch(executable_path=str(chrome_path), headless=True)
        raise


def _assert_no_overflow(page, label: str) -> None:
    metrics = page.evaluate("""() => ({
        sw: document.documentElement.scrollWidth,
        iw: window.innerWidth,
        broken: [...document.images].filter(i => i.complete && i.naturalWidth === 0).length
    })""")
    assert metrics["sw"] <= metrics["iw"], f"Horizontal overflow on {label}: {metrics}"
    assert metrics["broken"] == 0, f"Broken images on {label}: {metrics}"


def test_unified_platform_comprehensive_e2e_and_viewports(tmp_path):
    playwright = pytest.importorskip("playwright.sync_api")
    root, db_path, settings_path = _seed_isolated_workspace(tmp_path)
    app = create_app(
        project_root=root,
        db_path=db_path,
        settings_path=settings_path,
        frontend_dist=REPO_ROOT / "frontend/dist",
    )

    db = app.state.db
    sample_img = root / "data/annotated/local/smartphone/images/gb_demo_001.jpg"
    crop_path = root / "results/evaluations/sample_run/crop_1.jpg"
    shutil.copy2(sample_img, crop_path)

    db.save_inspection({
        "inspection_id": "insp_gb_mason",
        "title": "W Mason St Spring Survey",
        "inspection_date": "2026-04-12",
        "road_name": "W Mason St Corridor",
        "footage_source": "dashcam",
        "camera_type": "Municipal Dashcam 1080p",
        "video_id": "green_bay_mason",
        "filepath": "data/annotated/local/smartphone/images/gb_demo_001.jpg",
        "gps_latitude": 44.5133,
        "gps_longitude": -88.0195,
        "location_provenance": "vehicle_approximate",
        "notes": "Eastbound survey between Ashland and Monroe.",
    })
    db.register_video("green_bay_mason", {
        "filename": "Green_Bay_W_Mason.mp4",
        "filepath": "data/raw/local/Green_Bay_W_Mason.mp4",
        "duration_sec": 180.0,
    })
    db.save_events([
        CandidateEvent(
            event_id="evt_mason_01",
            video_id="green_bay_mason",
            road_segment_id="W Mason St & Ashland",
            track_id=1,
            first_timestamp_ms=14200,
            last_timestamp_ms=16100,
            first_frame_index=42,
            last_frame_index=48,
            observation_count=7,
            detector_conf_max=0.81,
            detector_conf_mean=0.74,
            rep_x1=180, rep_y1=240, rep_x2=290, rep_y2=315,
            rep_timestamp_ms=15100, rep_frame_index=45,
            policy_a_retained=True, policy_b_retained=True,
            crop_path=str(crop_path), full_frame_path=str(sample_img),
        ),
        CandidateEvent(
            event_id="evt_mason_02",
            video_id="green_bay_mason",
            road_segment_id="W Mason St & Oneida",
            track_id=2,
            first_timestamp_ms=32400,
            last_timestamp_ms=33900,
            first_frame_index=97,
            last_frame_index=102,
            observation_count=5,
            detector_conf_max=0.44,
            detector_conf_mean=0.40,
            rep_x1=420, rep_y1=260, rep_x2=510, rep_y2=320,
            rep_timestamp_ms=33100, rep_frame_index=99,
            policy_a_retained=True, policy_b_retained=True,
            crop_path=str(crop_path), full_frame_path=str(sample_img),
        ),
    ])
    db.save_review("evt_mason_02", "rejected", "shadow", "Tree shadow across curb lane", actor_role="municipal_inspector")
    db.update_report_lifecycle(
        "evt_mason_01",
        maintenance_status="inspection_scheduled",
        priority="high",
        gps_latitude=44.5138,
        gps_longitude=-88.0181,
        location_provenance="manual_entry",
    )

    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    try:
        for _ in range(50):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=1)
                break
            except Exception:
                time.sleep(0.1)

        ARTIFACT_SCREENSHOT_DIR.mkdir(parents=True, exist_ok=True)
        with playwright.sync_playwright() as p:
            try:
                browser = _launch_chrome(p)
            except Exception as exc:
                pytest.skip(f"Chrome unavailable: {exc}")

            page = browser.new_page(viewport={"width": 1440, "height": 900})
            page_errors: list[str] = []
            console_errors: list[str] = []
            server_500s: list[str] = []
            page.on("pageerror", lambda err: page_errors.append(str(err)))
            page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
            page.on("response", lambda res: server_500s.append(f"{res.status} {res.url}") if res.status >= 500 else None)

            # --- 1. Operations Overview & Keyboard Quick Jump ---
            page.goto(f"http://127.0.0.1:{port}/")
            page.wait_for_selector("h1:has-text('Municipal Road Operations Overview')")
            page.wait_for_timeout(250)
            _assert_no_overflow(page, "1440 overview")
            page.screenshot(path=str(ARTIFACT_SCREENSHOT_DIR / "01_operations_overview.png"))

            # Keyboard Ctrl+K opens Quick Jump and Escape closes cleanly
            page.keyboard.press("Control+k")
            page.wait_for_selector("text=Jump to workspace section")
            page.keyboard.press("Escape")
            page.wait_for_selector("text=Jump to workspace section", state="detached")
            assert page.locator("nav >> text=Model Configuration").count() == 0

            # --- 2. Field Inspections + Honest Experiment C Local Checkpoint Notice ---
            page.click("button.rl-nav-item:has-text('Field Inspections')")
            page.wait_for_selector("h1:has-text('Field Inspections & Processing')")
            page.wait_for_selector("text=yolo11n_exp_c.pt")
            page.wait_for_timeout(200)
            _assert_no_overflow(page, "1440 inspections")
            page.screenshot(path=str(ARTIFACT_SCREENSHOT_DIR / "02_field_inspections.png"))

            # --- 3. Reports Drawer Confirmation + Lifecycle & Export Verification ---
            page.click("button.rl-nav-item:has-text('Inspection Reports')")
            page.wait_for_selector("text=evt_mason_01")
            page.locator("table button:has-text('Inspect')").first.click()
            page.wait_for_selector("text=Human Verification Decision")
            page.click("button:has-text('Quick Confirm')")
            page.wait_for_selector("text=Saved human verification decision")
            page.wait_for_timeout(200)
            page.screenshot(path=str(ARTIFACT_SCREENSHOT_DIR / "03_reports_and_drawer.png"))
            page.click("button[aria-label='Close report drawer']")

            csv_dl = page.request.get(f"http://127.0.0.1:{port}/api/reports/export/csv?decisions=confirmed&role=municipal_inspector")
            assert csv_dl.status == 200 and "evt_mason_02" in csv_dl.text()
            geo_dl = page.request.get(f"http://127.0.0.1:{port}/api/reports/export/geojson?role=municipal_inspector")
            assert geo_dl.status == 200 and "FeatureCollection" in geo_dl.text()

            # --- 4. Infrastructure Map ---
            page.click("button.rl-nav-item:has-text('Infrastructure Map')")
            page.wait_for_selector("h1:has-text('Municipal Road Infrastructure Map')")
            page.wait_for_selector("text=W Mason St & Ashland")
            page.wait_for_timeout(350)
            _assert_no_overflow(page, "1440 map")
            page.screenshot(path=str(ARTIFACT_SCREENSHOT_DIR / "04_infrastructure_map.png"))

            # --- 5. Annotation Studio Deep Workflow Test ---
            page.click("button.rl-nav-item:has-text('Annotation Studio')")
            canvas = page.get_by_test_id("annotation-canvas")
            canvas.wait_for(state="visible")
            page.wait_for_selector("text=2 box(es)")
            page.wait_for_selector("text=Adjacent Sequence Frames")
            page.wait_for_timeout(250)
            cbox = canvas.bounding_box()
            assert cbox is not None and cbox["width"] > 200

            # Zoom in via toolbar (+) and draw first new box while zoomed (2 -> 3 boxes)
            page.click("button[aria-label='Zoom in']")
            cx = cbox["x"] + cbox["width"] / 2
            cy = cbox["y"] + cbox["height"] / 2
            page.mouse.move(cx - 45, cy - 35)
            page.mouse.down()
            page.mouse.move(cx + 35, cy + 30, steps=5)
            page.mouse.up()
            page.wait_for_selector("text=3 box(es)")

            # Draw second new box (3 -> 4 boxes), Undo (4 -> 3), Redo (3 -> 4)
            page.mouse.move(cx + 50, cy - 25)
            page.mouse.down()
            page.mouse.move(cx + 120, cy + 40, steps=5)
            page.mouse.up()
            page.wait_for_selector("text=4 box(es)")
            page.click("button[aria-label='Undo']")
            page.wait_for_selector("text=3 box(es)")
            page.click("button[aria-label='Redo']")
            page.wait_for_selector("text=4 box(es)")

            # Test Focus Mode (Tab hides sidebars, Tab restores)
            page.keyboard.press("Tab")
            page.wait_for_selector("button:has-text('Exit Focus')")
            page.keyboard.press("Tab")
            page.wait_for_selector("text=Quick Frame Actions")

            # Wait briefly for debounced draft autosave, reload page, and verify Draft Recovery!
            page.wait_for_timeout(1100)
            page.reload()
            page.wait_for_selector("text=Recovered uncommitted draft")
            page.click("button:has-text('Restore Draft')")
            page.wait_for_selector("text=4 box(es)")

            # Switch to Privacy Redact mode & draw plate mask WITHOUT losing boxes
            page.locator(".rl-studio-toolbar button:has-text('Redact')").click()
            cbox2 = canvas.bounding_box()
            assert cbox2 is not None
            cx2 = cbox2["x"] + cbox2["width"] / 2
            cy2 = cbox2["y"] + cbox2["height"] / 2
            page.mouse.move(cx2 - 110, cy2 + 20)
            page.mouse.down()
            page.mouse.move(cx2 - 35, cy2 + 65, steps=5)
            page.mouse.up()
            page.wait_for_selector("text=4 box(es) · 1 privacy mask(s)")

            # Verify wheel scroll stays inside canvas without scrolling page
            page.mouse.move(cx2, cy2)
            page.mouse.wheel(0, -140)
            assert page.evaluate("window.scrollY") == 0

            # Capture high-clarity dark studio screenshot & click Save & Next -> advances cleanly to gb_demo_003!
            page.locator(".rl-studio-toolbar button:has-text('Save'):not(:has-text('Next'))").click()
            page.wait_for_selector("text=All edits persisted")
            page.screenshot(path=str(ARTIFACT_SCREENSHOT_DIR / "05_annotation_studio_dark.png"))

            page.locator(".rl-studio-toolbar button:has-text('Save & Next')").click()
            page.wait_for_selector("span.mono:has-text('gb_demo_003')")
            # Mark gb_demo_003 as No Potholes cleanly
            page.click("button:has-text('No Potholes')")
            page.wait_for_selector("text=Session completed:")

            # --- 6. Public Contributor Quiz, Upload Guard, Upload & Inspector Approval ---
            page.select_option("select[aria-label='Workspace Role Switcher']", "public_contributor")
            page.wait_for_selector("h1:has-text('Public Road Defect Contributor Portal')")
            assert page.locator("nav >> text=Inspection Reports").count() == 0

            png_buf = io.BytesIO()
            Image.new("RGB", (400, 300), "#334155").save(png_buf, format="PNG")
            page.fill("#c-title", "Oak St Curb Pothole")
            page.fill("#c-road", "N Oak St")
            page.set_input_files("#c-file", files=[{"name": "oak.png", "mimeType": "image/png", "buffer": png_buf.getvalue()}])
            page.locator("form input[type='checkbox']").check()
            page.click("button:has-text('Stage Upload & Label Defect')")
            page.wait_for_selector("text=Oak St Curb Pothole")
            page.screenshot(path=str(ARTIFACT_SCREENSHOT_DIR / "06_public_contributor_portal.png"))
            page.click("button:has-text('Submit for Municipal Review')")
            page.wait_for_selector("text=Submitted cleanly")

            # --- 7. Research Admin -> Approve Contributor + Experiments A-E + Privacy/Audit ---
            page.select_option("select[aria-label='Workspace Role Switcher']", "research_admin")
            page.wait_for_selector("nav >> text=Experiments A-E")

            page.click("button.rl-nav-item:has-text('Contributor Review Queue')")
            page.wait_for_selector("text=Oak St Curb Pothole")
            page.click("button:has-text('Approve Submission')")
            page.wait_for_selector("span.rl-badge:has-text('approved')")

            page.click("button.rl-nav-item:has-text('Experiments A-E')")
            page.wait_for_selector("h1:has-text('Original-Image Experiments A–E')")
            page.wait_for_timeout(200)
            page.screenshot(path=str(ARTIFACT_SCREENSHOT_DIR / "07_research_experiments.png"))

            page.click("button.rl-nav-item:has-text('Privacy & System Audit')")
            page.wait_for_selector("h1:has-text('Privacy Controls, Diagnostics & Audit Trail')")
            page.wait_for_timeout(200)
            page.screenshot(path=str(ARTIFACT_SCREENSHOT_DIR / "08_admin_security_audit.png"))

            # Verify zero emoji characters in rendered UI copy
            visible_text = page.evaluate("document.body.innerText")
            assert not re.search(r"[\U0001F300-\U0001FAFF]", visible_text)

            # --- 8. Multi-Viewport Matrix (1920x1080, 1280x800, 768x1024, 390x844) ---
            for vp_name, w, h, route, wait_sel, shot in [
                ("1920x1080 overview", 1920, 1080, "overview", "h1:has-text('Municipal Road Operations Overview')", "vp_1920_overview.png"),
                ("1920x1080 studio", 1920, 1080, "annotate", "text=Quick Frame Actions", "vp_1920_annotation_studio.png"),
                ("1280x800 reports", 1280, 800, "reports", "h1:has-text('Inspection Reports & Maintenance Triage')", "vp_1280_reports.png"),
                ("768x1024 tablet", 768, 1024, "overview", "h1:has-text('Municipal Road Operations Overview')", "vp_768_tablet_overview.png"),
                ("390x844 mobile", 390, 844, "overview", "h1:has-text('Municipal Road Operations Overview')", "09_mobile_responsive_overview.png"),
            ]:
                page.set_viewport_size({"width": w, "height": h})
                page.goto(f"http://127.0.0.1:{port}/#/{route}")
                page.wait_for_selector(wait_sel)
                page.wait_for_timeout(300)
                _assert_no_overflow(page, vp_name)
                page.screenshot(path=str(ARTIFACT_SCREENSHOT_DIR / shot))

            assert page_errors == [], f"Uncaught JS pageerrors: {page_errors}"
            assert console_errors == [], f"Browser console errors: {console_errors}"
            assert server_500s == [], f"Unexpected 5xx responses: {server_500s}"
            browser.close()
    finally:
        server.should_exit = True
        thread.join(timeout=3)
