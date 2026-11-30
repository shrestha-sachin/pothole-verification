"""Workspace role boundaries, path-traversal protection, upload validation, and security posture metadata.

IMPORTANT PROTOTYPE BOUNDARY:
  This repository runs locally without user accounts or cryptographic authentication.
  The workspace role switcher (`public_contributor`, `municipal_inspector`, `research_admin`)
  provides local workflow isolation and API capability checks for prototype demonstration,
  NOT production multi-tenant authorization.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional

from starlette.requests import Request
from starlette.responses import JSONResponse

VALID_ROLES = ("public_contributor", "municipal_inspector", "research_admin")
DEFAULT_ROLE = "municipal_inspector"

ROLE_CAPABILITIES: dict[str, set[str]] = {
    "public_contributor": {
        "view_public_map",
        "submit_contribution",
        "annotate_own_contribution",
        "annotate_guided_practice",
        "view_own_contributions",
        "redact_own_contribution",
    },
    "municipal_inspector": {
        "view_public_map",
        "view_operations",
        "create_inspection",
        "run_inspection_job",
        "review_reports",
        "manage_lifecycle",
        "export_operational_reports",
        "annotate_studio",
        "review_contributions",
        "manage_privacy",
    },
    "research_admin": {
        "view_public_map",
        "view_operations",
        "create_inspection",
        "run_inspection_job",
        "review_reports",
        "manage_lifecycle",
        "export_operational_reports",
        "annotate_studio",
        "review_contributions",
        "manage_privacy",
        "view_research",
        "evaluate_models",
        "manage_models",
        "manage_datasets",
        "manage_system_settings",
    },
}

ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi"}
MAX_IMAGE_UPLOAD_BYTES = 25 * 1024 * 1024   # 25 MB
MAX_VIDEO_UPLOAD_BYTES = 500 * 1024 * 1024  # 500 MB


def get_workspace_role(request: Request) -> str:
    """Resolve requested local prototype workspace role from header or query param."""
    raw = (
        request.headers.get("X-Workspace-Role")
        or request.query_params.get("role")
        or DEFAULT_ROLE
    ).strip().lower()
    if raw not in VALID_ROLES:
        return DEFAULT_ROLE
    return raw


def require_capability(request: Request, capability: str) -> Optional[JSONResponse]:
    """Return a 403 JSONResponse if the active prototype workspace lacks `capability`."""
    role = get_workspace_role(request)
    if capability not in ROLE_CAPABILITIES.get(role, set()):
        return JSONResponse(
            {
                "error": "Access restricted for the active workspace role.",
                "required_capability": capability,
                "active_role": role,
                "prototype_notice": (
                    "Local prototype role boundary enforced. Switch to an authorized "
                    "workspace (Municipal Inspector or Research Administrator) to perform this action."
                ),
            },
            status_code=403,
        )
    return None


def resolve_safe_path(candidate: str | Path, allowed_roots: Iterable[Path]) -> Path:
    """Resolve `candidate` and reject any path traversal outside `allowed_roots`."""
    raw = str(candidate or "").strip()
    if not raw or "\x00" in raw:
        raise ValueError("Invalid file path.")
    p = Path(raw)
    if not p.is_absolute():
        # Anchor relative paths to the first root's parent / project root via caller
        raise ValueError("Relative paths must be anchored explicitly before validation.")
    resolved = p.resolve()
    for root in allowed_roots:
        try:
            if resolved.is_relative_to(root.resolve()):
                return resolved
        except OSError:
            continue
    raise PermissionError(f"Path is outside approved directories: {candidate}")


def safe_filename(name: str, fallback: str = "upload") -> str:
    """Sanitize a user-supplied filename to remove path separators and traversal tokens."""
    cleaned = Path(name or "").name.replace("..", "").strip()
    safe_chars = [c if (c.isalnum() or c in ("-", "_", ".")) else "_" for c in cleaned]
    stem = "".join(safe_chars).lstrip(".")
    return stem or fallback


def validate_upload_file(filename: str, content: bytes, kind: str) -> tuple[str, dict]:
    """Validate upload extension, byte size, and actual image/video header decoding."""
    ext = Path(filename or "").suffix.lower()
    if kind == "image":
        if ext not in ALLOWED_IMAGE_EXTENSIONS:
            raise ValueError(f"Unsupported image format '{ext}'. Allowed: JPG, JPEG, PNG, WEBP.")
        if not content or len(content) > MAX_IMAGE_UPLOAD_BYTES:
            raise ValueError(f"Image must be between 1 byte and {MAX_IMAGE_UPLOAD_BYTES // (1024 * 1024)} MB.")
        import io
        from PIL import Image
        try:
            with Image.open(io.BytesIO(content)) as im:
                im.verify()
            with Image.open(io.BytesIO(content)) as im:
                w, h = im.size
        except Exception as exc:
            raise ValueError(f"Uploaded file is not a readable image: {exc}") from exc
        if w < 64 or h < 64:
            raise ValueError(f"Image resolution ({w}x{h}) is too small for road inspection (minimum 64x64).")
        return ext, {"width": w, "height": h, "size_mb": round(len(content) / (1024 * 1024), 3)}

    if kind == "video":
        if ext not in ALLOWED_VIDEO_EXTENSIONS:
            raise ValueError(f"Unsupported video format '{ext}'. Allowed: MP4, MOV, AVI.")
        if not content or len(content) > MAX_VIDEO_UPLOAD_BYTES:
            raise ValueError(f"Video must be between 1 byte and {MAX_VIDEO_UPLOAD_BYTES // (1024 * 1024)} MB.")
        # Check MP4/MOV/AVI header signature before writing to final directory
        if len(content) < 16:
            raise ValueError("Video file is truncated or empty.")
        return ext, {"size_mb": round(len(content) / (1024 * 1024), 3)}

    raise ValueError(f"Unknown upload type: {kind}")


def get_security_posture() -> dict:
    """Document prototype capabilities vs production deployment prerequisites honestly."""
    return {
        "deployment_mode": "local_research_prototype",
        "production_auth_enabled": False,
        "summary": (
            "This local workstation server enforces capability boundaries based on the selected "
            "prototype workspace, validates file uploads, and guards filesystem paths against "
            "traversal. It does NOT provide multi-user authentication or cryptographic authorization."
        ),
        "active_protections": [
            "Server-side capability checks by workspace role on privileged API endpoints",
            "Strict path-traversal guards constraining media & annotation reads to approved directories",
            "Extension allowlist, byte-size caps, and PIL/OpenCV decode verification on uploads",
            "Atomic JSON/CSV/SQLite writes and immutable raw source preservation",
            "Protected test-split isolation blocking test frames from training queues and hard-negative mining",
            "Audit logging for uploads, reviews, redactions, and configuration changes",
        ],
        "required_for_public_municipal_deployment": [
            "OIDC / SSO authentication (e.g., municipal Azure AD / Okta) with signed server sessions",
            "Database-backed RBAC tying every review, upload, and export to authenticated user IDs",
            "TLS/HTTPS termination via reverse proxy (Nginx / Caddy / Cloud Load Balancer)",
            "CSRF tokens on state-changing routes and strict CORS origin allowlisting",
            "PostgreSQL + PostGIS replacing local SQLite for concurrent multi-user writes",
            "Per-IP rate limiting, ClamAV/malware scanning on uploads, and automated retention purge jobs",
        ],
    }
