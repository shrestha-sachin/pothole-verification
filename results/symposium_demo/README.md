# Symposium Demonstration Assets

Place your local H.264 MP4 demonstration videos in this directory (`results/symposium_demo/`):

- `original.mp4` — Unprocessed road footage (left panel)
- `processed.mp4` — Corresponding AI-processed road footage with detection/verification overlays (right panel)

Optional alternative layouts:
- `combined.mp4` — Single already-combined side-by-side comparison video
- `detector_only.mp4` and `verified.mp4` — Optional Policy A (Detector Only) vs Policy C (Visually Verified) comparison mode

Optional approved, redacted example images (`examples/`):
- `examples/pothole.jpg` (or `.png`)
- `examples/shadow.jpg` (or `.png`)
- `examples/repaired_patch.jpg` (or `.png`)
- `examples/manhole_cover.jpg` (or `.png`)

Optional one-click sample frames for interactive model testing (`samples/`):
- Place any `.jpg`, `.png`, or `.webp` road frames in `results/symposium_demo/samples/` and trained detector weights (e.g. `yolo11n_exp_c.pt`) in `models/detector/`.

No frontend rebuild is required after adding or replacing files here; reload the homepage in your browser.
