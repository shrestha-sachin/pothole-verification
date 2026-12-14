# Pothole Detection Dataset Quality & Curation Report

**Active Experiment Profile:** `exp_f_tiled_50_50` (`roi`)

## 1. Original Annotated Inventory (Approved Sources Only)

| Source | Total | Reviewed | Unreviewed | Uncertain | Positives | Reviewed Negatives | Boxes |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `rdd2022_usa` | 4805 | 4805 | 0 | 0 | 116 | 4689 | 135 |
| `local_smartphone` | 154 | 154 | 0 | 0 | 38 | 116 | 90 |
| `local_dashcam` | 198 | 198 | 0 | 0 | 84 | 114 | 224 |
| `mapillary` | 838 | 838 | 0 | 0 | 269 | 569 | 917 |

## 1B. Object vs. Physical Pothole Accounting (Explicit Distinction)

> [!IMPORTANT]
> Annotated 2D bounding boxes and heuristic temporal encounters are **not** verified physical pothole counts. Verified physical counts require human `gt_event_id` linking across frames.

| Source | Images | Positive Images | Bounding-Box Instances | Verified Physical Potholes (`gt_event_id`) | Est. Temporal Encounters (Unverified <=4s heuristic) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `rdd2022_usa` | 4805 | 116 | 135 | 0 | N/A (still images) |
| `local_smartphone` | 154 | 38 | 90 | 0 | 16 |
| `local_dashcam` | 198 | 84 | 224 | 0 | 22 |
| `mapillary` | 838 | 269 | 917 | 0 | N/A (still images) |

## 2. Active Curated Detector Splits

| Split | Images | Positive Images | Negative Images | Pothole Boxes |
| :--- | ---: | ---: | ---: | ---: |
| **train** | 1195 | 533 | 662 | 1355 |
| **val** | 234 | 63 | 171 | 136 |
| **test** | 184 | 77 | 107 | 175 |

### Training Composition (Target vs. Achieved)
- **Target:** Positive `50%`, Hard-Negative `40%`, Ordinary-Negative `10%`
- **Achieved:** Positive `44.60%`, Hard-Negative `32.97%`, Ordinary-Negative `12.97%`
- **Unused reviewed negatives preserved:** 859 (plus full RDD2022 USA pool)

## 3. Small-Object Effective Pixel Resolution (Full Frame vs. ROI vs. Horizontal 2-Tile)

| Mode | imgsz=640 Median (W×H px) | imgsz=960 Median (W×H px) | imgsz=1280 Median (W×H px) | % <16px @960 |
| :--- | :---: | :---: | :---: | ---: |
| `full_frame` | 16.5×8.3 | 24.7×12.5 | 33.0×16.7 | 67.1% |
| `roi` | 17.0×8.7 | 25.5×13.1 | 34.0×17.5 | 64.9% |
| `roi_tiled` | 27.1×14.1 | 40.6×21.1 | 54.1×28.2 | 30.0% |

## 4. ROI Coverage, Deduplication & Exclusions
- **ROI Box Retention:** 1666 / 1366 boxes retained (0 dropped, 0 truncated).
- **Deduplication:** {'exact_duplicates': 0, 'cross_split_near_duplicates': 0, 'adjacent_video_negative_duplicates': 13}
- **Excluded/Flagged records logged:** 14 (see `data/manifests/excluded_images.csv`).

## 5. Visual Previews
- `results/reports/visuals/roi_before_after.png`
- `results/reports/visuals/roi_tiled_preview.png`
- `results/reports/visuals/positive_samples.png`
- `results/reports/visuals/hard_negative_samples.png`
- `results/reports/visuals/augmentation_preview.png`