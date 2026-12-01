# Pothole Detection Dataset Quality & Curation Report

**Active Experiment Profile:** `exp_f_balanced_50_50` (`roi`)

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
| **train** | 790 | 395 | 395 | 1086 |
| **val** | 148 | 56 | 92 | 128 |
| **test** | 113 | 56 | 57 | 150 |

### Training Composition (Target vs. Achieved)
- **Target:** Positive `50%`, Hard-Negative `40%`, Ordinary-Negative `10%`
- **Achieved:** Positive `50.00%`, Hard-Negative `40.00%`, Ordinary-Negative `10.00%`
- **Unused reviewed negatives preserved:** 859 (plus full RDD2022 USA pool)

## 3. Small-Object Effective Pixel Resolution (Full Frame vs. ROI vs. Horizontal 2-Tile)

| Mode | imgsz=640 Median (W×H px) | imgsz=960 Median (W×H px) | imgsz=1280 Median (W×H px) | % <16px @960 |
| :--- | :---: | :---: | :---: | ---: |
| `full_frame` | 17.6×9.2 | 26.3×13.8 | 35.1×18.3 | 61.7% |
| `roi` | 18.1×9.4 | 27.1×14.1 | 36.2×18.8 | 59.4% |
| `roi_tiled` | 27.3×14.4 | 41.0×21.6 | 54.7×28.8 | 28.3% |

## 4. ROI Coverage, Deduplication & Exclusions
- **ROI Box Retention:** 1364 / 1366 boxes retained (0 dropped, 0 truncated).
- **Deduplication:** {'exact_duplicates': 0, 'cross_split_near_duplicates': 0, 'adjacent_video_negative_duplicates': 13}
- **Excluded/Flagged records logged:** 14 (see `data/manifests/excluded_images.csv`).

## 5. Visual Previews
- `results/reports/visuals/roi_before_after.png`
- `results/reports/visuals/roi_tiled_preview.png`
- `results/reports/visuals/positive_samples.png`
- `results/reports/visuals/hard_negative_samples.png`
- `results/reports/visuals/augmentation_preview.png`