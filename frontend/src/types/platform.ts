export type WorkspaceRole = 'public_contributor' | 'municipal_inspector' | 'research_admin';

export type AnnotationCategory =
  | 'pothole'
  | 'shadow'
  | 'repaired_patch'
  | 'manhole'
  | 'crack'
  | 'road_marking'
  | 'water_reflection'
  | 'ordinary_road'
  | 'other_confusing';

export interface CategoryMeta {
  value: AnnotationCategory;
  label: string;
  color: string;
  hotkey?: string;
  group: 'defect' | 'lookalike' | 'background';
}

export const ANNOTATION_CATEGORIES: CategoryMeta[] = [
  { value: 'pothole', label: 'Pothole', color: '#EF4444', hotkey: '1', group: 'defect' },
  { value: 'shadow', label: 'Shadow (Hard Negative)', color: '#A855F7', hotkey: '2', group: 'lookalike' },
  { value: 'repaired_patch', label: 'Repaired Patch', color: '#3B82F6', hotkey: '3', group: 'lookalike' },
  { value: 'manhole', label: 'Manhole Cover', color: '#10B981', hotkey: '4', group: 'lookalike' },
  { value: 'crack', label: 'Road Crack', color: '#F97316', group: 'lookalike' },
  { value: 'road_marking', label: 'Road Marking / Paint', color: '#14B8A6', group: 'lookalike' },
  { value: 'water_reflection', label: 'Water / Glare / Reflection', color: '#0EA5E9', group: 'lookalike' },
  { value: 'ordinary_road', label: 'Ordinary Clean Road', color: '#EAB308', group: 'background' },
  { value: 'other_confusing', label: 'Other Confusing Object', color: '#D946EF', group: 'lookalike' },
];

export interface LocalVideoSummary {
  filename: string;
  filepath: string;
  duration_sec: number;
  width: number;
  height: number;
  file_size_mb: number;
}

export interface WorkspaceSettings {
  detector_path: string;
  verifier_path: string;
  detector_conf: number;
  detector_iou: number;
  verifier_threshold: number;
  sample_fps: number;
  imgsz: number;
  min_obs: number;
  temporal_window: number;
  tracking: boolean;
  generate_clips: boolean;
  research_tools: boolean;
  [key: string]: unknown;
}

export interface ModelStatusInfo {
  detector_path: string;
  detector_present_locally: boolean;
  detector_profile: string;
  detector_preprocessing: string;
  detector_tiled: boolean;
  detector_imgsz: number;
  preprocessing_note: string;
  verifier_path: string;
  verifier_present_locally: boolean;
}

export interface SecurityPosture {
  deployment_mode: string;
  production_auth_enabled: boolean;
  summary: string;
  active_protections: string[];
  required_for_public_municipal_deployment: string[];
}

export interface WorkspaceBootstrap {
  role: WorkspaceRole;
  capabilities: string[];
  prototype_notice: string;
  settings: WorkspaceSettings;
  local_videos: LocalVideoSummary[];
  device: string;
  model_status?: ModelStatusInfo;
  security_posture: SecurityPosture;
}

export interface PlatformOverviewMetrics {
  total_videos: number;
  total_events: number;
  policy_a_retained: number;
  policy_b_retained: number;
  policy_c_retained: number;
  policy_c_scored: number;
  reviewed: number;
  confirmed: number;
  rejected: number;
  uncertain: number;
  flag_grouping: number;
  pending_review: number;
  inspections_completed: number;
  inspections_registered: number;
  videos_total: number;
  open_maintenance_reports: number;
  resolved_maintenance_reports: number;
  geolocated_reports: number;
  maintenance_breakdown: Record<string, number>;
  rejection_reasons: Record<string, number>;
  trends: Array<{ date: string; candidates: number; confirmed: number; rejected: number }>;
  contributions_total: number;
  contributions_pending_review: number;
  last_activity_at: string | null;
}

export interface InspectionRecord {
  inspection_id: string;
  title: string;
  inspection_date: string;
  road_name: string;
  footage_source: string;
  camera_type: string;
  video_id: string;
  filepath: string;
  gps_latitude: number | null;
  gps_longitude: number | null;
  location_provenance: string;
  location_notes: string;
  notes: string;
  created_by_role: string;
  created_at: string;
}

export interface InspectionJob {
  job_id: string;
  inspection_id: string | null;
  video_id: string;
  mode: 'review_events' | 'marked_video';
  preset: string;
  status: 'queued' | 'running' | 'completed' | 'failed' | 'cancelled';
  stage: string;
  frames_processed: number;
  total_frames: number;
  candidate_count: number;
  started_at: string | null;
  finished_at: string | null;
  elapsed_sec: number;
  error_message: string;
  config_json: string;
  result_summary_json: string;
  cancel_requested: number;
  created_at: string;
}

export interface ReportRow {
  event_id: string;
  video_id: string;
  video_name: string;
  road_name: string;
  inspection_title: string;
  first_timestamp_ms: number | null;
  last_timestamp_ms: number | null;
  rep_timestamp_ms: number | null;
  observation_count: number;
  detector_conf_max: number | null;
  detector_conf_mean?: number | null;
  policy_a_retained: boolean;
  policy_b_retained: boolean;
  policy_c_score: number | null;
  policy_c_retained: boolean | null;
  rep_box: { x1: number | null; y1: number | null; x2: number | null; y2: number | null };
  has_crop: boolean;
  has_frame: boolean;
  has_clip: boolean;
  review_status: 'unreviewed' | 'confirmed' | 'rejected' | 'uncertain' | 'flag_grouping';
  rejection_reason: string;
  reviewer_notes: string;
  reviewed_at: string;
  maintenance_status: string;
  priority: string;
  assigned_reviewer: string;
  assigned_crew: string;
  gps_latitude: number | null;
  gps_longitude: number | null;
  location_provenance: string;
  location_notes: string;
  created_at: string;
}

export interface ReviewHistoryEntry {
  history_id: number;
  event_id: string;
  actor_role: string;
  actor_name: string;
  action_type: string;
  previous_value: string;
  new_value: string;
  notes: string;
  created_at: string;
}

export interface MapFeature {
  event_id: string;
  road_name: string;
  lat: number;
  lon: number;
  location_provenance: string;
  location_notes: string;
  review_status: string;
  maintenance_status: string;
  priority: string;
  has_crop: boolean;
}

export interface AnnotationQueueItem {
  image_id: string;
  source: string;
  segment?: string;
  city?: string;
  state?: string;
  city_state?: string;
  annotation_source?: string;
  model_name?: string;
  original_filename: string;
  filepath: string;
  image_available: boolean;
  split: string;
  group_id: string;
  parent_video: string;
  sequence_id?: string;
  captured_iso?: string;
  frame_index: string;
  timestamp_ms: string;
  review_status: 'unreviewed' | 'reviewed' | 'uncertain';
  pothole_count: number;
  negative_count: number;
  shadows_present: boolean;
  patches_present: boolean;
  manholes_present: boolean;
  negative_subcategory: string;
  unsuitable: boolean;
  ground_truth_verified: boolean;
  has_gt_event_id: boolean;
  eligible_active_dataset: boolean;
  excluded_reason: string;
  assist_bucket: string;
  assist_max_conf: number | null;
  assist_box_count: number;
  requires_manual_localization?: boolean;
  geographic_overlap_flag?: boolean;
  near_duplicate: boolean;
  quality_flags: string[];
  laplacian_var: number | string | null;
  brightness_mean: number | string | null;
  roi_crop_px: string;
}

export interface EditorBox {
  id: string;
  category: AnnotationCategory | string;
  x: number;
  y: number;
  w: number;
  h: number;
  gt_event_id?: string;
}

export interface AiDraftBox {
  id: string;
  category: string;
  x: number;
  y: number;
  w: number;
  h: number;
  confidence?: number | null;
  model_used?: string;
  model_name?: string;
  annotation_source?: string;
  localizable?: boolean;
  note?: string;
}

export interface RedactionMask {
  id: string;
  x: number;
  y: number;
  w: number;
  h: number;
  kind?: string;
  source?: string;
}

export interface PrivacyRedactionRecord {
  target_id: string;
  target_type: string;
  source_filepath?: string;
  redacted_filepath?: string;
  masks: RedactionMask[];
  reviewed: boolean;
  updated_by_role?: string;
  updated_at?: string;
}

export interface AnnotationDetail {
  meta: AnnotationQueueItem;
  annotation: {
    image_id: string;
    image_width: number;
    image_height: number;
    review_status: 'unreviewed' | 'reviewed' | 'uncertain';
    notes: string;
    shadows_present: boolean;
    patches_present: boolean;
    manholes_present: boolean;
    negative_subcategory: string;
    unsuitable: boolean;
    unsuitable_reason?: string;
    video_id?: string;
    timestamp_ms?: number | null;
    ground_truth_verified?: boolean;
    _revision: number;
    [key: string]: unknown;
  };
  boxes: EditorBox[];
  ai_drafts: AiDraftBox[];
  ai_assist_meta: {
    bucket: string;
    model_used: string;
    max_conf: number | null;
    annotation_source?: string;
    requires_manual_localization?: boolean;
  };
  pending_draft: { boxes: EditorBox[]; notes: string; saved_at: string; base_revision: number } | null;
  redaction: PrivacyRedactionRecord | null;
  adjacent_frames?: Array<{
    image_id: string;
    timestamp_ms: string;
    pothole_count: number;
    review_status: string;
    has_gt_event_id: boolean;
    is_current: boolean;
  }>;
  read_only: boolean;
}

export interface ContributionRecord {
  contribution_id: string;
  contributor_label: string;
  title: string;
  road_name: string;
  media_type: 'image' | 'video';
  raw_filepath: string;
  redacted_filepath: string;
  consent_accepted: boolean;
  retention_days: number;
  gps_latitude: number | null;
  gps_longitude: number | null;
  location_provenance: string;
  ai_draft_boxes: AiDraftBox[];
  contributor_boxes: EditorBox[];
  negative_regions: EditorBox[];
  uncertain: boolean;
  unsuitable: boolean;
  notes: string;
  status: 'draft' | 'submitted' | 'in_review' | 'approved' | 'returned' | 'rejected';
  reviewer_feedback: string;
  reviewed_by: string;
  reviewed_at: string | null;
  created_at: string;
  updated_at: string;
}
