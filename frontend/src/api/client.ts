import type {
  AnnotationDetail,
  AnnotationQueueItem,
  ContributionRecord,
  EditorBox,
  InspectionJob,
  InspectionRecord,
  MapFeature,
  PlatformOverviewMetrics,
  PrivacyRedactionRecord,
  RedactionMask,
  ReportRow,
  ReviewHistoryEntry,
  WorkspaceBootstrap,
  WorkspaceRole,
  WorkspaceSettings,
} from '../types/platform';

const ROLE_STORAGE_KEY = 'roadlens_workspace_role';

export function getStoredRole(): WorkspaceRole {
  try {
    const val = window.localStorage.getItem(ROLE_STORAGE_KEY);
    if (val === 'public_contributor' || val === 'municipal_inspector' || val === 'research_admin') {
      return val;
    }
  } catch {
    // ignore storage errors
  }
  return 'municipal_inspector';
}

export function setStoredRole(role: WorkspaceRole): void {
  try {
    window.localStorage.setItem(ROLE_STORAGE_KEY, role);
  } catch {
    // ignore
  }
}

export class ApiError extends Error {
  status: number;
  constructor(message: string, status: number) {
    super(message);
    this.status = status;
  }
}

async function apiFetch<T>(
  path: string,
  role: WorkspaceRole,
  init: RequestInit = {},
): Promise<T> {
  const headers = new Headers(init.headers || {});
  headers.set('X-Workspace-Role', role);
  if (init.body && !(init.body instanceof FormData) && !headers.has('Content-Type')) {
    headers.set('Content-Type', 'application/json');
  }
  const res = await fetch(path, { ...init, headers });
  const contentType = res.headers.get('content-type') || '';
  if (!res.ok) {
    let msg = `Request failed (${res.status})`;
    if (contentType.includes('application/json')) {
      try {
        const data = await res.json();
        if (data?.error) msg = String(data.error);
      } catch {
        // fallback
      }
    }
    throw new ApiError(msg, res.status);
  }
  return res.json() as Promise<T>;
}

export const api = {
  getWorkspace(role: WorkspaceRole) {
    return apiFetch<WorkspaceBootstrap>('/api/workspace', role);
  },

  getOverview(role: WorkspaceRole, params: { area?: string; date_from?: string; date_to?: string } = {}) {
    const qs = new URLSearchParams();
    if (params.area && params.area !== 'all') qs.set('area', params.area);
    if (params.date_from) qs.set('date_from', params.date_from);
    if (params.date_to) qs.set('date_to', params.date_to);
    return apiFetch<{
      overview: PlatformOverviewMetrics;
      areas: string[];
      recent_inspections: InspectionRecord[];
      recent_videos: Array<Record<string, unknown>>;
      recent_jobs: InspectionJob[];
      pending_queue: Array<Record<string, unknown>>;
      recent_evidence: Array<Record<string, unknown>>;
      map_markers: Array<{ event_id: string; lat: number; lon: number; provenance: string; decision: string; road_name: string }>;
    }>(`/api/overview?${qs.toString()}`, role);
  },

  listInspections(role: WorkspaceRole) {
    return apiFetch<{
      inspections: InspectionRecord[];
      jobs: InspectionJob[];
      annotated_videos: Array<Record<string, unknown>>;
    }>('/api/inspections', role);
  },

  createInspection(role: WorkspaceRole, payload: Record<string, unknown>) {
    return apiFetch<{ inspection: InspectionRecord }>('/api/inspections', role, {
      method: 'POST',
      body: JSON.stringify(payload),
    });
  },

  uploadInspectionMedia(role: WorkspaceRole, file: File) {
    const fd = new FormData();
    fd.append('file', file);
    return apiFetch<{ filename: string; filepath: string; kind: string; metadata: Record<string, unknown> }>(
      '/api/inspections/upload',
      role,
      { method: 'POST', body: fd },
    );
  },

  startInspectionJob(
    role: WorkspaceRole,
    inspectionId: string,
    payload: { mode: 'review_events' | 'marked_video'; preset: string; overrides?: Record<string, unknown> },
  ) {
    return apiFetch<{ job: InspectionJob; duplicate_prevented: boolean }>(
      `/api/inspections/${encodeURIComponent(inspectionId)}/jobs`,
      role,
      { method: 'POST', body: JSON.stringify(payload) },
    );
  },

  getJob(role: WorkspaceRole, jobId: string) {
    return apiFetch<{ job: InspectionJob }>(`/api/jobs/${encodeURIComponent(jobId)}`, role);
  },

  cancelJob(role: WorkspaceRole, jobId: string) {
    return apiFetch<{ job: InspectionJob }>(`/api/jobs/${encodeURIComponent(jobId)}/cancel`, role, { method: 'POST' });
  },

  listReports(
    role: WorkspaceRole,
    params: {
      status?: string;
      maintenance?: string;
      priority?: string;
      video_id?: string;
      road?: string;
      search?: string;
      sort?: string;
      page?: number;
      page_size?: number;
    },
  ) {
    const qs = new URLSearchParams();
    Object.entries(params).forEach(([k, v]) => {
      if (v !== undefined && v !== '' && v !== 'all') qs.set(k, String(v));
    });
    return apiFetch<{
      items: ReportRow[];
      total: number;
      page: number;
      page_size: number;
      roads: string[];
      videos: Array<{ video_id: string; filename: string }>;
    }>(`/api/reports?${qs.toString()}`, role);
  },

  getReportDetail(role: WorkspaceRole, eventId: string) {
    return apiFetch<{
      report: ReportRow;
      observations: Array<Record<string, unknown>>;
      review_history: ReviewHistoryEntry[];
      video: { video_id?: string; filename?: string; filepath?: string; duration_sec?: number };
      adjacent_frames: Array<{ filename: string; timestamp_ms: number; filepath: string }>;
    }>(`/api/reports/${encodeURIComponent(eventId)}`, role);
  },

  reviewReport(
    role: WorkspaceRole,
    eventId: string,
    payload: { decision: string; rejection_reason?: string; notes?: string; stage_hard_negative?: boolean },
  ) {
    return apiFetch<{
      report: ReportRow;
      observations: Array<Record<string, unknown>>;
      review_history: ReviewHistoryEntry[];
      video: { video_id?: string; filename?: string; filepath?: string; duration_sec?: number };
      adjacent_frames: Array<{ filename: string; timestamp_ms: number; filepath: string }>;
    }>(`/api/reports/${encodeURIComponent(eventId)}/review`, role, {
      method: 'POST',
      body: JSON.stringify(payload),
    });
  },

  bulkReviewReports(
    role: WorkspaceRole,
    payload: { event_ids: string[]; decision: string; rejection_reason?: string; notes?: string },
  ) {
    return apiFetch<{ updated: number }>('/api/reports/bulk-review', role, {
      method: 'POST',
      body: JSON.stringify(payload),
    });
  },

  updateReportLifecycle(role: WorkspaceRole, eventId: string, payload: Record<string, unknown>) {
    return apiFetch<{ lifecycle: Record<string, unknown>; review_history: ReviewHistoryEntry[] }>(
      `/api/reports/${encodeURIComponent(eventId)}/lifecycle`,
      role,
      { method: 'PATCH', body: JSON.stringify(payload) },
    );
  },

  getMapFeatures(role: WorkspaceRole) {
    return apiFetch<{
      features: MapFeature[];
      inspection_anchors: Array<{
        inspection_id: string;
        title: string;
        road_name: string;
        lat: number;
        lon: number;
        location_provenance: string;
        inspection_date: string;
      }>;
      unlocated_reports_count: number;
      gps_integrity_notice: string;
    }>('/api/map/features', role);
  },

  getAnnotationQueue(
    role: WorkspaceRole,
    params: {
      source?: string;
      segment?: string;
      city_state?: string;
      annotation_source?: string;
      status?: string;
      eligibility?: string;
      triage?: string;
      search?: string;
      diversify?: boolean;
      include_test_readonly?: boolean;
      page?: number;
      page_size?: number;
    },
  ) {
    const qs = new URLSearchParams();
    if (params.source) qs.set('source', params.source);
    if (params.segment && params.segment !== 'all') qs.set('segment', params.segment);
    if (params.city_state && params.city_state !== 'all') qs.set('city_state', params.city_state);
    if (params.annotation_source && params.annotation_source !== 'all') qs.set('annotation_source', params.annotation_source);
    if (params.status) qs.set('status', params.status);
    if (params.eligibility) qs.set('eligibility', params.eligibility);
    if (params.triage) qs.set('triage', params.triage);
    if (params.search) qs.set('search', params.search);
    qs.set('diversify', params.diversify === false ? '0' : '1');
    if (params.include_test_readonly) qs.set('include_test_readonly', '1');
    if (params.page) qs.set('page', String(params.page));
    if (params.page_size) qs.set('page_size', String(params.page_size));
    return apiFetch<{
      items: AnnotationQueueItem[];
      total: number;
      page: number;
      page_size: number;
      reviewed_count: number;
      eligible_count: number;
      queue_summary?: {
        strong_positive_candidates?: number;
        needs_localization?: number;
        uncertain_candidates?: number;
        positive_candidates: number;
        reviewed_positives: number;
        reviewed_negatives?: number;
        retained_negatives: number;
        outstanding_localization: number;
        retained_images?: number;
        pending_reviews?: number;
      };
      sources: string[];
      segments?: string[];
      cities?: string[];
      source_stats?: Record<string, { total: number; reviewed: number; available: number }>;
    }>(`/api/annotations/queue?${qs.toString()}`, role);
  },

  getAnnotationItem(role: WorkspaceRole, imageId: string, includeTest = false) {
    const qs = includeTest ? '?include_test_readonly=1' : '';
    return apiFetch<AnnotationDetail>(`/api/annotations/items/${encodeURIComponent(imageId)}${qs}`, role);
  },

  saveAnnotationBoxes(role: WorkspaceRole, imageId: string, boxes: EditorBox[], expectedRevision: number) {
    return apiFetch<{ annotation: AnnotationDetail['annotation']; boxes: EditorBox[] }>(
      `/api/annotations/items/${encodeURIComponent(imageId)}`,
      role,
      { method: 'PUT', body: JSON.stringify({ boxes, expected_revision: expectedRevision }) },
    );
  },

  saveAnnotationDraft(role: WorkspaceRole, imageId: string, boxes: EditorBox[], revision: number, notes: string) {
    return apiFetch<{ draft: Record<string, unknown> }>(
      `/api/annotations/items/${encodeURIComponent(imageId)}/draft`,
      role,
      { method: 'POST', body: JSON.stringify({ boxes, revision, notes }) },
    );
  },

  saveAnnotationReview(role: WorkspaceRole, imageId: string, payload: Record<string, unknown>) {
    return apiFetch<{ annotation: AnnotationDetail['annotation']; boxes: EditorBox[] }>(
      `/api/annotations/items/${encodeURIComponent(imageId)}/review`,
      role,
      { method: 'POST', body: JSON.stringify(payload) },
    );
  },

  runAiSuggest(role: WorkspaceRole, imageId: string) {
    return apiFetch<{ drafts: AnnotationDetail['ai_drafts']; model_used: string }>(
      `/api/annotations/items/${encodeURIComponent(imageId)}/ai-suggest`,
      role,
      { method: 'POST' },
    );
  },

  listAnnotationVideos(role: WorkspaceRole) {
    return apiFetch<{
      videos: Array<{
        video_key: string;
        filename: string;
        filepath: string;
        frame_count: number;
        reviewed_frames: number;
        verified_gt_frames: number;
        has_video_file: boolean;
      }>;
    }>('/api/annotations/videos', role);
  },

  getAnnotationVideoFrames(role: WorkspaceRole, videoKey: string) {
    return apiFetch<{
      video_key: string;
      frames: AnnotationQueueItem[];
      physical_potholes: Array<{
        gt_event_id: string;
        sightings: number;
        frames: Array<{ image_id: string; timestamp_ms: string }>;
      }>;
    }>(`/api/annotations/videos/${encodeURIComponent(videoKey)}/frames`, role);
  },

  saveRedaction(
    role: WorkspaceRole,
    targetId: string,
    targetType: 'annotation_image' | 'contribution',
    masks: RedactionMask[],
  ) {
    return apiFetch<{ redaction: PrivacyRedactionRecord }>(`/api/redaction/${encodeURIComponent(targetId)}`, role, {
      method: 'POST',
      body: JSON.stringify({ target_type: targetType, masks }),
    });
  },

  autoDetectPlates(role: WorkspaceRole, targetId: string, targetType: 'annotation_image' | 'contribution') {
    return apiFetch<{ suggestions: RedactionMask[]; note: string }>(
      `/api/redaction/${encodeURIComponent(targetId)}/auto-detect?target_type=${targetType}`,
      role,
      { method: 'POST' },
    );
  },

  listContributions(role: WorkspaceRole, status = 'all') {
    const qs = status !== 'all' ? `?status=${encodeURIComponent(status)}` : '';
    return apiFetch<{ contributions: ContributionRecord[]; isolation_notice: string }>(
      `/api/contributions${qs}`,
      role,
    );
  },

  uploadContribution(role: WorkspaceRole, fd: FormData) {
    return apiFetch<{ contribution: ContributionRecord }>('/api/contributions/upload', role, {
      method: 'POST',
      body: fd,
    });
  },

  annotateContribution(
    role: WorkspaceRole,
    contributionId: string,
    payload: { boxes: EditorBox[]; uncertain?: boolean; unsuitable?: boolean; notes?: string },
  ) {
    return apiFetch<{ contribution: ContributionRecord }>(
      `/api/contributions/${encodeURIComponent(contributionId)}/annotate`,
      role,
      { method: 'PUT', body: JSON.stringify(payload) },
    );
  },

  submitContribution(role: WorkspaceRole, contributionId: string) {
    return apiFetch<{ contribution: ContributionRecord }>(
      `/api/contributions/${encodeURIComponent(contributionId)}/submit`,
      role,
      { method: 'POST' },
    );
  },

  reviewContribution(
    role: WorkspaceRole,
    contributionId: string,
    payload: { status: 'approved' | 'returned' | 'rejected' | 'in_review'; reviewer_feedback?: string },
  ) {
    return apiFetch<{ contribution: ContributionRecord }>(
      `/api/contributions/${encodeURIComponent(contributionId)}/review`,
      role,
      { method: 'POST', body: JSON.stringify(payload) },
    );
  },

  deleteContribution(role: WorkspaceRole, contributionId: string) {
    return apiFetch<{ deleted: boolean; contribution_id: string }>(
      `/api/contributions/${encodeURIComponent(contributionId)}`,
      role,
      { method: 'DELETE' },
    );
  },

  getResearchDataset(role: WorkspaceRole) {
    return apiFetch<{
      dataset_summary: Record<string, unknown>;
      historical_v5: Record<string, unknown>;
      quality_report_md: string;
      frozen_versions: Array<Record<string, unknown>>;
    }>('/api/research/dataset', role);
  },

  getResearchModels(role: WorkspaceRole) {
    return apiFetch<{
      detector_models: Array<Record<string, unknown>>;
      verifier_models: string[];
      production_notice: string;
    }>('/api/research/models', role);
  },

  getResearchExperiments(role: WorkspaceRole) {
    return apiFetch<{
      comparison: {
        evaluated: Array<Record<string, unknown>>;
        defined_experiments: Record<string, Record<string, unknown>>;
      };
      snapshot: Record<string, unknown>;
    }>('/api/research/experiments', role);
  },

  evaluatePolicy(
    role: WorkspaceRole,
    payload: { video_id: string; iou_threshold?: number; temporal_tolerance_ms?: number; gt_csv_text?: string },
  ) {
    return apiFetch<{
      policy_a: Record<string, unknown>;
      policy_b: Record<string, unknown>;
      policy_c: Record<string, unknown> | null;
      verifier_coverage: { scored: number; total: number; available: boolean };
      sensitivity: Record<string, Record<string, unknown>>;
    }>('/api/research/evaluate-policy', role, {
      method: 'POST',
      body: JSON.stringify(payload),
    });
  },

  getHardNegatives(role: WorkspaceRole) {
    return apiFetch<{ candidates: Array<Record<string, unknown>> }>('/api/research/hard-negatives', role);
  },

  getSettings(role: WorkspaceRole) {
    return apiFetch<{ settings: WorkspaceSettings; defaults: WorkspaceSettings }>('/api/settings', role);
  },

  saveSettings(role: WorkspaceRole, settings: WorkspaceSettings) {
    return apiFetch<{ settings: WorkspaceSettings }>('/api/settings', role, {
      method: 'PUT',
      body: JSON.stringify(settings),
    });
  },

  getDiagnostics(role: WorkspaceRole) {
    return apiFetch<{
      python_version: string;
      compute_device: string;
      database_path: string;
      database_size_kb: number;
      security_posture: WorkspaceBootstrap['security_posture'];
    }>('/api/system/diagnostics', role);
  },

  getAuditLog(role: WorkspaceRole) {
    return apiFetch<{ logs: Array<Record<string, unknown>> }>('/api/system/audit-log', role);
  },

  validateDataset(role: WorkspaceRole) {
    return apiFetch<Record<string, unknown>>('/api/system/validate-dataset', role, { method: 'POST' });
  },
};
