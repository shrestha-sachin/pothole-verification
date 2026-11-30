import React, { useCallback, useEffect, useState } from 'react';
import {
  Check,
  Download,
  ExternalLink,
  FileText,
  Printer,
  SlidersHorizontal,
  X,
} from 'lucide-react';
import { api } from '../api/client';
import { EmptyState, ProvenanceTag, StatusBadge, formatMs } from '../components/ui';
import type { ReportRow, ReviewHistoryEntry, WorkspaceRole } from '../types/platform';

const REJECTION_REASONS = [
  { value: 'shadow', label: 'Shadow / Tree Shade' },
  { value: 'repaired_patch', label: 'Repaired Asphalt Patch' },
  { value: 'manhole', label: 'Manhole / Utility Cover' },
  { value: 'crack', label: 'Sealed or Minor Road Crack' },
  { value: 'water_reflection', label: 'Water Puddle / Glare' },
  { value: 'road_marking', label: 'Road Marking / Paint' },
  { value: 'other', label: 'Other Confusing Look-alike' },
];

export function ReportsPage({
  role,
  focusedEventId,
  onClearFocus,
  notify,
}: {
  role: WorkspaceRole;
  focusedEventId: string | null;
  onClearFocus: () => void;
  notify: (msg: string, isError?: boolean) => void;
}) {
  const [rows, setRows] = useState<ReportRow[]>([]);
  const [total, setTotal] = useState(0);
  const [roads, setRoads] = useState<string[]>([]);
  const [videos, setVideos] = useState<Array<{ video_id: string; filename: string }>>([]);
  const [filters, setFilters] = useState({
    status: 'all',
    maintenance: 'all',
    priority: 'all',
    road: 'all',
    video_id: 'all',
    search: '',
    sort: 'newest',
    page: 1,
  });
  const [selectedIds, setSelectedIds] = useState<string[]>([]);
  const [showLocationCol, setShowLocationCol] = useState(true);
  const [showModelCol, setShowModelCol] = useState(true);

  // Slide-over Evidence Drawer state
  const [drawerData, setDrawerData] = useState<{
    report: ReportRow;
    observations: Array<Record<string, unknown>>;
    review_history: ReviewHistoryEntry[];
    video: { video_id?: string; filename?: string; filepath?: string; duration_sec?: number };
    adjacent_frames: Array<{ filename: string; timestamp_ms: number; filepath: string }>;
  } | null>(null);
  const [evidenceView, setEvidenceView] = useState<'crop' | 'frame' | 'clip'>('frame');
  const [showOverlayBox, setShowOverlayBox] = useState(true);

  // Drawer editable forms
  const [reviewDecision, setReviewDecision] = useState('confirmed');
  const [rejectionReason, setRejectionReason] = useState('shadow');
  const [reviewNotes, setReviewNotes] = useState('');
  const [stageHardNeg, setStageHardNeg] = useState(true);

  const [lifecycleForm, setLifecycleForm] = useState({
    maintenance_status: 'not_scheduled',
    priority: 'unassigned',
    assigned_reviewer: '',
    assigned_crew: '',
    gps_latitude: '',
    gps_longitude: '',
    location_provenance: 'manual_entry',
    location_notes: '',
  });

  const loadReports = useCallback(async () => {
    try {
      const res = await api.listReports(role, { ...filters, page_size: 25 });
      setRows(res.items);
      setTotal(res.total);
      setRoads(res.roads);
      setVideos(res.videos);
    } catch (err) {
      notify(err instanceof Error ? err.message : 'Unable to load reports', true);
    }
  }, [filters, notify, role]);

  useEffect(() => {
    loadReports();
  }, [loadReports]);

  const openReport = useCallback(
    async (eventId: string) => {
      try {
        const res = await api.getReportDetail(role, eventId);
        setDrawerData(res);
        setReviewDecision(res.report.review_status === 'unreviewed' ? 'confirmed' : res.report.review_status);
        setRejectionReason(res.report.rejection_reason || 'shadow');
        setReviewNotes(res.report.reviewer_notes || '');
        setLifecycleForm({
          maintenance_status: res.report.maintenance_status || 'not_scheduled',
          priority: res.report.priority || 'unassigned',
          assigned_reviewer: res.report.assigned_reviewer || '',
          assigned_crew: res.report.assigned_crew || '',
          gps_latitude: res.report.gps_latitude !== null ? String(res.report.gps_latitude) : '',
          gps_longitude: res.report.gps_longitude !== null ? String(res.report.gps_longitude) : '',
          location_provenance: res.report.location_provenance || 'manual_entry',
          location_notes: res.report.location_notes || '',
        });
        setEvidenceView(res.report.has_frame ? 'frame' : res.report.has_crop ? 'crop' : 'clip');
      } catch (err) {
        notify(err instanceof Error ? err.message : 'Unable to load report details', true);
      }
    },
    [notify, role],
  );

  useEffect(() => {
    if (focusedEventId) {
      openReport(focusedEventId);
    }
  }, [focusedEventId, openReport]);

  const submitReview = async (decisionOverride?: string) => {
    if (!drawerData) return;
    const dec = decisionOverride || reviewDecision;
    try {
      const res = await api.reviewReport(role, drawerData.report.event_id, {
        decision: dec,
        rejection_reason: dec === 'rejected' ? rejectionReason : undefined,
        notes: reviewNotes,
        stage_hard_negative: dec === 'rejected' ? stageHardNeg : false,
      });
      setDrawerData(res);
      loadReports();
      notify(`Saved human verification decision (${dec}) for ${res.report.event_id}.`);
    } catch (err) {
      notify(err instanceof Error ? err.message : 'Unable to save review', true);
    }
  };

  const submitLifecycle = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!drawerData) return;
    try {
      const payload: Record<string, unknown> = {
        maintenance_status: lifecycleForm.maintenance_status,
        priority: lifecycleForm.priority,
        assigned_reviewer: lifecycleForm.assigned_reviewer,
        assigned_crew: lifecycleForm.assigned_crew,
        location_provenance: lifecycleForm.location_provenance,
        location_notes: lifecycleForm.location_notes,
      };
      if (lifecycleForm.gps_latitude.trim() && lifecycleForm.gps_longitude.trim()) {
        payload.gps_latitude = Number(lifecycleForm.gps_latitude);
        payload.gps_longitude = Number(lifecycleForm.gps_longitude);
      }
      const res = await api.updateReportLifecycle(role, drawerData.report.event_id, payload);
      setDrawerData((prev) => (prev ? { ...prev, review_history: res.review_history } : prev));
      await openReport(drawerData.report.event_id);
      loadReports();
      notify('Updated municipal maintenance lifecycle & location record.');
    } catch (err) {
      notify(err instanceof Error ? err.message : 'Failed to update lifecycle', true);
    }
  };

  const handleBulkAction = async (decision: 'confirmed' | 'rejected' | 'uncertain') => {
    if (!selectedIds.length) return;
    try {
      const res = await api.bulkReviewReports(role, {
        event_ids: selectedIds,
        decision,
        rejection_reason: decision === 'rejected' ? 'other' : undefined,
      });
      setSelectedIds([]);
      loadReports();
      notify(`Updated ${res.updated} report(s) to "${decision}".`);
    } catch (err) {
      notify(err instanceof Error ? err.message : 'Bulk action failed', true);
    }
  };

  const toggleAll = (checked: boolean) => {
    setSelectedIds(checked ? rows.map((r) => r.event_id) : []);
  };

  return (
    <div>
      <div className="rl-page-head">
        <div>
          <h1 className="rl-page-title">Inspection Reports & Maintenance Triage</h1>
          <p className="rl-page-subtitle">
            Review AI detection candidates, classify false positives cleanly, assign human priority, and track maintenance resolution.
          </p>
        </div>
        <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
          <a className="rl-btn rl-btn-sm" href={`/api/reports/export/csv?decisions=confirmed&role=${role}`} download>
            <Download size={14} /> Export CSV
          </a>
          <a className="rl-btn rl-btn-sm" href={`/api/reports/export/geojson?role=${role}`} download>
            <Download size={14} /> Export GeoJSON
          </a>
          <a className="rl-btn rl-btn-sm" href={`/api/reports/export/print?role=${role}`} target="_blank" rel="noreferrer">
            <Printer size={14} /> Printable Work Order
          </a>
        </div>
      </div>

      {/* Filters & Column Controls */}
      <div className="rl-card rl-card-tight" style={{ marginBottom: 14 }}>
        <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', alignItems: 'center' }}>
          <input
            type="search"
            className="rl-input"
            style={{ width: 220 }}
            placeholder="Search ID, road, notes..."
            value={filters.search}
            onChange={(e) => setFilters((f) => ({ ...f, search: e.target.value, page: 1 }))}
            aria-label="Search reports"
          />
          <select
            className="rl-select"
            style={{ width: 155 }}
            value={filters.status}
            onChange={(e) => setFilters((f) => ({ ...f, status: e.target.value, page: 1 }))}
            aria-label="Filter by verification status"
          >
            <option value="all">All Verification</option>
            <option value="unreviewed">Unreviewed</option>
            <option value="confirmed">Confirmed</option>
            <option value="rejected">Rejected (False)</option>
            <option value="uncertain">Uncertain</option>
          </select>
          <select
            className="rl-select"
            style={{ width: 170 }}
            value={filters.maintenance}
            onChange={(e) => setFilters((f) => ({ ...f, maintenance: e.target.value, page: 1 }))}
            aria-label="Filter by maintenance status"
          >
            <option value="all">All Maintenance</option>
            <option value="not_scheduled">Not Scheduled</option>
            <option value="inspection_scheduled">Inspection Scheduled</option>
            <option value="maintenance_scheduled">Maintenance Scheduled</option>
            <option value="in_progress">In Progress</option>
            <option value="resolved">Resolved</option>
            <option value="closed">Closed</option>
          </select>
          <select
            className="rl-select"
            style={{ width: 150 }}
            value={filters.priority}
            onChange={(e) => setFilters((f) => ({ ...f, priority: e.target.value, page: 1 }))}
            aria-label="Filter by human priority"
          >
            <option value="all">All Priority</option>
            <option value="unassigned">Unassigned</option>
            <option value="low">Low</option>
            <option value="medium">Medium</option>
            <option value="high">High</option>
            <option value="critical">Critical</option>
          </select>
          <select
            className="rl-select"
            style={{ width: 165 }}
            value={filters.road}
            onChange={(e) => setFilters((f) => ({ ...f, road: e.target.value, page: 1 }))}
            aria-label="Filter by road"
          >
            <option value="all">All Corridors</option>
            {roads.map((r) => (
              <option key={r} value={r}>
                {r}
              </option>
            ))}
          </select>
          <select
            className="rl-select"
            style={{ width: 165 }}
            value={filters.video_id}
            onChange={(e) => setFilters((f) => ({ ...f, video_id: e.target.value, page: 1 }))}
            aria-label="Filter by video"
          >
            <option value="all">All Videos</option>
            {videos.map((v) => (
              <option key={v.video_id} value={v.video_id}>
                {v.filename}
              </option>
            ))}
          </select>

          <span style={{ flex: 1 }} />
          <label style={{ fontSize: 12, display: 'inline-flex', alignItems: 'center', gap: 4 }}>
            <input type="checkbox" checked={showLocationCol} onChange={(e) => setShowLocationCol(e.target.checked)} /> GPS Col
          </label>
          <label style={{ fontSize: 12, display: 'inline-flex', alignItems: 'center', gap: 4 }}>
            <input type="checkbox" checked={showModelCol} onChange={(e) => setShowModelCol(e.target.checked)} /> Model Evidence Col
          </label>
        </div>

        {selectedIds.length > 0 && (
          <div style={{ marginTop: 10, paddingTop: 10, borderTop: '1px solid var(--rl-border)', display: 'flex', alignItems: 'center', gap: 8 }}>
            <strong style={{ fontSize: 12 }}>{selectedIds.length} selected</strong>
            <button type="button" className="rl-btn rl-btn-sm rl-btn-primary" onClick={() => handleBulkAction('confirmed')}>
              Confirm Selected
            </button>
            <button type="button" className="rl-btn rl-btn-sm rl-btn-danger-outline" onClick={() => handleBulkAction('rejected')}>
              Mark False Positive
            </button>
            <button type="button" className="rl-btn rl-btn-sm" onClick={() => handleBulkAction('uncertain')}>
              Mark Uncertain
            </button>
          </div>
        )}
      </div>

      {/* Main Operational Table */}
      {rows.length === 0 ? (
        <EmptyState
          icon={<FileText size={20} />}
          title="No candidate reports match these filters"
          description="Run a video inspection or clear filters above to view road defect candidates."
        />
      ) : (
        <div className="rl-table-wrap">
          <table className="rl-table">
            <thead>
              <tr>
                <th style={{ width: 32 }}>
                  <input
                    type="checkbox"
                    aria-label="Select all visible reports"
                    checked={rows.length > 0 && selectedIds.length === rows.length}
                    onChange={(e) => toggleAll(e.target.checked)}
                  />
                </th>
                <th>Report ID</th>
                <th>Corridor / Video</th>
                <th>Timestamp</th>
                {showModelCol && <th>AI Evidence</th>}
                <th>Human Review</th>
                <th>Maintenance</th>
                <th>Human Priority</th>
                {showLocationCol && <th>Location / Provenance</th>}
                <th>Action</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => (
                <tr key={r.event_id} className={drawerData?.report.event_id === r.event_id ? 'selected' : ''}>
                  <td>
                    <input
                      type="checkbox"
                      aria-label={`Select ${r.event_id}`}
                      checked={selectedIds.includes(r.event_id)}
                      onChange={(e) =>
                        setSelectedIds((prev) =>
                          e.target.checked ? [...prev, r.event_id] : prev.filter((id) => id !== r.event_id),
                        )
                      }
                    />
                  </td>
                  <td>
                    <div className="mono" style={{ fontWeight: 600 }}>
                      {r.event_id}
                    </div>
                  </td>
                  <td>
                    <div style={{ fontWeight: 500 }}>{r.road_name}</div>
                    <div style={{ fontSize: 11, color: 'var(--rl-text-secondary)' }}>{r.video_name}</div>
                  </td>
                  <td className="tabular-nums">{formatMs(r.rep_timestamp_ms)}</td>
                  {showModelCol && (
                    <td className="tabular-nums">
                      <div>
                        Match {r.detector_conf_max !== null ? `${Math.round(r.detector_conf_max * 100)}%` : '—'}
                      </div>
                      <div style={{ fontSize: 11, color: 'var(--rl-text-secondary)' }}>
                        {r.observation_count} frame hits · Multi-frame: {r.policy_b_retained ? 'Yes' : 'No'}
                      </div>
                    </td>
                  )}
                  <td>
                    <StatusBadge status={r.review_status} />
                    {r.rejection_reason && (
                      <div style={{ fontSize: 11, color: 'var(--rl-text-secondary)', marginTop: 2 }}>
                        {r.rejection_reason.replaceAll('_', ' ')}
                      </div>
                    )}
                  </td>
                  <td>
                    <StatusBadge status={r.maintenance_status} />
                  </td>
                  <td>
                    <StatusBadge status={r.priority} />
                  </td>
                  {showLocationCol && (
                    <td>
                      <ProvenanceTag provenance={r.location_provenance} />
                      {r.gps_latitude !== null && r.gps_longitude !== null && (
                        <div className="mono" style={{ fontSize: 11, color: 'var(--rl-text-secondary)', marginTop: 2 }}>
                          {r.gps_latitude.toFixed(4)}, {r.gps_longitude.toFixed(4)}
                        </div>
                      )}
                    </td>
                  )}
                  <td>
                    <button type="button" className="rl-btn rl-btn-sm rl-btn-primary" onClick={() => openReport(r.event_id)}>
                      Inspect <ExternalLink size={12} />
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {/* Pagination */}
      {total > 25 && (
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginTop: 12, fontSize: 12 }}>
          <span>Showing page {filters.page} ({total} total reports)</span>
          <div style={{ display: 'flex', gap: 6 }}>
            <button
              type="button"
              className="rl-btn rl-btn-sm"
              disabled={filters.page <= 1}
              onClick={() => setFilters((f) => ({ ...f, page: Math.max(1, f.page - 1) }))}
            >
              Previous
            </button>
            <button
              type="button"
              className="rl-btn rl-btn-sm"
              disabled={filters.page * 25 >= total}
              onClick={() => setFilters((f) => ({ ...f, page: f.page + 1 }))}
            >
              Next
            </button>
          </div>
        </div>
      )}

      {/* Slide-over Evidence & Lifecycle Drawer */}
      {drawerData && (
        <div className="rl-drawer-backdrop" role="dialog" aria-modal="true" aria-label={`Inspect report ${drawerData.report.event_id}`}>
          <div className="rl-drawer">
            <div className="rl-drawer-head">
              <div>
                <div className="mono" style={{ fontSize: 13, fontWeight: 700 }}>
                  {drawerData.report.event_id}
                </div>
                <div style={{ fontSize: 12, color: 'var(--rl-text-secondary)' }}>
                  {drawerData.report.road_name} · {formatMs(drawerData.report.rep_timestamp_ms)}
                </div>
              </div>
              <button
                type="button"
                className="rl-icon-btn"
                onClick={() => {
                  setDrawerData(null);
                  onClearFocus();
                }}
                aria-label="Close report drawer"
              >
                <X size={16} />
              </button>
            </div>

            <div className="rl-drawer-body">
              {/* Visual Evidence */}
              <div style={{ display: 'flex', gap: 6, marginBottom: 10, flexWrap: 'wrap', alignItems: 'center' }}>
                {drawerData.report.has_frame && (
                  <button type="button" className="rl-btn rl-btn-sm" aria-pressed={evidenceView === 'frame'} onClick={() => setEvidenceView('frame')}>
                    Full Frame Context
                  </button>
                )}
                {drawerData.report.has_crop && (
                  <button type="button" className="rl-btn rl-btn-sm" aria-pressed={evidenceView === 'crop'} onClick={() => setEvidenceView('crop')}>
                    Defect Crop
                  </button>
                )}
                {drawerData.report.has_clip && (
                  <button type="button" className="rl-btn rl-btn-sm" aria-pressed={evidenceView === 'clip'} onClick={() => setEvidenceView('clip')}>
                    Video Clip
                  </button>
                )}
                <label style={{ marginLeft: 'auto', fontSize: 12, display: 'inline-flex', alignItems: 'center', gap: 4 }}>
                  <input type="checkbox" checked={showOverlayBox} onChange={(e) => setShowOverlayBox(e.target.checked)} />
                  Overlay Highlight
                </label>
              </div>

              <div style={{ position: 'relative', background: '#0B1220', borderRadius: 6, overflow: 'hidden', marginBottom: 14, minHeight: 180 }}>
                {evidenceView === 'clip' && drawerData.report.has_clip ? (
                  <video controls style={{ width: '100%', maxHeight: 300 }} src={`/api/media/event/${encodeURIComponent(drawerData.report.event_id)}/clip?role=${role}`} />
                ) : (
                  <img
                    src={`/api/media/event/${encodeURIComponent(drawerData.report.event_id)}/${evidenceView === 'crop' ? 'crop' : 'frame'}?role=${role}`}
                    alt={`Visual evidence for ${drawerData.report.event_id}`}
                    style={{ width: '100%', maxHeight: 300, objectFit: 'contain', display: 'block' }}
                  />
                )}
                {showOverlayBox && evidenceView === 'frame' && drawerData.report.rep_box.x1 !== null && (
                  <div style={{ padding: '4px 10px', background: '#162238', color: '#E2E8F0', fontSize: 11 }} className="mono">
                    Representative Box: [{Math.round(drawerData.report.rep_box.x1 || 0)}, {Math.round(drawerData.report.rep_box.y1 || 0)}, {Math.round(drawerData.report.rep_box.x2 || 0)}, {Math.round(drawerData.report.rep_box.y2 || 0)}]
                  </div>
                )}
              </div>

              {/* AI Evidence Summary (strictly separated from physical severity claims) */}
              <div className="rl-card rl-card-tight" style={{ marginBottom: 14, background: 'var(--rl-surface-muted)' }}>
                <div style={{ fontWeight: 600, fontSize: 12, marginBottom: 6 }}>AI Detection Evidence (Model Output Only)</div>
                <div style={{ display: 'flex', gap: 16, flexWrap: 'wrap', fontSize: 12 }} className="tabular-nums">
                  <span>Max Confidence: <strong>{drawerData.report.detector_conf_max !== null ? `${Math.round(drawerData.report.detector_conf_max * 100)}%` : '—'}</strong></span>
                  <span>Tracked Observations: <strong>{drawerData.report.observation_count}</strong></span>
                  <span>Verifier Score: <strong>{drawerData.report.policy_c_score !== null ? drawerData.report.policy_c_score.toFixed(2) : 'Not scored'}</strong></span>
                </div>
                <div style={{ fontSize: 11, color: 'var(--rl-text-secondary)', marginTop: 4 }}>
                  Note: 2D detection confidence measures visual pattern match only—not physical depth, diameter, or road repair priority.
                </div>
              </div>

              {/* Human Verification Decision */}
              <div className="rl-card rl-card-tight" style={{ marginBottom: 14 }}>
                <div style={{ fontWeight: 600, fontSize: 13, marginBottom: 8 }}>Human Verification Decision</div>
                <div className="rl-grid-2">
                  <div className="rl-field">
                    <label htmlFor="drw-dec">Decision</label>
                    <select id="drw-dec" className="rl-select" value={reviewDecision} onChange={(e) => setReviewDecision(e.target.value)}>
                      <option value="confirmed">Confirmed Real Pothole</option>
                      <option value="rejected">Rejected False Positive</option>
                      <option value="uncertain">Uncertain / Escalate</option>
                      <option value="flag_grouping">Flag Tracking / Grouping Split</option>
                    </select>
                  </div>
                  {reviewDecision === 'rejected' && (
                    <div className="rl-field">
                      <label htmlFor="drw-fp">Look-alike Cause</label>
                      <select id="drw-fp" className="rl-select" value={rejectionReason} onChange={(e) => setRejectionReason(e.target.value)}>
                        {REJECTION_REASONS.map((r) => (
                          <option key={r.value} value={r.value}>
                            {r.label}
                          </option>
                        ))}
                      </select>
                    </div>
                  )}
                </div>

                {reviewDecision === 'rejected' && (
                  <label style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: 12, marginBottom: 8 }}>
                    <input type="checkbox" checked={stageHardNeg} onChange={(e) => setStageHardNeg(e.target.checked)} />
                    Stage rejected false positive into separate Research Hard-Negative Queue (never modifies held-out splits)
                  </label>
                )}

                <div className="rl-field">
                  <label htmlFor="drw-notes">Inspector Verification Notes</label>
                  <textarea id="drw-notes" className="rl-textarea" value={reviewNotes} onChange={(e) => setReviewNotes(e.target.value)} />
                </div>

                <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
                  <button type="button" className="rl-btn rl-btn-primary" onClick={() => submitReview()}>
                    <Check size={14} /> Save Review Decision
                  </button>
                  <button type="button" className="rl-btn rl-btn-sm" onClick={() => submitReview('confirmed')}>
                    Quick Confirm
                  </button>
                  <button type="button" className="rl-btn rl-btn-sm rl-btn-danger-outline" onClick={() => submitReview('rejected')}>
                    Quick Reject
                  </button>
                </div>
              </div>

              {/* Municipal Maintenance Lifecycle & Location Pin */}
              <form className="rl-card rl-card-tight" style={{ marginBottom: 14 }} onSubmit={submitLifecycle}>
                <div style={{ fontWeight: 600, fontSize: 13, marginBottom: 8 }}>
                  <SlidersHorizontal size={14} style={{ verticalAlign: 'middle', marginRight: 6 }} />
                  Municipal Maintenance Status & Location Assignment
                </div>
                <div className="rl-grid-2">
                  <div className="rl-field">
                    <label htmlFor="lc-maint">Maintenance Status</label>
                    <select
                      id="lc-maint"
                      className="rl-select"
                      value={lifecycleForm.maintenance_status}
                      onChange={(e) => setLifecycleForm((f) => ({ ...f, maintenance_status: e.target.value }))}
                    >
                      <option value="not_scheduled">Not Scheduled</option>
                      <option value="inspection_scheduled">Field Inspection Scheduled</option>
                      <option value="maintenance_scheduled">Maintenance Crew Scheduled</option>
                      <option value="in_progress">Repair In Progress</option>
                      <option value="resolved">Resolved / Patched</option>
                      <option value="closed">Closed</option>
                    </select>
                  </div>
                  <div className="rl-field">
                    <label htmlFor="lc-prio">Human-Assigned Priority</label>
                    <select
                      id="lc-prio"
                      className="rl-select"
                      value={lifecycleForm.priority}
                      onChange={(e) => setLifecycleForm((f) => ({ ...f, priority: e.target.value }))}
                    >
                      <option value="unassigned">Unassigned</option>
                      <option value="low">Low</option>
                      <option value="medium">Medium</option>
                      <option value="high">High</option>
                      <option value="critical">Critical Safety Hazard</option>
                    </select>
                  </div>
                  <div className="rl-field">
                    <label htmlFor="lc-crew">Assigned Crew / Team</label>
                    <input
                      id="lc-crew"
                      className="rl-input"
                      placeholder="e.g. East District Asphalt Crew B"
                      value={lifecycleForm.assigned_crew}
                      onChange={(e) => setLifecycleForm((f) => ({ ...f, assigned_crew: e.target.value }))}
                    />
                  </div>
                  <div className="rl-field">
                    <label htmlFor="lc-prov">Location Provenance</label>
                    <select
                      id="lc-prov"
                      className="rl-select"
                      value={lifecycleForm.location_provenance}
                      onChange={(e) => setLifecycleForm((f) => ({ ...f, location_provenance: e.target.value }))}
                    >
                      <option value="unknown">Location Unspecified</option>
                      <option value="manual_entry">Manual Map Pin Entry</option>
                      <option value="vehicle_approximate">Vehicle-Approximate Dashcam GPS</option>
                      <option value="extracted_gps">Extracted GPS Telemetry</option>
                      <option value="estimated_defect">Estimated Defect Position</option>
                    </select>
                  </div>
                  <div className="rl-field">
                    <label htmlFor="lc-lat">GPS Latitude</label>
                    <input
                      id="lc-lat"
                      type="number"
                      step="any"
                      className="rl-input"
                      placeholder="44.5133"
                      value={lifecycleForm.gps_latitude}
                      onChange={(e) => setLifecycleForm((f) => ({ ...f, gps_latitude: e.target.value }))}
                    />
                  </div>
                  <div className="rl-field">
                    <label htmlFor="lc-lon">GPS Longitude</label>
                    <input
                      id="lc-lon"
                      type="number"
                      step="any"
                      className="rl-input"
                      placeholder="-88.0133"
                      value={lifecycleForm.gps_longitude}
                      onChange={(e) => setLifecycleForm((f) => ({ ...f, gps_longitude: e.target.value }))}
                    />
                  </div>
                </div>
                <button type="submit" className="rl-btn rl-btn-navy">
                  Save Maintenance & Location
                </button>
              </form>

              {/* Review Audit Trail */}
              <div className="rl-card rl-card-tight">
                <div style={{ fontWeight: 600, fontSize: 13, marginBottom: 8 }}>Verification History</div>
                {drawerData.review_history.length ? (
                  <div style={{ display: 'flex', flexDirection: 'column', gap: 6, fontSize: 12 }}>
                    {drawerData.review_history.map((h) => (
                      <div key={h.history_id} style={{ paddingBottom: 6, borderBottom: '1px solid var(--rl-border)' }}>
                        <strong>{h.action_type.replaceAll('_', ' ')}</strong> · {h.new_value}
                        <div style={{ color: 'var(--rl-text-secondary)', fontSize: 11 }}>
                          {h.actor_name} ({h.actor_role}) · {h.created_at.slice(0, 19).replace('T', ' ')}
                        </div>
                      </div>
                    ))}
                  </div>
                ) : (
                  <div style={{ fontSize: 12, color: 'var(--rl-text-secondary)' }}>No history events logged yet.</div>
                )}
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
