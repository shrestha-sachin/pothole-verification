import { useCallback, useEffect, useState } from 'react';
import { ArrowRight, CheckCircle2, Clock, FileText, MapPin, PlusCircle, ShieldAlert } from 'lucide-react';
import { api } from '../api/client';
import type { NavPageId } from '../components/AppShell';
import { EmptyState, ProvenanceTag, StatusBadge } from '../components/ui';
import type { InspectionJob, InspectionRecord, PlatformOverviewMetrics, WorkspaceRole } from '../types/platform';

export function OverviewPage({
  role,
  onNavigate,
  onSelectReport,
  notify,
}: {
  role: WorkspaceRole;
  onNavigate: (page: NavPageId) => void;
  onSelectReport: (eventId: string) => void;
  notify: (msg: string, isError?: boolean) => void;
}) {
  const [area, setArea] = useState('all');
  const [dateFrom, setDateFrom] = useState('');
  const [dateTo, setDateTo] = useState('');
  const [loading, setLoading] = useState(true);
  const [data, setData] = useState<{
    overview: PlatformOverviewMetrics;
    areas: string[];
    recent_inspections: InspectionRecord[];
    recent_jobs: InspectionJob[];
    pending_queue: Array<Record<string, unknown>>;
    recent_evidence: Array<Record<string, unknown>>;
    map_markers: Array<{ event_id: string; lat: number; lon: number; provenance: string; decision: string; road_name: string }>;
  } | null>(null);

  const load = useCallback(async () => {
    setLoading(true);
    try {
      const res = await api.getOverview(role, { area, date_from: dateFrom, date_to: dateTo });
      setData(res);
    } catch (err) {
      notify(err instanceof Error ? err.message : 'Unable to load operations overview', true);
    } finally {
      setLoading(false);
    }
  }, [area, dateFrom, dateTo, notify, role]);

  useEffect(() => {
    load();
  }, [load]);

  if (loading && !data) {
    return <div className="rl-card">Loading municipal operations overview...</div>;
  }

  const ov = data?.overview;
  const hasEvents = Boolean(ov && ov.total_events > 0);
  const fpEntries = Object.entries(ov?.rejection_reasons || {});
  const maxFp = Math.max(1, ...fpEntries.map(([, c]) => c));

  const reviewBars = [
    { label: 'Pending Review', value: ov?.pending_review || 0, color: '#D97706' },
    { label: 'Confirmed', value: ov?.confirmed || 0, color: '#15803D' },
    { label: 'Rejected (False)', value: ov?.rejected || 0, color: '#B91C1C' },
    { label: 'Uncertain', value: ov?.uncertain || 0, color: '#475569' },
  ];
  const maxRev = Math.max(1, ...reviewBars.map((b) => b.value));

  return (
    <div>
      <div className="rl-page-head">
        <div>
          <h1 className="rl-page-title">Municipal Road Operations Overview</h1>
          <p className="rl-page-subtitle">
            Operational verification status from database-backed video inspections. Zero simulated telemetry.
          </p>
        </div>

        <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', alignItems: 'center' }}>
          <select
            className="rl-select"
            style={{ width: 170 }}
            value={area}
            onChange={(e) => setArea(e.target.value)}
            aria-label="Filter by road or corridor"
          >
            <option value="all">All Corridors</option>
            {(data?.areas || []).map((a) => (
              <option key={a} value={a}>
                {a}
              </option>
            ))}
          </select>
          <input
            type="date"
            className="rl-input"
            style={{ width: 140 }}
            value={dateFrom}
            onChange={(e) => setDateFrom(e.target.value)}
            aria-label="Filter from date"
          />
          <input
            type="date"
            className="rl-input"
            style={{ width: 140 }}
            value={dateTo}
            onChange={(e) => setDateTo(e.target.value)}
            aria-label="Filter to date"
          />
          <button type="button" className="rl-btn rl-btn-primary" onClick={() => onNavigate('inspections')}>
            <PlusCircle size={15} /> New Inspection
          </button>
        </div>
      </div>

      {/* KPI Strip */}
      <div className="rl-grid-kpi">
        <div className="rl-kpi-card">
          <div className="rl-kpi-label">Inspections Completed</div>
          <div className="rl-kpi-value">{ov?.inspections_completed || 0}</div>
          <div className="rl-kpi-meta">{ov?.inspections_registered || 0} registered corridor runs</div>
        </div>
        <div className="rl-kpi-card">
          <div className="rl-kpi-label">Pending Human Verification</div>
          <div className="rl-kpi-value" style={{ color: 'var(--rl-warning)' }}>
            {ov?.pending_review || 0}
          </div>
          <div className="rl-kpi-meta">{ov?.total_events || 0} candidate events total</div>
        </div>
        <div className="rl-kpi-card">
          <div className="rl-kpi-label">Confirmed Open Maintenance</div>
          <div className="rl-kpi-value" style={{ color: 'var(--rl-success)' }}>
            {ov?.open_maintenance_reports || 0}
          </div>
          <div className="rl-kpi-meta">{ov?.resolved_maintenance_reports || 0} resolved / closed</div>
        </div>
        <div className="rl-kpi-card">
          <div className="rl-kpi-label">Rejected False Positives</div>
          <div className="rl-kpi-value" style={{ color: 'var(--rl-critical)' }}>
            {ov?.rejected || 0}
          </div>
          <div className="rl-kpi-meta">Staged cleanly for review — never auto-trained</div>
        </div>
        <div className="rl-kpi-card">
          <div className="rl-kpi-label">Geolocated Reports</div>
          <div className="rl-kpi-value">{ov?.geolocated_reports || 0}</div>
          <div className="rl-kpi-meta">{ov?.contributions_pending_review || 0} contributor submissions waiting</div>
        </div>
      </div>

      {!hasEvents ? (
        <EmptyState
          icon={<FileText size={20} />}
          title="No verified road inspection events recorded yet"
          description="This database currently holds zero operational detection events. Start a municipal field inspection with existing Green Bay footage or inspect training images in the Annotation Studio."
          action={
            <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', justifyContent: 'center' }}>
              <button type="button" className="rl-btn rl-btn-primary" onClick={() => onNavigate('inspections')}>
                Start Field Inspection
              </button>
              <button type="button" className="rl-btn" onClick={() => onNavigate('annotate')}>
                Open Annotation Studio
              </button>
            </div>
          }
        />
      ) : (
        <>
          {/* Charts Row */}
          <div className="rl-grid-2" style={{ marginBottom: 16 }}>
            <div className="rl-card">
              <div className="rl-card-head">
                <h2 className="rl-section-title" style={{ margin: 0 }}>
                  Human Review Breakdown
                </h2>
                <button type="button" className="rl-btn rl-btn-sm" onClick={() => onNavigate('reports')}>
                  Open Reports Registry <ArrowRight size={13} />
                </button>
              </div>
              <svg width="100%" height={reviewBars.length * 38} role="img" aria-label="Review breakdown chart">
                {reviewBars.map((bar, idx) => {
                  const y = idx * 36 + 6;
                  const pct = (bar.value / maxRev) * 62;
                  return (
                    <g key={bar.label}>
                      <text x={0} y={y + 15} fontSize={12} fill="#334155">
                        {bar.label}
                      </text>
                      <rect x="34%" y={y + 3} width="54%" height={16} rx={3} fill="#F1F5F9" />
                      <rect x="34%" y={y + 3} width={`${pct * 0.87}%`} height={16} rx={3} fill={bar.color} />
                      <text x="91%" y={y + 15} fontSize={12} fontWeight={600} fill="#172033">
                        {bar.value}
                      </text>
                    </g>
                  );
                })}
              </svg>
            </div>

            <div className="rl-card">
              <div className="rl-card-head">
                <h2 className="rl-section-title" style={{ margin: 0 }}>
                  Rejected False-Positive Causes
                </h2>
                <span style={{ fontSize: 12, color: 'var(--rl-text-secondary)' }}>Inspector classifications</span>
              </div>
              {fpEntries.length ? (
                <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
                  {fpEntries.map(([cause, count]) => (
                    <div key={cause}>
                      <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 12, marginBottom: 4 }}>
                        <span style={{ textTransform: 'capitalize' }}>{cause.replaceAll('_', ' ')}</span>
                        <strong className="tabular-nums">{count}</strong>
                      </div>
                      <div className="rl-progress-bar">
                        <div
                          className="rl-progress-fill"
                          style={{ width: `${(count / maxFp) * 100}%`, background: 'var(--rl-critical)' }}
                        />
                      </div>
                    </div>
                  ))}
                </div>
              ) : (
                <div style={{ fontSize: 13, color: 'var(--rl-text-secondary)', padding: '24px 0' }}>
                  No rejected false-positive categorizations logged yet.
                </div>
              )}
            </div>
          </div>

          {/* Pending Queue + Geolocated Map Summary */}
          <div className="rl-grid-2" style={{ marginBottom: 16 }}>
            <div className="rl-card">
              <div className="rl-card-head">
                <h2 className="rl-section-title" style={{ margin: 0 }}>
                  Pending Verification Queue ({data?.pending_queue.length || 0})
                </h2>
                <button type="button" className="rl-btn rl-btn-sm" onClick={() => onNavigate('reports')}>
                  Review All
                </button>
              </div>
              {data?.pending_queue.length ? (
                <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
                  {data.pending_queue.map((item) => {
                    const eid = String(item.event_id);
                    return (
                      <div
                        key={eid}
                        style={{
                          display: 'flex',
                          alignItems: 'center',
                          justifyContent: 'space-between',
                          padding: '8px 10px',
                          border: '1px solid var(--rl-border)',
                          borderRadius: 6,
                          gap: 10,
                        }}
                      >
                        <div style={{ minWidth: 0 }}>
                          <div className="mono" style={{ fontSize: 12, fontWeight: 600 }}>
                            {eid}
                          </div>
                          <div style={{ fontSize: 12, color: 'var(--rl-text-secondary)' }}>
                            {String(item.road_name)} · Conf{' '}
                            <span className="tabular-nums">
                              {item.detector_conf_max !== null && item.detector_conf_max !== undefined
                                ? `${Math.round(Number(item.detector_conf_max) * 100)}%`
                                : '—'}
                            </span>
                          </div>
                        </div>
                        <button
                          type="button"
                          className="rl-btn rl-btn-sm rl-btn-primary"
                          onClick={() => onSelectReport(eid)}
                        >
                          Inspect
                        </button>
                      </div>
                    );
                  })}
                </div>
              ) : (
                <div style={{ display: 'flex', alignItems: 'center', gap: 8, color: 'var(--rl-success)', fontSize: 13 }}>
                  <CheckCircle2 size={16} /> All current detection candidates have been reviewed.
                </div>
              )}
            </div>

            <div className="rl-card">
              <div className="rl-card-head">
                <h2 className="rl-section-title" style={{ margin: 0 }}>
                  Geolocated Findings ({data?.map_markers.length || 0})
                </h2>
                <button type="button" className="rl-btn rl-btn-sm" onClick={() => onNavigate('map')}>
                  <MapPin size={13} /> Open Full Map
                </button>
              </div>
              {data?.map_markers.length ? (
                <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
                  {data.map_markers.slice(0, 6).map((m) => (
                    <div
                      key={m.event_id}
                      style={{
                        display: 'flex',
                        alignItems: 'center',
                        justifyContent: 'space-between',
                        padding: '6px 10px',
                        border: '1px solid var(--rl-border)',
                        borderRadius: 6,
                        gap: 8,
                      }}
                    >
                      <div>
                        <div style={{ fontSize: 13, fontWeight: 500 }}>{m.road_name}</div>
                        <div className="mono" style={{ fontSize: 11, color: 'var(--rl-text-secondary)' }}>
                          {m.lat.toFixed(5)}, {m.lon.toFixed(5)}
                        </div>
                      </div>
                      <div style={{ display: 'flex', gap: 6, alignItems: 'center' }}>
                        <ProvenanceTag provenance={m.provenance} />
                        <StatusBadge status={m.decision} />
                      </div>
                    </div>
                  ))}
                </div>
              ) : (
                <div style={{ fontSize: 13, color: 'var(--rl-text-secondary)' }}>
                  No coordinates assigned yet. Reports without verified GPS are kept unlocated until an inspector sets a pin or dashcam telemetry is attached.
                </div>
              )}
            </div>
          </div>
        </>
      )}

      {/* Recent Evidence & Jobs */}
      <div className="rl-grid-2">
        <div className="rl-card">
          <div className="rl-card-head">
            <h2 className="rl-section-title" style={{ margin: 0 }}>
              Recent Evidence Crops
            </h2>
            <span style={{ fontSize: 12, color: 'var(--rl-text-secondary)' }}>
              {ov?.last_activity_at ? `Last sync ${ov.last_activity_at.slice(0, 16).replace('T', ' ')}` : 'No sync recorded'}
            </span>
          </div>
          {data?.recent_evidence.length ? (
            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(120px, 1fr))', gap: 10 }}>
              {data.recent_evidence.map((ev) => {
                const eid = String(ev.event_id);
                return (
                  <button
                    key={eid}
                    type="button"
                    onClick={() => onSelectReport(eid)}
                    style={{
                      padding: 0,
                      border: '1px solid var(--rl-border)',
                      borderRadius: 6,
                      background: 'var(--rl-surface)',
                      cursor: 'pointer',
                      overflow: 'hidden',
                      textAlign: 'left',
                    }}
                  >
                    <img
                      src={`/api/media/event/${encodeURIComponent(eid)}/${ev.has_crop ? 'crop' : 'frame'}?role=${role}`}
                      alt={`Evidence for ${eid}`}
                      style={{ width: '100%', height: 84, objectFit: 'cover', display: 'block', background: '#0F172A' }}
                    />
                    <div style={{ padding: '6px 8px' }}>
                      <div className="mono" style={{ fontSize: 11, overflow: 'hidden', textOverflow: 'ellipsis' }}>
                        {eid}
                      </div>
                      <StatusBadge status={String(ev.decision)} />
                    </div>
                  </button>
                );
              })}
            </div>
          ) : (
            <div style={{ fontSize: 13, color: 'var(--rl-text-secondary)' }}>
              Evidence thumbnails will appear here as inspection runs complete.
            </div>
          )}
        </div>

        <div className="rl-card">
          <div className="rl-card-head">
            <h2 className="rl-section-title" style={{ margin: 0 }}>
              Recent Background Jobs
            </h2>
            <Clock size={15} color="#64748B" />
          </div>
          {data?.recent_jobs.length ? (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
              {data.recent_jobs.slice(0, 5).map((j) => (
                <div
                  key={j.job_id}
                  style={{
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'space-between',
                    padding: '8px 10px',
                    border: '1px solid var(--rl-border)',
                    borderRadius: 6,
                  }}
                >
                  <div>
                    <div style={{ fontSize: 13, fontWeight: 500 }}>{j.video_id}</div>
                    <div style={{ fontSize: 12, color: 'var(--rl-text-secondary)' }}>
                      Mode: {j.mode.replaceAll('_', ' ')} · Stage: {j.stage}
                    </div>
                  </div>
                  <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                    <span className="tabular-nums" style={{ fontSize: 12 }}>
                      {j.candidate_count} candidates
                    </span>
                    <StatusBadge status={j.status} />
                  </div>
                </div>
              ))}
            </div>
          ) : (
            <div style={{ fontSize: 13, color: 'var(--rl-text-secondary)' }}>
              No background processing jobs launched in this database yet.
            </div>
          )}
        </div>
      </div>

      <div style={{ marginTop: 14, fontSize: 12, color: 'var(--rl-text-secondary)', display: 'flex', alignItems: 'center', gap: 6 }}>
        <ShieldAlert size={14} /> Note: Confidence scores indicate model likelihood only and never substitute for civil engineering pavement severity inspections.
      </div>
    </div>
  );
}
