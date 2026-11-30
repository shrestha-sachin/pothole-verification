import React, { useCallback, useEffect, useState } from 'react';
import { CheckCircle2, Play, Square, Upload, Video } from 'lucide-react';
import { api } from '../api/client';
import type { NavPageId } from '../components/AppShell';
import { Callout, StatusBadge, safeJsonParse } from '../components/ui';
import type { InspectionJob, InspectionRecord, LocalVideoSummary, ModelStatusInfo, WorkspaceRole } from '../types/platform';

export function InspectionsPage({
  role,
  localVideos,
  modelStatus,
  onNavigate,
  notify,
}: {
  role: WorkspaceRole;
  localVideos: LocalVideoSummary[];
  modelStatus?: ModelStatusInfo;
  onNavigate: (page: NavPageId) => void;
  notify: (msg: string, isError?: boolean) => void;
}) {
  const [inspections, setInspections] = useState<InspectionRecord[]>([]);
  const [jobs, setJobs] = useState<InspectionJob[]>([]);
  const [activeJobId, setActiveJobId] = useState<string | null>(null);
  const [activeJob, setActiveJob] = useState<InspectionJob | null>(null);

  // Form state for 5-step guided flow
  const [step, setStep] = useState<1 | 2 | 3 | 4>(1);
  const [title, setTitle] = useState('');
  const [roadName, setRoadName] = useState('');
  const [inspectionDate, setInspectionDate] = useState(() => new Date().toISOString().slice(0, 10));
  const [footageSource, setFootageSource] = useState('dashcam');
  const [cameraType, setCameraType] = useState('Vehicle Dashcam 1080p');
  const [selectedFilepath, setSelectedFilepath] = useState(localVideos[0]?.filepath || '');
  const [gpsLat, setGpsLat] = useState('');
  const [gpsLon, setGpsLon] = useState('');
  const [locationProvenance, setLocationProvenance] = useState('manual_entry');
  const [notes, setNotes] = useState('');
  const [uploading, setUploading] = useState(false);

  const [createdInspection, setCreatedInspection] = useState<InspectionRecord | null>(null);
  const [mode, setMode] = useState<'review_events' | 'marked_video'>('review_events');
  const [preset, setPreset] = useState('standard');
  const [confOverride, setConfOverride] = useState('0.25');

  const refresh = useCallback(async () => {
    try {
      const res = await api.listInspections(role);
      setInspections(res.inspections);
      setJobs(res.jobs);
    } catch (err) {
      notify(err instanceof Error ? err.message : 'Unable to fetch inspections', true);
    }
  }, [notify, role]);

  useEffect(() => {
    refresh();
  }, [refresh]);

  useEffect(() => {
    if (!selectedFilepath && localVideos.length > 0) {
      setSelectedFilepath(localVideos[0].filepath);
    }
  }, [localVideos, selectedFilepath]);

  // Poll active background job non-blockingly
  useEffect(() => {
    if (!activeJobId) return;
    let stop = false;
    const poll = async () => {
      try {
        const res = await api.getJob(role, activeJobId);
        if (stop) return;
        setActiveJob(res.job);
        if (['completed', 'failed', 'cancelled'].includes(res.job.status)) {
          refresh();
          return;
        }
        window.setTimeout(poll, 1000);
      } catch {
        // retry on transient hiccup
      }
    };
    poll();
    return () => {
      stop = true;
    };
  }, [activeJobId, refresh, role]);

  const handleUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setUploading(true);
    try {
      const res = await api.uploadInspectionMedia(role, file);
      setSelectedFilepath(res.filepath);
      notify(`Uploaded ${res.filename} for inspection setup.`);
    } catch (err) {
      notify(err instanceof Error ? err.message : 'Upload failed', true);
    } finally {
      setUploading(false);
    }
  };

  const handleCreateInspection = async (e: React.FormEvent) => {
    e.preventDefault();
    try {
      const payload: Record<string, unknown> = {
        title: title.trim(),
        road_name: roadName.trim(),
        inspection_date: inspectionDate,
        footage_source: footageSource,
        camera_type: cameraType,
        filepath: selectedFilepath,
        notes,
        location_provenance: gpsLat && gpsLon ? locationProvenance : 'unknown',
      };
      if (gpsLat.trim() && gpsLon.trim()) {
        payload.gps_latitude = Number(gpsLat);
        payload.gps_longitude = Number(gpsLon);
      }
      const res = await api.createInspection(role, payload);
      setCreatedInspection(res.inspection);
      setStep(3);
      refresh();
      notify(`Created inspection "${res.inspection.title}".`);
    } catch (err) {
      notify(err instanceof Error ? err.message : 'Unable to register inspection', true);
    }
  };

  const handleLaunchJob = async (inspectionId: string) => {
    try {
      const overrides =
        role === 'research_admin' ? { detector_conf: Number(confOverride) || 0.25 } : undefined;
      const res = await api.startInspectionJob(role, inspectionId, { mode, preset, overrides });
      setActiveJobId(res.job.job_id);
      setActiveJob(res.job);
      setStep(4);
      notify(
        res.duplicate_prevented
          ? 'Attached to an already-running inspection job for this video.'
          : 'Background inspection job queued.',
      );
      refresh();
    } catch (err) {
      notify(err instanceof Error ? err.message : 'Cannot start inference job', true);
    }
  };

  const jobSummary = safeJsonParse<{
    output_video_path?: string;
    annotated_video?: string;
    total_candidates?: number;
    candidate_events?: number;
  }>(activeJob?.result_summary_json, {});

  const resultVideoPath = jobSummary.output_video_path || jobSummary.annotated_video || '';
  const resultCandidateCount =
    jobSummary.total_candidates ?? jobSummary.candidate_events ?? activeJob?.candidate_count ?? 0;

  return (
    <div>
      <div className="rl-page-head">
        <div>
          <h1 className="rl-page-title">Field Inspections & Processing</h1>
          <p className="rl-page-subtitle">
            Municipal workflow: Create Inspection → Upload/Select Footage → Run Detector → Verify Evidence → Confirm & Export Reports.
          </p>
        </div>
      </div>

      {modelStatus && !modelStatus.detector_present_locally && (
        <Callout
          tone="warning"
          title={`Configured Development Model Not On Local Disk (${modelStatus.detector_path})`}
        >
          Experiment C (<code>{modelStatus.detector_profile}</code>, {modelStatus.detector_imgsz}px{' '}
          {modelStatus.detector_tiled ? 'Road ROI + Tiled' : modelStatus.detector_preprocessing}) runs cleanly when the weights file resides on your Windows RTX 4090 workstation or is configured locally in Model Configuration. You can still register inspections, annotate local footage, and review existing findings here.
        </Callout>
      )}

      {/* Stepper Header */}
      <div className="rl-card" style={{ marginBottom: 16 }}>
        <div style={{ display: 'flex', gap: 12, flexWrap: 'wrap', marginBottom: 14, borderBottom: '1px solid var(--rl-border)', paddingBottom: 10 }}>
          {[
            [1, '1. Inspection Details'],
            [2, '2. Select or Upload Footage'],
            [3, '3. Processing Preset'],
            [4, '4. Execution & Results'],
          ].map(([num, label]) => (
            <button
              key={num}
              type="button"
              className={`rl-btn rl-btn-sm ${step === num ? 'rl-btn-primary' : ''}`}
              onClick={() => setStep(num as 1 | 2 | 3 | 4)}
            >
              {label}
            </button>
          ))}
        </div>

        {(step === 1 || step === 2) && (
          <form onSubmit={handleCreateInspection}>
            <div className="rl-grid-2">
              <div>
                <div className="rl-field">
                  <label htmlFor="insp-title">Inspection Run Title *</label>
                  <input
                    id="insp-title"
                    className="rl-input"
                    required
                    placeholder="e.g. Main St Corridor Spring Survey"
                    value={title}
                    onChange={(e) => setTitle(e.target.value)}
                  />
                </div>
                <div className="rl-field">
                  <label htmlFor="insp-road">Road / Corridor Name *</label>
                  <input
                    id="insp-road"
                    className="rl-input"
                    required
                    placeholder="e.g. E Mason St, Green Bay"
                    value={roadName}
                    onChange={(e) => setRoadName(e.target.value)}
                  />
                </div>
                <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 10 }}>
                  <div className="rl-field">
                    <label htmlFor="insp-date">Capture Date</label>
                    <input
                      id="insp-date"
                      type="date"
                      className="rl-input"
                      value={inspectionDate}
                      onChange={(e) => setInspectionDate(e.target.value)}
                    />
                  </div>
                  <div className="rl-field">
                    <label htmlFor="insp-source">Capture Source</label>
                    <select
                      id="insp-source"
                      className="rl-select"
                      value={footageSource}
                      onChange={(e) => setFootageSource(e.target.value)}
                    >
                      <option value="dashcam">Municipal Dashcam</option>
                      <option value="smartphone">Smartphone Mount</option>
                      <option value="field_upload">Uploaded Clip</option>
                    </select>
                  </div>
                </div>
                <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 10 }}>
                  <div className="rl-field">
                    <label htmlFor="insp-lat">Start Pin Latitude (Optional)</label>
                    <input
                      id="insp-lat"
                      type="number"
                      step="any"
                      className="rl-input"
                      placeholder="44.5133"
                      value={gpsLat}
                      onChange={(e) => setGpsLat(e.target.value)}
                    />
                  </div>
                  <div className="rl-field">
                    <label htmlFor="insp-lon">Start Pin Longitude (Optional)</label>
                    <input
                      id="insp-lon"
                      type="number"
                      step="any"
                      className="rl-input"
                      placeholder="-88.0133"
                      value={gpsLon}
                      onChange={(e) => setGpsLon(e.target.value)}
                    />
                  </div>
                </div>
                <div className="rl-field">
                  <label htmlFor="insp-prov">Coordinate Provenance (if entered)</label>
                  <select
                    id="insp-prov"
                    className="rl-select"
                    value={locationProvenance}
                    onChange={(e) => setLocationProvenance(e.target.value)}
                  >
                    <option value="manual_entry">Manual Pin Entry</option>
                    <option value="vehicle_approximate">Vehicle-Approximate Dashcam GPS</option>
                    <option value="extracted_gps">Extracted Telemetry GPS</option>
                  </select>
                </div>
              </div>

              <div>
                <div className="rl-field">
                  <label htmlFor="insp-video-select">Select Local Corridor Video</label>
                  <select
                    id="insp-video-select"
                    className="rl-select"
                    value={selectedFilepath}
                    onChange={(e) => setSelectedFilepath(e.target.value)}
                  >
                    {localVideos.map((v) => (
                      <option key={v.filepath} value={v.filepath}>
                        {v.filename} ({v.width}x{v.height}, {Math.round(v.duration_sec)}s, {v.file_size_mb} MB)
                      </option>
                    ))}
                    {selectedFilepath && !localVideos.some((v) => v.filepath === selectedFilepath) && (
                      <option value={selectedFilepath}>{selectedFilepath} (Uploaded)</option>
                    )}
                  </select>
                </div>

                <div className="rl-field">
                  <label htmlFor="insp-upload">Or Upload New Inspection Video / Photo</label>
                  <div style={{ display: 'flex', gap: 8, alignItems: 'center' }}>
                    <input
                      id="insp-upload"
                      type="file"
                      accept=".mp4,.mov,.avi,.jpg,.jpeg,.png"
                      onChange={handleUpload}
                      disabled={uploading}
                    />
                    {uploading && <span style={{ fontSize: 12 }}>Validating media...</span>}
                  </div>
                </div>

                <div className="rl-field">
                  <label htmlFor="insp-cam">Camera Mount / Capture Notes</label>
                  <input
                    id="insp-cam"
                    className="rl-input"
                    value={cameraType}
                    onChange={(e) => setCameraType(e.target.value)}
                  />
                </div>

                <div className="rl-field">
                  <label htmlFor="insp-notes">Field Notes</label>
                  <textarea
                    id="insp-notes"
                    className="rl-textarea"
                    placeholder="Weather, lighting, shadows, or corridor remarks..."
                    value={notes}
                    onChange={(e) => setNotes(e.target.value)}
                  />
                </div>
              </div>
            </div>

            <div style={{ display: 'flex', justifyContent: 'flex-end', gap: 8, marginTop: 8 }}>
              <button type="submit" className="rl-btn rl-btn-primary">
                Register Inspection & Continue <Upload size={14} />
              </button>
            </div>
          </form>
        )}

        {step === 3 && createdInspection && (
          <div>
            <Callout tone="info" title={`Registered: ${createdInspection.title} (${createdInspection.road_name})`}>
              Choose an operational analysis mode. Note: if the configured detector weights file resides only on the GPU workstation, the API will explain cleanly instead of fabricating predictions.
            </Callout>

            <div className="rl-grid-2" style={{ marginBottom: 14 }}>
              <div className="rl-field">
                <label htmlFor="job-mode">Processing Output Mode</label>
                <select id="job-mode" className="rl-select" value={mode} onChange={(e) => setMode(e.target.value as 'review_events' | 'marked_video')}>
                  <option value="review_events">Event Triage & Crops (Fastest for Verification)</option>
                  <option value="marked_video">Full Marked Inspection Video + Events</option>
                </select>
              </div>
              <div className="rl-field">
                <label htmlFor="job-preset">Detection Sensitivity Preset</label>
                <select id="job-preset" className="rl-select" value={preset} onChange={(e) => setPreset(e.target.value)}>
                  <option value="standard">Standard Municipal Balance</option>
                  <option value="high_sensitivity">High Sensitivity Recall Sweep</option>
                  <option value="privacy_protected">Privacy-Protected Inspection Run</option>
                </select>
              </div>
            </div>

            {role === 'research_admin' && (
              <div className="rl-field" style={{ maxWidth: 260 }}>
                <label htmlFor="conf-ovr">Confidence Threshold Override (0.10 – 0.90)</label>
                <input
                  id="conf-ovr"
                  type="number"
                  step="0.05"
                  min="0.1"
                  max="0.9"
                  className="rl-input"
                  value={confOverride}
                  onChange={(e) => setConfOverride(e.target.value)}
                />
              </div>
            )}

            <button
              type="button"
              className="rl-btn rl-btn-primary"
              onClick={() => handleLaunchJob(createdInspection.inspection_id)}
            >
              <Play size={14} /> Run Background Inspection
            </button>
          </div>
        )}

        {step === 4 && activeJob && (
          <div>
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 10 }}>
              <div>
                <strong>Job {activeJob.job_id}</strong> · Stage: <code>{activeJob.stage}</code>
              </div>
              <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                <StatusBadge status={activeJob.status} />
                {(activeJob.status === 'queued' || activeJob.status === 'running') && (
                  <button
                    type="button"
                    className="rl-btn rl-btn-sm rl-btn-danger-outline"
                    onClick={() => api.cancelJob(role, activeJob.job_id).then((r) => setActiveJob(r.job))}
                  >
                    <Square size={12} /> Cancel Job
                  </button>
                )}
              </div>
            </div>

            {activeJob.total_frames > 0 && (
              <div style={{ marginBottom: 10 }}>
                <div className="rl-progress-bar">
                  <div
                    className="rl-progress-fill"
                    style={{ width: `${Math.min(100, Math.round((activeJob.frames_processed / activeJob.total_frames) * 100))}%` }}
                  />
                </div>
                <div style={{ fontSize: 12, color: 'var(--rl-text-secondary)', marginTop: 4 }} className="tabular-nums">
                  {activeJob.frames_processed} / {activeJob.total_frames} frames · {activeJob.candidate_count} candidate event(s)
                </div>
              </div>
            )}

            {activeJob.status === 'failed' && activeJob.error_message && (
              <Callout tone="critical" title="Processing Stopped">
                {activeJob.error_message}
              </Callout>
            )}

            {activeJob.status === 'completed' && (
              <div>
                <Callout tone="success" title="Inspection Processing Completed">
                  Generated {resultCandidateCount} candidate defect event(s) in{' '}
                  {activeJob.elapsed_sec.toFixed(1)}s.
                </Callout>
                <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
                  <button type="button" className="rl-btn rl-btn-primary" onClick={() => onNavigate('reports')}>
                    <CheckCircle2 size={14} /> Verify Candidate Reports
                  </button>
                </div>
                {resultVideoPath && (
                  <div style={{ marginTop: 12 }}>
                    <video
                      controls
                      style={{ width: '100%', maxHeight: 380, borderRadius: 6, background: '#0B1220' }}
                      src={`/api/media/video?path=${encodeURIComponent(resultVideoPath)}&role=${role}`}
                    />
                  </div>
                )}
              </div>
            )}
          </div>
        )}
      </div>

      {/* Inspection Registry & Job History */}
      <div className="rl-grid-2">
        <div className="rl-card">
          <div className="rl-card-head">
            <h2 className="rl-section-title" style={{ margin: 0 }}>
              Registered Inspections ({inspections.length})
            </h2>
          </div>
          {inspections.length ? (
            <div className="rl-table-wrap">
              <table className="rl-table">
                <thead>
                  <tr>
                    <th>Title</th>
                    <th>Corridor</th>
                    <th>Date</th>
                    <th>Action</th>
                  </tr>
                </thead>
                <tbody>
                  {inspections.map((ins) => (
                    <tr key={ins.inspection_id}>
                      <td>
                        <strong>{ins.title}</strong>
                        <div className="mono" style={{ fontSize: 11, color: 'var(--rl-text-secondary)' }}>
                          {ins.video_id}
                        </div>
                      </td>
                      <td>{ins.road_name}</td>
                      <td className="tabular-nums">{ins.inspection_date || ins.created_at.slice(0, 10)}</td>
                      <td>
                        <button
                          type="button"
                          className="rl-btn rl-btn-sm"
                          onClick={() => {
                            setCreatedInspection(ins);
                            setStep(3);
                          }}
                        >
                          Configure & Run
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <div style={{ fontSize: 13, color: 'var(--rl-text-secondary)' }}>
              No field inspections registered yet. Use the form above to register local dashcam footage or upload a road video.
            </div>
          )}
        </div>

        <div className="rl-card">
          <div className="rl-card-head">
            <h2 className="rl-section-title" style={{ margin: 0 }}>
              Job Execution Log ({jobs.length})
            </h2>
            <Video size={16} color="#64748B" />
          </div>
          {jobs.length ? (
            <div className="rl-table-wrap">
              <table className="rl-table">
                <thead>
                  <tr>
                    <th>Video</th>
                    <th>Mode</th>
                    <th>Status</th>
                    <th>Candidates</th>
                  </tr>
                </thead>
                <tbody>
                  {jobs.map((j) => (
                    <tr key={j.job_id}>
                      <td>
                        <div className="mono" style={{ fontSize: 12 }}>
                          {j.video_id}
                        </div>
                        <div style={{ fontSize: 11, color: 'var(--rl-text-secondary)' }}>{j.stage}</div>
                      </td>
                      <td>{j.mode}</td>
                      <td>
                        <StatusBadge status={j.status} />
                      </td>
                      <td className="tabular-nums">{j.candidate_count}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <div style={{ fontSize: 13, color: 'var(--rl-text-secondary)' }}>No inference jobs executed yet.</div>
          )}
        </div>
      </div>
    </div>
  );
}
