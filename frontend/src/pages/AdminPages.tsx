import React, { useCallback, useEffect, useState } from 'react';
import { CheckCircle2, RotateCcw, Save, ShieldCheck, Sliders } from 'lucide-react';
import { api } from '../api/client';
import { Callout, StatusBadge } from '../components/ui';
import type { WorkspaceBootstrap, WorkspaceRole, WorkspaceSettings } from '../types/platform';

export function AdminPages({
  role,
  activeSection,
  onSettingsUpdated,
  notify,
}: {
  role: WorkspaceRole;
  activeSection: 'admin-config' | 'admin-data' | 'admin-system';
  onSettingsUpdated: () => void;
  notify: (msg: string, isError?: boolean) => void;
}) {
  const [settings, setSettings] = useState<WorkspaceSettings | null>(null);
  const [defaults, setDefaults] = useState<WorkspaceSettings | null>(null);
  const [validationResult, setValidationResult] = useState<Record<string, unknown> | null>(null);
  const [diagnostics, setDiagnostics] = useState<{
    python_version: string;
    compute_device: string;
    database_path: string;
    database_size_kb: number;
    security_posture: WorkspaceBootstrap['security_posture'];
  } | null>(null);
  const [auditLogs, setAuditLogs] = useState<Array<Record<string, unknown>>>([]);

  const load = useCallback(async () => {
    try {
      if (activeSection === 'admin-config') {
        const res = await api.getSettings(role);
        setSettings(res.settings);
        setDefaults(res.defaults);
      } else if (activeSection === 'admin-system') {
        const [diag, audit] = await Promise.all([api.getDiagnostics(role), api.getAuditLog(role)]);
        setDiagnostics(diag);
        setAuditLogs(audit.logs);
      }
    } catch (err) {
      notify(err instanceof Error ? err.message : 'Unable to load admin settings', true);
    }
  }, [activeSection, notify, role]);

  useEffect(() => {
    load();
  }, [load]);

  const handleSaveConfig = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!settings) return;
    try {
      const res = await api.saveSettings(role, settings);
      setSettings(res.settings);
      onSettingsUpdated();
      notify('Saved dashboard inference settings to configs/dashboard_settings.json.');
    } catch (err) {
      notify(err instanceof Error ? err.message : 'Validation failed', true);
    }
  };

  if (activeSection === 'admin-config') {
    return (
      <div>
        <div className="rl-page-head">
          <div>
            <h1 className="rl-page-title">Model & Inference Defaults</h1>
            <p className="rl-page-subtitle">
              Synchronized directly with <code>configs/dashboard_settings.json</code> and validated by <code>dashboard/preferences.py</code>.
            </p>
          </div>
        </div>

        {settings && (
          <form className="rl-card" onSubmit={handleSaveConfig}>
            <div className="rl-grid-2">
              <div className="rl-field">
                <label htmlFor="cfg-det">Detector Weights Path (Experiment C Default)</label>
                <input
                  id="cfg-det"
                  className="rl-input mono"
                  value={settings.detector_path}
                  onChange={(e) => setSettings((s) => (s ? { ...s, detector_path: e.target.value } : s))}
                />
              </div>
              <div className="rl-field">
                <label htmlFor="cfg-ver">Verifier Weights Path</label>
                <input
                  id="cfg-ver"
                  className="rl-input mono"
                  value={settings.verifier_path}
                  onChange={(e) => setSettings((s) => (s ? { ...s, verifier_path: e.target.value } : s))}
                />
              </div>
              <div className="rl-field">
                <label htmlFor="cfg-dconf">Detector Confidence Threshold (0.10 – 0.90)</label>
                <input
                  id="cfg-dconf"
                  type="number"
                  step="0.05"
                  min="0.1"
                  max="0.9"
                  className="rl-input"
                  value={settings.detector_conf}
                  onChange={(e) => setSettings((s) => (s ? { ...s, detector_conf: Number(e.target.value) } : s))}
                />
              </div>
              <div className="rl-field">
                <label htmlFor="cfg-diou">Detector NMS IoU Threshold (0.10 – 0.90)</label>
                <input
                  id="cfg-diou"
                  type="number"
                  step="0.05"
                  min="0.1"
                  max="0.9"
                  className="rl-input"
                  value={settings.detector_iou}
                  onChange={(e) => setSettings((s) => (s ? { ...s, detector_iou: Number(e.target.value) } : s))}
                />
              </div>
              <div className="rl-field">
                <label htmlFor="cfg-vthr">Verifier Accept Threshold (0.10 – 0.90)</label>
                <input
                  id="cfg-vthr"
                  type="number"
                  step="0.05"
                  min="0.1"
                  max="0.9"
                  className="rl-input"
                  value={settings.verifier_threshold}
                  onChange={(e) => setSettings((s) => (s ? { ...s, verifier_threshold: Number(e.target.value) } : s))}
                />
              </div>
              <div className="rl-field">
                <label htmlFor="cfg-fps">Video Frame Sampling Rate (1 – 15 FPS)</label>
                <input
                  id="cfg-fps"
                  type="number"
                  step="1"
                  min="1"
                  max="15"
                  className="rl-input"
                  value={settings.sample_fps}
                  onChange={(e) => setSettings((s) => (s ? { ...s, sample_fps: Number(e.target.value) } : s))}
                />
              </div>
              <div className="rl-field">
                <label htmlFor="cfg-obs">Minimum Track Sightings (1 – 10)</label>
                <input
                  id="cfg-obs"
                  type="number"
                  step="1"
                  min="1"
                  max="10"
                  className="rl-input"
                  value={settings.min_obs}
                  onChange={(e) => setSettings((s) => (s ? { ...s, min_obs: Number(e.target.value) } : s))}
                />
              </div>
              <div className="rl-field">
                <label htmlFor="cfg-win">Temporal Sliding Window (Frames, 2 – 10)</label>
                <input
                  id="cfg-win"
                  type="number"
                  step="1"
                  min="2"
                  max="10"
                  className="rl-input"
                  value={settings.temporal_window}
                  onChange={(e) => setSettings((s) => (s ? { ...s, temporal_window: Number(e.target.value) } : s))}
                />
              </div>
              <div className="rl-field">
                <label htmlFor="cfg-imgsz">Checkpoint Input Resolution</label>
                <select
                  id="cfg-imgsz"
                  className="rl-select"
                  value={settings.imgsz}
                  onChange={(e) => setSettings((s) => (s ? { ...s, imgsz: Number(e.target.value) } : s))}
                >
                  <option value={416}>416 px</option>
                  <option value={640}>640 px</option>
                  <option value={960}>960 px (Experiment C Standard)</option>
                  <option value={1280}>1280 px</option>
                </select>
              </div>
              <div className="rl-field" style={{ justifyContent: 'center', gap: 8 }}>
                <label style={{ display: 'flex', alignItems: 'center', gap: 6, color: 'var(--rl-text-primary)', fontWeight: 500 }}>
                  <input
                    type="checkbox"
                    checked={Boolean(settings.tracking)}
                    onChange={(e) => setSettings((s) => (s ? { ...s, tracking: e.target.checked } : s))}
                  />
                  Enable BoT-SORT Multi-Frame Tracking
                </label>
                <label style={{ display: 'flex', alignItems: 'center', gap: 6, color: 'var(--rl-text-primary)', fontWeight: 500 }}>
                  <input
                    type="checkbox"
                    checked={Boolean(settings.generate_clips)}
                    onChange={(e) => setSettings((s) => (s ? { ...s, generate_clips: e.target.checked } : s))}
                  />
                  Extract short MP4 evidence clips per candidate
                </label>
              </div>
            </div>

            <div style={{ display: 'flex', gap: 8, marginTop: 8 }}>
              <button type="submit" className="rl-btn rl-btn-primary">
                <Save size={14} /> Save Defaults
              </button>
              {defaults && (
                <button
                  type="button"
                  className="rl-btn"
                  onClick={() => setSettings(defaults)}
                >
                  <RotateCcw size={14} /> Reset to Shipped Defaults
                </button>
              )}
            </div>
          </form>
        )}
      </div>
    );
  }

  if (activeSection === 'admin-data') {
    return (
      <div>
        <div className="rl-page-head">
          <div>
            <h1 className="rl-page-title">Data Governance & Split Protection</h1>
            <p className="rl-page-subtitle">
              Verify dataset integrity cleanly and preserve separation between raw footage, frozen curated manifests, held-out test splits, and operational uploads.
            </p>
          </div>
        </div>

        <Callout tone="info" title="Data Protection Guarantees">
          Raw imagery in <code>data/raw/</code>, video frames in <code>data/processed/</code>, frozen manifests in{' '}
          <code>data/manifests/</code>, and held-out test labels are never overwritten by dashboard reviews or public contributions.
        </Callout>

        <div className="rl-card">
          <div className="rl-card-head">
            <h2 className="rl-section-title" style={{ margin: 0 }}>
              <Sliders size={15} style={{ verticalAlign: 'middle', marginRight: 6 }} />
              Validate YOLO Processed Dataset (<code>data/processed/detector</code>)
            </h2>
            <button
              type="button"
              className="rl-btn rl-btn-primary"
              onClick={() =>
                api
                  .validateDataset(role)
                  .then((res) => setValidationResult(res))
                  .catch((err) => notify(err instanceof Error ? err.message : 'Validation failed', true))
              }
            >
              Run Integrity Check
            </button>
          </div>

          {validationResult ? (
            <pre style={{ background: 'var(--rl-surface-muted)', padding: 12, borderRadius: 6, fontSize: 12, overflowX: 'auto' }}>
              {JSON.stringify(validationResult, null, 2)}
            </pre>
          ) : (
            <div style={{ fontSize: 13, color: 'var(--rl-text-secondary)' }}>
              Run validation to inspect <code>data/processed/detector</code> label/image matching and split isolation.
            </div>
          )}
        </div>
      </div>
    );
  }

  return (
    <div>
      <div className="rl-page-head">
        <div>
          <h1 className="rl-page-title">Privacy Controls, Diagnostics & Audit Trail</h1>
          <p className="rl-page-subtitle">
            Security posture disclosure distinguishing local capstone prototype controls from production civic deployment requirements.
          </p>
        </div>
      </div>

      {diagnostics && (
        <div className="rl-grid-2" style={{ marginBottom: 16 }}>
          <div className="rl-card">
            <h2 className="rl-section-title">
              <ShieldCheck size={15} style={{ verticalAlign: 'middle', marginRight: 6 }} />
              Prototype vs Production Security Posture
            </h2>
            <Callout tone="warning" title={`Deployment Mode: ${(diagnostics.security_posture.deployment_mode || 'local_research_prototype').replaceAll('_', ' ')}`}>
              {diagnostics.security_posture.summary}
            </Callout>
            <div style={{ fontSize: 12, fontWeight: 600, marginBottom: 4 }}>Active Prototype Controls</div>
            <ul style={{ fontSize: 12, paddingLeft: 18, color: 'var(--rl-text-secondary)', marginBottom: 10 }}>
              {(diagnostics.security_posture.active_protections || []).map((item) => (
                <li key={item} style={{ marginBottom: 3 }}>
                  {item}
                </li>
              ))}
            </ul>
            <div style={{ fontSize: 12, fontWeight: 600, marginBottom: 4 }}>Required Before Public Municipal Deployment</div>
            <ul style={{ fontSize: 12, paddingLeft: 18, color: 'var(--rl-text-secondary)', margin: 0 }}>
              {(diagnostics.security_posture.required_for_public_municipal_deployment || []).map((req) => (
                <li key={req} style={{ marginBottom: 3 }}>
                  {req}
                </li>
              ))}
            </ul>
          </div>

          <div className="rl-card">
            <h2 className="rl-section-title">Runtime Environment Diagnostics</h2>
            <div style={{ display: 'flex', flexDirection: 'column', gap: 8, fontSize: 13 }}>
              <div>Python Runtime: <strong className="mono">{diagnostics.python_version}</strong></div>
              <div>Active Inference Device: <strong className="mono">{diagnostics.compute_device}</strong></div>
              <div>SQLite Store: <strong className="mono">{diagnostics.database_path}</strong></div>
              <div>Database Footprint: <strong className="tabular-nums">{diagnostics.database_size_kb} KB</strong></div>
              <div>
                Prototype RBAC Enforcement:{' '}
                <StatusBadge status="confirmed" label="Server Capability Guards Active" />
              </div>
              <div>
                Cryptographic Auth:{' '}
                <StatusBadge status="warning" label="Local Prototype Header (Requires OIDC in Prod)" />
              </div>
            </div>
          </div>
        </div>
      )}

      <div className="rl-card">
        <div className="rl-card-head">
          <h2 className="rl-section-title" style={{ margin: 0 }}>
            Platform Audit Log ({auditLogs.length})
          </h2>
          <CheckCircle2 size={15} color="var(--rl-success)" />
        </div>
        {auditLogs.length ? (
          <div className="rl-table-wrap">
            <table className="rl-table">
              <thead>
                <tr>
                  <th>Timestamp</th>
                  <th>Role</th>
                  <th>Action</th>
                  <th>Target</th>
                  <th>Details</th>
                </tr>
              </thead>
              <tbody>
                {auditLogs.map((l) => (
                  <tr key={String(l.audit_id)}>
                    <td className="mono">{String(l.created_at).slice(0, 19).replace('T', ' ')}</td>
                    <td>{String(l.actor_role)}</td>
                    <td><strong>{String(l.action)}</strong></td>
                    <td className="mono">{String(l.target_type)}:{String(l.target_id)}</td>
                    <td className="mono">{JSON.stringify(l.details || {})}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <div style={{ fontSize: 13, color: 'var(--rl-text-secondary)' }}>No audit actions logged in this database yet.</div>
        )}
      </div>
    </div>
  );
}
