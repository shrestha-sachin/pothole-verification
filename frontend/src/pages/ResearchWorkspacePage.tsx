import React, { useCallback, useEffect, useState } from 'react';
import { BarChart3, CheckCircle2, Cpu, Database as DbIcon, FlaskConical } from 'lucide-react';
import { api } from '../api/client';
import { Callout, StatusBadge, formatPct } from '../components/ui';
import type { WorkspaceRole } from '../types/platform';

export function ResearchWorkspacePage({
  role,
  activeSection,
  notify,
}: {
  role: WorkspaceRole;
  activeSection:
    | 'research-dataset'
    | 'research-models'
    | 'research-experiments'
    | 'research-evaluate'
    | 'research-hard-negatives';
  notify: (msg: string, isError?: boolean) => void;
}) {
  const [datasetData, setDatasetData] = useState<{
    dataset_summary: Record<string, unknown>;
    historical_v5: Record<string, unknown>;
    quality_report_md: string;
    frozen_versions: Array<Record<string, unknown>>;
  } | null>(null);
  const [modelsData, setModelsData] = useState<{
    detector_models: Array<Record<string, unknown>>;
    verifier_models: string[];
    production_notice: string;
  } | null>(null);
  const [expData, setExpData] = useState<{
    comparison: { evaluated: Array<Record<string, unknown>>; defined_experiments: Record<string, Record<string, unknown>> };
    snapshot: Record<string, unknown>;
  } | null>(null);
  const [hardNegs, setHardNegs] = useState<Array<Record<string, unknown>>>([]);

  // Policy A/B/C evaluation form
  const [videos, setVideos] = useState<Array<{ video_id: string; filename: string }>>([]);
  const [evalVideoId, setEvalVideoId] = useState('');
  const [iouThresh, setIouThresh] = useState('0.50');
  const [tempTol, setTempTol] = useState('0');
  const [gtCsvText, setGtCsvText] = useState('');
  const [evalResult, setEvalResult] = useState<{
    policy_a: Record<string, unknown>;
    policy_b: Record<string, unknown>;
    policy_c: Record<string, unknown> | null;
    verifier_coverage: { scored: number; total: number; available: boolean };
  } | null>(null);

  const loadSection = useCallback(async () => {
    try {
      if (activeSection === 'research-dataset') {
        setDatasetData(await api.getResearchDataset(role));
      } else if (activeSection === 'research-models') {
        setModelsData(await api.getResearchModels(role));
      } else if (activeSection === 'research-experiments') {
        setExpData(await api.getResearchExperiments(role));
      } else if (activeSection === 'research-hard-negatives') {
        const res = await api.getHardNegatives(role);
        setHardNegs(res.candidates);
      } else if (activeSection === 'research-evaluate') {
        const rpt = await api.listReports(role, { page_size: 5 });
        setVideos(rpt.videos);
        if (rpt.videos.length && !evalVideoId) {
          setEvalVideoId(rpt.videos[0].video_id);
        }
      }
    } catch (err) {
      notify(err instanceof Error ? err.message : 'Unable to load research view', true);
    }
  }, [activeSection, evalVideoId, notify, role]);

  useEffect(() => {
    loadSection();
  }, [loadSection]);

  const handleRunEval = async (e: React.FormEvent) => {
    e.preventDefault();
    try {
      const res = await api.evaluatePolicy(role, {
        video_id: evalVideoId,
        iou_threshold: Number(iouThresh) || 0.5,
        temporal_tolerance_ms: Number(tempTol) || 0,
        gt_csv_text: gtCsvText.trim() || undefined,
      });
      setEvalResult(res);
      notify('Computed event-level Policy A / B / C evaluation metrics.');
    } catch (err) {
      notify(err instanceof Error ? err.message : 'Evaluation failed', true);
    }
  };

  if (activeSection === 'research-dataset') {
    const splitSummary = (datasetData?.dataset_summary?.splits || {}) as Record<string, Record<string, number>>;
    return (
      <div>
        <div className="rl-page-head">
          <div>
            <h1 className="rl-page-title">Dataset Splits & Frozen Manifests</h1>
            <p className="rl-page-subtitle">
              Audited source lineage and frozen split versions. Protected test splits remain read-only during active curation.
            </p>
          </div>
        </div>

        <div className="rl-card" style={{ marginBottom: 16 }}>
          <div className="rl-card-head">
            <h2 className="rl-section-title" style={{ margin: 0 }}>
              <DbIcon size={15} style={{ verticalAlign: 'middle', marginRight: 6 }} />
              Frozen Manifests (SHA-256 Checksum Verified)
            </h2>
          </div>
          <div className="rl-table-wrap">
            <table className="rl-table">
              <thead>
                <tr>
                  <th>Version</th>
                  <th>Experiment Profile</th>
                  <th>Preprocessing</th>
                  <th>Split Counts</th>
                  <th>Manifest SHA-256</th>
                </tr>
              </thead>
              <tbody>
                {(datasetData?.frozen_versions || []).map((v) => (
                  <tr key={String(v.file)}>
                    <td>
                      <strong>{String(v.dataset_version || v.file)}</strong>
                    </td>
                    <td>{String(v.experiment_profile || '—')}</td>
                    <td>
                      {String(v.preprocessing_mode || '—')} {v.tile_wide_roi ? '(tiled)' : ''}
                    </td>
                    <td className="mono">{JSON.stringify(v.splits || {})}</td>
                    <td className="mono">{String(v.manifest_sha256 || '—').slice(0, 16)}...</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        <div className="rl-card" style={{ marginBottom: 16 }}>
          <h2 className="rl-section-title">Split Summary Metrics (<code>data/splits/dataset_summary.json</code>)</h2>
          {Object.keys(splitSummary).length ? (
            <div className="rl-table-wrap">
              <table className="rl-table">
                <thead>
                  <tr>
                    <th>Split</th>
                    <th>Total Frames</th>
                    <th>Positives</th>
                    <th>Negatives</th>
                    <th>Pothole Boxes</th>
                  </tr>
                </thead>
                <tbody>
                  {Object.entries(splitSummary).map(([sp, s]) => (
                    <tr key={sp}>
                      <td>
                        <StatusBadge status={sp === 'test' ? 'critical' : 'confirmed'} label={sp} />
                      </td>
                      <td className="tabular-nums">{s.total ?? s.images ?? '—'}</td>
                      <td className="tabular-nums">{s.positives ?? '—'}</td>
                      <td className="tabular-nums">{s.negatives ?? '—'}</td>
                      <td className="tabular-nums">{s.boxes ?? '—'}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <div style={{ fontSize: 13, color: 'var(--rl-text-secondary)' }}>No split summary file detected.</div>
          )}
        </div>

        {datasetData?.quality_report_md && (
          <div className="rl-card">
            <h2 className="rl-section-title">Dataset Quality Report Excerpt</h2>
            <pre style={{ whiteSpace: 'pre-wrap', fontSize: 12, background: 'var(--rl-surface-muted)', padding: 12, borderRadius: 6, maxHeight: 340, overflowY: 'auto' }}>
              {datasetData.quality_report_md}
            </pre>
          </div>
        )}
      </div>
    );
  }

  if (activeSection === 'research-models') {
    return (
      <div>
        <div className="rl-page-head">
          <div>
            <h1 className="rl-page-title">Model & Checkpoint Registry</h1>
            <p className="rl-page-subtitle">
              Track detector preprocessing profiles (`full_frame`, `roi`, `roi_tiled`), metadata provenance, and local file availability.
            </p>
          </div>
        </div>

        {modelsData?.production_notice && (
          <Callout tone="warning" title="Governance Notice">
            {modelsData.production_notice}
          </Callout>
        )}

        <div className="rl-card" style={{ marginBottom: 16 }}>
          <div className="rl-card-head">
            <h2 className="rl-section-title" style={{ margin: 0 }}>
              <Cpu size={15} style={{ verticalAlign: 'middle', marginRight: 6 }} />
              Detector Checkpoints ({modelsData?.detector_models.length || 0})
            </h2>
          </div>
          <div className="rl-table-wrap">
            <table className="rl-table">
              <thead>
                <tr>
                  <th>Model ID</th>
                  <th>Architecture</th>
                  <th>Preprocessing / Imgsz</th>
                  <th>Status</th>
                  <th>Local Weights</th>
                </tr>
              </thead>
              <tbody>
                {(modelsData?.detector_models || []).map((m) => (
                  <tr key={String(m.id)}>
                    <td>
                      <strong className="mono">{String(m.id)}</strong>
                      <div style={{ fontSize: 11, color: 'var(--rl-text-secondary)' }}>{String(m.dataset_version)}</div>
                    </td>
                    <td>{String(m.architecture)}</td>
                    <td className="tabular-nums">
                      {String(m.preprocessing_profile)} {m.tile_wide_roi ? '+ tiled' : ''} · {String(m.input_imgsz)}px
                    </td>
                    <td>
                      <StatusBadge
                        status={String(m.status).includes('Approved') ? 'confirmed' : String(m.status).includes('Archived') ? 'uncertain' : 'draft'}
                        label={String(m.status)}
                      />
                    </td>
                    <td>
                      {m.weights_present_locally ? (
                        <StatusBadge status="confirmed" label={`Present (${String(m.size_mb)} MB)`} />
                      ) : (
                        <StatusBadge status="warning" label="Lab GPU Workstation Only" />
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        <div className="rl-card">
          <h2 className="rl-section-title">Verifier Checkpoints (<code>models/verifier/</code>)</h2>
          {modelsData?.verifier_models.length ? (
            <ul>
              {modelsData.verifier_models.map((v) => (
                <li key={v} className="mono">
                  {v}
                </li>
              ))}
            </ul>
          ) : (
            <div style={{ fontSize: 13, color: 'var(--rl-text-secondary)' }}>
              No verifier <code>.pt</code> file is present in <code>models/verifier/</code> on this machine (Policy B tracking verification remains active; Policy C waits for <code>verifier_v1.pt</code>).
            </div>
          )}
        </div>
      </div>
    );
  }

  if (activeSection === 'research-experiments') {
    const evals = expData?.comparison.evaluated || [];
    const defs = expData?.comparison.defined_experiments || {};
    return (
      <div>
        <div className="rl-page-head">
          <div>
            <h1 className="rl-page-title">Original-Image Experiments A–E</h1>
            <p className="rl-page-subtitle">
              Capstone experimental comparisons evaluated strictly on held-out original resolution imagery (<code>results/reports/experiment_comparison.json</code>).
            </p>
          </div>
        </div>

        <div className="rl-card" style={{ marginBottom: 16 }}>
          <div className="rl-card-head">
            <h2 className="rl-section-title" style={{ margin: 0 }}>
              <FlaskConical size={15} style={{ verticalAlign: 'middle', marginRight: 6 }} />
              Evaluated Detector Benchmarks
            </h2>
          </div>
          {evals.length ? (
            <div className="rl-table-wrap">
              <table className="rl-table">
                <thead>
                  <tr>
                    <th>Profile</th>
                    <th>Checkpoint</th>
                    <th>Preprocessing</th>
                    <th>mAP@50</th>
                    <th>Precision</th>
                    <th>Recall</th>
                    <th>F1</th>
                    <th>FP / Image</th>
                    <th>Latency</th>
                  </tr>
                </thead>
                <tbody>
                  {evals.map((row, idx) => {
                    const m = (row.metrics || row) as Record<string, unknown>;
                    const fpImg = m.false_positives_per_image ?? m.fp_per_image ?? m.fp_per_img ?? 0;
                    const latMs = m.latency_ms_mean ?? m.latency_ms_per_img ?? m.latency_ms ?? 0;
                    return (
                      <tr key={idx}>
                        <td><strong>{String(row.experiment_profile || row.name || `Run ${idx + 1}`)}</strong></td>
                        <td className="mono">{String(row.checkpoint || row.model || '—')}</td>
                        <td>{String(row.preprocessing_profile || row.preprocessing || '—')}</td>
                        <td className="tabular-nums">{formatPct(Number(m.mAP50 ?? m.map50), 2)}</td>
                        <td className="tabular-nums">{formatPct(Number(m.precision), 2)}</td>
                        <td className="tabular-nums">{formatPct(Number(m.recall), 2)}</td>
                        <td className="tabular-nums">{formatPct(Number(m.f1), 2)}</td>
                        <td className="tabular-nums">{Number(fpImg).toFixed(4)}</td>
                        <td className="tabular-nums">{Number(latMs).toFixed(1)} ms</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          ) : (
            <div style={{ fontSize: 13, color: 'var(--rl-text-secondary)' }}>No evaluated experiments recorded in JSON yet.</div>
          )}
        </div>

        <div className="rl-card">
          <h2 className="rl-section-title">Defined Experimental Profiles (<code>configs/training.yaml</code>)</h2>
          <div className="rl-grid-2">
            {Object.entries(defs).map(([k, info]) => (
              <div key={k} style={{ padding: 12, border: '1px solid var(--rl-border)', borderRadius: 6, minWidth: 0 }}>
                <strong className="mono" style={{ display: 'block', marginBottom: 4 }}>{k}</strong>
                {Boolean(info.description) && (
                  <p style={{ margin: '0 0 6px', fontSize: 12, color: 'var(--rl-text-secondary)', lineHeight: 1.45 }}>
                    {String(info.description)}
                  </p>
                )}
                <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap', fontSize: 11 }}>
                  {Boolean(info.preprocessing) && <span className="rl-badge">Preproc: {String(info.preprocessing)}</span>}
                  {info.tile_wide_roi !== undefined && (
                    <span className="rl-badge">Tiled: {info.tile_wide_roi ? 'Yes' : 'No'}</span>
                  )}
                  {Boolean(info.imgsz) && <span className="rl-badge tabular-nums">Imgsz: {String(info.imgsz)}px</span>}
                  {info.positive_ratio !== undefined && (
                    <span className="rl-badge tabular-nums">Pos Ratio: {Math.round(Number(info.positive_ratio) * 100)}%</span>
                  )}
                </div>
              </div>
            ))}
          </div>
        </div>
      </div>
    );
  }

  if (activeSection === 'research-evaluate') {
    return (
      <div>
        <div className="rl-page-head">
          <div>
            <h1 className="rl-page-title">Capstone Video Policy Evaluation (A vs B vs C)</h1>
            <p className="rl-page-subtitle">
              Measure physical pothole recall, report precision, false reports per minute, and look-alike suppression across raw detector vs tracking vs visual verification.
            </p>
          </div>
        </div>

        <form className="rl-card" style={{ marginBottom: 16 }} onSubmit={handleRunEval}>
          <div className="rl-grid-3">
            <div className="rl-field">
              <label htmlFor="ev-vid">Processed Inspection Video</label>
              <select id="ev-vid" className="rl-select" value={evalVideoId} onChange={(e) => setEvalVideoId(e.target.value)}>
                {videos.map((v) => (
                  <option key={v.video_id} value={v.video_id}>
                    {v.filename}
                  </option>
                ))}
              </select>
            </div>
            <div className="rl-field">
              <label htmlFor="ev-iou">IoU Match Threshold</label>
              <input id="ev-iou" type="number" step="0.05" min="0.1" max="0.95" className="rl-input" value={iouThresh} onChange={(e) => setIouThresh(e.target.value)} />
            </div>
            <div className="rl-field">
              <label htmlFor="ev-tol">Temporal Tolerance (ms)</label>
              <input id="ev-tol" type="number" step="100" min="0" className="rl-input" value={tempTol} onChange={(e) => setTempTol(e.target.value)} />
            </div>
          </div>

          <div className="rl-field">
            <label htmlFor="ev-csv">Optional Override Ground-Truth CSV (leave blank to load verified video JSON annotations)</label>
            <textarea
              id="ev-csv"
              className="rl-textarea mono"
              placeholder="gt_event_id,video_id,first_timestamp_ms,last_timestamp_ms,x1,y1,x2,y2,lookalike_type"
              value={gtCsvText}
              onChange={(e) => setGtCsvText(e.target.value)}
            />
          </div>

          <button type="submit" className="rl-btn rl-btn-primary" disabled={!evalVideoId}>
            <BarChart3 size={14} /> Run Policy Comparison
          </button>
        </form>

        {evalResult && (
          <div className="rl-card">
            <h2 className="rl-section-title">Evaluation Results</h2>
            <div className="rl-table-wrap">
              <table className="rl-table">
                <thead>
                  <tr>
                    <th>Policy</th>
                    <th>Total Reports</th>
                    <th>GT Potholes</th>
                    <th>True Positives</th>
                    <th>False Positives</th>
                    <th>Event Recall</th>
                    <th>Precision</th>
                    <th>False Reports / Min</th>
                  </tr>
                </thead>
                <tbody>
                  {[
                    ['Policy A (Detector Only)', evalResult.policy_a],
                    ['Policy B (+ BoT-SORT Tracking)', evalResult.policy_b],
                    ['Policy C (+ MobileNetV3 Verifier)', evalResult.policy_c],
                  ].map(([label, m]) => {
                    const row = m as Record<string, number> | null;
                    return (
                      <tr key={String(label)}>
                        <td><strong>{String(label)}</strong></td>
                        {row ? (
                          <>
                            <td className="tabular-nums">{row.total_reports}</td>
                            <td className="tabular-nums">{row.total_gt_potholes}</td>
                            <td className="tabular-nums">{row.true_positives}</td>
                            <td className="tabular-nums">{row.false_positives}</td>
                            <td className="tabular-nums">{formatPct(row.event_recall)}</td>
                            <td className="tabular-nums">{formatPct(row.report_precision)}</td>
                            <td className="tabular-nums">{row.false_reports_per_minute}</td>
                          </>
                        ) : (
                          <td colSpan={7} style={{ color: 'var(--rl-text-secondary)' }}>
                            Verifier scores unavailable ({evalResult.verifier_coverage.scored}/{evalResult.verifier_coverage.total} scored)
                          </td>
                        )}
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </div>
    );
  }

  return (
    <div>
      <div className="rl-page-head">
        <div>
          <h1 className="rl-page-title">Staged Hard-Negative Candidates</h1>
          <p className="rl-page-subtitle">
            Rejected municipal false positives staged safely for offline dataset curation without modifying protected test splits.
          </p>
        </div>
      </div>

      <div className="rl-card">
        {hardNegs.length ? (
          <div className="rl-table-wrap">
            <table className="rl-table">
              <thead>
                <tr>
                  <th>Candidate ID</th>
                  <th>Video</th>
                  <th>False-Positive Cause</th>
                  <th>Source Split</th>
                  <th>Reviewer</th>
                </tr>
              </thead>
              <tbody>
                {hardNegs.map((hn) => (
                  <tr key={String(hn.candidate_id)}>
                    <td className="mono">{String(hn.candidate_id)}</td>
                    <td className="mono">{String(hn.video_id)}</td>
                    <td><StatusBadge status="rejected" label={String(hn.fp_category)} /></td>
                    <td>{String(hn.source_split)}</td>
                    <td>{String(hn.reviewed_by || '—')}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <div style={{ display: 'flex', alignItems: 'center', gap: 8, fontSize: 13, color: 'var(--rl-text-secondary)' }}>
            <CheckCircle2 size={16} color="var(--rl-success)" />
            No rejected false-positive hard negatives staged yet. Rejecting a false detection in Reports offers one-click staging here.
          </div>
        )}
      </div>
    </div>
  );
}
