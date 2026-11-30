import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  CheckCircle2,
  Eye,
  HelpCircle,
  Send,
  Shield,
  Square,
  Trash2,
  Upload,
} from 'lucide-react';
import { api } from '../api/client';
import { AnnotationCanvas, type AnnotationCanvasHandle, type CanvasToolMode } from '../components/AnnotationCanvas';
import { Callout, StatusBadge } from '../components/ui';
import type { ContributionRecord, EditorBox, RedactionMask, WorkspaceRole } from '../types/platform';

const CONTRIBUTOR_CATEGORIES = [
  { value: 'pothole', label: 'Confirmed Pothole' },
  { value: 'shadow', label: 'Shadow Look-alike' },
  { value: 'repaired_patch', label: 'Repaired Asphalt Patch' },
  { value: 'manhole', label: 'Manhole / Utility Cover' },
];

const PRACTICE_CASES = [
  {
    id: 'q1',
    title: 'Scenario 1: Dark, crisp-edged rectangle cast diagonally across bright pavement near curb trees',
    correct: 'shadow',
    explanation: 'Sharp linear/leaf boundaries fading without recessed rim walls indicate tree or utility-pole shadow, not pavement failure.',
  },
  {
    id: 'q2',
    title: 'Scenario 2: Sealed dark asphalt rectangle flush with road level, saw-cut edges, no gravel cavity',
    correct: 'repaired_patch',
    explanation: 'Freshly compacted patches darken under wet/sunlight angles but sit flush with the surface and reduce false pothole alerts when labeled separately.',
  },
  {
    id: 'q3',
    title: 'Scenario 3: Irregular broken asphalt perimeter revealing deeper aggregate bowl and jagged shadow interior',
    correct: 'pothole',
    explanation: 'Visible broken asphalt lip plus recessed depth crater indicates a true pavement defect.',
  },
];

export function ContributorPortalPage({
  role,
  notify,
}: {
  role: WorkspaceRole;
  notify: (msg: string, isError?: boolean) => void;
}) {
  const [contributions, setContributions] = useState<ContributionRecord[]>([]);
  const [isolationNotice, setIsolationNotice] = useState('');
  const [activeTab, setActiveTab] = useState<'guide' | 'upload' | 'label'>('upload');

  // Interactive practice quiz state
  const [quizAnswers, setQuizAnswers] = useState<Record<string, string>>({});

  // Upload form
  const [title, setTitle] = useState('');
  const [roadName, setRoadName] = useState('');
  const [notes, setNotes] = useState('');
  const [gpsLat, setGpsLat] = useState('');
  const [gpsLon, setGpsLon] = useState('');
  const [retentionDays, setRetentionDays] = useState('90');
  const [consent, setConsent] = useState(false);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [uploading, setUploading] = useState(false);

  // Selected contribution annotation state
  const [activeContrib, setActiveContrib] = useState<ContributionRecord | null>(null);
  const [boxes, setBoxes] = useState<EditorBox[]>([]);
  const [selectedBoxId, setSelectedBoxId] = useState<string | null>(null);
  const [masks, setMasks] = useState<RedactionMask[]>([]);
  const [selectedMaskId, setSelectedMaskId] = useState<string | null>(null);
  const [mode, setMode] = useState<CanvasToolMode>('draw');
  const [activeCategory, setActiveCategory] = useState('pothole');
  const [uncertain, setUncertain] = useState(false);
  const [unsuitable, setUnsuitable] = useState(false);
  const [labelNotes, setLabelNotes] = useState('');
  const [imgDims, setImgDims] = useState({ w: 1280, h: 720 });
  const canvasRef = useRef<AnnotationCanvasHandle | null>(null);

  const loadList = useCallback(async () => {
    try {
      const res = await api.listContributions(role);
      setContributions(res.contributions);
      setIsolationNotice(res.isolation_notice);
      if (res.contributions.length && !activeContrib) {
        selectContribution(res.contributions[0]);
      }
    } catch (err) {
      notify(err instanceof Error ? err.message : 'Unable to fetch submissions', true);
    }
  }, [activeContrib, notify, role]);

  useEffect(() => {
    loadList();
  }, [loadList]);

  const selectContribution = (c: ContributionRecord) => {
    setActiveContrib(c);
    setBoxes([...(c.contributor_boxes || []), ...(c.negative_regions || [])]);
    setUncertain(Boolean(c.uncertain));
    setUnsuitable(Boolean(c.unsuitable));
    setLabelNotes(c.notes || '');
    setSelectedBoxId(null);
    setMasks([]);

    if (c.media_type === 'image') {
      const im = new Image();
      im.onload = () => setImgDims({ w: im.naturalWidth || 1280, h: im.naturalHeight || 720 });
      im.src = `/api/media/contribution/${encodeURIComponent(c.contribution_id)}?role=${role}`;
    }
  };

  const handleUpload = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!selectedFile) {
      notify('Select a road photo or short dashcam clip first.', true);
      return;
    }
    if (!consent) {
      notify('Please confirm the civic privacy & consent disclosure before uploading.', true);
      return;
    }
    setUploading(true);
    try {
      const fd = new FormData();
      fd.append('title', title.trim());
      fd.append('road_name', roadName.trim());
      fd.append('notes', notes);
      fd.append('consent_accepted', 'true');
      fd.append('retention_days', retentionDays);
      if (gpsLat.trim() && gpsLon.trim()) {
        fd.append('gps_latitude', gpsLat.trim());
        fd.append('gps_longitude', gpsLon.trim());
      }
      fd.append('file', selectedFile);
      const res = await api.uploadContribution(role, fd);
      notify(`Uploaded submission "${res.contribution.title}" to staging.`);
      setTitle('');
      setRoadName('');
      setNotes('');
      setSelectedFile(null);
      setConsent(false);
      await loadList();
      selectContribution(res.contribution);
      setActiveTab('label');
    } catch (err) {
      notify(err instanceof Error ? err.message : 'Submission upload failed', true);
    } finally {
      setUploading(false);
    }
  };

  const handleSaveContributionLabels = async () => {
    if (!activeContrib) return;
    try {
      const res = await api.annotateContribution(role, activeContrib.contribution_id, {
        boxes,
        uncertain,
        unsuitable,
        notes: labelNotes,
      });
      setActiveContrib(res.contribution);
      notify('Saved guided annotations cleanly.');
      loadList();
    } catch (err) {
      notify(err instanceof Error ? err.message : 'Unable to save labels', true);
    }
  };

  const handleSubmitForReview = async () => {
    if (!activeContrib) return;
    try {
      await handleSaveContributionLabels();
      if (masks.length > 0) {
        await api.saveRedaction(role, activeContrib.contribution_id, 'contribution', masks);
      }
      const res = await api.submitContribution(role, activeContrib.contribution_id);
      setActiveContrib(res.contribution);
      notify('Submitted contribution for municipal inspection review.');
      loadList();
    } catch (err) {
      notify(err instanceof Error ? err.message : 'Submit failed', true);
    }
  };

  const handleAutoDetectPlates = async () => {
    if (!activeContrib) return;
    try {
      const res = await api.autoDetectPlates(role, activeContrib.contribution_id, 'contribution');
      if (res.suggestions.length) {
        setMasks((m) => [...m, ...res.suggestions]);
        setMode('redact');
        notify(`Found ${res.suggestions.length} candidate license plate area(s). Inspect and save redactions.`);
      } else {
        notify('No automated plate regions detected. Use Privacy Mask mode to blur plates manually if visible.');
      }
    } catch (err) {
      notify(err instanceof Error ? err.message : 'Auto-detect unavailable', true);
    }
  };

  const handleSaveRedactions = async () => {
    if (!activeContrib) return;
    try {
      await api.saveRedaction(role, activeContrib.contribution_id, 'contribution', masks);
      notify('Saved redacted derivative cleanly while preserving original staged file.');
      loadList();
    } catch (err) {
      notify(err instanceof Error ? err.message : 'Failed to save redaction masks', true);
    }
  };

  const handleDelete = async (cid: string) => {
    try {
      await api.deleteContribution(role, cid);
      if (activeContrib?.contribution_id === cid) setActiveContrib(null);
      loadList();
      notify('Deleted draft submission.');
    } catch (err) {
      notify(err instanceof Error ? err.message : 'Cannot delete submission', true);
    }
  };

  return (
    <div>
      <div className="rl-page-head">
        <div>
          <h1 className="rl-page-title">Public Road Defect Contributor Portal</h1>
          <p className="rl-page-subtitle">
            Help City Public Works identify road hazards and reduce false alerts caused by shadows, patches, and manhole covers.
          </p>
        </div>
      </div>

      {isolationNotice && <Callout tone="info" title="Staging & Safety Notice">{isolationNotice}</Callout>}

      <div className="rl-tabs" role="tablist">
        <button type="button" role="tab" aria-selected={activeTab === 'upload'} className={`rl-tab ${activeTab === 'upload' ? 'active' : ''}`} onClick={() => setActiveTab('upload')}>
          1. Submit Footage & Consent
        </button>
        <button type="button" role="tab" aria-selected={activeTab === 'label'} className={`rl-tab ${activeTab === 'label' ? 'active' : ''}`} onClick={() => setActiveTab('label')}>
          2. Guided Labeling & Privacy Blur ({contributions.length})
        </button>
        <button type="button" role="tab" aria-selected={activeTab === 'guide'} className={`rl-tab ${activeTab === 'guide' ? 'active' : ''}`} onClick={() => setActiveTab('guide')}>
          Visual Guide & Practice Quiz
        </button>
      </div>

      {activeTab === 'guide' && (
        <div>
          <div className="rl-grid-2" style={{ marginBottom: 16 }}>
            <div className="rl-card">
              <h2 className="rl-section-title">What Makes a True Pothole vs Look-alike?</h2>
              <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 10 }}>
                <div style={{ border: '1px solid var(--rl-success-border)', background: 'var(--rl-success-bg)', padding: 10, borderRadius: 6 }}>
                  <strong style={{ color: 'var(--rl-success)' }}>True Pothole</strong>
                  <p style={{ fontSize: 12, margin: '4px 0 0' }}>
                    Broken asphalt perimeter with exposed gravel/aggregate depth crater and jagged edges.
                  </p>
                </div>
                <div style={{ border: '1px solid var(--rl-border)', background: 'var(--rl-surface-muted)', padding: 10, borderRadius: 6 }}>
                  <strong>Tree / Pole Shadow</strong>
                  <p style={{ fontSize: 12, margin: '4px 0 0' }}>
                    Dark patch without recessed rim walls, extending across lane lines or curbs.
                  </p>
                </div>
                <div style={{ border: '1px solid var(--rl-border)', background: 'var(--rl-surface-muted)', padding: 10, borderRadius: 6 }}>
                  <strong>Repaired Asphalt Patch</strong>
                  <p style={{ fontSize: 12, margin: '4px 0 0' }}>
                    Dark rectangular fill flush with road grade, sealed seam perimeter, no open cavity.
                  </p>
                </div>
                <div style={{ border: '1px solid var(--rl-border)', background: 'var(--rl-surface-muted)', padding: 10, borderRadius: 6 }}>
                  <strong>Manhole / Drain Cover</strong>
                  <p style={{ fontSize: 12, margin: '4px 0 0' }}>
                    Circular or framed utility hardware with symmetric cast ring.
                  </p>
                </div>
              </div>
            </div>

            <div className="rl-card">
              <h2 className="rl-section-title">
                <HelpCircle size={15} style={{ verticalAlign: 'middle', marginRight: 6 }} />
                Quick Recognition Check
              </h2>
              <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
                {PRACTICE_CASES.map((q) => {
                  const ans = quizAnswers[q.id];
                  const isCorrect = ans === q.correct;
                  return (
                    <div key={q.id} style={{ padding: 10, border: '1px solid var(--rl-border)', borderRadius: 6 }}>
                      <div style={{ fontSize: 13, fontWeight: 500, marginBottom: 6 }}>{q.title}</div>
                      <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
                        {CONTRIBUTOR_CATEGORIES.map((c) => (
                          <button
                            key={c.value}
                            type="button"
                            className={`rl-btn rl-btn-sm ${ans === c.value ? 'rl-btn-primary' : ''}`}
                            onClick={() => setQuizAnswers((prev) => ({ ...prev, [q.id]: c.value }))}
                          >
                            {c.label}
                          </button>
                        ))}
                      </div>
                      {ans && (
                        <div style={{ marginTop: 6, fontSize: 12, color: isCorrect ? 'var(--rl-success)' : 'var(--rl-critical)' }}>
                          {isCorrect ? 'Correct: ' : 'Try again — '}
                          {q.explanation}
                        </div>
                      )}
                    </div>
                  );
                })}
              </div>
            </div>
          </div>
        </div>
      )}

      {activeTab === 'upload' && (
        <div className="rl-grid-2">
          <form className="rl-card" onSubmit={handleUpload}>
            <h2 className="rl-section-title">Upload Road Photo or Clip</h2>
            <div className="rl-field">
              <label htmlFor="c-title">Report Summary *</label>
              <input
                id="c-title"
                className="rl-input"
                required
                placeholder="e.g. Right-lane crater near Mason & Monroe intersection"
                value={title}
                onChange={(e) => setTitle(e.target.value)}
              />
            </div>
            <div className="rl-field">
              <label htmlFor="c-road">Street / Intersection *</label>
              <input
                id="c-road"
                className="rl-input"
                required
                placeholder="e.g. W Mason St, Green Bay"
                value={roadName}
                onChange={(e) => setRoadName(e.target.value)}
              />
            </div>
            <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 10 }}>
              <div className="rl-field">
                <label htmlFor="c-lat">Approximate Latitude (Optional)</label>
                <input id="c-lat" type="number" step="any" className="rl-input" placeholder="44.5133" value={gpsLat} onChange={(e) => setGpsLat(e.target.value)} />
              </div>
              <div className="rl-field">
                <label htmlFor="c-lon">Approximate Longitude (Optional)</label>
                <input id="c-lon" type="number" step="any" className="rl-input" placeholder="-88.0133" value={gpsLon} onChange={(e) => setGpsLon(e.target.value)} />
              </div>
            </div>
            <div className="rl-field">
              <label htmlFor="c-file">Road Photo (.jpg, .png) or Dashcam Video (.mp4, .mov) *</label>
              <input
                id="c-file"
                type="file"
                accept=".jpg,.jpeg,.png,.webp,.mp4,.mov,.avi"
                onChange={(e) => setSelectedFile(e.target.files?.[0] || null)}
                required
              />
            </div>
            <div className="rl-field">
              <label htmlFor="c-ret">Retention Preference</label>
              <select id="c-ret" className="rl-select" value={retentionDays} onChange={(e) => setRetentionDays(e.target.value)}>
                <option value="30">30 days after review</option>
                <option value="90">90 days after review (Recommended)</option>
                <option value="365">1 year municipal research archive</option>
              </select>
            </div>
            <div className="rl-field">
              <label htmlFor="c-notes">Road Notes</label>
              <textarea id="c-notes" className="rl-textarea" value={notes} onChange={(e) => setNotes(e.target.value)} placeholder="Direction of travel, lane, visibility notes..." />
            </div>

            <label style={{ display: 'flex', alignItems: 'flex-start', gap: 8, fontSize: 12, marginBottom: 14, color: 'var(--rl-text-secondary)' }}>
              <input type="checkbox" checked={consent} onChange={(e) => setConsent(e.target.checked)} style={{ marginTop: 2 }} />
              <span>
                I confirm I recorded this footage safely as a passenger/parked observer or mounted camera, consent to staged municipal inspection review, and understand license plates will be masked before review publication.
              </span>
            </label>

            <button type="submit" className="rl-btn rl-btn-primary" disabled={uploading}>
              <Upload size={14} /> {uploading ? 'Uploading...' : 'Stage Upload & Label Defect'}
            </button>
          </form>

          <div className="rl-card">
            <h2 className="rl-section-title">Your Staged Submissions ({contributions.length})</h2>
            {contributions.length ? (
              <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
                {contributions.map((c) => (
                  <div
                    key={c.contribution_id}
                    style={{
                      padding: 10,
                      border: '1px solid var(--rl-border)',
                      borderRadius: 6,
                      display: 'flex',
                      alignItems: 'center',
                      justifyContent: 'space-between',
                      gap: 10,
                    }}
                  >
                    <div>
                      <div style={{ fontWeight: 600 }}>{c.title}</div>
                      <div style={{ fontSize: 12, color: 'var(--rl-text-secondary)' }}>
                        {c.road_name} · {c.contributor_boxes.length} defect box(es) ·{' '}
                        {c.redacted_filepath ? 'Redacted copy ready' : 'Unredacted draft'}
                      </div>
                      {c.reviewer_feedback && (
                        <div style={{ fontSize: 12, color: 'var(--rl-navy)', marginTop: 4 }}>
                          Reviewer feedback: {c.reviewer_feedback}
                        </div>
                      )}
                    </div>
                    <div style={{ display: 'flex', gap: 6, alignItems: 'center' }}>
                      <StatusBadge status={c.status} />
                      <button
                        type="button"
                        className="rl-btn rl-btn-sm"
                        onClick={() => {
                          selectContribution(c);
                          setActiveTab('label');
                        }}
                      >
                        <Eye size={13} /> Open
                      </button>
                      {c.status !== 'approved' && (
                        <button
                          type="button"
                          className="rl-icon-btn"
                          onClick={() => handleDelete(c.contribution_id)}
                          aria-label={`Delete ${c.title}`}
                        >
                          <Trash2 size={14} />
                        </button>
                      )}
                    </div>
                  </div>
                ))}
              </div>
            ) : (
              <div style={{ fontSize: 13, color: 'var(--rl-text-secondary)' }}>
                No public submissions staged yet. Upload a road photo or short dashcam clip on the left to begin.
              </div>
            )}
          </div>
        </div>
      )}

      {activeTab === 'label' && (
        <div className="rl-card">
          {!activeContrib ? (
            <div style={{ fontSize: 13, color: 'var(--rl-text-secondary)' }}>
              Upload or select a submission first to label potholes, confusing look-alikes, and license plate redactions.
            </div>
          ) : (
            <div>
              <div className="rl-card-head" style={{ flexWrap: 'wrap' }}>
                <div>
                  <strong>{activeContrib.title}</strong> · {activeContrib.road_name}{' '}
                  <StatusBadge status={activeContrib.status} />
                </div>
                <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
                  <button type="button" className="rl-btn rl-btn-sm" aria-pressed={mode === 'draw'} onClick={() => setMode('draw')}>
                    <Square size={13} /> Draw Box
                  </button>
                  <button type="button" className="rl-btn rl-btn-sm" aria-pressed={mode === 'redact'} onClick={() => setMode('redact')}>
                    <Shield size={13} /> Blur Plate
                  </button>
                  <select className="rl-select" style={{ width: 190 }} value={activeCategory} onChange={(e) => { setActiveCategory(e.target.value); setMode('draw'); }} aria-label="Label class">
                    {CONTRIBUTOR_CATEGORIES.map((c) => (
                      <option key={c.value} value={c.value}>
                        {c.label}
                      </option>
                    ))}
                  </select>
                  <button type="button" className="rl-btn rl-btn-sm" onClick={handleAutoDetectPlates}>
                    Auto-Suggest Plates
                  </button>
                  <button type="button" className="rl-btn rl-btn-sm" onClick={handleSaveRedactions} disabled={!masks.length}>
                    Save Redactions ({masks.length})
                  </button>
                </div>
              </div>

              {activeContrib.media_type === 'image' ? (
                <div style={{ height: 420, borderRadius: 6, overflow: 'hidden', border: '1px solid var(--rl-border)' }}>
                  <AnnotationCanvas
                    ref={canvasRef}
                    imageUrl={`/api/media/contribution/${encodeURIComponent(activeContrib.contribution_id)}?role=${role}`}
                    imageAvailable
                    imageWidth={imgDims.w}
                    imageHeight={imgDims.h}
                    boxes={boxes}
                    onChangeBoxes={(b) => setBoxes(b)}
                    selectedBoxId={selectedBoxId}
                    onSelectBoxId={setSelectedBoxId}
                    mode={mode}
                    onChangeMode={setMode}
                    activeCategory={activeCategory}
                    redactionMasks={masks}
                    onChangeRedactionMasks={setMasks}
                    selectedMaskId={selectedMaskId}
                    onSelectMaskId={setSelectedMaskId}
                  />
                </div>
              ) : (
                <video controls style={{ width: '100%', maxHeight: 380, background: '#0B1220', borderRadius: 6 }} src={`/api/media/contribution/${encodeURIComponent(activeContrib.contribution_id)}?role=${role}`} />
              )}

              <div className="rl-grid-2" style={{ marginTop: 14 }}>
                <div>
                  <label style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: 13, marginBottom: 6 }}>
                    <input type="checkbox" checked={uncertain} onChange={(e) => setUncertain(e.target.checked)} />
                    I am unsure whether this is a real pothole or look-alike
                  </label>
                  <label style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: 13, marginBottom: 8 }}>
                    <input type="checkbox" checked={unsuitable} onChange={(e) => setUnsuitable(e.target.checked)} />
                    Road surface is obscured by glare, motion blur, or traffic
                  </label>
                  <textarea className="rl-textarea" placeholder="Describe lane position or nearby landmarks..." value={labelNotes} onChange={(e) => setLabelNotes(e.target.value)} />
                </div>

                <div style={{ display: 'flex', flexDirection: 'column', justifyContent: 'space-between' }}>
                  <div style={{ fontSize: 12, color: 'var(--rl-text-secondary)' }}>
                    Drawn boxes: <strong>{boxes.length}</strong> · Privacy masks: <strong>{masks.length}</strong>. When ready, submit so municipal inspectors can review your report.
                  </div>
                  <div style={{ display: 'flex', gap: 8, marginTop: 12, flexWrap: 'wrap' }}>
                    <button type="button" className="rl-btn" onClick={handleSaveContributionLabels}>
                      Save Draft
                    </button>
                    <button type="button" className="rl-btn rl-btn-primary" onClick={handleSubmitForReview}>
                      <Send size={14} /> Submit for Municipal Review
                    </button>
                  </div>
                </div>
              </div>
              {activeContrib.status === 'submitted' && (
                <div style={{ marginTop: 10 }}>
                  <Callout tone="success" title="Submitted cleanly">
                    <CheckCircle2 size={14} style={{ verticalAlign: 'middle', marginRight: 4 }} />
                    Municipal reviewers can now inspect this submission in their Contributor Review Queue.
                  </Callout>
                </div>
              )}
            </div>
          )}
        </div>
      )}
    </div>
  );
}
