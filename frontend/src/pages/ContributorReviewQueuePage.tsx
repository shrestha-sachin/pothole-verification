import { useCallback, useEffect, useState } from 'react';
import { Check, MessageSquareWarning, Trash2, Users, X } from 'lucide-react';
import { api } from '../api/client';
import { Callout, EmptyState, ProvenanceTag, StatusBadge } from '../components/ui';
import type { ContributionRecord, WorkspaceRole } from '../types/platform';

export function ContributorReviewQueuePage({
  role,
  notify,
}: {
  role: WorkspaceRole;
  notify: (msg: string, isError?: boolean) => void;
}) {
  const [items, setItems] = useState<ContributionRecord[]>([]);
  const [notice, setNotice] = useState('');
  const [statusFilter, setStatusFilter] = useState('all');
  const [selected, setSelected] = useState<ContributionRecord | null>(null);
  const [feedback, setFeedback] = useState('');

  const load = useCallback(async () => {
    try {
      const res = await api.listContributions(role, statusFilter);
      setItems(res.contributions);
      setNotice(res.isolation_notice);
      if (res.contributions.length && (!selected || !res.contributions.some((x) => x.contribution_id === selected.contribution_id))) {
        setSelected(res.contributions[0]);
      } else if (!res.contributions.length) {
        setSelected(null);
      }
    } catch (err) {
      notify(err instanceof Error ? err.message : 'Unable to load contributor queue', true);
    }
  }, [notify, role, selected, statusFilter]);

  useEffect(() => {
    load();
  }, [load]);

  const dispose = async (status: 'approved' | 'returned' | 'rejected') => {
    if (!selected) return;
    try {
      const res = await api.reviewContribution(role, selected.contribution_id, {
        status,
        reviewer_feedback: feedback,
      });
      setSelected(res.contribution);
      setFeedback('');
      load();
      notify(`Updated contribution ${selected.contribution_id} to "${status}".`);
    } catch (err) {
      notify(err instanceof Error ? err.message : 'Review update failed', true);
    }
  };

  const remove = async (cid: string) => {
    try {
      await api.deleteContribution(role, cid);
      load();
      notify('Removed contribution from staging queue.');
    } catch (err) {
      notify(err instanceof Error ? err.message : 'Delete failed', true);
    }
  };

  return (
    <div>
      <div className="rl-page-head">
        <div>
          <h1 className="rl-page-title">Public Contribution Review Queue</h1>
          <p className="rl-page-subtitle">
            Inspect community-submitted road imagery, verify privacy masks, and approve or return submissions with constructive notes.
          </p>
        </div>
        <select
          className="rl-select"
          style={{ width: 180 }}
          value={statusFilter}
          onChange={(e) => setStatusFilter(e.target.value)}
          aria-label="Filter contribution status"
        >
          <option value="all">All Submissions</option>
          <option value="submitted">Submitted (Pending)</option>
          <option value="approved">Approved</option>
          <option value="returned">Returned for Edits</option>
          <option value="rejected">Rejected</option>
          <option value="draft">Drafts</option>
        </select>
      </div>

      {notice && <Callout tone="info" title="Dataset Isolation Protection">{notice}</Callout>}

      {items.length === 0 ? (
        <EmptyState
          icon={<Users size={20} />}
          title="No public contributions in this queue"
          description="Public road submissions appear here when uploaded via the Public Contributor workspace."
        />
      ) : (
        <div className="rl-grid-2">
          <div className="rl-card">
            <h2 className="rl-section-title">Submissions ({items.length})</h2>
            <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
              {items.map((item) => (
                <div
                  key={item.contribution_id}
                  onClick={() => setSelected(item)}
                  style={{
                    padding: 10,
                    border: `1px solid ${selected?.contribution_id === item.contribution_id ? 'var(--rl-blue)' : 'var(--rl-border)'}`,
                    borderRadius: 6,
                    cursor: 'pointer',
                    background: selected?.contribution_id === item.contribution_id ? 'var(--rl-blue-soft)' : 'var(--rl-surface)',
                  }}
                >
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                    <strong>{item.title}</strong>
                    <StatusBadge status={item.status} />
                  </div>
                  <div style={{ fontSize: 12, color: 'var(--rl-text-secondary)', marginTop: 2 }}>
                    {item.road_name} · {item.contributor_boxes.length} defect(s) · {item.negative_regions.length} look-alike(s)
                  </div>
                </div>
              ))}
            </div>
          </div>

          {selected && (
            <div className="rl-card">
              <div className="rl-card-head">
                <div>
                  <h2 className="rl-section-title" style={{ margin: 0 }}>
                    {selected.title}
                  </h2>
                  <div style={{ fontSize: 12, color: 'var(--rl-text-secondary)' }}>
                    {selected.road_name} · Contributor: {selected.contributor_label}
                  </div>
                </div>
                <StatusBadge status={selected.status} />
              </div>

              <div style={{ marginBottom: 12, background: '#0B1220', borderRadius: 6, overflow: 'hidden' }}>
                {selected.media_type === 'video' ? (
                  <video controls style={{ width: '100%', maxHeight: 280 }} src={`/api/media/contribution/${encodeURIComponent(selected.contribution_id)}?role=${role}`} />
                ) : (
                  <img
                    src={`/api/media/contribution/${encodeURIComponent(selected.contribution_id)}?redacted=1&role=${role}`}
                    alt={selected.title}
                    style={{ width: '100%', maxHeight: 280, objectFit: 'contain', display: 'block' }}
                  />
                )}
              </div>

              <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap', marginBottom: 12, fontSize: 12 }}>
                <ProvenanceTag provenance={selected.location_provenance} />
                <span className="rl-badge">Consent: {selected.consent_accepted ? 'Confirmed' : 'Missing'}</span>
                <span className="rl-badge">
                  Redaction: {selected.redacted_filepath ? 'Redacted copy saved' : 'Not redacted yet'}
                </span>
              </div>

              <div className="rl-field">
                <label htmlFor="rev-fb">Reviewer Feedback (shared with contributor)</label>
                <textarea
                  id="rev-fb"
                  className="rl-textarea"
                  value={feedback}
                  onChange={(e) => setFeedback(e.target.value)}
                  placeholder="Optional guidance if returning or clarifying boxes..."
                />
              </div>

              <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
                <button type="button" className="rl-btn rl-btn-primary" onClick={() => dispose('approved')}>
                  <Check size={14} /> Approve Submission
                </button>
                <button type="button" className="rl-btn" onClick={() => dispose('returned')}>
                  <MessageSquareWarning size={14} /> Return for Edits
                </button>
                <button type="button" className="rl-btn rl-btn-danger-outline" onClick={() => dispose('rejected')}>
                  <X size={14} /> Reject
                </button>
                <button type="button" className="rl-btn rl-btn-sm" style={{ marginLeft: 'auto' }} onClick={() => remove(selected.contribution_id)}>
                  <Trash2 size={13} /> Delete
                </button>
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
