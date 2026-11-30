import React from 'react';
import { AlertCircle, CheckCircle2, Info, AlertTriangle } from 'lucide-react';

export function StatusBadge({
  status,
  label,
}: {
  status: string;
  label?: string;
}) {
  const normalized = (status || '').toLowerCase();
  let variant = 'rl-badge';
  if (
    ['confirmed', 'reviewed', 'approved', 'completed', 'done', 'resolved', 'closed', 'extracted_gps'].includes(
      normalized,
    )
  ) {
    variant = 'rl-badge rl-badge-success';
  } else if (
    [
      'unreviewed',
      'uncertain',
      'queued',
      'running',
      'in_review',
      'returned',
      'inspection_scheduled',
      'maintenance_scheduled',
      'in_progress',
      'vehicle_approximate',
      'manual_entry',
      'estimated_defect',
      'flag_grouping',
    ].includes(normalized)
  ) {
    variant = 'rl-badge rl-badge-warning';
  } else if (['rejected', 'failed', 'critical', 'high', 'unsuitable'].includes(normalized)) {
    variant = 'rl-badge rl-badge-critical';
  } else if (['draft', 'submitted', 'experimental', 'medium'].includes(normalized)) {
    variant = 'rl-badge rl-badge-info';
  }

  const text = label || (status || 'unknown').replaceAll('_', ' ');
  return <span className={variant}>{text}</span>;
}

export function Callout({
  tone = 'info',
  title,
  children,
}: {
  tone?: 'info' | 'warning' | 'critical' | 'success';
  title?: string;
  children: React.ReactNode;
}) {
  const Icon =
    tone === 'success'
      ? CheckCircle2
      : tone === 'warning'
        ? AlertTriangle
        : tone === 'critical'
          ? AlertCircle
          : Info;
  return (
    <div className={`rl-alert rl-alert-${tone}`} role={tone === 'critical' ? 'alert' : 'note'}>
      <Icon size={16} style={{ flexShrink: 0, marginTop: 2 }} aria-hidden="true" />
      <div style={{ minWidth: 0, flex: 1 }}>
        {title && <div style={{ fontWeight: 600, marginBottom: 2 }}>{title}</div>}
        <div>{children}</div>
      </div>
    </div>
  );
}

export function EmptyState({
  icon,
  title,
  description,
  action,
}: {
  icon: React.ReactNode;
  title: string;
  description: string;
  action?: React.ReactNode;
}) {
  return (
    <div
      className="rl-card"
      style={{
        textAlign: 'center',
        padding: '32px 20px',
        display: 'flex',
        flexDirection: 'column',
        alignItems: 'center',
        gap: 10,
      }}
    >
      <div
        style={{
          width: 40,
          height: 40,
          borderRadius: 8,
          background: 'var(--rl-surface-muted)',
          color: 'var(--rl-navy)',
          display: 'inline-flex',
          alignItems: 'center',
          justifyContent: 'center',
        }}
        aria-hidden="true"
      >
        {icon}
      </div>
      <div style={{ fontWeight: 600, fontSize: 15, color: 'var(--rl-text-primary)' }}>{title}</div>
      <div style={{ maxWidth: 480, fontSize: 13, color: 'var(--rl-text-secondary)' }}>{description}</div>
      {action && <div style={{ marginTop: 4 }}>{action}</div>}
    </div>
  );
}

export function ProvenanceTag({ provenance }: { provenance: string }) {
  const map: Record<string, { label: string; tone: string }> = {
    extracted_gps: { label: 'Extracted GPS', tone: 'rl-badge-success' },
    manual_entry: { label: 'Manual Pin Entry', tone: 'rl-badge-info' },
    vehicle_approximate: { label: 'Vehicle Approximate', tone: 'rl-badge-warning' },
    estimated_defect: { label: 'Estimated Defect Pos.', tone: 'rl-badge-warning' },
    unknown: { label: 'Location Unspecified', tone: '' },
  };
  const info = map[provenance] || map.unknown;
  return <span className={`rl-badge ${info.tone}`}>{info.label}</span>;
}

export function formatMs(ms: number | null | undefined): string {
  if (ms === null || ms === undefined || Number.isNaN(ms)) return '—';
  const totalSec = Math.max(0, ms / 1000);
  const mins = Math.floor(totalSec / 60);
  const secs = (totalSec % 60).toFixed(1).padStart(4, '0');
  return `${mins}:${secs}`;
}

export function formatPct(val: number | null | undefined, digits = 1): string {
  if (val === null || val === undefined || Number.isNaN(val)) return '—';
  return `${(val * 100).toFixed(digits)}%`;
}

export function safeJsonParse<T>(raw: string | null | undefined, fallback: T): T {
  if (!raw) return fallback;
  try {
    return JSON.parse(raw) as T;
  } catch {
    return fallback;
  }
}
