import React, { useEffect, useMemo, useState } from 'react';
import {
  Activity,
  BarChart3,
  CheckSquare,
  ChevronRight,
  Cpu,
  Database as DbIcon,
  FileText,
  FlaskConical,
  GraduationCap,
  HelpCircle,
  LayoutDashboard,
  Map as MapIcon,
  Menu,
  PanelLeftClose,
  PanelLeftOpen,
  PenTool,
  Search,
  Settings,
  ShieldCheck,
  Sliders,
  UploadCloud,
  Users,
  Video,
  X,
} from 'lucide-react';
import type { WorkspaceBootstrap, WorkspaceRole } from '../types/platform';

export type NavPageId =
  | 'home'
  | 'overview'
  | 'inspections'
  | 'reports'
  | 'map'
  | 'annotate'
  | 'contributor-review'
  | 'contributions'
  | 'research-dataset'
  | 'research-models'
  | 'research-experiments'
  | 'research-evaluate'
  | 'research-hard-negatives'
  | 'admin-config'
  | 'admin-data'
  | 'admin-system';

export interface NavItem {
  id: NavPageId;
  label: string;
  section: 'Symposium' | 'Operations' | 'Contributions' | 'Research' | 'Administration';
  icon: React.ReactNode;
  capability: string;
  badge?: number | string;
}

export const ROLE_LABELS: Record<WorkspaceRole, string> = {
  public_contributor: 'Public Contributor (Prototype)',
  municipal_inspector: 'Municipal Inspector (Prototype)',
  research_admin: 'Research Admin (Prototype)',
};

export function AppShell({
  role,
  onChangeRole,
  bootstrap,
  activePage,
  onNavigate,
  pendingReportsCount,
  pendingContributionsCount,
  presentationMode = false,
  toasts,
  onDismissToast,
  children,
}: {
  role: WorkspaceRole;
  onChangeRole: (role: WorkspaceRole) => void;
  bootstrap: WorkspaceBootstrap | null;
  activePage: NavPageId;
  onNavigate: (page: NavPageId) => void;
  pendingReportsCount?: number;
  pendingContributionsCount?: number;
  presentationMode?: boolean;
  toasts: Array<{ id: number; message: string; isError?: boolean }>;
  onDismissToast: (id: number) => void;
  children: React.ReactNode;
}) {
  const [collapsed, setCollapsed] = useState(false);
  const [mobileOpen, setMobileOpen] = useState(false);
  const [bannerDismissed, setBannerDismissed] = useState(false);
  const [helpOpen, setHelpOpen] = useState(false);
  const [searchOpen, setSearchOpen] = useState(false);
  const [searchQuery, setSearchQuery] = useState('');

  const caps = useMemo(() => new Set(bootstrap?.capabilities || []), [bootstrap]);

  const navItems: NavItem[] = useMemo(
    () => [
      {
        id: 'home',
        label: 'Research Overview',
        section: 'Symposium',
        icon: <GraduationCap size={16} />,
        capability: 'always_visible',
      },
      {
        id: 'overview',
        label: 'Operations Overview',
        section: 'Operations',
        icon: <LayoutDashboard size={16} />,
        capability: 'view_operations',
      },
      {
        id: 'inspections',
        label: 'Field Inspections',
        section: 'Operations',
        icon: <Video size={16} />,
        capability: 'view_operations',
      },
      {
        id: 'reports',
        label: 'Inspection Reports',
        section: 'Operations',
        icon: <FileText size={16} />,
        capability: 'view_operations',
        badge: pendingReportsCount && pendingReportsCount > 0 ? pendingReportsCount : undefined,
      },
      {
        id: 'map',
        label: 'Infrastructure Map',
        section: 'Operations',
        icon: <MapIcon size={16} />,
        capability: 'view_public_map',
      },
      {
        id: 'annotate',
        label: 'Annotation Studio',
        section: 'Operations',
        icon: <PenTool size={16} />,
        capability: 'annotate_studio',
      },
      {
        id: 'contributions',
        label: 'Contributor Portal',
        section: 'Contributions',
        icon: <UploadCloud size={16} />,
        capability: 'submit_contribution',
      },
      {
        id: 'contributor-review',
        label: 'Contributor Review Queue',
        section: 'Contributions',
        icon: <Users size={16} />,
        capability: 'review_contributions',
        badge: pendingContributionsCount && pendingContributionsCount > 0 ? pendingContributionsCount : undefined,
      },
      {
        id: 'research-dataset',
        label: 'Dataset Explorer',
        section: 'Research',
        icon: <DbIcon size={16} />,
        capability: 'view_research',
      },
      {
        id: 'research-models',
        label: 'Model Registry',
        section: 'Research',
        icon: <Cpu size={16} />,
        capability: 'view_research',
      },
      {
        id: 'research-experiments',
        label: 'Experiments A-E',
        section: 'Research',
        icon: <FlaskConical size={16} />,
        capability: 'view_research',
      },
      {
        id: 'research-evaluate',
        label: 'Policy A/B/C Evaluation',
        section: 'Research',
        icon: <BarChart3 size={16} />,
        capability: 'evaluate_models',
      },
      {
        id: 'research-hard-negatives',
        label: 'Hard-Negative Staging',
        section: 'Research',
        icon: <CheckSquare size={16} />,
        capability: 'view_research',
      },
      {
        id: 'admin-config',
        label: 'Model Configuration',
        section: 'Administration',
        icon: <Sliders size={16} />,
        capability: 'manage_system_settings',
      },
      {
        id: 'admin-data',
        label: 'Data & Split Governance',
        section: 'Administration',
        icon: <Settings size={16} />,
        capability: 'manage_datasets',
      },
      {
        id: 'admin-system',
        label: 'Privacy & System Audit',
        section: 'Administration',
        icon: <ShieldCheck size={16} />,
        capability: 'manage_system_settings',
      },
    ],
    [pendingContributionsCount, pendingReportsCount],
  );

  const visibleNav = useMemo(
    () => navItems.filter((item) => item.capability === 'always_visible' || caps.has(item.capability)),
    [navItems, caps],
  );
  const sections: Array<NavItem['section']> = ['Symposium', 'Operations', 'Contributions', 'Research', 'Administration'];
  const currentItem = navItems.find((n) => n.id === activePage) || visibleNav[0];
  const hideChrome = presentationMode && activePage === 'home';

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        setSearchOpen((prev) => !prev);
      } else if (e.key === 'Escape' && searchOpen) {
        setSearchOpen(false);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [searchOpen]);

  const filteredQuickTargets = visibleNav.filter((item) =>
    `${item.label} ${item.section}`.toLowerCase().includes(searchQuery.trim().toLowerCase()),
  );

  return (
    <div className={`rl-shell ${activePage === 'annotate' ? 'studio-mode' : ''}`}>
      <a href="#main-content" className="skip-link">
        Skip to main content
      </a>

      {!hideChrome && (
      <aside className={`rl-sidebar ${collapsed ? 'collapsed' : ''} ${mobileOpen ? 'mobile-open' : ''}`} aria-label="Primary navigation">
        <div className="rl-brand">
          <div className="rl-brand-mark">
            <Activity size={20} color="#60A5FA" aria-hidden="true" />
            {!collapsed && (
              <div>
                RoadLens Municipal
                <span className="rl-brand-sub">Road Defect Intelligence</span>
              </div>
            )}
          </div>
          <button
            type="button"
            className="rl-icon-btn"
            style={{ background: 'transparent', borderColor: 'rgba(255,255,255,0.16)', color: '#CBD5E1' }}
            onClick={() => setCollapsed((c) => !c)}
            aria-label={collapsed ? 'Expand sidebar' : 'Collapse sidebar'}
            title={collapsed ? 'Expand navigation' : 'Collapse navigation'}
          >
            {collapsed ? <PanelLeftOpen size={15} /> : <PanelLeftClose size={15} />}
          </button>
        </div>

        <nav className="rl-nav-scroll">
          {sections.map((section) => {
            const items = visibleNav.filter((i) => i.section === section);
            if (!items.length) return null;
            return (
              <div className="rl-nav-group" key={section}>
                {!collapsed && <div className="rl-nav-group-label">{section}</div>}
                {items.map((item) => (
                  <button
                    key={item.id}
                    type="button"
                    className={`rl-nav-item ${activePage === item.id ? 'active' : ''}`}
                    onClick={() => {
                      onNavigate(item.id);
                      setMobileOpen(false);
                    }}
                    aria-current={activePage === item.id ? 'page' : undefined}
                    title={collapsed ? item.label : undefined}
                  >
                    <span aria-hidden="true" style={{ display: 'inline-flex', flexShrink: 0 }}>
                      {item.icon}
                    </span>
                    {!collapsed && <span>{item.label}</span>}
                    {!collapsed && item.badge !== undefined && <span className="rl-nav-badge">{item.badge}</span>}
                  </button>
                ))}
              </div>
            );
          })}
        </nav>

        {!collapsed && (
          <div className="rl-sidebar-footer">
            <div>Green Bay Capstone Platform</div>
            <div style={{ color: '#CBD5E1', marginTop: 2 }}>Compute: {bootstrap?.device || 'cpu'}</div>
          </div>
        )}
      </aside>
      )}

      <div className="rl-main-wrap">
        {!hideChrome && (
        <header className="rl-header">
          <div style={{ display: 'flex', alignItems: 'center', gap: 10, minWidth: 0 }}>
            <button
              type="button"
              className="rl-icon-btn"
              onClick={() => setMobileOpen((m) => !m)}
              aria-label="Toggle navigation menu"
            >
              <Menu size={16} />
            </button>
            <div className="rl-breadcrumbs" aria-label="Breadcrumb">
              <span>{currentItem?.section || 'Platform'}</span>
              <ChevronRight size={14} aria-hidden="true" />
              <strong>{currentItem?.label || 'Workspace'}</strong>
            </div>
          </div>

          <div className="rl-header-actions">
            <button
              type="button"
              className="rl-btn rl-btn-sm"
              onClick={() => setSearchOpen(true)}
              title="Quick navigation (Ctrl/Cmd+K)"
            >
              <Search size={14} aria-hidden="true" />
              <span>Quick Jump</span>
              <kbd className="rl-kbd rl-kbd-light">Ctrl K</kbd>
            </button>

            <label className="rl-workspace-pill">
              <span style={{ color: 'var(--rl-text-secondary)' }}>Workspace:</span>
              <select
                aria-label="Workspace Role Switcher"
                value={role}
                onChange={(e) => onChangeRole(e.target.value as WorkspaceRole)}
              >
                <option value="public_contributor">{ROLE_LABELS.public_contributor}</option>
                <option value="municipal_inspector">{ROLE_LABELS.municipal_inspector}</option>
                <option value="research_admin">{ROLE_LABELS.research_admin}</option>
              </select>
            </label>

            <button
              type="button"
              className="rl-icon-btn"
              onClick={() => setHelpOpen(true)}
              aria-label="Platform methodology and workflow guide"
              title="Workflow guide & methodology"
            >
              <HelpCircle size={16} />
            </button>
          </div>
        </header>
        )}

        {!hideChrome && !bannerDismissed && (
          <div className="rl-proto-banner">
            <span>
              <strong>Local Prototype Workspace Mode (No Auth):</strong> Switching roles previews capability boundaries enforced by the local API server. All inference outputs require human verification and 2D detection confidence does not measure physical depth or structural severity.
            </span>
            <button
              type="button"
              className="rl-btn rl-btn-sm"
              onClick={() => setBannerDismissed(true)}
              aria-label="Dismiss prototype banner"
            >
              Dismiss
            </button>
          </div>
        )}

        <main
          id="main-content"
          className={`rl-content ${activePage === 'annotate' ? 'studio-full' : ''}`}
          style={hideChrome ? { padding: 0, maxWidth: '100%' } : undefined}
          tabIndex={-1}
        >
          {children}
        </main>
      </div>

      {searchOpen && (
        <div className="rl-modal-backdrop" role="dialog" aria-modal="true" aria-label="Quick navigation">
          <div className="rl-modal">
            <div className="rl-card-head">
              <strong>Jump to workspace section</strong>
              <button type="button" className="rl-icon-btn" onClick={() => setSearchOpen(false)} aria-label="Close quick jump">
                <X size={16} />
              </button>
            </div>
            <input
              type="search"
              className="rl-input"
              placeholder="Filter pages (e.g. Annotation, Reports, Map, Experiments)..."
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              autoFocus
            />
            <div style={{ marginTop: 10, display: 'flex', flexDirection: 'column', gap: 4 }}>
              {filteredQuickTargets.map((item) => (
                <button
                  key={item.id}
                  type="button"
                  className="rl-btn"
                  style={{ justifyContent: 'space-between' }}
                  onClick={() => {
                    onNavigate(item.id);
                    setSearchOpen(false);
                    setSearchQuery('');
                  }}
                >
                  <span style={{ display: 'inline-flex', alignItems: 'center', gap: 8 }}>
                    {item.icon}
                    {item.label}
                  </span>
                  <span style={{ fontSize: 12, color: 'var(--rl-text-secondary)' }}>{item.section}</span>
                </button>
              ))}
            </div>
          </div>
        </div>
      )}

      {helpOpen && (
        <div className="rl-modal-backdrop" role="dialog" aria-modal="true" aria-label="Methodology and role guide">
          <div className="rl-modal">
            <div className="rl-card-head">
              <strong>Methodology & Operational Safeguards</strong>
              <button type="button" className="rl-icon-btn" onClick={() => setHelpOpen(false)} aria-label="Close help">
                <X size={16} />
              </button>
            </div>
            <div style={{ fontSize: 13, color: 'var(--rl-text-secondary)', display: 'flex', flexDirection: 'column', gap: 10 }}>
              <div>
                <strong style={{ color: 'var(--rl-text-primary)' }}>Verification Policy (A / B / C):</strong>{' '}
                Policy A tracks single-frame raw detector alerts; Policy B applies persistent multi-frame BoT-SORT tracking; Policy C combines tracking with MobileNetV3-Small visual verification when verifier weights are configured.
              </div>
              <div>
                <strong style={{ color: 'var(--rl-text-primary)' }}>Human-in-the-Loop Decisions:</strong>{' '}
                Detector confidence scores indicate model match likelihood only—never physical pavement depth, diameter, or repair urgency. Maintenance status and priority remain exclusively human-assigned.
              </div>
              <div>
                <strong style={{ color: 'var(--rl-text-primary)' }}>Data & Split Governance:</strong>{' '}
                Held-out test splits are protected from training edits. Public submissions remain staged separately until authorized review.
              </div>
            </div>
          </div>
        </div>
      )}

      <div className="rl-toast-stack" aria-live="polite">
        {toasts.map((t) => (
          <div key={t.id} className={`rl-toast ${t.isError ? 'error' : ''}`}>
            <span>{t.message}</span>
            <button
              type="button"
              onClick={() => onDismissToast(t.id)}
              style={{ background: 'transparent', border: 0, color: '#fff', cursor: 'pointer' }}
              aria-label="Dismiss notification"
            >
              <X size={14} />
            </button>
          </div>
        ))}
      </div>
    </div>
  );
}
