import { useCallback, useEffect, useState } from 'react';
import { api, getStoredRole, setStoredRole } from './api/client';
import { AppShell, type NavPageId } from './components/AppShell';
import { AdminPages } from './pages/AdminPages';
import { AnnotationStudioPage } from './pages/AnnotationStudioPage';
import { ContributorPortalPage } from './pages/ContributorPortalPage';
import { ContributorReviewQueuePage } from './pages/ContributorReviewQueuePage';
import { HomePage } from './pages/HomePage';
import { InspectionsPage } from './pages/InspectionsPage';
import { MapPage } from './pages/MapPage';
import { OverviewPage } from './pages/OverviewPage';
import { ReportsPage } from './pages/ReportsPage';
import { ResearchWorkspacePage } from './pages/ResearchWorkspacePage';
import type { WorkspaceBootstrap, WorkspaceRole } from './types/platform';

const DEFAULT_PAGE_FOR_ROLE: Record<WorkspaceRole, NavPageId> = {
  public_contributor: 'home',
  municipal_inspector: 'home',
  research_admin: 'home',
};

const ROLE_ALLOWED_PAGES: Record<WorkspaceRole, Set<NavPageId>> = {
  public_contributor: new Set(['home', 'contributions', 'map']),
  municipal_inspector: new Set([
    'home',
    'overview',
    'inspections',
    'reports',
    'map',
    'annotate',
    'contributor-review',
  ]),
  research_admin: new Set([
    'home',
    'overview',
    'inspections',
    'reports',
    'map',
    'annotate',
    'contributions',
    'contributor-review',
    'research-dataset',
    'research-models',
    'research-experiments',
    'research-evaluate',
    'research-hard-negatives',
    'admin-config',
    'admin-data',
    'admin-system',
  ]),
};

function initialPage(role: WorkspaceRole): NavPageId {
  const hash = window.location.hash.replace(/^#\/?/, '') as NavPageId;
  if (hash && ROLE_ALLOWED_PAGES[role].has(hash)) return hash;
  return DEFAULT_PAGE_FOR_ROLE[role];
}

export function App() {
  const [role, setRole] = useState<WorkspaceRole>(() => getStoredRole());
  const [activePage, setActivePage] = useState<NavPageId>(() => initialPage(getStoredRole()));
  const [bootstrap, setBootstrap] = useState<WorkspaceBootstrap | null>(null);
  const [focusedReportId, setFocusedReportId] = useState<string | null>(null);
  const [pendingReportsCount, setPendingReportsCount] = useState<number>(0);
  const [pendingContributionsCount, setPendingContributionsCount] = useState<number>(0);
  const [presentationMode, setPresentationMode] = useState<boolean>(false);
  const [toasts, setToasts] = useState<Array<{ id: number; message: string; isError?: boolean }>>([]);

  const notify = useCallback((message: string, isError = false) => {
    const id = Date.now() + Math.floor(Math.random() * 1000);
    setToasts((t) => [...t.slice(-1), { id, message, isError }]);
    window.setTimeout(() => {
      setToasts((t) => t.filter((item) => item.id !== id));
    }, 3600);
  }, []);

  const refreshBootstrap = useCallback(async (r: WorkspaceRole) => {
    try {
      const ws = await api.getWorkspace(r);
      setBootstrap(ws);
      if (ws.capabilities.includes('view_operations')) {
        api
          .getOverview(r)
          .then((ov) => {
            setPendingReportsCount(ov.overview.pending_review || 0);
            setPendingContributionsCount(ov.overview.contributions_pending_review || 0);
          })
          .catch(() => { });
      } else {
        setPendingReportsCount(0);
        setPendingContributionsCount(0);
      }
    } catch (err) {
      notify(err instanceof Error ? err.message : 'Unable to reach RoadLens API server', true);
    }
  }, [notify]);

  useEffect(() => {
    refreshBootstrap(role);
  }, [refreshBootstrap, role]);

  useEffect(() => {
    window.location.hash = `#/${activePage}`;
    if (activePage !== 'home' && presentationMode) {
      setPresentationMode(false);
    }
  }, [activePage, presentationMode]);

  useEffect(() => {
    if (!presentationMode) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        setPresentationMode(false);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [presentationMode]);

  useEffect(() => {
    const onHashChange = () => {
      const hash = window.location.hash.replace(/^#\/?/, '') as NavPageId;
      if (hash && ROLE_ALLOWED_PAGES[role].has(hash)) {
        setActivePage((cur) => (cur === hash ? cur : hash));
      }
    };
    window.addEventListener('hashchange', onHashChange);
    return () => window.removeEventListener('hashchange', onHashChange);
  }, [role]);

  const handleChangeRole = (nextRole: WorkspaceRole) => {
    setStoredRole(nextRole);
    setRole(nextRole);
    if (!ROLE_ALLOWED_PAGES[nextRole].has(activePage)) {
      setActivePage(DEFAULT_PAGE_FOR_ROLE[nextRole]);
    }
    notify(`Switched workspace to ${nextRole.replaceAll('_', ' ')}.`);
  };

  const openReportInDrawer = (eventId: string) => {
    setFocusedReportId(eventId);
    setActivePage('reports');
  };

  const renderPage = () => {
    switch (activePage) {
      case 'home':
        return (
          <HomePage
            role={role}
            onNavigate={setActivePage}
            presentationMode={presentationMode}
            onTogglePresentationMode={setPresentationMode}
          />
        );
      case 'overview':
        return (
          <OverviewPage
            role={role}
            onNavigate={setActivePage}
            onSelectReport={openReportInDrawer}
            notify={notify}
          />
        );
      case 'inspections':
        return (
          <InspectionsPage
            role={role}
            localVideos={bootstrap?.local_videos || []}
            modelStatus={bootstrap?.model_status}
            onNavigate={setActivePage}
            notify={notify}
          />
        );
      case 'reports':
        return (
          <ReportsPage
            role={role}
            focusedEventId={focusedReportId}
            onClearFocus={() => setFocusedReportId(null)}
            notify={notify}
          />
        );
      case 'map':
        return <MapPage role={role} onSelectReport={openReportInDrawer} notify={notify} />;
      case 'annotate':
        return <AnnotationStudioPage role={role} notify={notify} />;
      case 'contributions':
        return <ContributorPortalPage role={role} notify={notify} />;
      case 'contributor-review':
        return <ContributorReviewQueuePage role={role} notify={notify} />;
      case 'research-dataset':
      case 'research-models':
      case 'research-experiments':
      case 'research-evaluate':
      case 'research-hard-negatives':
        return <ResearchWorkspacePage role={role} activeSection={activePage} notify={notify} />;
      case 'admin-config':
      case 'admin-data':
      case 'admin-system':
        return (
          <AdminPages
            role={role}
            activeSection={activePage}
            onSettingsUpdated={() => refreshBootstrap(role)}
            notify={notify}
          />
        );
      default:
        return null;
    }
  };

  if (activePage === 'home') {
    return (
      <HomePage
        role={role}
        onNavigate={setActivePage}
        presentationMode={presentationMode}
        onTogglePresentationMode={setPresentationMode}
      />
    );
  }

  return (
    <AppShell
      role={role}
      onChangeRole={handleChangeRole}
      bootstrap={bootstrap}
      activePage={activePage}
      onNavigate={setActivePage}
      pendingReportsCount={pendingReportsCount}
      pendingContributionsCount={pendingContributionsCount}
      presentationMode={presentationMode}
      toasts={toasts}
      onDismissToast={(id) => setToasts((t) => t.filter((x) => x.id !== id))}
    >
      {renderPage()}
    </AppShell>
  );
}
