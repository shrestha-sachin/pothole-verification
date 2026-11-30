import { useCallback, useEffect, useRef, useState } from 'react';
import {
  ArrowLeft,
  ArrowRight,
  Ban,
  Check,
  Crosshair,
  Eye,
  EyeOff,
  Film,
  Focus,
  Hand,
  HelpCircle,
  Layers,
  Maximize2,
  MousePointer,
  PanelLeft,
  PanelRight,
  Redo2,
  RotateCcw,
  Save,
  Shield,
  SkipForward,
  Sparkles,
  Square,
  Trash2,
  Undo2,
  X,
  ZoomIn,
  ZoomOut,
} from 'lucide-react';
import { api, ApiError } from '../api/client';
import {
  ANNOTATION_CATEGORIES,
  type AiDraftBox,
  type AnnotationDetail,
  type AnnotationQueueItem,
  type EditorBox,
  type RedactionMask,
  type WorkspaceRole,
} from '../types/platform';
import { AnnotationCanvas, type AnnotationCanvasHandle, type CanvasToolMode } from '../components/AnnotationCanvas';
import { StatusBadge, formatMs } from '../components/ui';

const PREFS_KEY = 'roadlens_studio_prefs_v2';

interface StudioPrefs {
  source: string;
  segment: string;
  cityState: string;
  annotationSource: string;
  status: string;
  eligibility: string;
  triage: string;
  diversify: boolean;
  leftWidth: number;
  rightWidth: number;
  leftOpen: boolean;
  rightOpen: boolean;
  showBoxes: boolean;
  showAiDrafts: boolean;
  showCrosshair: boolean;
  showRoi: boolean;
  lastImageId: string | null;
}

const DEFAULT_PREFS: StudioPrefs = {
  source: 'all',
  segment: 'all',
  cityState: 'all',
  annotationSource: 'all',
  status: 'all',
  eligibility: 'all',
  triage: 'all',
  diversify: true,
  leftWidth: 276,
  rightWidth: 324,
  leftOpen: true,
  rightOpen: true,
  showBoxes: true,
  showAiDrafts: true,
  showCrosshair: true,
  showRoi: false,
  lastImageId: null,
};

function loadStudioPrefs(): StudioPrefs {
  try {
    const raw = window.localStorage.getItem(PREFS_KEY);
    if (!raw) return DEFAULT_PREFS;
    return { ...DEFAULT_PREFS, ...JSON.parse(raw) };
  } catch {
    return DEFAULT_PREFS;
  }
}

export function AnnotationStudioPage({
  role,
  notify,
}: {
  role: WorkspaceRole;
  notify: (msg: string, isError?: boolean) => void;
}) {
  const [prefs, setPrefs] = useState<StudioPrefs>(() => loadStudioPrefs());
  const [studioTab, setStudioTab] = useState<'images' | 'videos'>('images');

  // Queue state
  const [queueItems, setQueueItems] = useState<AnnotationQueueItem[]>([]);
  const [queueTotal, setQueueTotal] = useState(0);
  const [reviewedCount, setReviewedCount] = useState(0);
  const [eligibleCount, setEligibleCount] = useState(0);
  const [sources, setSources] = useState<string[]>([]);
  const [segments, setSegments] = useState<string[]>([]);
  const [cities, setCities] = useState<string[]>([]);
  const [sourceStats, setSourceStats] = useState<Record<string, { total: number; reviewed: number; available: number }>>({});
  const [queueSummary, setQueueSummary] = useState<{
    strong_positive_candidates?: number;
    needs_localization?: number;
    uncertain_candidates?: number;
    positive_candidates: number;
    reviewed_positives: number;
    reviewed_negatives?: number;
    retained_negatives: number;
    outstanding_localization: number;
    retained_images?: number;
    pending_reviews?: number;
  }>({
    strong_positive_candidates: 0,
    needs_localization: 0,
    uncertain_candidates: 0,
    positive_candidates: 0,
    reviewed_positives: 0,
    reviewed_negatives: 0,
    retained_negatives: 0,
    outstanding_localization: 0,
    retained_images: 0,
    pending_reviews: 0,
  });
  const [searchText, setSearchText] = useState('');
  const [includeTest, setIncludeTest] = useState(false);
  const [page, setPage] = useState(1);

  // Active image & session state
  const [selectedImageId, setSelectedImageId] = useState<string | null>(() => loadStudioPrefs().lastImageId);
  const [detail, setDetail] = useState<AnnotationDetail | null>(null);
  const [boxes, setBoxes] = useState<EditorBox[]>([]);
  const [history, setHistory] = useState<EditorBox[][]>([]);
  const [future, setFuture] = useState<EditorBox[][]>([]);
  const [selectedBoxId, setSelectedBoxId] = useState<string | null>(null);
  const [redactionMasks, setRedactionMasks] = useState<RedactionMask[]>([]);
  const [selectedMaskId, setSelectedMaskId] = useState<string | null>(null);
  const [sessionReviewed, setSessionReviewed] = useState(0);
  const [discardPromptTarget, setDiscardPromptTarget] = useState<string | null>(null);
  const [dismissedDraftForId, setDismissedDraftForId] = useState<string | null>(null);

  // Studio UI controls
  const [focusMode, setFocusMode] = useState(false);
  const [mode, setMode] = useState<CanvasToolMode>('draw');
  const [activeCategory, setActiveCategory] = useState('pothole');
  const [viewRedacted, setViewRedacted] = useState(false);
  const [zoomPct, setZoomPct] = useState(100);
  const [cursorPos, setCursorPos] = useState<{ x: number; y: number } | null>(null);
  const [saveState, setSaveState] = useState<'saved' | 'saving' | 'unsaved' | 'conflict' | 'error'>('saved');
  const [shortcutsOpen, setShortcutsOpen] = useState(false);
  const [busyAi, setBusyAi] = useState(false);

  // Review metadata form state
  const [reviewForm, setReviewForm] = useState({
    review_status: 'reviewed' as 'unreviewed' | 'reviewed' | 'uncertain',
    notes: '',
    shadows_present: false,
    patches_present: false,
    manholes_present: false,
    negative_subcategory: '',
    unsuitable: false,
    unsuitable_reason: '',
    ground_truth_verified: false,
  });

  // Video Annotation Timeline state
  const [videoSources, setVideoSources] = useState<Array<Record<string, unknown>>>([]);
  const [selectedVideoKey, setSelectedVideoKey] = useState<string>('');
  const [videoFramesData, setVideoFramesData] = useState<{
    frames: AnnotationQueueItem[];
    physical_potholes: Array<{ gt_event_id: string; sightings: number; frames: Array<{ image_id: string; timestamp_ms: string }> }>;
  }>({ frames: [], physical_potholes: [] });
  const [playbackRate, setPlaybackRate] = useState(1);

  const canvasRef = useRef<AnnotationCanvasHandle | null>(null);
  const studioRootRef = useRef<HTMLDivElement | null>(null);
  const videoElRef = useRef<HTMLVideoElement | null>(null);
  const autosaveTimerRef = useRef<number | null>(null);
  const lastCommittedBoxesRef = useRef<EditorBox[]>([]);
  const selectedImageIdRef = useRef<string | null>(selectedImageId);
  selectedImageIdRef.current = selectedImageId;
  const historyMapRef = useRef<Map<string, { history: EditorBox[][]; future: EditorBox[][] }>>(new Map());

  const updatePref = useCallback(<K extends keyof StudioPrefs>(key: K, value: StudioPrefs[K]) => {
    setPrefs((prev) => {
      const next = { ...prev, [key]: value };
      try {
        window.localStorage.setItem(PREFS_KEY, JSON.stringify(next));
      } catch {
        // ignore storage errors
      }
      return next;
    });
  }, []);

  const loadQueue = useCallback(async () => {
    try {
      const res = await api.getAnnotationQueue(role, {
        source: prefs.source,
        segment: prefs.segment,
        city_state: prefs.cityState,
        annotation_source: prefs.annotationSource,
        status: prefs.status,
        eligibility: prefs.eligibility,
        triage: prefs.triage,
        search: searchText,
        diversify: prefs.diversify,
        include_test_readonly: includeTest && role === 'research_admin',
        page,
        page_size: 40,
      });
      setQueueItems(res.items);
      setQueueTotal(res.total);
      setReviewedCount(res.reviewed_count);
      setEligibleCount(res.eligible_count);
      setSources(res.sources);
      setSegments(res.segments || []);
      setCities(res.cities || []);
      if (res.source_stats) setSourceStats(res.source_stats);
      if (res.queue_summary) setQueueSummary(res.queue_summary);

      const curId = selectedImageIdRef.current;
      if (res.items.length > 0 && (!curId || !res.items.some((i) => i.image_id === curId))) {
        const prefer =
          res.items.find((i) => i.image_available && i.review_status === 'unreviewed') ||
          res.items.find((i) => i.image_available) ||
          res.items[0];
        setSelectedImageId(prefer.image_id);
        updatePref('lastImageId', prefer.image_id);
      }
    } catch (err) {
      notify(err instanceof Error ? err.message : 'Failed to load annotation queue', true);
    }
  }, [
    includeTest,
    notify,
    page,
    prefs.annotationSource,
    prefs.cityState,
    prefs.diversify,
    prefs.eligibility,
    prefs.segment,
    prefs.source,
    prefs.status,
    prefs.triage,
    role,
    searchText,
    updatePref,
  ]);

  useEffect(() => {
    loadQueue();
  }, [loadQueue]);

  // Persist per-frame undo stack across navigation
  useEffect(() => {
    if (!selectedImageId) return;
    historyMapRef.current.set(selectedImageId, { history, future });
  }, [future, history, selectedImageId]);

  const cancelDraftAutosave = useCallback(() => {
    if (autosaveTimerRef.current) {
      window.clearTimeout(autosaveTimerRef.current);
      autosaveTimerRef.current = null;
    }
  }, []);

  useEffect(() => () => cancelDraftAutosave(), [cancelDraftAutosave]);

  const loadItem = useCallback(
    async (imageId: string) => {
      cancelDraftAutosave();
      try {
        const res = await api.getAnnotationItem(role, imageId, includeTest && role === 'research_admin');
        setDetail(res);
        const loadedBoxes = res.boxes || [];
        setBoxes(loadedBoxes);
        lastCommittedBoxesRef.current = loadedBoxes;
        const savedStacks = historyMapRef.current.get(imageId);
        setHistory(savedStacks?.history || []);
        setFuture(savedStacks?.future || []);
        setSelectedBoxId(null);
        setSelectedMaskId(null);
        setRedactionMasks(res.redaction?.masks || []);
        setReviewForm({
          review_status:
            res.annotation.review_status === 'unreviewed' ? 'reviewed' : res.annotation.review_status || 'reviewed',
          notes: res.annotation.notes || '',
          shadows_present: Boolean(res.annotation.shadows_present),
          patches_present: Boolean(res.annotation.patches_present),
          manholes_present: Boolean(res.annotation.manholes_present),
          negative_subcategory: res.annotation.negative_subcategory || '',
          unsuitable: Boolean(res.annotation.unsuitable),
          unsuitable_reason: res.annotation.unsuitable_reason || '',
          ground_truth_verified: Boolean(res.annotation.ground_truth_verified),
        });
        setSaveState('saved');
        setDiscardPromptTarget(null);
        setDismissedDraftForId(null);
      } catch (err) {
        notify(err instanceof Error ? err.message : 'Unable to load image details', true);
      }
    },
    [includeTest, notify, role],
  );

  useEffect(() => {
    if (selectedImageId) {
      updatePref('lastImageId', selectedImageId);
      loadItem(selectedImageId);
    }
  }, [loadItem, selectedImageId, updatePref]);

  const navigateToImage = useCallback(
    (targetId: string, force = false) => {
      if (!force && saveState === 'unsaved') {
        setDiscardPromptTarget(targetId);
        return;
      }
      cancelDraftAutosave();
      setDiscardPromptTarget(null);
      setSelectedImageId(targetId);
    },
    [cancelDraftAutosave, saveState],
  );

  const findNextFrameId = useCallback(
    (preferUnreviewed = true): string | null => {
      if (!queueItems.length) return null;
      const curIdx = selectedImageId ? queueItems.findIndex((i) => i.image_id === selectedImageId) : -1;
      if (preferUnreviewed) {
        const after = queueItems.slice(curIdx + 1).find((i) => i.review_status === 'unreviewed');
        if (after) return after.image_id;
        const wrap = queueItems.slice(0, Math.max(0, curIdx)).find((i) => i.review_status === 'unreviewed');
        if (wrap) return wrap.image_id;
      }
      if (curIdx >= 0 && curIdx + 1 < queueItems.length) return queueItems[curIdx + 1].image_id;
      return queueItems[0]?.image_id || null;
    },
    [queueItems, selectedImageId],
  );

  // Debounced autosave to draft storage when boxes change
  const scheduleDraftAutosave = useCallback(
    (nextBoxes: EditorBox[], imageId: string, revision: number, notes: string) => {
      cancelDraftAutosave();
      setSaveState('unsaved');
      autosaveTimerRef.current = window.setTimeout(async () => {
        autosaveTimerRef.current = null;
        if (selectedImageIdRef.current !== imageId) return;
        try {
          await api.saveAnnotationDraft(role, imageId, nextBoxes, revision, notes);
        } catch {
          // draft autosave failure does not block drawing
        }
      }, 800);
    },
    [cancelDraftAutosave, role],
  );

  const handleBoxesChange = (next: EditorBox[], commitHistory = false) => {
    if (detail?.read_only) return;
    if (commitHistory) {
      const prevSnapshot = JSON.parse(JSON.stringify(lastCommittedBoxesRef.current)) as EditorBox[];
      setHistory((h) => [...h.slice(-99), prevSnapshot]);
      setFuture([]);
      lastCommittedBoxesRef.current = JSON.parse(JSON.stringify(next)) as EditorBox[];
      if (detail) {
        scheduleDraftAutosave(next, detail.meta.image_id, detail.annotation._revision || 1, reviewForm.notes);
      }
    }
    setBoxes(next);
  };

  const handleUndo = useCallback(() => {
    if (!history.length) return;
    const prev = history[history.length - 1];
    setHistory((h) => h.slice(0, -1));
    setFuture((f) => [JSON.parse(JSON.stringify(boxes)), ...f]);
    setBoxes(prev);
    lastCommittedBoxesRef.current = JSON.parse(JSON.stringify(prev));
    setSelectedBoxId(null);
    if (detail) {
      scheduleDraftAutosave(prev, detail.meta.image_id, detail.annotation._revision || 1, reviewForm.notes);
    } else {
      setSaveState('unsaved');
    }
  }, [boxes, detail, history, reviewForm.notes, scheduleDraftAutosave]);

  const handleRedo = useCallback(() => {
    if (!future.length) return;
    const nxt = future[0];
    setFuture((f) => f.slice(1));
    setHistory((h) => [...h, JSON.parse(JSON.stringify(boxes))]);
    setBoxes(nxt);
    lastCommittedBoxesRef.current = JSON.parse(JSON.stringify(nxt));
    setSelectedBoxId(null);
    if (detail) {
      scheduleDraftAutosave(nxt, detail.meta.image_id, detail.annotation._revision || 1, reviewForm.notes);
    } else {
      setSaveState('unsaved');
    }
  }, [boxes, detail, future, reviewForm.notes, scheduleDraftAutosave]);

  const handleSaveBoxes = async (): Promise<boolean> => {
    if (!detail || detail.read_only) return false;
    cancelDraftAutosave();
    setSaveState('saving');
    try {
      const res = await api.saveAnnotationBoxes(
        role,
        detail.meta.image_id,
        boxes,
        detail.annotation._revision || 1,
      );
      cancelDraftAutosave();
      setDetail((d) => (d ? { ...d, annotation: res.annotation, boxes: res.boxes, pending_draft: null } : d));
      setBoxes(res.boxes);
      lastCommittedBoxesRef.current = JSON.parse(JSON.stringify(res.boxes));
      setSaveState('saved');
      notify(`Saved ${res.boxes.length} box(es) for ${detail.meta.image_id}.`);
      loadQueue();
      return true;
    } catch (err) {
      if (err instanceof ApiError && err.status === 409) {
        setSaveState('conflict');
        notify('Revision conflict: frame was updated elsewhere. Reloading latest revision.', true);
      } else {
        setSaveState('error');
        notify(err instanceof Error ? err.message : 'Save failed', true);
      }
      return false;
    }
  };

  const handleQuickDisposition = useCallback(
    async (
      disposition: 'reviewed' | 'uncertain' | 'no_potholes',
      advanceAfter = true,
    ) => {
      if (!detail || detail.read_only) return;
      cancelDraftAutosave();
      setSaveState('saving');
      const nextStatus: 'reviewed' | 'uncertain' = disposition === 'uncertain' ? 'uncertain' : 'reviewed';
      const payloadBoxes =
        disposition === 'no_potholes'
          ? boxes.filter((b) => b.category !== 'pothole')
          : boxes;
      try {
        const res = await api.saveAnnotationReview(role, detail.meta.image_id, {
          ...reviewForm,
          review_status: nextStatus,
          boxes: payloadBoxes,
          expected_revision: detail.annotation._revision || 1,
        });
        cancelDraftAutosave();
        setDetail((d) => (d ? { ...d, annotation: res.annotation, boxes: res.boxes, pending_draft: null } : d));
        setBoxes(res.boxes);
        lastCommittedBoxesRef.current = JSON.parse(JSON.stringify(res.boxes));
        setSaveState('saved');
        setSessionReviewed((c) => c + 1);
        const label =
          disposition === 'no_potholes'
            ? 'No potholes (negative/look-alike frame)'
            : nextStatus;
        notify(`Saved "${label}" for ${detail.meta.image_id}.`);
        await loadQueue();
        if (advanceAfter) {
          const nextId = findNextFrameId(true);
          if (nextId && nextId !== detail.meta.image_id) {
            setSelectedImageId(nextId);
          }
        }
      } catch (err) {
        if (err instanceof ApiError && err.status === 409) {
          setSaveState('conflict');
        } else {
          setSaveState('error');
        }
        notify(err instanceof Error ? err.message : 'Failed to save review', true);
      }
    },
    [boxes, cancelDraftAutosave, detail, findNextFrameId, loadQueue, notify, reviewForm, role],
  );

  const stepQueue = (delta: number) => {
    if (!queueItems.length || !selectedImageId) return;
    const idx = queueItems.findIndex((i) => i.image_id === selectedImageId);
    const nextIdx = Math.max(0, Math.min(queueItems.length - 1, idx + delta));
    if (queueItems[nextIdx]?.image_id !== selectedImageId) {
      navigateToImage(queueItems[nextIdx].image_id);
    }
  };

  // Studio-level keyboard shortcuts (Tab focus mode, Ctrl+Enter Save&Next, N No Potholes, U Uncertain, J Skip, Arrows, ?)
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const tag = document.activeElement?.tagName;
      if (tag && ['INPUT', 'SELECT', 'TEXTAREA'].includes(tag)) return;
      if (studioTab !== 'images') return;

      const mod = e.ctrlKey || e.metaKey;
      if (e.key === 'Tab') {
        e.preventDefault();
        setFocusMode((f) => !f);
      } else if (mod && e.key === 'Enter') {
        e.preventDefault();
        handleQuickDisposition('reviewed', true);
      } else if (!mod && e.key.toLowerCase() === 'n') {
        e.preventDefault();
        handleQuickDisposition('no_potholes', true);
      } else if (!mod && e.key.toLowerCase() === 'u') {
        e.preventDefault();
        handleQuickDisposition('uncertain', true);
      } else if (!mod && e.key.toLowerCase() === 'j') {
        e.preventDefault();
        const nxt = findNextFrameId(true);
        if (nxt && nxt !== selectedImageId) navigateToImage(nxt);
      } else if (e.key === 'ArrowRight') {
        e.preventDefault();
        stepQueue(1);
      } else if (e.key === 'ArrowLeft') {
        e.preventDefault();
        stepQueue(-1);
      } else if (e.key === '?') {
        e.preventDefault();
        setShortcutsOpen((s) => !s);
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  });

  const acceptAiDraft = (draft: AiDraftBox, adjust = false) => {
    if (detail?.read_only) return;
    const newBox: EditorBox = {
      id: `box_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`,
      category: draft.category || 'pothole',
      x: Math.round(draft.x),
      y: Math.round(draft.y),
      w: Math.max(1, Math.round(draft.w)),
      h: Math.max(1, Math.round(draft.h)),
      gt_event_id: '',
    };
    handleBoxesChange([...boxes, newBox], true);
    setDetail((prev) =>
      prev ? { ...prev, ai_drafts: prev.ai_drafts.filter((x) => x.id !== draft.id) } : prev,
    );
    if (adjust) {
      setMode('select');
      setSelectedBoxId(newBox.id);
    }
    notify('Accepted AI draft box for human inspection. Save to commit.');
  };

  const acceptAllAiDrafts = () => {
    if (detail?.read_only || !(detail?.ai_drafts || []).length) return;
    const newBoxes: EditorBox[] = (detail?.ai_drafts || []).map((draft, i) => ({
      id: `box_${Date.now()}_${i}_${Math.random().toString(36).slice(2, 6)}`,
      category: draft.category || 'pothole',
      x: Math.round(draft.x),
      y: Math.round(draft.y),
      w: Math.max(1, Math.round(draft.w)),
      h: Math.max(1, Math.round(draft.h)),
      gt_event_id: '',
    }));
    handleBoxesChange([...boxes, ...newBoxes], true);
    setDetail((prev) => (prev ? { ...prev, ai_drafts: [] } : prev));
    setMode('select');
    notify(`Moved ${newBoxes.length} AI draft box(es) into editor for verification. Save to commit.`);
  };

  const runOnDemandAi = async () => {
    if (!detail || detail.read_only) return;
    setBusyAi(true);
    try {
      const res = await api.runAiSuggest(role, detail.meta.image_id);
      setDetail((d) => (d ? { ...d, ai_drafts: res.drafts } : d));
      updatePref('showAiDrafts', true);
      notify(`Generated ${res.drafts.length} AI proposal(s) using ${res.model_used}.`);
    } catch (err) {
      notify(err instanceof Error ? err.message : 'AI assist unavailable', true);
    } finally {
      setBusyAi(false);
    }
  };

  const handleSaveRedactions = async () => {
    if (!detail) return;
    try {
      const res = await api.saveRedaction(role, detail.meta.image_id, 'annotation_image', redactionMasks);
      setDetail((d) => (d ? { ...d, redaction: res.redaction } : d));
      notify(`Saved ${redactionMasks.length} privacy mask(s) cleanly without altering original source file.`);
    } catch (err) {
      notify(err instanceof Error ? err.message : 'Failed to save privacy redactions', true);
    }
  };

  const handleAutoDetectPlates = async () => {
    if (!detail) return;
    try {
      const res = await api.autoDetectPlates(role, detail.meta.image_id, 'annotation_image');
      if (!res.suggestions.length) {
        notify('No automated plate candidates found. Use Redact (P) to draw manual masks.');
      } else {
        setRedactionMasks((m) => [...m, ...res.suggestions]);
        setMode('redact');
        notify(`Added ${res.suggestions.length} plate suggestion(s) for confirmation.`);
      }
    } catch (err) {
      notify(err instanceof Error ? err.message : 'Plate suggestion unavailable', true);
    }
  };

  // Drag resize handlers for Left Queue and Right Inspector
  const startResize = (side: 'left' | 'right', startX: number) => {
    const startWidth = side === 'left' ? prefs.leftWidth : prefs.rightWidth;
    const onMove = (ev: MouseEvent) => {
      const delta = ev.clientX - startX;
      const clamped =
        side === 'left'
          ? Math.max(220, Math.min(400, startWidth + delta))
          : Math.max(260, Math.min(440, startWidth - delta));
      updatePref(side === 'left' ? 'leftWidth' : 'rightWidth', clamped);
    };
    const onUp = () => {
      window.removeEventListener('mousemove', onMove);
      window.removeEventListener('mouseup', onUp);
    };
    window.addEventListener('mousemove', onMove);
    window.addEventListener('mouseup', onUp);
  };

  // Load Video Sources when switching to Video Timeline tab
  useEffect(() => {
    if (studioTab !== 'videos') return;
    api
      .listAnnotationVideos(role)
      .then((res) => {
        setVideoSources(res.videos);
        if (res.videos.length && !selectedVideoKey) {
          setSelectedVideoKey(res.videos[0].video_key);
        }
      })
      .catch((err) => notify(err instanceof Error ? err.message : 'Failed to load videos', true));
  }, [notify, role, selectedVideoKey, studioTab]);

  useEffect(() => {
    if (studioTab !== 'videos' || !selectedVideoKey) return;
    api
      .getAnnotationVideoFrames(role, selectedVideoKey)
      .then((res) => setVideoFramesData({ frames: res.frames, physical_potholes: res.physical_potholes }))
      .catch((err) => notify(err instanceof Error ? err.message : 'Failed to load video timeline', true));
  }, [notify, role, selectedVideoKey, studioTab]);

  const selectedBox = boxes.find((b) => b.id === selectedBoxId) || null;
  const currentVideoMeta = videoSources.find((v) => v.video_key === selectedVideoKey) as
    | { video_key: string; filename: string; filepath: string; has_video_file: boolean }
    | undefined;

  const progressPct = eligibleCount > 0 ? Math.round((reviewedCount / eligibleCount) * 100) : 0;
  const showLeftPanel = !focusMode && prefs.leftOpen;
  const showRightPanel = !focusMode && prefs.rightOpen;

  const pendingDraftDiffers = Boolean(
    detail?.pending_draft &&
      dismissedDraftForId !== detail.meta.image_id &&
      JSON.stringify(detail.pending_draft.boxes || []) !== JSON.stringify(detail.boxes || []),
  );

  return (
    <div ref={studioRootRef} className="rl-studio-shell">
      {/* Studio Top Toolbar */}
      <div className="rl-studio-toolbar">
        <div style={{ display: 'flex', alignItems: 'center', gap: 4 }}>
          <button
            type="button"
            className="rl-btn rl-btn-sm"
            aria-pressed={studioTab === 'images'}
            onClick={() => setStudioTab('images')}
          >
            <Layers size={14} /> Image Studio
          </button>
          <button
            type="button"
            className="rl-btn rl-btn-sm"
            aria-pressed={studioTab === 'videos'}
            onClick={() => setStudioTab('videos')}
          >
            <Film size={14} /> Video & Physical IDs
          </button>
        </div>

        <button
          type="button"
          className="rl-icon-btn"
          onClick={() => {
            setFocusMode(false);
            updatePref('leftOpen', !prefs.leftOpen);
          }}
          aria-pressed={showLeftPanel}
          title="Toggle image queue sidebar"
          aria-label="Toggle image queue sidebar"
        >
          <PanelLeft size={15} />
        </button>

        {studioTab === 'images' && (
          <>
            <button type="button" className="rl-icon-btn" onClick={() => stepQueue(-1)} title="Previous frame (ArrowLeft)" aria-label="Previous frame">
              <ArrowLeft size={15} />
            </button>
            <button type="button" className="rl-icon-btn" onClick={() => stepQueue(1)} title="Next frame (ArrowRight)" aria-label="Next frame">
              <ArrowRight size={15} />
            </button>

            <span className="mono" style={{ color: '#E2E8F0', padding: '0 6px' }} title={detail?.meta.original_filename || ''}>
              {detail?.meta.image_id || 'No image selected'}
            </span>
            {detail?.read_only && <StatusBadge status="critical" label="Held-Out Test (Read-Only)" />}

            <span style={{ width: 1, height: 22, background: '#334155', margin: '0 2px' }} />

            <button
              type="button"
              className="rl-btn rl-btn-sm"
              aria-pressed={mode === 'draw'}
              onClick={() => setMode('draw')}
              disabled={detail?.read_only}
              title="Draw Bounding Box (B or D)"
            >
              <Square size={14} /> Draw
            </button>
            <button
              type="button"
              className="rl-btn rl-btn-sm"
              aria-pressed={mode === 'select'}
              onClick={() => setMode('select')}
              disabled={detail?.read_only}
              title="Select / Move / Resize (V)"
            >
              <MousePointer size={14} /> Select
            </button>
            <button
              type="button"
              className="rl-btn rl-btn-sm"
              aria-pressed={mode === 'pan'}
              onClick={() => setMode('pan')}
              title="Pan Canvas (H or Hold Space)"
            >
              <Hand size={14} /> Pan
            </button>
            <button
              type="button"
              className="rl-btn rl-btn-sm"
              aria-pressed={mode === 'redact'}
              onClick={() => setMode('redact')}
              disabled={detail?.read_only}
              title="Draw License Plate / Privacy Mask (P)"
            >
              <Shield size={14} /> Redact
            </button>

            <select
              className="rl-select"
              style={{ width: 170, minHeight: 28, padding: '3px 8px' }}
              value={activeCategory}
              onChange={(e) => {
                setActiveCategory(e.target.value);
                if (mode !== 'draw') setMode('draw');
              }}
              aria-label="Active annotation class"
            >
              {ANNOTATION_CATEGORIES.map((c) => (
                <option key={c.value} value={c.value}>
                  {c.hotkey ? `[${c.hotkey}] ` : ''}{c.label}
                </option>
              ))}
            </select>

            <button type="button" className="rl-icon-btn" onClick={handleUndo} disabled={!history.length} title="Undo (Ctrl/Cmd+Z)" aria-label="Undo">
              <Undo2 size={15} />
            </button>
            <button type="button" className="rl-icon-btn" onClick={handleRedo} disabled={!future.length} title="Redo (Ctrl/Cmd+Shift+Z)" aria-label="Redo">
              <Redo2 size={15} />
            </button>
            <button
              type="button"
              className="rl-icon-btn"
              disabled={!selectedBoxId || detail?.read_only}
              onClick={() => {
                if (selectedBoxId) {
                  handleBoxesChange(boxes.filter((b) => b.id !== selectedBoxId), true);
                  setSelectedBoxId(null);
                }
              }}
              title="Delete selected box (Delete)"
              aria-label="Delete selected box"
            >
              <Trash2 size={15} />
            </button>

            <span style={{ flex: 1 }} />

            <button type="button" className="rl-icon-btn" onClick={() => canvasRef.current?.zoomOut()} title="Zoom out (-)" aria-label="Zoom out">
              <ZoomOut size={15} />
            </button>
            <span className="tabular-nums" style={{ fontSize: 12, minWidth: 42, textAlign: 'center', color: '#CBD5E1' }}>
              {zoomPct}%
            </span>
            <button type="button" className="rl-icon-btn" onClick={() => canvasRef.current?.zoomIn()} title="Zoom in (+)" aria-label="Zoom in">
              <ZoomIn size={15} />
            </button>
            <button type="button" className="rl-btn rl-btn-sm" onClick={() => canvasRef.current?.fitView()} title="Fit image (F or 0)">
              Fit
            </button>
            <button type="button" className="rl-btn rl-btn-sm" onClick={() => canvasRef.current?.resetActualSize()} title="100% pixel zoom">
              1:1
            </button>

            <button
              type="button"
              className="rl-icon-btn"
              aria-pressed={prefs.showBoxes}
              onClick={() => updatePref('showBoxes', !prefs.showBoxes)}
              title="Toggle boxes visibility"
              aria-label="Toggle bounding boxes"
            >
              {prefs.showBoxes ? <Eye size={15} /> : <EyeOff size={15} />}
            </button>
            <button
              type="button"
              className="rl-icon-btn"
              aria-pressed={prefs.showCrosshair}
              onClick={() => updatePref('showCrosshair', !prefs.showCrosshair)}
              title="Toggle crosshair"
              aria-label="Toggle crosshair"
            >
              <Crosshair size={15} />
            </button>
            <button
              type="button"
              className="rl-btn rl-btn-sm"
              aria-pressed={prefs.showRoi}
              onClick={() => updatePref('showRoi', !prefs.showRoi)}
              title="Toggle Road ROI training guide overlay"
            >
              ROI
            </button>
            <button
              type="button"
              className="rl-btn rl-btn-sm"
              aria-pressed={focusMode}
              onClick={() => setFocusMode((f) => !f)}
              title="Distraction-free canvas focus mode (Tab)"
            >
              <Focus size={14} /> Focus
            </button>

            <button
              type="button"
              className="rl-btn rl-btn-sm rl-btn-primary"
              disabled={detail?.read_only || saveState === 'saving'}
              onClick={handleSaveBoxes}
              title="Save boxes to canonical JSON/YOLO (Ctrl/Cmd+S)"
            >
              <Save size={14} /> {saveState === 'saving' ? 'Saving...' : 'Save'}
            </button>
            <button
              type="button"
              className="rl-btn rl-btn-sm"
              style={{ background: '#15803D', borderColor: '#16A34A', color: '#FFFFFF' }}
              disabled={detail?.read_only || saveState === 'saving'}
              onClick={() => handleQuickDisposition('reviewed', true)}
              title="Save review and advance to next unreviewed frame (Ctrl/Cmd+Enter)"
            >
              <Check size={14} /> Save & Next
            </button>
            <button
              type="button"
              className="rl-icon-btn"
              onClick={() => setShortcutsOpen(true)}
              title="Keyboard shortcuts (?)"
              aria-label="Keyboard shortcuts"
            >
              <HelpCircle size={15} />
            </button>
            <button
              type="button"
              className="rl-icon-btn"
              onClick={() => {
                if (document.fullscreenElement) document.exitFullscreen().catch(() => {});
                else studioRootRef.current?.requestFullscreen().catch(() => {});
              }}
              title="Toggle fullscreen"
              aria-label="Toggle fullscreen"
            >
              <Maximize2 size={15} />
            </button>
          </>
        )}

        <button
          type="button"
          className="rl-icon-btn"
          onClick={() => {
            setFocusMode(false);
            updatePref('rightOpen', !prefs.rightOpen);
          }}
          aria-pressed={showRightPanel}
          title="Toggle inspector sidebar"
          aria-label="Toggle inspector sidebar"
        >
          <PanelRight size={15} />
        </button>
      </div>

      {studioTab === 'images' ? (
        <div className="rl-studio-body">
          {/* Left Resizable Queue Sidebar */}
          {showLeftPanel && (
            <>
              <aside className="rl-studio-queue" style={{ width: prefs.leftWidth }} aria-label="Annotation queue">
                <div style={{ padding: 10, borderBottom: '1px solid #25344E', display: 'flex', flexDirection: 'column', gap: 6 }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 12, color: '#CBD5E1' }}>
                    <span>Reviewed Progress</span>
                    <span className="tabular-nums">
                      {reviewedCount} / {eligibleCount} ({progressPct}%)
                    </span>
                  </div>
                  <div className="rl-progress-bar" style={{ background: '#25344E' }}>
                    <div className="rl-progress-fill" style={{ width: `${progressPct}%` }} />
                  </div>
                  <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 11, color: '#94A3B8' }}>
                    <span>Session completed: <strong style={{ color: '#F8FAFC' }}>{sessionReviewed}</strong></span>
                    <span className="tabular-nums">{queueTotal} matching</span>
                  </div>
                  <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 4, fontSize: 10 }}>
                    <span style={{ background: '#172554', border: '1px solid #1E40AF', color: '#93C5FD', borderRadius: 4, padding: '2px 6px' }}>
                      Strong pos: <strong>{queueSummary.strong_positive_candidates ?? queueSummary.positive_candidates}</strong>
                    </span>
                    <span style={{ background: '#451A03', border: '1px solid #92400E', color: '#FCD34D', borderRadius: 4, padding: '2px 6px' }}>
                      Needs loc: <strong>{queueSummary.needs_localization ?? queueSummary.outstanding_localization}</strong>
                    </span>
                    <span style={{ background: '#3B0764', border: '1px solid #6B21A8', color: '#E9D5FF', borderRadius: 4, padding: '2px 6px' }}>
                      Uncertain: <strong>{queueSummary.uncertain_candidates ?? 0}</strong>
                    </span>
                    <span style={{ background: '#14532D', border: '1px solid #166534', color: '#86EFAC', borderRadius: 4, padding: '2px 6px' }}>
                      Rev pos/neg: <strong>{queueSummary.reviewed_positives}/{queueSummary.reviewed_negatives ?? 0}</strong>
                    </span>
                    <span style={{ background: '#1E293B', border: '1px solid #334155', color: '#CBD5E1', borderRadius: 4, padding: '2px 6px' }}>
                      Negatives: <strong>{queueSummary.retained_negatives}</strong>
                    </span>
                    <span style={{ background: '#0F172A', border: '1px solid #334155', color: '#E2E8F0', borderRadius: 4, padding: '2px 6px' }}>
                      Pending: <strong>{queueSummary.pending_reviews ?? queueTotal}</strong>
                    </span>
                  </div>

                  {/* Source-specific progress micro-summary */}
                  {Object.keys(sourceStats).length > 0 && (
                    <div style={{ display: 'flex', gap: 4, flexWrap: 'wrap' }}>
                      {Object.entries(sourceStats).map(([src, st]) => (
                        <button
                          key={src}
                          type="button"
                          onClick={() => {
                            updatePref('source', prefs.source === src ? 'all' : src);
                            setPage(1);
                          }}
                          style={{
                            border: `1px solid ${prefs.source === src ? '#3B82F6' : '#334155'}`,
                            background: prefs.source === src ? '#1E3A5F' : '#0F172A',
                            color: '#CBD5E1',
                            borderRadius: 4,
                            padding: '2px 6px',
                            fontSize: 10,
                            cursor: 'pointer',
                          }}
                          title={`Click to filter ${src} (${st.available} locally readable)`}
                        >
                          {src.replace('local_', '')}: {st.reviewed}/{st.total}
                        </button>
                      ))}
                    </div>
                  )}

                  {/* Quick session preset pills */}
                  <div style={{ display: 'flex', gap: 4, flexWrap: 'wrap' }}>
                    <button
                      type="button"
                      className="rl-btn rl-btn-sm"
                      style={{
                        minHeight: 22,
                        padding: '2px 6px',
                        fontSize: 11,
                        background: prefs.eligibility === 'train_sources' ? '#2563EB' : '#1C2A44',
                        color: '#F8FAFC',
                        borderColor: '#334155',
                      }}
                      onClick={() => {
                        updatePref('eligibility', prefs.eligibility === 'train_sources' ? 'all' : 'train_sources');
                        setPage(1);
                      }}
                    >
                      Train Sources Only
                    </button>
                    <button
                      type="button"
                      className="rl-btn rl-btn-sm"
                      style={{
                        minHeight: 22,
                        padding: '2px 6px',
                        fontSize: 11,
                        background: prefs.triage === 'shadows' ? '#7C3AED' : '#1C2A44',
                        color: '#F8FAFC',
                        borderColor: '#334155',
                      }}
                      onClick={() => {
                        updatePref('triage', prefs.triage === 'shadows' ? 'all' : 'shadows');
                        setPage(1);
                      }}
                    >
                      Shadow Queue
                    </button>
                  </div>

                  <input
                    type="search"
                    className="rl-input"
                    style={{ background: '#0F172A', borderColor: '#334155', color: '#F8FAFC', minHeight: 28, fontSize: 12 }}
                    placeholder="Search ID, file, video..."
                    value={searchText}
                    onChange={(e) => {
                      setSearchText(e.target.value);
                      setPage(1);
                    }}
                  />

                  <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 4 }}>
                    <select
                      className="rl-select"
                      style={{ background: '#0F172A', borderColor: '#334155', color: '#F8FAFC', minHeight: 28, fontSize: 12 }}
                      value={prefs.source}
                      onChange={(e) => {
                        updatePref('source', e.target.value);
                        setPage(1);
                      }}
                      aria-label="Filter by source"
                    >
                      <option value="all">All sources</option>
                      {sources.map((s) => (
                        <option key={s} value={s}>
                          {s}
                        </option>
                      ))}
                    </select>

                    <select
                      className="rl-select"
                      style={{ background: '#0F172A', borderColor: '#334155', color: '#F8FAFC', minHeight: 28, fontSize: 12 }}
                      value={prefs.status}
                      onChange={(e) => {
                        updatePref('status', e.target.value);
                        setPage(1);
                      }}
                      aria-label="Filter by review status"
                    >
                      <option value="all">All status</option>
                      <option value="unreviewed">Unreviewed</option>
                      <option value="reviewed">Reviewed</option>
                      <option value="uncertain">Uncertain</option>
                    </select>
                  </div>

                  <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 4 }}>
                    <select
                      className="rl-select"
                      style={{ background: '#0F172A', borderColor: '#334155', color: '#F8FAFC', minHeight: 28, fontSize: 12 }}
                      value={prefs.segment}
                      onChange={(e) => {
                        updatePref('segment', e.target.value);
                        setPage(1);
                      }}
                      aria-label="Filter by segment"
                    >
                      <option value="all">All segments</option>
                      {segments.map((seg) => (
                        <option key={seg} value={seg}>
                          {seg}
                        </option>
                      ))}
                    </select>

                    <select
                      className="rl-select"
                      style={{ background: '#0F172A', borderColor: '#334155', color: '#F8FAFC', minHeight: 28, fontSize: 12 }}
                      value={prefs.cityState}
                      onChange={(e) => {
                        updatePref('cityState', e.target.value);
                        setPage(1);
                      }}
                      aria-label="Filter by city and state"
                    >
                      <option value="all">All cities</option>
                      {cities.map((c) => (
                        <option key={c} value={c}>
                          {c}
                        </option>
                      ))}
                    </select>
                  </div>

                  <select
                    className="rl-select"
                    style={{ background: '#0F172A', borderColor: '#334155', color: '#F8FAFC', minHeight: 28, fontSize: 12 }}
                    value={prefs.annotationSource}
                    onChange={(e) => {
                      updatePref('annotationSource', e.target.value);
                      setPage(1);
                    }}
                    aria-label="Filter by annotation source"
                  >
                    <option value="all">All annotation sources</option>
                    <option value="ai_generated">AI-annotated (drafts)</option>
                    <option value="human">Human-reviewed / manual</option>
                  </select>

                  <select
                    className="rl-select"
                    style={{ background: '#0F172A', borderColor: '#334155', color: '#F8FAFC', minHeight: 28, fontSize: 12 }}
                    value={prefs.triage}
                    onChange={(e) => {
                      updatePref('triage', e.target.value);
                      setPage(1);
                    }}
                    aria-label="Filter by triage bucket"
                  >
                    <option value="all">All scenes & buckets</option>
                    <option value="available_only">Image file available locally</option>
                    <option value="ai_annotated">AI-annotated images</option>
                    <option value="potential_potholes">Potential potholes (all)</option>
                    <option value="strong_pothole_candidate">Strong pothole candidates</option>
                    <option value="potential_pothole_needs_localization">Needs manual localization</option>
                    <option value="uncertain_det">Uncertain model detections</option>
                    <option value="model_disagreement">Model disagreement</option>
                    <option value="shadows">Shadow candidates</option>
                    <option value="repaired_patch_candidate">Repaired patch candidates</option>
                    <option value="manhole_candidate">Manhole cover candidates</option>
                    <option value="other_hard_negative">Other hard negatives</option>
                    <option value="hard_neg">Hard negatives (all)</option>
                    <option value="no_detected_potholes">No detected potholes</option>
                    <option value="quality_warn">Quality issues / warnings</option>
                  </select>

                  <label style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: 11, color: '#CBD5E1', cursor: 'pointer' }}>
                    <input
                      type="checkbox"
                      checked={prefs.diversify}
                      onChange={(e) => updatePref('diversify', e.target.checked)}
                    />
                    Interleave diverse videos/scenes
                  </label>

                  {role === 'research_admin' && (
                    <label style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: 11, color: '#FCA5A5', cursor: 'pointer' }}>
                      <input
                        type="checkbox"
                        checked={includeTest}
                        onChange={(e) => {
                          setIncludeTest(e.target.checked);
                          setPage(1);
                        }}
                      />
                      Include held-out test (read-only)
                    </label>
                  )}
                </div>

                <div className="rl-queue-list">
                  {queueItems.map((item) => {
                    const active = item.image_id === selectedImageId;
                    return (
                      <button
                        key={item.image_id}
                        type="button"
                        className={`rl-queue-item ${active ? 'active' : ''}`}
                        onClick={() => navigateToImage(item.image_id)}
                      >
                        {item.image_available ? (
                          <img
                            src={`/api/media/annotation/${encodeURIComponent(item.image_id)}?thumb=1&role=${role}${includeTest && role === 'research_admin' ? '&include_test_readonly=1' : ''}`}
                            alt=""
                            loading="lazy"
                            style={{ width: 46, height: 34, objectFit: 'cover', borderRadius: 4, flexShrink: 0, background: '#0F172A' }}
                          />
                        ) : (
                          <div
                            style={{
                              width: 46,
                              height: 34,
                              borderRadius: 4,
                              background: '#1E293B',
                              color: '#94A3B8',
                              fontSize: 10,
                              display: 'flex',
                              alignItems: 'center',
                              justifyContent: 'center',
                              flexShrink: 0,
                            }}
                          >
                            Remote
                          </div>
                        )}
                        <div style={{ minWidth: 0, flex: 1 }}>
                          <div className="mono" style={{ fontSize: 11, whiteSpace: 'nowrap', overflow: 'hidden', textOverflow: 'ellipsis' }}>
                            {item.image_id}
                          </div>
                          <div style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: 11, color: '#94A3B8', marginTop: 2, flexWrap: 'wrap' }}>
                            <span>{item.segment ? `${item.source}/${item.segment}` : item.source}</span>
                            {item.city_state && <span>· {item.city_state}</span>}
                            <span>{item.pothole_count}P</span>
                            <span>{item.negative_count}N</span>
                            {item.assist_box_count > 0 && <span style={{ color: '#FBBF24' }}>{item.assist_box_count}AI</span>}
                            <span style={{ color: item.review_status === 'reviewed' ? '#4ADE80' : item.review_status === 'uncertain' ? '#FBBF24' : '#94A3B8' }}>
                              {item.review_status}
                            </span>
                          </div>
                        </div>
                      </button>
                    );
                  })}
                  {!queueItems.length && (
                    <div style={{ padding: 16, fontSize: 12, color: '#94A3B8', textAlign: 'center' }}>
                      No images match current filters.
                    </div>
                  )}
                </div>

                <div style={{ padding: '6px 10px', borderTop: '1px solid #25344E', display: 'flex', justifyContent: 'space-between', alignItems: 'center', fontSize: 11, color: '#94A3B8' }}>
                  <button
                    type="button"
                    className="rl-btn rl-btn-sm"
                    style={{ background: '#1C2A44', color: '#E2E8F0', borderColor: '#334155' }}
                    disabled={page <= 1}
                    onClick={() => setPage((p) => Math.max(1, p - 1))}
                  >
                    Prev
                  </button>
                  <span className="tabular-nums">
                    Pg {page} ({queueTotal})
                  </span>
                  <button
                    type="button"
                    className="rl-btn rl-btn-sm"
                    style={{ background: '#1C2A44', color: '#E2E8F0', borderColor: '#334155' }}
                    disabled={page * 40 >= queueTotal}
                    onClick={() => setPage((p) => p + 1)}
                  >
                    Next
                  </button>
                </div>
              </aside>
              <div
                className="rl-studio-resizer"
                role="separator"
                aria-orientation="vertical"
                title="Drag to resize queue panel"
                onMouseDown={(e) => startResize('left', e.clientX)}
              />
            </>
          )}

          {/* Central Dark Canvas */}
          <div className="rl-studio-stage-col">
            {saveState === 'conflict' && (
              <div className="rl-alert rl-alert-critical" style={{ margin: 8 }}>
                <span>
                  This frame was updated elsewhere (revision mismatch). Reload latest data before saving to avoid overwriting edits.
                </span>
                <button type="button" className="rl-btn rl-btn-sm" onClick={() => selectedImageId && loadItem(selectedImageId)}>
                  Reload Frame
                </button>
              </div>
            )}

            {pendingDraftDiffers && detail?.pending_draft && (
              <div className="rl-alert rl-alert-warning" style={{ margin: 8 }}>
                <span style={{ flex: 1 }}>
                  Recovered uncommitted draft from{' '}
                  <strong>{detail.pending_draft.saved_at.slice(0, 19).replace('T', ' ')}</strong> (
                  {detail.pending_draft.boxes.length} box(es)).
                </span>
                <div style={{ display: 'flex', gap: 6 }}>
                  <button
                    type="button"
                    className="rl-btn rl-btn-sm rl-btn-primary"
                    onClick={() => {
                      const recBoxes = detail.pending_draft?.boxes || [];
                      handleBoxesChange(recBoxes, true);
                      setDismissedDraftForId(detail.meta.image_id);
                      notify(`Restored ${recBoxes.length} box(es) from local recovery draft.`);
                    }}
                  >
                    <RotateCcw size={13} /> Restore Draft
                  </button>
                  <button
                    type="button"
                    className="rl-btn rl-btn-sm"
                    onClick={() => setDismissedDraftForId(detail.meta.image_id)}
                  >
                    Ignore
                  </button>
                </div>
              </div>
            )}

            {discardPromptTarget && (
              <div className="rl-alert rl-alert-warning" style={{ margin: 8 }}>
                <span style={{ flex: 1 }}>Uncommitted box edits on {detail?.meta.image_id}. Save before switching frames?</span>
                <div style={{ display: 'flex', gap: 6 }}>
                  <button
                    type="button"
                    className="rl-btn rl-btn-sm rl-btn-primary"
                    onClick={async () => {
                      const ok = await handleSaveBoxes();
                      if (ok) {
                        const tgt = discardPromptTarget;
                        setDiscardPromptTarget(null);
                        if (tgt) setSelectedImageId(tgt);
                      }
                    }}
                  >
                    Save & Switch
                  </button>
                  <button
                    type="button"
                    className="rl-btn rl-btn-sm rl-btn-danger-outline"
                    onClick={() => navigateToImage(discardPromptTarget, true)}
                  >
                    Discard & Switch
                  </button>
                  <button type="button" className="rl-btn rl-btn-sm" onClick={() => setDiscardPromptTarget(null)}>
                    Stay
                  </button>
                </div>
              </div>
            )}

            <AnnotationCanvas
              ref={canvasRef}
              imageUrl={
                detail?.meta.image_id
                  ? `/api/media/annotation/${encodeURIComponent(detail.meta.image_id)}?role=${role}${viewRedacted ? '&redacted=1' : ''}${includeTest && role === 'research_admin' ? '&include_test_readonly=1' : ''}`
                  : null
              }
              imageAvailable={Boolean(detail?.meta.image_available)}
              imageWidth={detail?.annotation.image_width || 1280}
              imageHeight={detail?.annotation.image_height || 720}
              boxes={boxes}
              onChangeBoxes={handleBoxesChange}
              selectedBoxId={selectedBoxId}
              onSelectBoxId={setSelectedBoxId}
              mode={mode}
              onChangeMode={setMode}
              activeCategory={activeCategory}
              onChangeCategory={setActiveCategory}
              aiDrafts={detail?.ai_drafts || []}
              showBoxes={prefs.showBoxes}
              showAiDrafts={prefs.showAiDrafts}
              showCrosshair={prefs.showCrosshair}
              showRoi={prefs.showRoi}
              redactionMasks={redactionMasks}
              onChangeRedactionMasks={setRedactionMasks}
              selectedMaskId={selectedMaskId}
              onSelectMaskId={setSelectedMaskId}
              readOnly={Boolean(detail?.read_only)}
              onUndo={handleUndo}
              onRedo={handleRedo}
              onSave={handleSaveBoxes}
              onZoomChange={setZoomPct}
              onCursorChange={setCursorPos}
              onAcceptAiDraft={(d) => acceptAiDraft(d, true)}
            />

            <div className="rl-studio-status-bar">
              <span>
                {boxes.length} box(es) · {redactionMasks.length} privacy mask(s) · Split:{' '}
                <strong>{detail?.meta.split || '—'}</strong> · Dimensions:{' '}
                <span className="tabular-nums">
                  {detail?.annotation.image_width || 0}x{detail?.annotation.image_height || 0}px
                </span>
                {cursorPos && (
                  <span className="tabular-nums" style={{ marginLeft: 8, color: '#94A3B8' }}>
                    Cursor: {cursorPos.x}, {cursorPos.y}
                  </span>
                )}
              </span>
              <span style={{ display: 'inline-flex', alignItems: 'center', gap: 10 }}>
                {focusMode && (
                  <button
                    type="button"
                    className="rl-btn rl-btn-sm"
                    style={{ minHeight: 22, padding: '2px 8px', background: '#1C2A44', borderColor: '#334155', color: '#F8FAFC' }}
                    onClick={() => setFocusMode(false)}
                  >
                    Exit Focus (Tab)
                  </button>
                )}
                <span>
                  {saveState === 'saved'
                    ? 'All edits persisted'
                    : saveState === 'saving'
                      ? 'Saving to canonical files...'
                      : saveState === 'unsaved'
                        ? 'Draft autosaved locally (Ctrl+S or Save & Next to commit)'
                        : saveState === 'conflict'
                          ? 'Revision conflict — reload frame'
                          : 'Save failed'}
                </span>
              </span>
            </div>
          </div>

          {/* Right Resizable Inspector & Review Panel */}
          {showRightPanel && (
            <>
              <div
                className="rl-studio-resizer"
                role="separator"
                aria-orientation="vertical"
                title="Drag to resize inspector panel"
                onMouseDown={(e) => startResize('right', e.clientX)}
              />
              <aside className="rl-studio-inspector" style={{ width: prefs.rightWidth }} aria-label="Annotation inspector and review">
                {/* Fast Triage Action Bar */}
                <div className="rl-studio-panel-card">
                  <div style={{ fontWeight: 600, fontSize: 12, marginBottom: 6, color: '#CBD5E1' }}>Quick Frame Actions</div>
                  <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 6 }}>
                    <button
                      type="button"
                      className="rl-btn rl-btn-sm rl-btn-primary"
                      disabled={detail?.read_only}
                      onClick={() => handleQuickDisposition('reviewed', true)}
                      title="Save & advance (Ctrl/Cmd+Enter)"
                    >
                      <Check size={13} /> Save & Next
                    </button>
                    <button
                      type="button"
                      className="rl-btn rl-btn-sm"
                      style={{ background: '#1C2A44', color: '#F8FAFC', borderColor: '#334155' }}
                      disabled={detail?.read_only}
                      onClick={() => handleQuickDisposition('no_potholes', true)}
                      title="Mark confirmed negative (N)"
                    >
                      <Ban size={13} /> No Potholes
                    </button>
                    <button
                      type="button"
                      className="rl-btn rl-btn-sm"
                      style={{ background: '#1C2A44', color: '#FDE68A', borderColor: '#334155' }}
                      disabled={detail?.read_only}
                      onClick={() => handleQuickDisposition('uncertain', true)}
                      title="Flag uncertain & advance (U)"
                    >
                      Uncertain
                    </button>
                    <button
                      type="button"
                      className="rl-btn rl-btn-sm"
                      style={{ background: '#1C2A44', color: '#CBD5E1', borderColor: '#334155' }}
                      onClick={() => {
                        const nxt = findNextFrameId(true);
                        if (nxt && nxt !== selectedImageId) navigateToImage(nxt);
                      }}
                      title="Skip to next unreviewed frame (J)"
                    >
                      <SkipForward size={13} /> Skip
                    </button>
                  </div>
                </div>

                {/* Selected Box Coordinates */}
                <div className="rl-studio-panel-card">
                  <div style={{ fontWeight: 600, fontSize: 13, marginBottom: 8, color: '#F8FAFC' }}>
                    {selectedBox ? 'Selected Box Properties' : `Boxes (${boxes.length})`}
                  </div>
                  {selectedBox ? (
                    <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
                      <div className="rl-field" style={{ marginBottom: 0 }}>
                        <label htmlFor="insp-cat">Category</label>
                        <select
                          id="insp-cat"
                          className="rl-select"
                          disabled={detail?.read_only}
                          value={selectedBox.category}
                          onChange={(e) =>
                            handleBoxesChange(
                              boxes.map((b) => (b.id === selectedBox.id ? { ...b, category: e.target.value } : b)),
                              true,
                            )
                          }
                        >
                          {ANNOTATION_CATEGORIES.map((c) => (
                            <option key={c.value} value={c.value}>
                              {c.label}
                            </option>
                          ))}
                        </select>
                      </div>
                      <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 6 }}>
                        {(['x', 'y', 'w', 'h'] as const).map((field) => (
                          <div className="rl-field" key={field} style={{ marginBottom: 0 }}>
                            <label htmlFor={`box-${field}`}>{field.toUpperCase()} (px)</label>
                            <input
                              id={`box-${field}`}
                              type="number"
                              className="rl-input tabular-nums"
                              disabled={detail?.read_only}
                              value={Math.round(selectedBox[field])}
                              onChange={(e) => {
                                const num = Math.max(field === 'w' || field === 'h' ? 1 : 0, Number(e.target.value) || 0);
                                handleBoxesChange(
                                  boxes.map((b) => (b.id === selectedBox.id ? { ...b, [field]: num } : b)),
                                  true,
                                );
                              }}
                            />
                          </div>
                        ))}
                      </div>
                      <div className="rl-field" style={{ marginBottom: 0 }}>
                        <label htmlFor="insp-gt">Physical Pothole ID (gt_event_id)</label>
                        <input
                          id="insp-gt"
                          className="rl-input"
                          placeholder="e.g. pothole_001"
                          disabled={detail?.read_only}
                          value={selectedBox.gt_event_id || ''}
                          onChange={(e) =>
                            handleBoxesChange(
                              boxes.map((b) => (b.id === selectedBox.id ? { ...b, gt_event_id: e.target.value } : b)),
                              true,
                            )
                          }
                        />
                      </div>
                    </div>
                  ) : (
                    <div style={{ display: 'flex', flexDirection: 'column', gap: 4, maxHeight: 130, overflowY: 'auto' }}>
                      {boxes.map((b, i) => (
                        <button
                          key={b.id}
                          type="button"
                          className="rl-queue-item"
                          style={{ padding: '4px 6px', fontSize: 12 }}
                          onClick={() => {
                            setSelectedBoxId(b.id);
                            setMode('select');
                          }}
                        >
                          <span style={{ color: '#94A3B8' }}>#{i + 1}</span>
                          <span>{b.category.replaceAll('_', ' ')}</span>
                          {b.gt_event_id && <span className="mono" style={{ fontSize: 10, color: '#60A5FA' }}>{b.gt_event_id}</span>}
                          <span className="tabular-nums" style={{ marginLeft: 'auto', color: '#94A3B8' }}>
                            {Math.round(b.w)}x{Math.round(b.h)}
                          </span>
                        </button>
                      ))}
                      {!boxes.length && <div style={{ fontSize: 12, color: '#94A3B8' }}>No boxes drawn yet. Use Draw (B) or Select (V).</div>}
                    </div>
                  )}
                </div>

                {/* Adjacent Frames in Video Sequence for Physical Pothole Linking */}
                {(detail?.adjacent_frames || []).length > 1 && (
                  <div className="rl-studio-panel-card">
                    <div style={{ fontWeight: 600, fontSize: 13, marginBottom: 6 }}>Adjacent Sequence Frames</div>
                    <div style={{ display: 'flex', gap: 4, flexWrap: 'wrap' }}>
                      {(detail?.adjacent_frames || []).map((af) => (
                        <button
                          key={af.image_id}
                          type="button"
                          className={`rl-btn rl-btn-sm ${af.is_current ? 'rl-btn-primary' : ''}`}
                          style={
                            af.is_current
                              ? {}
                              : { background: '#1C2A44', color: '#E2E8F0', borderColor: af.has_gt_event_id ? '#3B82F6' : '#334155' }
                          }
                          onClick={() => {
                            if (!af.is_current) navigateToImage(af.image_id);
                          }}
                        >
                          {af.timestamp_ms ? formatMs(Number(af.timestamp_ms)) : af.image_id.slice(-6)} ({af.pothole_count}P)
                        </button>
                      ))}
                    </div>
                  </div>
                )}

                {/* AI-Assisted Proposals (strictly separate from human ground truth) */}
                <div className="rl-studio-panel-card">
                  <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 8 }}>
                    <span style={{ fontWeight: 600, fontSize: 13 }}>AI-Assisted Proposals</span>
                    <label style={{ fontSize: 11, color: '#CBD5E1', display: 'flex', alignItems: 'center', gap: 4 }}>
                      <input
                        type="checkbox"
                        checked={prefs.showAiDrafts}
                        onChange={(e) => updatePref('showAiDrafts', e.target.checked)}
                      />
                      Show
                    </label>
                  </div>
                  <button
                    type="button"
                    className="rl-btn rl-btn-sm"
                    style={{ width: '100%', background: '#1C2A44', color: '#F8FAFC', borderColor: '#334155', marginBottom: 8 }}
                    onClick={runOnDemandAi}
                    disabled={busyAi || detail?.read_only}
                  >
                    <Sparkles size={13} /> {busyAi ? 'Running Detector...' : 'Generate AI Suggestion'}
                  </button>
                  {(detail?.ai_drafts || []).length > 0 ? (
                    <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
                      {detail?.ai_assist_meta?.model_used && (
                        <div style={{ fontSize: 11, color: '#94A3B8' }}>
                          Model: <span className="mono">{detail.ai_assist_meta.model_used}</span>
                          {detail.ai_assist_meta.bucket && ` · ${detail.ai_assist_meta.bucket.replaceAll('_', ' ')}`}
                        </div>
                      )}
                      {detail?.ai_assist_meta?.requires_manual_localization && (
                        <div style={{ fontSize: 11, color: '#FBBF24', background: '#451A03', padding: '4px 6px', borderRadius: 4 }}>
                          Flagged: potential pothole requiring manual localization
                        </div>
                      )}
                      <div style={{ display: 'flex', gap: 4 }}>
                        <button
                          type="button"
                          className="rl-btn rl-btn-sm rl-btn-primary"
                          style={{ flex: 1 }}
                          disabled={detail?.read_only}
                          onClick={acceptAllAiDrafts}
                        >
                          Accept All ({detail?.ai_drafts.length})
                        </button>
                        <button
                          type="button"
                          className="rl-btn rl-btn-sm"
                          style={{ background: '#1C2A44', color: '#FCA5A5', borderColor: '#334155' }}
                          onClick={() => setDetail((prev) => (prev ? { ...prev, ai_drafts: [] } : prev))}
                        >
                          Dismiss All
                        </button>
                      </div>
                      {(detail?.ai_drafts || []).map((d) => (
                        <div key={d.id} style={{ padding: 6, background: '#0F172A', borderRadius: 4, border: '1px solid #334155', fontSize: 12 }}>
                          <div style={{ display: 'flex', justifyContent: 'space-between', gap: 6 }}>
                            <span style={{ color: '#FBBF24', fontWeight: 600 }}>
                              AI · {(d.category || 'pothole').replaceAll('_', ' ')}
                              {d.confidence != null && d.confidence > 0 ? ` (${Math.round(d.confidence * 100)}%)` : ''}
                            </span>
                            <span className="tabular-nums" style={{ color: '#94A3B8' }}>
                              {Math.round(d.w)}x{Math.round(d.h)}
                            </span>
                          </div>
                          {d.note && (
                            <div style={{ fontSize: 11, color: '#94A3B8', marginTop: 2 }}>{d.note}</div>
                          )}
                          <div style={{ display: 'flex', gap: 4, marginTop: 6 }}>
                            <button type="button" className="rl-btn rl-btn-sm rl-btn-primary" disabled={detail?.read_only} onClick={() => acceptAiDraft(d, false)}>
                              Accept
                            </button>
                            <button type="button" className="rl-btn rl-btn-sm" style={{ background: '#1C2A44', color: '#F8FAFC', borderColor: '#334155' }} disabled={detail?.read_only} onClick={() => acceptAiDraft(d, true)}>
                              Adjust
                            </button>
                            <button
                              type="button"
                              className="rl-btn rl-btn-sm"
                              style={{ background: '#1C2A44', color: '#FCA5A5', borderColor: '#334155' }}
                              onClick={() =>
                                setDetail((prev) =>
                                  prev ? { ...prev, ai_drafts: prev.ai_drafts.filter((x) => x.id !== d.id) } : prev,
                                )
                              }
                            >
                              Dismiss
                            </button>
                          </div>
                        </div>
                      ))}
                    </div>
                  ) : (
                    <div style={{ fontSize: 11, color: '#94A3B8' }}>
                      AI proposals never auto-confirm into ground truth without explicit human acceptance.
                    </div>
                  )}
                </div>

                {/* Integrated Privacy Redaction */}
                <div className="rl-studio-panel-card">
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 6 }}>
                    <span style={{ fontWeight: 600, fontSize: 13 }}>Privacy Redaction</span>
                    <span className="tabular-nums" style={{ fontSize: 11, color: '#94A3B8' }}>
                      {redactionMasks.length} mask(s)
                    </span>
                  </div>
                  <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
                    <button
                      type="button"
                      className="rl-btn rl-btn-sm"
                      style={{ background: '#1C2A44', color: '#F8FAFC', borderColor: '#334155' }}
                      onClick={handleAutoDetectPlates}
                      disabled={detail?.read_only}
                    >
                      Auto-Suggest Plates
                    </button>
                    <button
                      type="button"
                      className="rl-btn rl-btn-sm"
                      style={{ background: '#1C2A44', color: '#F8FAFC', borderColor: '#334155' }}
                      onClick={handleSaveRedactions}
                      disabled={detail?.read_only}
                    >
                      Save Redacted Copy
                    </button>
                  </div>
                  {detail?.redaction?.redacted_filepath && (
                    <label style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: 11, color: '#CBD5E1', marginTop: 8 }}>
                      <input type="checkbox" checked={viewRedacted} onChange={(e) => setViewRedacted(e.target.checked)} />
                      Preview stored redacted derivative
                    </label>
                  )}
                </div>

                {/* Frame Review & Context Panel */}
                <div className="rl-studio-panel-card">
                  <div style={{ fontWeight: 600, fontSize: 13, marginBottom: 8 }}>Frame Review & Context</div>
                  <div className="rl-field">
                    <label htmlFor="rev-status">Review Disposition</label>
                    <select
                      id="rev-status"
                      className="rl-select"
                      disabled={detail?.read_only}
                      value={reviewForm.review_status}
                      onChange={(e) =>
                        setReviewForm((f) => ({ ...f, review_status: e.target.value as 'unreviewed' | 'reviewed' | 'uncertain' }))
                      }
                    >
                      <option value="reviewed">Reviewed (Usable Ground Truth)</option>
                      <option value="uncertain">Uncertain / Needs Second Look</option>
                      <option value="unreviewed">Not Yet Reviewed</option>
                    </select>
                  </div>

                  <div style={{ display: 'flex', flexDirection: 'column', gap: 5, fontSize: 12, marginBottom: 10 }}>
                    <label style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                      <input
                        type="checkbox"
                        disabled={detail?.read_only}
                        checked={reviewForm.shadows_present}
                        onChange={(e) => setReviewForm((f) => ({ ...f, shadows_present: e.target.checked }))}
                      />
                      Road shadows present
                    </label>
                    <label style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                      <input
                        type="checkbox"
                        disabled={detail?.read_only}
                        checked={reviewForm.patches_present}
                        onChange={(e) => setReviewForm((f) => ({ ...f, patches_present: e.target.checked }))}
                      />
                      Repaired asphalt patches present
                    </label>
                    <label style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                      <input
                        type="checkbox"
                        disabled={detail?.read_only}
                        checked={reviewForm.manholes_present}
                        onChange={(e) => setReviewForm((f) => ({ ...f, manholes_present: e.target.checked }))}
                      />
                      Manhole / utility cover present
                    </label>
                    <label style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                      <input
                        type="checkbox"
                        disabled={detail?.read_only}
                        checked={reviewForm.ground_truth_verified}
                        onChange={(e) => setReviewForm((f) => ({ ...f, ground_truth_verified: e.target.checked }))}
                      />
                      Video GT verified (physical ID check)
                    </label>
                    <label style={{ display: 'flex', alignItems: 'center', gap: 6, color: '#FCA5A5' }}>
                      <input
                        type="checkbox"
                        disabled={detail?.read_only}
                        checked={reviewForm.unsuitable}
                        onChange={(e) => setReviewForm((f) => ({ ...f, unsuitable: e.target.checked }))}
                      />
                      Mark frame unsuitable (blur / glare / obstructed)
                    </label>
                  </div>

                  <div className="rl-field">
                    <label htmlFor="rev-notes">Reviewer Notes</label>
                    <textarea
                      id="rev-notes"
                      className="rl-textarea"
                      style={{ minHeight: 54 }}
                      disabled={detail?.read_only}
                      value={reviewForm.notes}
                      onChange={(e) => setReviewForm((f) => ({ ...f, notes: e.target.value }))}
                    />
                  </div>

                  <button
                    type="button"
                    className="rl-btn"
                    style={{ width: '100%', background: '#1C2A44', color: '#F8FAFC', borderColor: '#334155' }}
                    disabled={detail?.read_only}
                    onClick={() => handleQuickDisposition(reviewForm.review_status === 'uncertain' ? 'uncertain' : 'reviewed', false)}
                  >
                    <Check size={14} /> Save Review Only
                  </button>
                </div>

                {/* Frame Metadata & Quality Readout */}
                {detail && (
                  <div className="rl-studio-panel-card" style={{ fontSize: 12, color: '#CBD5E1' }}>
                    <div style={{ fontWeight: 600, marginBottom: 6, color: '#F8FAFC' }}>Image Metadata</div>
                    <div>Source: {detail.meta.source}{detail.meta.segment ? ` / ${detail.meta.segment}` : ''}</div>
                    {detail.meta.city_state && <div>Location: {detail.meta.city_state}</div>}
                    {detail.meta.annotation_source && <div>Provenance: {detail.meta.annotation_source}</div>}
                    <div>Split: {detail.meta.split}</div>
                    <div>Group / Seq: {detail.meta.group_id || '—'}</div>
                    {detail.meta.captured_iso && <div>Captured: {detail.meta.captured_iso.slice(0, 10)}</div>}
                    <div>
                      Sharpness (Laplacian var):{' '}
                      <span className="tabular-nums">{detail.meta.laplacian_var || '—'}</span>
                    </div>
                    <div>
                      Brightness mean: <span className="tabular-nums">{detail.meta.brightness_mean || '—'}</span>
                    </div>
                    {detail.meta.quality_flags && detail.meta.quality_flags.length > 0 && (
                      <div style={{ color: '#FBBF24', marginTop: 4 }}>
                        Flags: {detail.meta.quality_flags.join(', ')}
                      </div>
                    )}
                    {Boolean(detail.annotation.attribution) && (
                      <div style={{ fontSize: 11, color: '#94A3B8', marginTop: 4 }}>
                        {String(detail.annotation.attribution)}
                      </div>
                    )}
                  </div>
                )}
              </aside>
            </>
          )}
        </div>
      ) : (
        /* Video & Physical Pothole Timeline Mode */
        <div style={{ flex: 1, overflowY: 'auto', padding: 20, background: 'var(--rl-bg)', color: 'var(--rl-text-primary)' }}>
          <div className="rl-card" style={{ marginBottom: 16 }}>
            <div className="rl-card-head">
              <div>
                <h2 className="rl-section-title" style={{ margin: 0 }}>
                  Video Playback & Physical Pothole Identity Linking
                </h2>
                <p style={{ margin: '4px 0 0', fontSize: 13, color: 'var(--rl-text-secondary)' }}>
                  Distinct metrics preserved: raw Frame Boxes are NOT physical potholes. Multiple frames linked to one{' '}
                  <code>gt_event_id</code> represent sightings of a single physical road defect.
                </p>
              </div>
              <select
                className="rl-select"
                style={{ width: 280 }}
                value={selectedVideoKey}
                onChange={(e) => setSelectedVideoKey(e.target.value)}
                aria-label="Select inspection video"
              >
                {videoSources.map((v) => (
                  <option key={String(v.video_key)} value={String(v.video_key)}>
                    {String(v.filename)} ({String(v.frame_count)} frames)
                  </option>
                ))}
              </select>
            </div>

            {currentVideoMeta?.has_video_file ? (
              <div>
                <video
                  ref={videoElRef}
                  controls
                  style={{ width: '100%', maxHeight: 420, background: '#0B1220', borderRadius: 6 }}
                  src={`/api/media/video?path=${encodeURIComponent(currentVideoMeta.filepath)}&role=${role}`}
                />
                <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginTop: 8, flexWrap: 'wrap' }}>
                  <span style={{ fontSize: 12, color: 'var(--rl-text-secondary)' }}>Playback speed:</span>
                  {[0.25, 0.5, 1, 1.5].map((rate) => (
                    <button
                      key={rate}
                      type="button"
                      className="rl-btn rl-btn-sm"
                      aria-pressed={playbackRate === rate}
                      onClick={() => {
                        setPlaybackRate(rate);
                        if (videoElRef.current) videoElRef.current.playbackRate = rate;
                      }}
                    >
                      {rate}x
                    </button>
                  ))}
                </div>
              </div>
            ) : (
              <div className="rl-alert rl-alert-info">
                Full MP4 file for this dashcam series resides on the lab workstation; extracted annotation frames and linked physical pothole IDs remain browsable below.
              </div>
            )}
          </div>

          <div className="rl-grid-2">
            <div className="rl-card">
              <h3 className="rl-section-title">
                Physical Pothole IDs ({videoFramesData.physical_potholes.length} verified physical entities)
              </h3>
              <div style={{ display: 'flex', flexDirection: 'column', gap: 8, maxHeight: 340, overflowY: 'auto' }}>
                {videoFramesData.physical_potholes.map((p) => (
                  <div key={p.gt_event_id} style={{ padding: 10, border: '1px solid var(--rl-border)', borderRadius: 6 }}>
                    <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                      <strong className="mono">{p.gt_event_id}</strong>
                      <span className="rl-badge rl-badge-info">{p.sightings} frame sighting(s)</span>
                    </div>
                    <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap', marginTop: 6 }}>
                      {p.frames.map((fr) => (
                        <button
                          key={fr.image_id}
                          type="button"
                          className="rl-btn rl-btn-sm"
                          onClick={() => {
                            setSelectedImageId(fr.image_id);
                            setStudioTab('images');
                          }}
                        >
                          {fr.timestamp_ms ? formatMs(Number(fr.timestamp_ms)) : fr.image_id}
                        </button>
                      ))}
                    </div>
                  </div>
                ))}
                {!videoFramesData.physical_potholes.length && (
                  <div style={{ fontSize: 13, color: 'var(--rl-text-secondary)' }}>
                    No <code>gt_event_id</code> physical pothole links assigned in this video yet.
                  </div>
                )}
              </div>
            </div>

            <div className="rl-card">
              <h3 className="rl-section-title">
                Extracted Frame Sequence ({videoFramesData.frames.length} frames)
              </h3>
              <div style={{ display: 'flex', flexDirection: 'column', gap: 6, maxHeight: 340, overflowY: 'auto' }}>
                {videoFramesData.frames.map((fr) => (
                  <div
                    key={fr.image_id}
                    style={{
                      display: 'flex',
                      alignItems: 'center',
                      justifyContent: 'space-between',
                      padding: '6px 10px',
                      border: '1px solid var(--rl-border)',
                      borderRadius: 6,
                    }}
                  >
                    <div>
                      <div className="mono" style={{ fontSize: 12 }}>
                        {fr.image_id}
                      </div>
                      <div style={{ fontSize: 11, color: 'var(--rl-text-secondary)' }}>
                        {fr.timestamp_ms ? formatMs(Number(fr.timestamp_ms)) : 'No timestamp'} · {fr.pothole_count}P / {fr.negative_count}N
                      </div>
                    </div>
                    <div style={{ display: 'flex', gap: 6 }}>
                      {fr.timestamp_ms && videoElRef.current && (
                        <button
                          type="button"
                          className="rl-btn rl-btn-sm"
                          onClick={() => {
                            if (videoElRef.current) {
                              videoElRef.current.currentTime = Number(fr.timestamp_ms) / 1000;
                            }
                          }}
                        >
                          Seek Video
                        </button>
                      )}
                      <button
                        type="button"
                        className="rl-btn rl-btn-sm rl-btn-primary"
                        onClick={() => {
                          setSelectedImageId(fr.image_id);
                          setStudioTab('images');
                        }}
                      >
                        Label Frame
                      </button>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </div>
      )}

      {shortcutsOpen && (
        <div className="rl-modal-backdrop" role="dialog" aria-modal="true" aria-label="Annotation Studio keyboard shortcuts">
          <div className="rl-modal">
            <div className="rl-card-head">
              <strong>Annotation Studio Keyboard Shortcuts</strong>
              <button type="button" className="rl-icon-btn" onClick={() => setShortcutsOpen(false)} aria-label="Close shortcuts dialog">
                <X size={16} />
              </button>
            </div>
            <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 8, fontSize: 13 }}>
              <div><kbd className="rl-kbd rl-kbd-light">B</kbd> or <kbd className="rl-kbd rl-kbd-light">D</kbd> Draw box</div>
              <div><kbd className="rl-kbd rl-kbd-light">V</kbd> Select / Move / Resize</div>
              <div><kbd className="rl-kbd rl-kbd-light">H</kbd> or hold <kbd className="rl-kbd rl-kbd-light">Space</kbd> Pan canvas</div>
              <div><kbd className="rl-kbd rl-kbd-light">P</kbd> Privacy redaction mask mode</div>
              <div><kbd className="rl-kbd rl-kbd-light">1</kbd> – <kbd className="rl-kbd rl-kbd-light">4</kbd> Quick class switch</div>
              <div><kbd className="rl-kbd rl-kbd-light">Tab</kbd> Toggle Focus Mode</div>
              <div><kbd className="rl-kbd rl-kbd-light">F</kbd> or <kbd className="rl-kbd rl-kbd-light">0</kbd> Fit frame</div>
              <div><kbd className="rl-kbd rl-kbd-light">+</kbd> / <kbd className="rl-kbd rl-kbd-light">-</kbd> Zoom in / out</div>
              <div><kbd className="rl-kbd rl-kbd-light">Ctrl/Cmd+Z</kbd> Undo / <kbd className="rl-kbd rl-kbd-light">+Shift+Z</kbd> Redo</div>
              <div><kbd className="rl-kbd rl-kbd-light">Ctrl/Cmd+S</kbd> Save boxes</div>
              <div><kbd className="rl-kbd rl-kbd-light">Ctrl/Cmd+Enter</kbd> Save & Next unreviewed</div>
              <div><kbd className="rl-kbd rl-kbd-light">N</kbd> No Potholes · <kbd className="rl-kbd rl-kbd-light">U</kbd> Uncertain · <kbd className="rl-kbd rl-kbd-light">J</kbd> Skip</div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
