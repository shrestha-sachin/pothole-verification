import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  ArrowRight,
  Cpu,
  ExternalLink,
  Film,
  GitBranch,
  Layers,
  Mail,
  Maximize2,
  Minimize2,
  Pause,
  Play,
  Presentation,
  RotateCcw,
  ScanSearch,
  Upload,
  UserCheck,
  Video,
} from 'lucide-react';
import type { NavPageId } from '../components/AppShell';
import type { WorkspaceRole } from '../types/platform';
import '../styles/home.css';

interface VideoAsset {
  available: boolean;
  url: string | null;
  size_mb: number | null;
}

interface ExampleAsset {
  available: boolean;
  url: string | null;
}

interface DetectorEvalMetrics {
  mAP50?: number;
  mAP50_95?: number;
  precision?: number;
  recall?: number;
  false_positives_per_image?: number;
  latency_ms_mean?: number;
}

interface DetectorEvalRow {
  model: string;
  model_stem?: string;
  experiment_profile: string;
  preprocessing_profile?: string;
  tile_wide_roi?: boolean;
  metrics?: DetectorEvalMetrics;
}

interface SymposiumOverviewPayload {
  demo_directory: string;
  videos: Record<string, VideoAsset>;
  examples: Record<string, ExampleAsset>;
  samples?: Array<{ name: string; url: string }>;
  available_detectors?: string[];
  available_verifiers?: string[];
  dataset: {
    splits?: Record<string, { images: number; positive_images: number; negative_images: number; pothole_boxes: number }>;
    raw_audit_by_source?: Record<string, { total: number; reviewed: number; positives: number; total_boxes: number }>;
    verifier_crops_available?: boolean;
  };
  detector_experiments?: {
    evaluated: DetectorEvalRow[];
  };
  pipeline_status?: {
    detector_weights_available?: boolean;
    verifier_weights_available: boolean;
    event_evaluations_available: boolean;
  };
}

interface PredictDetection {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  conf: number;
  verifier_score: number | null;
  verified_pothole: boolean | null;
}

interface PredictResult {
  media_type?: 'image' | 'video';
  model_used: string;
  preprocessing: string;
  verifier_used: string | null;
  inference_ms: number;
  image_width: number;
  image_height: number;
  detections: PredictDetection[];
  frame_results?: Array<{ t: number; detections: PredictDetection[] }>;
}

type DemoViewMode = 'raw_vs_processed' | 'combined' | 'detector_vs_verified';

const PIPELINE = [
  { id: 'video', title: 'Road Video', sub: 'Smartphone & dashcam footage', detail: 'Ingests MP4, MOV, or AVI road video.', icon: Video },
  { id: 'sampling', title: 'Frame Sampling', sub: 'Interval extraction', detail: 'Bounded-memory OpenCV sampling without loading full video into RAM.', icon: Film },
  { id: 'detector', title: 'YOLO11n', sub: 'Candidate detection', detail: '960px Road ROI + horizontal overlap tiling (Experiment C).', icon: ScanSearch },
  { id: 'tracker', title: 'BoT-SORT', sub: 'Event grouping', detail: 'Groups repeated detections into candidate events and selects sharpest crop.', icon: Layers },
  { id: 'verifier', title: 'MobileNetV3-Small', sub: 'Visual verification', detail: '224×224 crop classifier. Interface implemented; checkpoint training pending.', icon: Cpu },
  { id: 'review', title: 'Human Review', sub: 'Evidence inspection', detail: 'Surfaces candidate events in the inspection workspace for human confirmation.', icon: UserCheck },
];

const EXAMPLES = [
  { key: 'pothole', title: 'Actual Pothole', text: 'True pavement failure that should be retained.' },
  { key: 'shadow', title: 'Road Shadow', text: 'High-contrast shadow on intact asphalt (potential false positive).' },
  { key: 'repaired_patch', title: 'Repaired Asphalt Patch', text: 'Sealed road patch with distinct seams (potential false positive).' },
  { key: 'manhole_cover', title: 'Manhole Cover', text: 'Recessed utility casting (potential false positive).' },
];

function RoadFeatureSchematic({ kind }: { kind: string }) {
  return (
    <svg viewBox="0 0 320 200" width="100%" height="100%" aria-hidden="true">
      <defs>
        <linearGradient id={`asphalt-${kind}`} x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stopColor="#2c3531" />
          <stop offset="100%" stopColor="#1e2622" />
        </linearGradient>
      </defs>
      <rect width="320" height="200" fill={`url(#asphalt-${kind})`} />
      {/* Subtle lane stripe */}
      <rect x="0" y="16" width="320" height="4" fill="rgba(255,255,255,0.12)" />
      <rect x="28" y="176" width="54" height="5" rx="2" fill="rgba(234,179,8,0.45)" />
      <rect x="132" y="176" width="54" height="5" rx="2" fill="rgba(234,179,8,0.45)" />
      <rect x="236" y="176" width="54" height="5" rx="2" fill="rgba(234,179,8,0.45)" />

      {kind === 'pothole' && (
        <>
          <path d="M98,96 C105,68 158,62 198,75 C224,84 230,118 205,134 C174,148 112,140 98,116 Z" fill="#0d110f" stroke="#4b5550" strokeWidth="3" />
          <path d="M114,98 C126,84 166,80 192,90 C206,96 205,116 186,122 C158,128 118,118 114,98 Z" fill="#050706" />
          <rect x="86" y="58" width="150" height="94" rx="4" fill="none" stroke="#22c55e" strokeWidth="2.5" />
          <rect x="86" y="40" width="98" height="18" rx="3" fill="#16a34a" />
          <text x="92" y="53" fill="#ffffff" fontSize="10.5" fontWeight="700" fontFamily="monospace">POTHOLE · KEEP</text>
        </>
      )}

      {kind === 'shadow' && (
        <>
          <path d="M55,142 C82,102 128,74 226,64 L274,104 C205,124 146,144 86,158 Z" fill="rgba(8,11,10,0.72)" />
          <rect x="96" y="66" width="136" height="82" rx="4" fill="none" stroke="#f59e0b" strokeWidth="2.2" strokeDasharray="6 4" />
          <rect x="96" y="48" width="108" height="18" rx="3" fill="#b45309" />
          <text x="102" y="61" fill="#ffffff" fontSize="10.5" fontWeight="700" fontFamily="monospace">SHADOW · FILTER</text>
        </>
      )}

      {kind === 'repaired_patch' && (
        <>
          <polygon points="88,76 224,68 236,132 94,140" fill="#141917" stroke="#3c4641" strokeWidth="2" />
          <line x1="94" y1="106" x2="230" y2="98" stroke="#262e2a" strokeWidth="1.5" />
          <rect x="82" y="62" width="160" height="84" rx="4" fill="none" stroke="#f59e0b" strokeWidth="2.2" strokeDasharray="6 4" />
          <rect x="82" y="44" width="104" height="18" rx="3" fill="#b45309" />
          <text x="88" y="57" fill="#ffffff" fontSize="10.5" fontWeight="700" fontFamily="monospace">PATCH · FILTER</text>
        </>
      )}

      {kind === 'manhole_cover' && (
        <>
          <ellipse cx="160" cy="105" rx="48" ry="32" fill="#151b18" stroke="#525e58" strokeWidth="3" />
          <ellipse cx="160" cy="105" rx="38" ry="24" fill="#232b27" stroke="#3c4742" strokeWidth="1.5" />
          <line x1="132" y1="105" x2="188" y2="105" stroke="#3c4742" strokeWidth="2" />
          <line x1="160" y1="86" x2="160" y2="124" stroke="#3c4742" strokeWidth="2" />
          <rect x="104" y="66" width="112" height="78" rx="4" fill="none" stroke="#f59e0b" strokeWidth="2.2" strokeDasharray="6 4" />
          <rect x="104" y="48" width="112" height="18" rx="3" fill="#b45309" />
          <text x="110" y="61" fill="#ffffff" fontSize="10.5" fontWeight="700" fontFamily="monospace">MANHOLE · FILTER</text>
        </>
      )}
    </svg>
  );
}

function fmtTime(sec: number): string {
  if (!Number.isFinite(sec) || sec < 0) return '00:00';
  const m = Math.floor(sec / 60);
  const s = Math.floor(sec % 60);
  return `${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}`;
}

export function HomePage({
  role,
  onNavigate,
  presentationMode,
  onTogglePresentationMode,
}: {
  role: WorkspaceRole;
  onNavigate: (page: NavPageId) => void;
  presentationMode: boolean;
  onTogglePresentationMode: (next: boolean) => void;
}) {
  const [data, setData] = useState<SymposiumOverviewPayload | null>(null);
  const [demoMode, setDemoMode] = useState<DemoViewMode>('raw_vs_processed');
  const [selectedStage, setSelectedStage] = useState<string>('verifier');
  const [isPlaying, setIsPlaying] = useState<boolean>(true);
  const [autoplayBlocked, setAutoplayBlocked] = useState<boolean>(false);
  const [timecode, setTimecode] = useState<{ cur: number; dur: number }>({ cur: 0, dur: 0 });

  // Interactive model state
  const [selectedModel, setSelectedModel] = useState<string>('');
  const [confThreshold, setConfThreshold] = useState<number>(0.25);
  const [verifiedOnly, setVerifiedOnly] = useState<boolean>(false);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [previewKind, setPreviewKind] = useState<'image' | 'video'>('image');
  const [previewLabel, setPreviewLabel] = useState<string>('');
  const [uploadedFile, setUploadedFile] = useState<File | null>(null);
  const [selectedSampleName, setSelectedSampleName] = useState<string | null>(null);
  const [predicting, setPredicting] = useState<boolean>(false);
  const [scanPulse, setScanPulse] = useState<boolean>(false);
  const [videoTimeSec, setVideoTimeSec] = useState<number>(0);
  const [predictError, setPredictError] = useState<string | null>(null);
  const [predictResult, setPredictResult] = useState<PredictResult | null>(null);

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const tryVideoRef = useRef<HTMLVideoElement | null>(null);
  const demoRef = useRef<HTMLDivElement | null>(null);
  const leftRef = useRef<HTMLVideoElement | null>(null);
  const rightRef = useRef<HTMLVideoElement | null>(null);
  const singleRef = useRef<HTMLVideoElement | null>(null);

  useEffect(() => {
    let cancelled = false;
    fetch('/api/symposium/overview')
      .then((res) => (res.ok ? res.json() : null))
      .then((payload: SymposiumOverviewPayload | null) => {
        if (!cancelled && payload) {
          setData(payload);
          if (payload.available_detectors && payload.available_detectors.length > 0) {
            const preferred =
              payload.available_detectors.find((n) => n.includes('yolo26x_balanced_v1')) ||
              payload.available_detectors.find((n) => n.includes('exp_c')) ||
              payload.available_detectors[0];
            setSelectedModel(preferred);
          }
        }
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, []);

  const videos = data?.videos || {};
  const hasCombined = Boolean(videos['combined.mp4']?.available && videos['combined.mp4']?.url);
  const hasDetVsVer = Boolean(videos['detector_only.mp4']?.available && videos['verified.mp4']?.available);

  const leftUrl = demoMode === 'detector_vs_verified' ? videos['detector_only.mp4']?.url || null : videos['original.mp4']?.url || null;
  const rightUrl = demoMode === 'detector_vs_verified' ? videos['verified.mp4']?.url || null : videos['processed.mp4']?.url || null;
  const combinedUrl = videos['combined.mp4']?.url || null;
  const hasActiveMedia = demoMode === 'combined' ? Boolean(combinedUrl) : Boolean(leftUrl || rightUrl);

  useEffect(() => {
    const targets =
      demoMode === 'combined'
        ? [singleRef.current].filter((v): v is HTMLVideoElement => Boolean(v))
        : [leftRef.current, rightRef.current].filter((v): v is HTMLVideoElement => Boolean(v));
    if (targets.length === 0) return;

    let blocked = false;
    Promise.all(
      targets.map((v) => {
        v.muted = true;
        return v.play().catch(() => {
          blocked = true;
        });
      }),
    ).then(() => {
      setAutoplayBlocked(blocked);
      setIsPlaying(!blocked);
    });
  }, [demoMode, leftUrl, rightUrl, combinedUrl]);

  useEffect(() => {
    const id = window.setInterval(() => {
      const lead = demoMode === 'combined' ? singleRef.current : (leftRef.current || rightRef.current);
      if (lead && Number.isFinite(lead.duration)) {
        setTimecode({ cur: lead.currentTime || 0, dur: lead.duration || 0 });
      }
      if (demoMode === 'combined') return;
      const l = leftRef.current;
      const r = rightRef.current;
      if (!l || !r || l.paused || r.paused) return;
      if (Math.abs(l.currentTime - r.currentTime) > 0.25) {
        r.currentTime = l.currentTime;
      }
    }, 500);
    return () => window.clearInterval(id);
  }, [demoMode]);

  const togglePlay = useCallback(() => {
    const targets =
      demoMode === 'combined'
        ? [singleRef.current].filter((v): v is HTMLVideoElement => Boolean(v))
        : [leftRef.current, rightRef.current].filter((v): v is HTMLVideoElement => Boolean(v));
    if (targets.length === 0) return;
    const shouldPlay = targets.some((v) => v.paused);
    if (shouldPlay) {
      if (targets.length === 2) targets[1].currentTime = targets[0].currentTime;
      Promise.all(targets.map((v) => v.play().catch(() => {}))).then(() => {
        setIsPlaying(true);
        setAutoplayBlocked(false);
      });
    } else {
      targets.forEach((v) => v.pause());
      setIsPlaying(false);
    }
  }, [demoMode]);

  const restartVideos = useCallback(() => {
    const targets =
      demoMode === 'combined'
        ? [singleRef.current].filter((v): v is HTMLVideoElement => Boolean(v))
        : [leftRef.current, rightRef.current].filter((v): v is HTMLVideoElement => Boolean(v));
    targets.forEach((v) => {
      v.currentTime = 0;
      v.play().catch(() => {});
    });
    if (targets.length > 0) {
      setIsPlaying(true);
      setAutoplayBlocked(false);
    }
  }, [demoMode]);

  const toggleFullscreen = useCallback(() => {
    const el = demoRef.current;
    if (!el) return;
    if (document.fullscreenElement) {
      document.exitFullscreen().catch(() => {});
    } else {
      el.requestFullscreen?.().catch(() => {});
    }
  }, []);

  const scrollTo = (id: string) => {
    document.getElementById(id)?.scrollIntoView({ behavior: 'smooth', block: 'start' });
  };

  const dashboardTarget: NavPageId = role === 'public_contributor' ? 'contributions' : 'overview';
  const demoDir = data?.demo_directory || 'results/symposium_demo';

  const splits = data?.dataset?.splits || {};
  const trainCount = splits.train?.images || 0;
  const valCount = splits.val?.images || 0;
  const testCount = splits.test?.images || 0;
  const curatedTotal = trainCount + valCount + testCount;

  const rawSources = data?.dataset?.raw_audit_by_source || {};
  const rawTotal = Object.values(rawSources).reduce((acc, s) => acc + (s?.total || 0), 0);

  const evaluated = data?.detector_experiments?.evaluated || [];
  const maxMap50 = useMemo(() => Math.max(0.2, ...evaluated.map((d) => d.metrics?.mAP50 ?? 0)), [evaluated]);

  const verifierReady = Boolean(data?.pipeline_status?.verifier_weights_available);
  const eventEvalReady = Boolean(data?.pipeline_status?.event_evaluations_available);
  const activeStage = PIPELINE.find((s) => s.id === selectedStage) || PIPELINE[0];
  const availableDetectors = data?.available_detectors || [];
  const samples = data?.samples || [];

  const runInference = useCallback(
    async (fileArg?: File | null, sampleArg?: string | null) => {
      const targetFile = fileArg !== undefined ? fileArg : uploadedFile;
      const targetSample = sampleArg !== undefined ? sampleArg : selectedSampleName;
      if (!targetFile && !targetSample) return;

      setPredicting(true);
      setScanPulse(true);
      setPredictError(null);
      try {
        const fd = new FormData();
        if (targetFile) {
          fd.append('file', targetFile);
        } else if (targetSample) {
          fd.append('sample_path', `samples/${targetSample}`);
        }
        if (selectedModel) {
          fd.append('model_name', selectedModel);
        }
        const res = await fetch('/api/symposium/predict', { method: 'POST', body: fd });
        const body = await res.json();
        if (!res.ok) {
          setPredictError(body?.error || `Prediction failed (${res.status})`);
          setPredictResult(null);
        } else {
          setPredictResult(body as PredictResult);
        }
      } catch (err) {
        setPredictError(err instanceof Error ? err.message : 'Unable to reach inference server.');
      } finally {
        setPredicting(false);
        window.setTimeout(() => setScanPulse(false), 1400);
      }
    },
    [uploadedFile, selectedSampleName, selectedModel],
  );

  const handleFileChosen = (file: File | undefined | null) => {
    if (!file) return;
    if (previewUrl && previewUrl.startsWith('blob:')) {
      URL.revokeObjectURL(previewUrl);
    }
    const isVid = file.type.startsWith('video/') || /\.(mp4|mov|webm|avi)$/i.test(file.name);
    const nextUrl = URL.createObjectURL(file);
    setPreviewUrl(nextUrl);
    setPreviewKind(isVid ? 'video' : 'image');
    setPreviewLabel(file.name);
    setUploadedFile(file);
    setSelectedSampleName(null);
    setVideoTimeSec(0);
    setPredictResult(null);
    setPredictError(null);
    runInference(file, null);
  };

  const handleSelectSample = (sample: { name: string; url: string }) => {
    if (previewUrl && previewUrl.startsWith('blob:')) {
      URL.revokeObjectURL(previewUrl);
    }
    const isVid = /\.(mp4|mov|webm|avi)$/i.test(sample.name);
    setPreviewUrl(sample.url);
    setPreviewKind(isVid ? 'video' : 'image');
    setPreviewLabel(sample.name);
    setUploadedFile(null);
    setSelectedSampleName(sample.name);
    setVideoTimeSec(0);
    setPredictResult(null);
    setPredictError(null);
    runInference(null, sample.name);
  };

  const visibleDetections = useMemo(() => {
    if (!predictResult) return [];
    let activeList = predictResult.detections;
    if (predictResult.media_type === 'video' && predictResult.frame_results && predictResult.frame_results.length > 0) {
      let best = predictResult.frame_results[0];
      let bestDiff = Math.abs(videoTimeSec - best.t);
      for (const fr of predictResult.frame_results) {
        const diff = Math.abs(videoTimeSec - fr.t);
        if (diff < bestDiff) {
          best = fr;
          bestDiff = diff;
        }
      }
      activeList = best.detections;
    }
    return activeList.filter((d) => {
      if (d.conf < confThreshold) return false;
      if (verifiedOnly && d.verified_pothole === false) return false;
      return true;
    });
  }, [predictResult, confThreshold, verifiedOnly, videoTimeSec]);

  return (
    <div className={`symp-site ${presentationMode ? 'symp-presentation' : ''}`}>
      {presentationMode ? (
        <button type="button" className="symp-pres-exit" onClick={() => onTogglePresentationMode(false)}>
          <Minimize2 size={13} />
          Exit (Esc)
        </button>
      ) : (
        <header className="symp-nav">
          <div className="symp-nav-inner">
            <div className="symp-brand">
              <span className="symp-brand-dot" aria-hidden="true" />
              <span>Pothole Verification</span>
            </div>

            <nav className="symp-nav-links" aria-label="Main navigation">
              <button type="button" className="symp-nav-link" onClick={() => scrollTo('demo')}>Demo</button>
              <button type="button" className="symp-nav-link" onClick={() => scrollTo('try-model')}>Try Model</button>
              <button type="button" className="symp-nav-link" onClick={() => scrollTo('how-it-works')}>Architecture</button>
              <button type="button" className="symp-nav-link" onClick={() => scrollTo('results')}>Results</button>
              <button type="button" className="symp-nav-link" onClick={() => scrollTo('dataset')}>Dataset</button>
            </nav>

            <div className="symp-nav-actions">
              <button
                type="button"
                className="symp-btn symp-btn-icon"
                onClick={() => onTogglePresentationMode(true)}
                title="Presentation Mode"
                aria-label="Presentation Mode"
              >
                <Presentation size={15} />
              </button>
              <button type="button" className="symp-btn symp-btn-primary" onClick={() => onNavigate(dashboardTarget)}>
                Open Platform
                <ArrowRight size={14} />
              </button>
            </div>
          </div>
        </header>
      )}

      {/* Hero with Subtle Atmospheric Backdrop */}
      <div className="symp-hero-backdrop">
        <div className="symp-wrap">
          <section className="symp-hero">
            <h1 className="symp-h1">Reducing False Pothole Reports from Smartphone Video</h1>
            <p className="symp-subtitle">
              Two-stage road inspection combining YOLO11n candidate detection with MobileNetV3-Small visual verification to filter shadows, asphalt patches, and manhole covers while keeping real road damage.
            </p>
            {!presentationMode && (
              <div className="symp-hero-actions">
                <button type="button" className="symp-btn symp-btn-primary" onClick={() => scrollTo('try-model')}>
                  Try the Model
                </button>
                <button type="button" className="symp-btn" onClick={() => scrollTo('demo')}>
                  Watch Video Demo
                </button>
                <span className="symp-hero-byline">
                  Sachin Shrestha · University of Wisconsin–Green Bay
                </span>
              </div>
            )}
          </section>
        </div>
      </div>

      {/* System Demonstration */}
      <section id="demo" ref={demoRef} className="symp-band-demo">
        <div className="symp-wrap">
          <div className="symp-sec-head">
            <h2 className="symp-h2">System Demonstration</h2>

            <div className="symp-demo-controls">
              {(hasCombined || hasDetVsVer) && (
                <div className="symp-tabs" role="tablist">
                  <button
                    type="button"
                    role="tab"
                    aria-selected={demoMode === 'raw_vs_processed'}
                    className={`symp-tab ${demoMode === 'raw_vs_processed' ? 'active' : ''}`}
                    onClick={() => setDemoMode('raw_vs_processed')}
                  >
                    Raw vs. Processed
                  </button>
                  {hasCombined && (
                    <button
                      type="button"
                      role="tab"
                      aria-selected={demoMode === 'combined'}
                      className={`symp-tab ${demoMode === 'combined' ? 'active' : ''}`}
                      onClick={() => setDemoMode('combined')}
                    >
                      Combined
                    </button>
                  )}
                  {hasDetVsVer && (
                    <button
                      type="button"
                      role="tab"
                      aria-selected={demoMode === 'detector_vs_verified'}
                      className={`symp-tab ${demoMode === 'detector_vs_verified' ? 'active' : ''}`}
                      onClick={() => setDemoMode('detector_vs_verified')}
                    >
                      Detector vs. Verified
                    </button>
                  )}
                </div>
              )}

              {hasActiveMedia && (
                <span className="symp-timecode">
                  {fmtTime(timecode.cur)} / {fmtTime(timecode.dur)}
                </span>
              )}
              <button type="button" className="symp-btn" onClick={togglePlay} disabled={!hasActiveMedia}>
                {isPlaying ? <Pause size={13} /> : <Play size={13} />}
                {isPlaying ? 'Pause' : 'Play'}
              </button>
              <button type="button" className="symp-btn" onClick={restartVideos} disabled={!hasActiveMedia}>
                <RotateCcw size={13} />
                Restart
              </button>
              <button type="button" className="symp-btn" onClick={toggleFullscreen}>
                <Maximize2 size={13} />
                Fullscreen
              </button>
            </div>
          </div>

          {demoMode === 'combined' ? (
            <div className="symp-video-grid single">
              <figure className="symp-video-figure">
                <div className="symp-video-stage">
                  {combinedUrl ? (
                    <video ref={singleRef} className="symp-video-el" src={combinedUrl} autoPlay loop muted playsInline preload="auto" />
                  ) : (
                    <div className="symp-video-empty">
                      <Video size={22} />
                      <span>Place combined comparison MP4 at <code>{demoDir}/combined.mp4</code></span>
                    </div>
                  )}
                </div>
                <figcaption className="symp-video-cap">
                  <strong>Combined Side-by-Side Comparison</strong>
                  <span>Original footage alongside AI-processed output</span>
                </figcaption>
              </figure>
            </div>
          ) : (
            <div className="symp-video-grid">
              <figure className="symp-video-figure">
                <div className="symp-video-stage">
                  {leftUrl ? (
                    <>
                      <video ref={leftRef} className="symp-video-el" src={leftUrl} autoPlay loop muted playsInline preload="auto" />
                      {autoplayBlocked && (
                        <div className="symp-autoplay-overlay">
                          <button type="button" className="symp-btn symp-btn-primary" onClick={togglePlay}>
                            <Play size={14} /> Play Demo
                          </button>
                        </div>
                      )}
                    </>
                  ) : (
                    <div className="symp-video-empty">
                      <Video size={22} />
                      <span>Place H.264 MP4 at <code>{demoDir}/{demoMode === 'detector_vs_verified' ? 'detector_only.mp4' : 'original.mp4'}</code></span>
                    </div>
                  )}
                </div>
                <figcaption className="symp-video-cap">
                  <strong>{demoMode === 'detector_vs_verified' ? 'Detector-Only (Policy A)' : 'Original Footage'}</strong>
                  <span>{demoMode === 'detector_vs_verified' ? 'Unverified detector alerts' : 'Input road video before AI analysis'}</span>
                </figcaption>
              </figure>

              <figure className="symp-video-figure">
                <div className="symp-video-stage">
                  {rightUrl ? (
                    <video ref={rightRef} className="symp-video-el" src={rightUrl} autoPlay loop muted playsInline preload="auto" />
                  ) : (
                    <div className="symp-video-empty">
                      <Video size={22} />
                      <span>Place H.264 MP4 at <code>{demoDir}/{demoMode === 'detector_vs_verified' ? 'verified.mp4' : 'processed.mp4'}</code></span>
                    </div>
                  )}
                </div>
                <figcaption className="symp-video-cap">
                  <strong>{demoMode === 'detector_vs_verified' ? 'Visually Verified (Policy C)' : 'AI-Processed Footage'}</strong>
                  <span>{demoMode === 'detector_vs_verified' ? 'MobileNetV3-Small verified events' : 'Pothole detection and visual verification'}</span>
                </figcaption>
              </figure>
            </div>
          )}
        </div>
      </section>

      {/* Interactive Model Playground */}
      <section id="try-model" className="symp-band alt">
        <div className="symp-wrap">
          <div className="symp-sec-head">
            <div>
              <h2 className="symp-h2">Try the Trained Model</h2>
              <p className="symp-lead">
                Upload a road image or video clip to run live detection and adjust the confidence threshold interactively.
              </p>
            </div>
          </div>

          <div className="symp-try-grid">
            <div className="symp-try-controls">
              <input
                ref={fileInputRef}
                type="file"
                accept="image/jpeg,image/png,image/webp,video/mp4,video/quicktime,video/webm"
                style={{ display: 'none' }}
                onChange={(e) => handleFileChosen(e.target.files?.[0])}
              />
              <div
                role="button"
                tabIndex={0}
                className="symp-dropzone"
                onClick={() => fileInputRef.current?.click()}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' || e.key === ' ') {
                    e.preventDefault();
                    fileInputRef.current?.click();
                  }
                }}
                onDragOver={(e) => e.preventDefault()}
                onDrop={(e) => {
                  e.preventDefault();
                  handleFileChosen(e.dataTransfer.files?.[0]);
                }}
              >
                <Upload size={18} color="#0e4d34" />
                <strong style={{ color: 'var(--ink)' }}>
                  {previewLabel ? `Selected: ${previewLabel}` : 'Upload Road Image or Video'}
                </strong>
                <span>JPG, PNG, WebP, MP4, or MOV (click or drop)</span>
              </div>

              {samples.length > 0 && (
                <div className="symp-field">
                  <label>Sample Road Frames</label>
                  <div className="symp-sample-list">
                    {samples.map((s) => (
                      <button
                        key={s.name}
                        type="button"
                        className={`symp-btn ${selectedSampleName === s.name ? 'symp-btn-primary' : ''}`}
                        onClick={() => handleSelectSample(s)}
                      >
                        {s.name}
                      </button>
                    ))}
                  </div>
                </div>
              )}

              <div className="symp-field">
                <label htmlFor="symp-model-select">Detector Checkpoint</label>
                {availableDetectors.length > 0 ? (
                  <select
                    id="symp-model-select"
                    className="symp-select"
                    value={selectedModel}
                    onChange={(e) => setSelectedModel(e.target.value)}
                  >
                    {availableDetectors.map((name) => (
                      <option key={name} value={name}>{name}</option>
                    ))}
                  </select>
                ) : (
                  <span style={{ fontSize: 12.5, color: 'var(--ink-3)' }}>
                    Place trained checkpoint (e.g. <code>models/detector/yolo11n_exp_c.pt</code>) to enable inference.
                  </span>
                )}
              </div>

              <div className="symp-field">
                <label htmlFor="symp-conf-slider">
                  <span>Confidence Threshold</span>
                  <span>{confThreshold.toFixed(2)}</span>
                </label>
                <input
                  id="symp-conf-slider"
                  className="symp-range"
                  type="range"
                  min={0.15}
                  max={0.85}
                  step={0.05}
                  value={confThreshold}
                  onChange={(e) => setConfThreshold(Number(e.target.value))}
                />
              </div>

              {predictResult?.verifier_used && (
                <label style={{ display: 'flex', alignItems: 'center', gap: 8, fontSize: 13, cursor: 'pointer' }}>
                  <input
                    type="checkbox"
                    checked={verifiedOnly}
                    onChange={(e) => setVerifiedOnly(e.target.checked)}
                  />
                  Show Stage-2 verified potholes only
                </label>
              )}

              <button
                type="button"
                className="symp-btn symp-btn-primary"
                disabled={predicting || (!uploadedFile && !selectedSampleName)}
                onClick={() => runInference()}
              >
                {predicting ? 'Running Inference...' : 'Run Detection'}
              </button>

              {predictError && <div className="symp-try-error">{predictError}</div>}
            </div>

            <div className="symp-try-viewer">
              <div className="symp-try-stage">
                <div className="symp-cv-grid-overlay" />
                {previewUrl ? (
                  <div className="symp-try-canvas-wrap">
                    {previewKind === 'video' ? (
                      <video
                        ref={tryVideoRef}
                        src={previewUrl}
                        autoPlay
                        loop
                        muted
                        playsInline
                        className="symp-try-img"
                        onTimeUpdate={(e) => setVideoTimeSec(e.currentTarget.currentTime)}
                      />
                    ) : (
                      <img src={previewUrl} alt="Road inspection input" className="symp-try-img" />
                    )}
                    {predictResult && predictResult.image_width > 0 && (
                      <svg
                        className="symp-try-svg"
                        viewBox={`0 0 ${predictResult.image_width} ${predictResult.image_height}`}
                        preserveAspectRatio="none"
                      >
                        {visibleDetections.map((d, idx) => {
                          const w = Math.max(1, d.x2 - d.x1);
                          const h = Math.max(1, d.y2 - d.y1);
                          const filteredOut = d.verified_pothole === false;
                          const stroke = filteredOut ? '#d97706' : '#22c55e';
                          const lbl =
                            d.verifier_score !== null
                              ? `det ${d.conf.toFixed(2)} · ver ${d.verifier_score.toFixed(2)}`
                              : `pothole ${d.conf.toFixed(2)}`;
                          const fontSize = Math.max(12, Math.round(predictResult.image_width * 0.015));
                          const labelY = Math.max(fontSize + 4, d.y1 - 6);
                          return (
                            <g key={idx}>
                              <rect
                                x={d.x1}
                                y={d.y1}
                                width={w}
                                height={h}
                                fill="none"
                                stroke={stroke}
                                strokeWidth={Math.max(2, Math.round(predictResult.image_width * 0.0025))}
                                strokeDasharray={filteredOut ? '6 4' : undefined}
                              />
                              <text
                                x={d.x1}
                                y={labelY}
                                fill={stroke}
                                fontSize={fontSize}
                                fontWeight={700}
                                style={{ paintOrder: 'stroke', stroke: '#0b0f0d', strokeWidth: 3 }}
                              >
                                {lbl}
                              </text>
                            </g>
                          );
                        })}
                      </svg>
                    )}
                  </div>
                ) : (
                  <div className="symp-cv-idle">
                    <div className="symp-cv-reticle">
                      <span className="symp-cv-corner tl" />
                      <span className="symp-cv-corner tr" />
                      <span className="symp-cv-corner bl" />
                      <span className="symp-cv-corner br" />
                      <span className="symp-cv-tag">YOLO11n · ROI_TILED</span>
                      <ScanSearch size={24} color="#4ade80" />
                      <span className="symp-cv-caption">Upload road image or video</span>
                      <span className="symp-cv-sub">960px · IoU 0.50 · conf {confThreshold.toFixed(2)}</span>
                    </div>
                  </div>
                )}

                {/* Unified CV scanline & HUD corners for idle, image, and video */}
                {(!previewUrl || predicting || scanPulse) && <div className="symp-cv-scanline" />}
                <div className="symp-cv-hud-corners">
                  <span className="symp-cv-corner tl" />
                  <span className="symp-cv-corner tr" />
                  <span className="symp-cv-corner bl" />
                  <span className="symp-cv-corner br" />
                </div>
              </div>

              <div className="symp-try-meta">
                {predictResult ? (
                  <>
                    <span>
                      <strong>{visibleDetections.length}</strong> detection{visibleDetections.length === 1 ? '' : 's'} shown
                      {' · '}<code>{predictResult.model_used}</code> ({predictResult.preprocessing})
                      {predictResult.verifier_used ? ` + ${predictResult.verifier_used}` : ' (detector only)'}
                    </span>
                    <span>{predictResult.inference_ms} ms</span>
                  </>
                ) : (
                  <>
                    <span>
                      Pipeline: <strong>{selectedModel || 'YOLO11n (awaiting weights)'}</strong> · conf &ge; {confThreshold.toFixed(2)}
                    </span>
                    <span>{verifierReady ? 'Stage-2 Verifier Ready' : 'Stage-1 Detector Mode'}</span>
                  </>
                )}
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* Why This Matters */}
      <section className="symp-band">
        <div className="symp-wrap">
          <div className="symp-sec-head">
            <div>
              <h2 className="symp-h2">Why This Research Matters</h2>
              <p className="symp-lead">
                Reduce unnecessary pothole reports without sacrificing the detection of genuine road damage.
              </p>
            </div>
          </div>

          <div className="symp-examples">
            {EXAMPLES.map((ex) => {
              const img = data?.examples?.[ex.key];
              return (
                <figure className="symp-ex-item" key={ex.key}>
                  <div className="symp-ex-media">
                    {img?.available && img.url ? (
                      <img src={img.url} alt={ex.title} />
                    ) : (
                      <RoadFeatureSchematic kind={ex.key} />
                    )}
                  </div>
                  <div className="symp-ex-title">{ex.title}</div>
                  <div className="symp-ex-sub">{ex.text}</div>
                </figure>
              );
            })}
          </div>
        </div>
      </section>

      {/* System Architecture & Policies */}
      <section id="how-it-works" className="symp-band alt">
        <div className="symp-wrap">
          <div className="symp-sec-head">
            <div>
              <h2 className="symp-h2">System Architecture &amp; Approach</h2>
              <p className="symp-lead">
                Select any stage in the pipeline to inspect its role. All three reporting policies share identical YOLO11n detections and BoT-SORT grouping; Policy C does not require Policy B&apos;s temporal rule.
              </p>
            </div>
          </div>

          <div className="symp-pipe">
            {PIPELINE.map((stage, i) => {
              const Icon = stage.icon;
              return (
                <div className="symp-pipe-step" key={stage.id}>
                  <button
                    type="button"
                    className={`symp-pipe-btn ${selectedStage === stage.id ? 'active' : ''}`}
                    onClick={() => setSelectedStage(stage.id)}
                  >
                    <Icon size={15} color="#0e4d34" />
                    <span className="symp-pipe-name">{stage.title}</span>
                    <span className="symp-pipe-sub">{stage.sub}</span>
                  </button>
                  {i < PIPELINE.length - 1 && (
                    <ArrowRight size={14} color="#0e4d34" className="symp-pipe-arrow-anim" />
                  )}
                </div>
              );
            })}
          </div>
          <p className="symp-pipe-detail">
            <strong>{activeStage.title}:</strong> {activeStage.detail}
          </p>

          <div className="symp-policies">
            <div className="symp-policy">
              <div className="symp-policy-k">Policy A</div>
              <h3>Detector Only</h3>
              <p>YOLO11n confidence threshold with shared candidate event grouping.</p>
            </div>
            <div className="symp-policy">
              <div className="symp-policy-k">Policy B</div>
              <h3>Temporal Verification</h3>
              <p>Requires repeated detections across sampled frames in a sliding window.</p>
            </div>
            <div className="symp-policy proposed">
              <div className="symp-policy-k">Policy C · Proposed</div>
              <h3>Learned Visual Verification</h3>
              <p>Classifies candidate evidence crops using MobileNetV3-Small.</p>
            </div>
          </div>
        </div>
      </section>

      {/* Results */}
      <section id="results" className="symp-band">
        <div className="symp-wrap">
          <div className="symp-sec-head">
            <div>
              <h2 className="symp-h2">Validation Benchmarks</h2>
              <p className="symp-lead">
                Detector evaluation on the validation split in original-image space.
              </p>
            </div>
          </div>

          {evaluated.length > 0 && (
            <div className="symp-split-2">
              <div className="symp-table-wrap">
                <table className="symp-table">
                  <thead>
                    <tr>
                      <th>Checkpoint</th>
                      <th>Preprocessing</th>
                      <th>mAP50</th>
                      <th>Precision</th>
                      <th>Recall</th>
                      <th>FP / img</th>
                      <th>Latency</th>
                    </tr>
                  </thead>
                  <tbody>
                    {evaluated.map((row) => {
                      const m = row.metrics || {};
                      const isExpC = (row.experiment_profile || '').includes('exp_c');
                      const name = row.model_stem ? `${row.model_stem}.pt` : row.model.split(/[/\\]/).pop() || row.model;
                      const prep = row.tile_wide_roi ? 'roi_tiled' : row.preprocessing_profile || 'full_frame';
                      return (
                        <tr key={row.model} className={isExpC ? 'hl' : ''}>
                          <td><code>{name}</code></td>
                          <td>{prep}</td>
                          <td>{(m.mAP50 ?? 0).toFixed(4)}</td>
                          <td>{(m.precision ?? 0).toFixed(4)}</td>
                          <td>{(m.recall ?? 0).toFixed(4)}</td>
                          <td>{(m.false_positives_per_image ?? 0).toFixed(4)}</td>
                          <td>{(m.latency_ms_mean ?? 0).toFixed(1)} ms</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>

              <div className="symp-bars">
                {evaluated.map((row) => {
                  const map50 = row.metrics?.mAP50 ?? 0;
                  const pct = Math.max(5, Math.round((map50 / maxMap50) * 100));
                  const name = row.model_stem ? `${row.model_stem}.pt` : row.model.split(/[/\\]/).pop() || row.model;
                  return (
                    <div key={row.model}>
                      <div className="symp-bar-meta">
                        <span style={{ color: 'var(--ink-2)' }}>{name}</span>
                        <span style={{ fontWeight: 600 }}>{map50.toFixed(4)}</span>
                      </div>
                      <div className="symp-bar-track">
                        <div className="symp-bar-fill" style={{ width: `${pct}%` }} />
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          )}

          <p className="symp-note">
            Status: Detector validation complete.{' '}
            {verifierReady ? 'Verifier metrics recorded.' : 'MobileNetV3-Small verifier training and '}
            {eventEvalReady ? 'Event-level evaluation recorded.' : 'end-to-end Policy A/B/C event evaluation in progress.'}
          </p>
        </div>
      </section>

      {/* Dataset */}
      <section id="dataset" className="symp-band alt">
        <div className="symp-wrap">
          <div className="symp-sec-head">
            <div>
              <h2 className="symp-h2">Dataset Overview</h2>
              <p className="symp-lead">
                {curatedTotal || 520} curated detector images from {rawTotal || 6005} audited raw images across RDD2022 USA, Mapillary, and local Green Bay footage using sequence-isolated splits.
              </p>
            </div>
          </div>

          <div className="symp-split-2">
            <div>
              {curatedTotal > 0 && (
                <div>
                  <div className="symp-stacked">
                    <div style={{ width: `${(trainCount / curatedTotal) * 100}%`, background: '#0e4d34' }} />
                    <div style={{ width: `${(valCount / curatedTotal) * 100}%`, background: '#3b8265' }} />
                    <div style={{ width: `${(testCount / curatedTotal) * 100}%`, background: '#9ab9aa' }} />
                  </div>
                  <div className="symp-legend">
                    <span><span className="symp-dot" style={{ background: '#0e4d34' }} />Train: <strong>{trainCount}</strong></span>
                    <span><span className="symp-dot" style={{ background: '#3b8265' }} />Val: <strong>{valCount}</strong></span>
                    <span><span className="symp-dot" style={{ background: '#9ab9aa' }} />Held-out Test: <strong>{testCount}</strong></span>
                  </div>
                </div>
              )}
              <p className="symp-note">
                Verifier crops export: {data?.dataset?.verifier_crops_available ? 'Available' : 'Pending'}. Frames from the same driving sequence stay in the same split.
              </p>
            </div>

            <div className="symp-table-wrap">
              <table className="symp-table">
                <thead>
                  <tr>
                    <th>Source</th>
                    <th>Total</th>
                    <th>Reviewed</th>
                    <th>Positives</th>
                    <th>Boxes</th>
                  </tr>
                </thead>
                <tbody>
                  {Object.entries(rawSources).map(([src, info]) => (
                    <tr key={src}>
                      <td><code>{src}</code></td>
                      <td>{info.total}</td>
                      <td>{info.reviewed}</td>
                      <td>{info.positives}</td>
                      <td>{info.total_boxes}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      </section>

      {/* Impact */}
      <section className="symp-band">
        <div className="symp-wrap">
          <div className="symp-sec-head">
            <h2 className="symp-h2">Potential Applications</h2>
          </div>
          <ul className="symp-impact-list">
            <li><strong>Efficient inspections:</strong> Prioritizes credible road defect candidates across survey routes.</li>
            <li><strong>Less manual triage:</strong> Filters recurring false alerts from shadows, patches, and utility covers.</li>
            <li><strong>Accessible capture:</strong> Operates on ordinary smartphone and dashcam road video.</li>
            <li><strong>Human-in-the-loop:</strong> Supplies organized visual evidence for engineering review.</li>
          </ul>
        </div>
      </section>

      {/* Footer */}
      <footer className="symp-footer">
        <div className="symp-wrap symp-footer-inner">
          <div>
            <strong style={{ color: 'var(--ink)' }}>Sachin Shrestha</strong> · Computer Science (COMP SCI 490) · University of Wisconsin–Green Bay
            <p className="symp-disclaimer">
              Academic research prototype providing inspection evidence for human review; not a certified road safety assessment tool.
            </p>
          </div>

          <div className="symp-footer-links">
            <a href="https://github.com/shrestha-sachin/pothole-verification" target="_blank" rel="noreferrer">
              <GitBranch size={14} /> GitHub <ExternalLink size={12} />
            </a>
            <a href="mailto:shres02@uwgb.edu">
              <Mail size={14} /> shres02@uwgb.edu
            </a>
          </div>
        </div>
      </footer>
    </div>
  );
}
