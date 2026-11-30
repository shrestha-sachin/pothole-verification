import React, { useCallback, useEffect, useImperativeHandle, useRef, useState } from 'react';
import {
  ANNOTATION_CATEGORIES,
  type AiDraftBox,
  type EditorBox,
  type RedactionMask,
} from '../types/platform';

export type CanvasToolMode = 'draw' | 'select' | 'pan' | 'redact';

export interface AnnotationCanvasHandle {
  zoomIn: () => void;
  zoomOut: () => void;
  fitView: () => void;
  resetActualSize: () => void;
}

interface AnnotationCanvasProps {
  imageUrl: string | null;
  imageAvailable: boolean;
  imageWidth: number;
  imageHeight: number;
  boxes: EditorBox[];
  onChangeBoxes: (next: EditorBox[], commitHistory?: boolean) => void;
  selectedBoxId: string | null;
  onSelectBoxId: (id: string | null) => void;
  mode: CanvasToolMode;
  onChangeMode: (mode: CanvasToolMode) => void;
  activeCategory: string;
  onChangeCategory?: (cat: string) => void;
  aiDrafts?: AiDraftBox[];
  showBoxes?: boolean;
  showAiDrafts?: boolean;
  showCrosshair?: boolean;
  showRoi?: boolean;
  redactionMasks?: RedactionMask[];
  onChangeRedactionMasks?: (next: RedactionMask[]) => void;
  selectedMaskId?: string | null;
  onSelectMaskId?: (id: string | null) => void;
  readOnly?: boolean;
  onUndo?: () => void;
  onRedo?: () => void;
  onSave?: () => void;
  onZoomChange?: (pct: number) => void;
  onCursorChange?: (pos: { x: number; y: number } | null) => void;
  onAcceptAiDraft?: (draft: AiDraftBox) => void;
}

const COLOR_MAP: Record<string, string> = Object.fromEntries(
  ANNOTATION_CATEGORIES.map((c) => [c.value, c.color]),
);

function clamp(val: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, val));
}

function getHandles(b: { x: number; y: number; w: number; h: number }) {
  const { x, y, w, h } = b;
  const r = x + w;
  const d = y + h;
  const mx = x + w / 2;
  const my = y + h / 2;
  return [
    [x, y, 'nw'],
    [mx, y, 'n'],
    [r, y, 'ne'],
    [r, my, 'e'],
    [r, d, 'se'],
    [mx, d, 's'],
    [x, d, 'sw'],
    [x, my, 'w'],
  ] as const;
}

export const AnnotationCanvas = React.forwardRef<AnnotationCanvasHandle, AnnotationCanvasProps>(
  function AnnotationCanvas(
    {
      imageUrl,
      imageAvailable,
      imageWidth,
      imageHeight,
      boxes,
      onChangeBoxes,
      selectedBoxId,
      onSelectBoxId,
      mode,
      onChangeMode,
      activeCategory,
      onChangeCategory,
      aiDrafts = [],
      showBoxes = true,
      showAiDrafts = true,
      showCrosshair = true,
      showRoi = false,
      redactionMasks = [],
      onChangeRedactionMasks,
      selectedMaskId = null,
      onSelectMaskId,
      readOnly = false,
      onUndo,
      onRedo,
      onSave,
      onZoomChange,
      onCursorChange,
      onAcceptAiDraft,
    },
    ref,
  ) {
    const stageRef = useRef<HTMLDivElement | null>(null);
    const canvasRef = useRef<HTMLCanvasElement | null>(null);
    const imgRef = useRef<HTMLImageElement | null>(null);
    const [imgLoaded, setImgLoaded] = useState(false);
    const [imgError, setImgError] = useState(false);

    const viewRef = useRef({ z: 1, tx: 0, ty: 0 });
    const [spacePressed, setSpacePressed] = useState(false);
    const pointerImgRef = useRef<{ x: number; y: number } | null>(null);

    const gestureRef = useRef<
      | null
      | {
          type: 'pan';
          startPx: number;
          startPy: number;
          origTx: number;
          origTy: number;
        }
      | {
          type: 'draw' | 'redact';
          startX: number;
          startY: number;
          preview?: { x: number; y: number; w: number; h: number };
        }
      | {
          type: 'move' | 'resize';
          targetKind: 'box' | 'mask';
          targetId: string;
          handle?: string;
          startX: number;
          startY: number;
          original: { x: number; y: number; w: number; h: number };
          latestRect?: { x: number; y: number; w: number; h: number };
          didChange?: boolean;
        }
    >(null);

    const rafRef = useRef<number>(0);

    const width = Math.max(1, imageWidth || 1280);
    const height = Math.max(1, imageHeight || 720);

    const reportZoom = useCallback(
      (z: number) => {
        onZoomChange?.(Math.round(z * 100));
      },
      [onZoomChange],
    );

    const drawFrame = useCallback(() => {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = requestAnimationFrame(() => {
        const stage = stageRef.current;
        const canvas = canvasRef.current;
        if (!stage || !canvas) return;
        const ctx = canvas.getContext('2d');
        if (!ctx) return;

        const dpr = window.devicePixelRatio || 1;
        const sw = Math.max(1, stage.clientWidth);
        const sh = Math.max(1, stage.clientHeight);
        if (canvas.width !== Math.round(sw * dpr) || canvas.height !== Math.round(sh * dpr)) {
          canvas.width = Math.round(sw * dpr);
          canvas.height = Math.round(sh * dpr);
        }

        const { z, tx, ty } = viewRef.current;
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        ctx.clearRect(0, 0, sw, sh);
        ctx.fillStyle = '#0B1220';
        ctx.fillRect(0, 0, sw, sh);

        ctx.save();
        ctx.translate(tx, ty);
        ctx.scale(z, z);

        // Draw base frame surface or honest offline placeholder
        if (imgLoaded && imgRef.current && imageAvailable) {
          ctx.drawImage(imgRef.current, 0, 0, width, height);
        } else {
          ctx.fillStyle = '#162238';
          ctx.fillRect(0, 0, width, height);
          ctx.strokeStyle = '#334155';
          ctx.lineWidth = 2 / z;
          ctx.strokeRect(0, 0, width, height);
          ctx.fillStyle = '#CBD5E1';
          ctx.font = `${Math.max(12, 16 / z)}px sans-serif`;
          const msg = imgError
            ? 'Source image could not be decoded on this workstation.'
            : !imageAvailable
              ? 'Raw source image is on lab storage; metadata & box coordinates remain inspectable.'
              : 'Loading image...';
          ctx.fillText(msg, 28 / z, 48 / z);
        }

        // Optional Road-Focus ROI overlay matching training preprocessor
        if (showRoi) {
          const rx = width * 0.08;
          const ry = height * 0.42;
          const rw = width * 0.84;
          const rh = height * 0.48;
          ctx.fillStyle = 'rgba(37, 99, 235, 0.12)';
          ctx.fillRect(rx, ry, rw, rh);
          ctx.strokeStyle = '#60A5FA';
          ctx.setLineDash([8 / z, 6 / z]);
          ctx.lineWidth = 1.8 / z;
          ctx.strokeRect(rx, ry, rw, rh);
          ctx.setLineDash([]);
        }

        // Existing Redaction Masks
        for (const m of redactionMasks) {
          const active = m.id === selectedMaskId;
          ctx.fillStyle = 'rgba(15, 23, 42, 0.92)';
          ctx.fillRect(m.x, m.y, m.w, m.h);
          ctx.strokeStyle = active ? '#FBBF24' : '#94A3B8';
          ctx.lineWidth = (active ? 2.5 : 1.5) / z;
          ctx.strokeRect(m.x, m.y, m.w, m.h);
          ctx.fillStyle = '#F8FAFC';
          ctx.font = `${11 / z}px sans-serif`;
          ctx.fillText(m.source === 'auto_suggestion' ? 'Plate Mask (Suggested)' : 'Privacy Mask', m.x + 4 / z, Math.max(12 / z, m.y + 14 / z));
          if (active && !readOnly) {
            for (const [hx, hy] of getHandles(m)) {
              ctx.fillStyle = '#FBBF24';
              ctx.fillRect(hx - 4 / z, hy - 4 / z, 8 / z, 8 / z);
            }
          }
        }

        // AI Draft Proposals (non-ground-truth dashed boxes, visually distinct from solid human boxes)
        if (showAiDrafts && aiDrafts.length > 0) {
          for (const d of aiDrafts) {
            const cat = d.category || 'pothole';
            const color = COLOR_MAP[cat] || '#F59E0B';
            ctx.save();
            ctx.setLineDash([7 / z, 4 / z]);
            ctx.strokeStyle = color;
            ctx.lineWidth = 2 / z;
            ctx.fillStyle = color + '1C';
            ctx.fillRect(d.x, d.y, d.w, d.h);
            ctx.strokeRect(d.x, d.y, d.w, d.h);
            ctx.restore();
            const catText = cat.replaceAll('_', ' ');
            const confText = d.confidence != null && d.confidence > 0 ? ` ${Math.round(d.confidence * 100)}%` : '';
            const label = `AI Draft · ${catText}${confText}`;
            ctx.font = `600 ${11 / z}px sans-serif`;
            const tw = ctx.measureText(label).width;
            ctx.fillStyle = 'rgba(15, 23, 42, 0.90)';
            ctx.fillRect(d.x, Math.max(0, d.y - 20 / z), tw + 10 / z, 18 / z);
            ctx.strokeStyle = color;
            ctx.lineWidth = 1 / z;
            ctx.strokeRect(d.x, Math.max(0, d.y - 20 / z), tw + 10 / z, 18 / z);
            ctx.fillStyle = '#FEF3C7';
            ctx.fillText(label, d.x + 5 / z, Math.max(13 / z, d.y - 7 / z));
          }
        }

        // Human Bounding Boxes
        if (showBoxes) {
          for (const b of boxes) {
            const active = b.id === selectedBoxId;
            const color = COLOR_MAP[b.category] || '#EF4444';
            ctx.fillStyle = color + (active ? '2E' : '18');
            ctx.fillRect(b.x, b.y, b.w, b.h);
            ctx.strokeStyle = color;
            ctx.lineWidth = (active ? 2.6 : 1.7) / z;
            ctx.strokeRect(b.x, b.y, b.w, b.h);

            const label = b.category.replaceAll('_', ' ') + (b.gt_event_id ? ` · ${b.gt_event_id}` : '');
            ctx.font = `600 ${12 / z}px sans-serif`;
            const tw = ctx.measureText(label).width;
            const ly = Math.max(0, b.y - 22 / z);
            ctx.fillStyle = '#0F172AE8';
            ctx.fillRect(b.x, ly, tw + 10 / z, 20 / z);
            ctx.fillStyle = color;
            ctx.fillText(label, b.x + 5 / z, ly + 14 / z);

            if (active && !readOnly) {
              for (const [hx, hy] of getHandles(b)) {
                ctx.fillStyle = '#FFFFFF';
                ctx.fillRect(hx - 4 / z, hy - 4 / z, 8 / z, 8 / z);
                ctx.strokeStyle = color;
                ctx.lineWidth = 1.5 / z;
                ctx.strokeRect(hx - 4 / z, hy - 4 / z, 8 / z, 8 / z);
              }
            }
          }
        }

        // In-progress draw or redact preview
        const g = gestureRef.current;
        if (g && (g.type === 'draw' || g.type === 'redact') && g.preview) {
          const p = g.preview;
          const color = g.type === 'redact' ? '#FBBF24' : COLOR_MAP[activeCategory] || '#EF4444';
          ctx.fillStyle = g.type === 'redact' ? 'rgba(15, 23, 42, 0.85)' : color + '28';
          ctx.fillRect(p.x, p.y, p.w, p.h);
          ctx.strokeStyle = color;
          ctx.lineWidth = 2 / z;
          ctx.strokeRect(p.x, p.y, p.w, p.h);
          const dimText = `${Math.round(p.w)}x${Math.round(p.h)} px`;
          ctx.font = `600 ${11 / z}px sans-serif`;
          const tw = ctx.measureText(dimText).width;
          ctx.fillStyle = '#0F172AE8';
          ctx.fillRect(p.x, Math.max(0, p.y - 20 / z), tw + 10 / z, 18 / z);
          ctx.fillStyle = '#F8FAFC';
          ctx.fillText(dimText, p.x + 5 / z, Math.max(13 / z, p.y - 7 / z));
        }

        // Precision Crosshair
        if (showCrosshair && pointerImgRef.current && (mode === 'draw' || mode === 'redact') && !spacePressed && !readOnly) {
          const ptr = pointerImgRef.current;
          if (ptr.x >= 0 && ptr.x <= width && ptr.y >= 0 && ptr.y <= height) {
            ctx.strokeStyle = 'rgba(248, 250, 252, 0.35)';
            ctx.lineWidth = 1 / z;
            ctx.beginPath();
            ctx.moveTo(ptr.x, 0);
            ctx.lineTo(ptr.x, height);
            ctx.moveTo(0, ptr.y);
            ctx.lineTo(width, ptr.y);
            ctx.stroke();
          }
        }

        ctx.restore();
      });
    }, [
      activeCategory,
      aiDrafts,
      boxes,
      height,
      imageAvailable,
      imgError,
      imgLoaded,
      mode,
      readOnly,
      redactionMasks,
      selectedBoxId,
      selectedMaskId,
      showAiDrafts,
      showBoxes,
      showCrosshair,
      showRoi,
      spacePressed,
      width,
    ]);

    const drawFrameRef = useRef<() => void>(() => {});
    useEffect(() => {
      drawFrameRef.current = drawFrame;
    }, [drawFrame]);

    const fitView = useCallback(() => {
      const stage = stageRef.current;
      if (!stage) return;
      const sw = Math.max(100, stage.clientWidth);
      const sh = Math.max(100, stage.clientHeight);
      const pad = 28;
      const z = Math.min((sw - pad) / width, (sh - pad) / height);
      viewRef.current = {
        z,
        tx: (sw - width * z) / 2,
        ty: (sh - height * z) / 2,
      };
      onZoomChange?.(Math.round(z * 100));
      drawFrameRef.current();
    }, [height, onZoomChange, width]);

    const fitViewRef = useRef(fitView);
    useEffect(() => {
      fitViewRef.current = fitView;
    }, [fitView]);

    const zoomAt = useCallback(
      (factor: number, px?: number, py?: number) => {
        const stage = stageRef.current;
        if (!stage) return;
        const cx = px ?? stage.clientWidth / 2;
        const cy = py ?? stage.clientHeight / 2;
        const cur = viewRef.current;
        const nz = clamp(cur.z * factor, 0.05, 12);
        const ratio = nz / cur.z;
        viewRef.current = {
          z: nz,
          tx: cx - (cx - cur.tx) * ratio,
          ty: cy - (cy - cur.ty) * ratio,
        };
        reportZoom(nz);
        drawFrameRef.current();
      },
      [reportZoom],
    );

    useImperativeHandle(
      ref,
      () => ({
        zoomIn: () => zoomAt(1.25),
        zoomOut: () => zoomAt(0.8),
        fitView: () => fitViewRef.current(),
        resetActualSize: () => {
          const stage = stageRef.current;
          if (!stage) return;
          viewRef.current = {
            z: 1,
            tx: (stage.clientWidth - width) / 2,
            ty: (stage.clientHeight - height) / 2,
          };
          reportZoom(1);
          drawFrameRef.current();
        },
      }),
      [height, reportZoom, width, zoomAt],
    );

    // Load new image cleanly whenever URL or availability changes (never re-trigger on box/selection edits)
    useEffect(() => {
      setImgLoaded(false);
      setImgError(false);
      if (!imageUrl || !imageAvailable) {
        imgRef.current = null;
        fitViewRef.current();
        return;
      }
      let cancelled = false;
      const img = new Image();
      img.onload = () => {
        if (cancelled) return;
        imgRef.current = img;
        setImgLoaded(true);
        fitViewRef.current();
      };
      img.onerror = () => {
        if (cancelled) return;
        imgRef.current = null;
        setImgError(true);
        fitViewRef.current();
      };
      img.src = imageUrl;
      return () => {
        cancelled = true;
      };
    }, [imageAvailable, imageUrl]);

    useEffect(() => {
      drawFrame();
    }, [drawFrame]);

    useEffect(() => {
      const stage = stageRef.current;
      if (!stage) return;
      const obs = new ResizeObserver(() => fitViewRef.current());
      obs.observe(stage);
      return () => obs.disconnect();
    }, []);

    // Prevent browser page scroll during wheel zoom on stage
    useEffect(() => {
      const stage = stageRef.current;
      if (!stage) return;
      const onWheel = (e: WheelEvent) => {
        e.preventDefault();
        const rect = stage.getBoundingClientRect();
        const px = e.clientX - rect.left;
        const py = e.clientY - rect.top;
        const factor = Math.exp(-clamp(e.deltaY, -100, 100) * 0.003);
        zoomAt(factor, px, py);
      };
      stage.addEventListener('wheel', onWheel, { passive: false });
      return () => stage.removeEventListener('wheel', onWheel);
    }, [zoomAt]);

    // Scoped keyboard shortcuts (never hijack active text inputs)
    useEffect(() => {
      const onKeyDown = (e: KeyboardEvent) => {
        const activeTag = document.activeElement?.tagName;
        if (activeTag && ['INPUT', 'SELECT', 'TEXTAREA'].includes(activeTag)) return;

        const mod = e.ctrlKey || e.metaKey;
        if (mod && e.key.toLowerCase() === 's') {
          e.preventDefault();
          onSave?.();
          return;
        }
        if (mod && e.key.toLowerCase() === 'z') {
          e.preventDefault();
          if (e.shiftKey) onRedo?.();
          else onUndo?.();
          return;
        }
        if (mod && e.key.toLowerCase() === 'y') {
          e.preventDefault();
          onRedo?.();
          return;
        }
        if (e.code === 'Space') {
          e.preventDefault();
          setSpacePressed(true);
          return;
        }
        if (e.key === 'Escape') {
          if (gestureRef.current) {
            gestureRef.current = null;
            drawFrame();
          } else {
            onSelectBoxId(null);
            onSelectMaskId?.(null);
          }
          return;
        }
        if (readOnly) {
          if (e.key.toLowerCase() === 'f' || e.key === '0') {
            e.preventDefault();
            fitView();
          } else if (e.key === '+' || e.key === '=') {
            e.preventDefault();
            zoomAt(1.25);
          } else if (e.key === '-') {
            e.preventDefault();
            zoomAt(0.8);
          }
          return;
        }

        const k = e.key.toLowerCase();
        if (k === 'b' || k === 'd') {
          e.preventDefault();
          onChangeMode('draw');
        } else if (k === 'v') {
          e.preventDefault();
          onChangeMode('select');
        } else if (k === 'h') {
          e.preventDefault();
          onChangeMode('pan');
        } else if (k === 'p' && onChangeRedactionMasks) {
          e.preventDefault();
          onChangeMode('redact');
        } else if (k === 'f' || k === '0') {
          e.preventDefault();
          fitView();
        } else if (e.key === '+' || e.key === '=') {
          e.preventDefault();
          zoomAt(1.25);
        } else if (e.key === '-') {
          e.preventDefault();
          zoomAt(0.8);
        } else if (e.key === 'delete' || e.key === 'backspace') {
          if (selectedBoxId) {
            e.preventDefault();
            onChangeBoxes(boxes.filter((b) => b.id !== selectedBoxId), true);
            onSelectBoxId(null);
          } else if (selectedMaskId && onChangeRedactionMasks) {
            e.preventDefault();
            onChangeRedactionMasks(redactionMasks.filter((m) => m.id !== selectedMaskId));
            onSelectMaskId?.(null);
          }
        } else if (['1', '2', '3', '4'].includes(e.key) && onChangeCategory) {
          const match = ANNOTATION_CATEGORIES.find((c) => c.hotkey === e.key);
          if (match) {
            e.preventDefault();
            onChangeCategory(match.value);
          }
        }
      };

      const onKeyUp = (e: KeyboardEvent) => {
        if (e.code === 'Space') setSpacePressed(false);
      };
      const onBlur = () => setSpacePressed(false);

      window.addEventListener('keydown', onKeyDown);
      window.addEventListener('keyup', onKeyUp);
      window.addEventListener('blur', onBlur);
      return () => {
        window.removeEventListener('keydown', onKeyDown);
        window.removeEventListener('keyup', onKeyUp);
        window.removeEventListener('blur', onBlur);
      };
    }, [
      boxes,
      drawFrame,
      fitView,
      onChangeBoxes,
      onChangeCategory,
      onChangeMode,
      onChangeRedactionMasks,
      onRedo,
      onSave,
      onSelectBoxId,
      onSelectMaskId,
      onUndo,
      readOnly,
      redactionMasks,
      selectedBoxId,
      selectedMaskId,
      zoomAt,
    ]);

    const toImgCoords = (clientX: number, clientY: number) => {
      const stage = stageRef.current!;
      const rect = stage.getBoundingClientRect();
      const px = clientX - rect.left;
      const py = clientY - rect.top;
      const { z, tx, ty } = viewRef.current;
      return {
        px,
        py,
        x: (px - tx) / z,
        y: (py - ty) / z,
      };
    };

    const hitHandle = (b: { x: number; y: number; w: number; h: number }, x: number, y: number) => {
      const { z } = viewRef.current;
      const tol = 9 / z;
      return getHandles(b).find(([hx, hy]) => Math.abs(hx - x) <= tol && Math.abs(hy - y) <= tol);
    };

    const handlePointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
      if (e.button !== 0) return;
      stageRef.current?.focus({ preventScroll: true });
      e.preventDefault();
      e.currentTarget.setPointerCapture(e.pointerId);
      const p = toImgCoords(e.clientX, e.clientY);

      if (spacePressed || mode === 'pan' || readOnly) {
        gestureRef.current = {
          type: 'pan',
          startPx: p.px,
          startPy: p.py,
          origTx: viewRef.current.tx,
          origTy: viewRef.current.ty,
        };
        return;
      }

      if (mode === 'redact' && onChangeRedactionMasks) {
        if (p.x < 0 || p.y < 0 || p.x > width || p.y > height) return;
        gestureRef.current = {
          type: 'redact',
          startX: clamp(p.x, 0, width),
          startY: clamp(p.y, 0, height),
        };
        onSelectMaskId?.(null);
        return;
      }

      if (mode === 'draw') {
        if (p.x < 0 || p.y < 0 || p.x > width || p.y > height) return;
        gestureRef.current = {
          type: 'draw',
          startX: clamp(p.x, 0, width),
          startY: clamp(p.y, 0, height),
        };
        onSelectBoxId(null);
        return;
      }

      // Select / move / resize
      // First check active box handles
      const currentBox = boxes.find((b) => b.id === selectedBoxId);
      if (currentBox) {
        const h = hitHandle(currentBox, p.x, p.y);
        if (h) {
          gestureRef.current = {
            type: 'resize',
            targetKind: 'box',
            targetId: currentBox.id,
            handle: h[2],
            startX: p.x,
            startY: p.y,
            original: { x: currentBox.x, y: currentBox.y, w: currentBox.w, h: currentBox.h },
          };
          return;
        }
      }

      // Check AI draft click if enabled
      if (showAiDrafts && onAcceptAiDraft) {
        const hitDraft = aiDrafts.find((d) => p.x >= d.x && p.x <= d.x + d.w && p.y >= d.y && p.y <= d.y + d.h);
        if (hitDraft && !boxes.some((b) => p.x >= b.x && p.x <= b.x + b.w && p.y >= b.y && p.y <= b.y + b.h)) {
          onAcceptAiDraft(hitDraft);
          return;
        }
      }

      // Hit existing human boxes (topmost first)
      const hitBox = [...boxes].reverse().find((b) => p.x >= b.x && p.x <= b.x + b.w && p.y >= b.y && p.y <= b.y + b.h);
      if (hitBox) {
        onSelectBoxId(hitBox.id);
        onSelectMaskId?.(null);
        gestureRef.current = {
          type: 'move',
          targetKind: 'box',
          targetId: hitBox.id,
          startX: p.x,
          startY: p.y,
          original: { x: hitBox.x, y: hitBox.y, w: hitBox.w, h: hitBox.h },
        };
        return;
      }

      // Hit redaction masks
      const hitMask = [...redactionMasks]
        .reverse()
        .find((m) => p.x >= m.x && p.x <= m.x + m.w && p.y >= m.y && p.y <= m.y + m.h);
      if (hitMask && onChangeRedactionMasks) {
        onSelectMaskId?.(hitMask.id);
        onSelectBoxId(null);
        gestureRef.current = {
          type: 'move',
          targetKind: 'mask',
          targetId: hitMask.id,
          startX: p.x,
          startY: p.y,
          original: { x: hitMask.x, y: hitMask.y, w: hitMask.w, h: hitMask.h },
        };
        return;
      }

      onSelectBoxId(null);
      onSelectMaskId?.(null);
    };

    const handlePointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
      const p = toImgCoords(e.clientX, e.clientY);
      pointerImgRef.current = { x: p.x, y: p.y };
      if (p.x >= 0 && p.y >= 0 && p.x <= width && p.y <= height) {
        onCursorChange?.({ x: Math.round(p.x), y: Math.round(p.y) });
      } else {
        onCursorChange?.(null);
      }
      const g = gestureRef.current;
      if (!g) {
        if (showCrosshair) drawFrame();
        return;
      }

      if (g.type === 'pan') {
        viewRef.current.tx = g.origTx + (p.px - g.startPx);
        viewRef.current.ty = g.origTy + (p.py - g.startPy);
        drawFrame();
        return;
      }

      if (g.type === 'draw' || g.type === 'redact') {
        const cx = clamp(p.x, 0, width);
        const cy = clamp(p.y, 0, height);
        g.preview = {
          x: Math.min(cx, g.startX),
          y: Math.min(cy, g.startY),
          w: Math.abs(cx - g.startX),
          h: Math.abs(cy - g.startY),
        };
        drawFrame();
        return;
      }

      if (g.type !== 'move' && g.type !== 'resize') return;

      const dx = p.x - g.startX;
      const dy = p.y - g.startY;
      const o = g.original;
      let nextRect = { ...o };

      if (g.type === 'move') {
        nextRect = {
          x: Math.round(clamp(o.x + dx, 0, Math.max(0, width - o.w))),
          y: Math.round(clamp(o.y + dy, 0, Math.max(0, height - o.h))),
          w: o.w,
          h: o.h,
        };
      } else if (g.type === 'resize' && g.handle) {
        let l = o.x;
        let t = o.y;
        let r = o.x + o.w;
        let b = o.y + o.h;
        if (g.handle.includes('w')) l = clamp(o.x + dx, 0, r - 4);
        if (g.handle.includes('e')) r = clamp(o.x + o.w + dx, l + 4, width);
        if (g.handle.includes('n')) t = clamp(o.y + dy, 0, b - 4);
        if (g.handle.includes('s')) b = clamp(o.y + o.h + dy, t + 4, height);
        nextRect = {
          x: Math.round(l),
          y: Math.round(t),
          w: Math.max(1, Math.round(r - l)),
          h: Math.max(1, Math.round(b - t)),
        };
      }

      if (
        nextRect.x !== o.x ||
        nextRect.y !== o.y ||
        nextRect.w !== o.w ||
        nextRect.h !== o.h
      ) {
        g.didChange = true;
      }
      g.latestRect = nextRect;

      if (g.targetKind === 'box') {
        onChangeBoxes(
          boxes.map((b) => (b.id === g.targetId ? { ...b, ...nextRect } : b)),
          false,
        );
      } else if (g.targetKind === 'mask' && onChangeRedactionMasks) {
        onChangeRedactionMasks(redactionMasks.map((m) => (m.id === g.targetId ? { ...m, ...nextRect } : m)));
      }
    };

    const handlePointerUp = () => {
      const g = gestureRef.current;
      if (!g) return;
      gestureRef.current = null;
      const { z } = viewRef.current;

      if (g.type === 'draw' && g.preview && g.preview.w * z >= 4 && g.preview.h * z >= 4) {
        const nb: EditorBox = {
          id: `box_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`,
          category: activeCategory,
          x: clamp(Math.round(g.preview.x), 0, width - 1),
          y: clamp(Math.round(g.preview.y), 0, height - 1),
          w: clamp(Math.round(g.preview.w), 1, width),
          h: clamp(Math.round(g.preview.h), 1, height),
          gt_event_id: '',
        };
        nb.w = clamp(nb.w, 1, width - nb.x);
        nb.h = clamp(nb.h, 1, height - nb.y);
        onChangeBoxes([...boxes, nb], true);
        onSelectBoxId(nb.id);
      } else if (g.type === 'redact' && g.preview && g.preview.w * z >= 4 && g.preview.h * z >= 4 && onChangeRedactionMasks) {
        const nm: RedactionMask = {
          id: `mask_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`,
          x: clamp(Math.round(g.preview.x), 0, width - 1),
          y: clamp(Math.round(g.preview.y), 0, height - 1),
          w: clamp(Math.round(g.preview.w), 1, width),
          h: clamp(Math.round(g.preview.h), 1, height),
          kind: 'plate',
          source: 'manual',
        };
        onChangeRedactionMasks([...redactionMasks, nm]);
        onSelectMaskId?.(nm.id);
      } else if (g.type === 'move' || g.type === 'resize') {
        if (g.targetKind === 'box' && g.didChange && g.latestRect) {
          const committedRect = g.latestRect;
          onChangeBoxes(
            boxes.map((b) => (b.id === g.targetId ? { ...b, ...committedRect } : b)),
            true,
          );
        }
      }
      drawFrame();
    };

    const cursorStyle = spacePressed || mode === 'pan' ? 'grab' : mode === 'draw' || mode === 'redact' ? 'crosshair' : 'default';

    return (
      <div
        ref={stageRef}
        className="rl-studio-canvas-wrap"
        tabIndex={0}
        role="region"
        aria-label="Interactive image annotation canvas"
        style={{ cursor: cursorStyle }}
      >
        <canvas
          ref={canvasRef}
          data-testid="annotation-canvas"
          onPointerDown={handlePointerDown}
          onPointerMove={handlePointerMove}
          onPointerUp={handlePointerUp}
          onPointerCancel={handlePointerUp}
          onPointerLeave={() => {
            pointerImgRef.current = null;
            onCursorChange?.(null);
            drawFrame();
          }}
        />
      </div>
    );
  },
);
