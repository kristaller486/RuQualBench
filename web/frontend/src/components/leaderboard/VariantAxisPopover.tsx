import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { Link, useNavigate } from "react-router-dom";
import type { VariantSummary } from "@/types";
import { cn } from "@/lib/utils";
import { layoutAxisLabels } from "./variantLayout";

export type VariantMetricKey =
  | "weighted_per_1k"
  | "weighted_per_avg"
  | "l3_per_1k"
  | "l2_per_1k"
  | "l1_per_1k";

const METRIC_TABS: { key: VariantMetricKey; short: string }[] = [
  { key: "weighted_per_1k", short: "1k" },
  { key: "weighted_per_avg", short: "ответ" },
  { key: "l3_per_1k", short: "L3" },
  { key: "l2_per_1k", short: "L2" },
  { key: "l1_per_1k", short: "L1" },
];

let cachedCtx: CanvasRenderingContext2D | null = null;
function measureTextPx(text: string, weight: 400 | 500 = 400): number {
  if (typeof document === "undefined") return text.length * 7;
  if (!cachedCtx) {
    cachedCtx = document.createElement("canvas").getContext("2d");
  }
  if (!cachedCtx) return text.length * 7;
  const family = getComputedStyle(document.body).fontFamily || "sans-serif";
  cachedCtx.font = `${weight} 12px ${family}`;
  return cachedCtx.measureText(text).width;
}

export function variantViewerHref(modelId: string, variant: VariantSummary): string {
  if (variant.is_primary) return `/results/${modelId}`;
  return `/results/${modelId}?variant=${encodeURIComponent(variant.variant_id)}`;
}

interface Props {
  modelId: string;
  modelName: string;
  variants: VariantSummary[];
  shownVariantId: string;
  initialMetric: VariantMetricKey;
  anchorEl: HTMLElement | null;
  onMouseEnter: () => void;
  onMouseLeave: () => void;
  onPin: () => void;
  onClose: () => void;
  onApplyToRow: (modelId: string, variantId: string) => void;
  onResetRow: (modelId: string) => void;
}

export function VariantAxisPopover({
  modelId,
  modelName,
  variants,
  shownVariantId,
  initialMetric,
  anchorEl,
  onMouseEnter,
  onMouseLeave,
  onPin,
  onClose,
  onApplyToRow,
  onResetRow,
}: Props) {
  const navigate = useNavigate();
  const popRef = useRef<HTMLDivElement>(null);
  const axisWrapRef = useRef<HTMLDivElement>(null);

  const [metric, setMetric] = useState<VariantMetricKey>(initialMetric);
  const [focusedId, setFocusedId] = useState<string>(shownVariantId);
  const [svgWidth, setSvgWidth] = useState<number>(508);
  const [pos, setPos] = useState<{ top: number; left: number } | null>(null);

  useEffect(() => {
    setMetric(initialMetric);
  }, [modelId, initialMetric]);

  useEffect(() => {
    setFocusedId(shownVariantId);
  }, [modelId, shownVariantId]);

  const primary = useMemo(
    () => variants.find((v) => v.is_primary) ?? variants[0],
    [variants]
  );
  const shown = useMemo(
    () => variants.find((v) => v.variant_id === shownVariantId) ?? primary,
    [variants, shownVariantId, primary]
  );
  const focused = useMemo(
    () => variants.find((v) => v.variant_id === focusedId) ?? shown,
    [variants, focusedId, shown]
  );

  const updateGeometry = useCallback(() => {
    const pop = popRef.current;
    const wrap = axisWrapRef.current;
    if (wrap) {
      const inner = Math.max(240, wrap.clientWidth - 32);
      if (inner > 0) setSvgWidth((prev) => (Math.abs(prev - inner) > 1 ? inner : prev));
    }
    if (!pop || !anchorEl) return;
    const rect = anchorEl.getBoundingClientRect();
    const pw = pop.offsetWidth;
    const ph = pop.offsetHeight;
    const margin = 16;

    let top = rect.bottom + 8;
    if (top + ph > window.innerHeight - margin && rect.top - ph - 8 >= margin) {
      top = rect.top - ph - 8;
    }
    const left = Math.max(
      margin,
      Math.min(window.innerWidth - pw - margin, rect.left - 24)
    );
    setPos({ top: Math.round(top), left: Math.round(left) });
  }, [anchorEl]);

  useLayoutEffect(() => {
    updateGeometry();
  }, [updateGeometry, metric, variants.length, svgWidth]);

  useEffect(() => {
    const onScrollOrResize = () => updateGeometry();
    window.addEventListener("resize", onScrollOrResize);
    window.addEventListener("scroll", onScrollOrResize, true);
    return () => {
      window.removeEventListener("resize", onScrollOrResize);
      window.removeEventListener("scroll", onScrollOrResize, true);
    };
  }, [updateGeometry]);

  useEffect(() => {
    const onDocClick = (e: MouseEvent) => {
      const target = e.target as Node | null;
      if (!target) return;
      if (popRef.current?.contains(target)) return;
      if (anchorEl?.contains(target)) return;
      onClose();
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    document.addEventListener("click", onDocClick);
    window.addEventListener("keydown", onKeyDown);
    return () => {
      document.removeEventListener("click", onDocClick);
      window.removeEventListener("keydown", onKeyDown);
    };
  }, [anchorEl, onClose]);

  const axisData = useMemo(() => {
    const padL = Math.min(52, Math.round(svgWidth * 0.1));
    const padR = Math.min(44, Math.round(svgWidth * 0.085));
    const spanW = Math.max(80, svgWidth - padL - padR);

    const sorted = [...variants].sort((a, b) => a[metric] - b[metric]);
    const minV = sorted[0]?.[metric] ?? 0;
    const maxV = sorted[sorted.length - 1]?.[metric] ?? 0;
    const range = maxV - minV;

    const points = sorted.map((v, idx) => {
      const norm =
        range > 0
          ? (v[metric] - minV) / range
          : sorted.length === 1
          ? 0.5
          : idx / (sorted.length - 1);
      const tx = padL + norm * spanW;
      const valText = v[metric].toFixed(2);
      return {
        v,
        tx,
        valText,
        valW: Math.max(32, measureTextPx(valText, 500) + 4),
        nameW: measureTextPx(v.label, 500) + 4,
      };
    });

    const topLayout = layoutAxisLabels(
      points.map((p) => ({ id: p.v.variant_id, tx: p.tx, w: p.valW, text: p.valText })),
      svgWidth,
      padL,
      padR,
      10
    );
    const botLayout = layoutAxisLabels(
      points.map((p) => ({ id: p.v.variant_id, tx: p.tx, w: p.nameW, text: p.v.label })),
      svgWidth,
      padL,
      padR,
      12
    );

    const rowH = 18;
    const axisY = 14 + topLayout.rows * rowH + 10;
    const svgH = axisY + 14 + botLayout.rows * rowH + 6;

    return {
      points,
      topMap: new Map(topLayout.placed.map((p) => [p.id, p])),
      botMap: new Map(botLayout.placed.map((p) => [p.id, p])),
      rowH,
      axisY,
      svgH,
    };
  }, [variants, metric, svgWidth]);

  if (!anchorEl || !focused || !primary || !shown) return null;

  const diff = focused[metric] - primary[metric];
  const showSwap = focused.variant_id !== shown.variant_id;
  const showReset = !showSwap && shown.variant_id !== primary.variant_id;

  return createPortal(
    <div
      ref={popRef}
      role="dialog"
      aria-label={`Варианты замеров ${modelName}`}
      onMouseEnter={onMouseEnter}
      onMouseLeave={onMouseLeave}
      onClick={(e) => e.stopPropagation()}
      className="fixed z-50 rounded-md border border-border bg-card popover-shadow overflow-hidden text-foreground"
      style={{
        width: "min(540px, calc(100vw - 32px))",
        top: pos ? pos.top : 0,
        left: pos ? pos.left : 0,
        visibility: pos ? "visible" : "hidden",
      }}
    >
      <div className="h-10 px-4 flex items-center justify-between gap-3">
        <div className="flex items-baseline gap-2 min-w-0">
          <span className="text-xs font-medium text-foreground truncate">
            {modelName}
          </span>
          <span className="text-xs text-muted-foreground tabular-nums shrink-0">
            {variants.length}
          </span>
        </div>
        <div className="flex items-center gap-2 text-xs shrink-0">
          {METRIC_TABS.map((tab) => {
            const active = tab.key === metric;
            return (
              <button
                key={tab.key}
                type="button"
                onClick={() => {
                  setMetric(tab.key);
                  onPin();
                }}
                className={cn(
                  "transition-colors duration-150",
                  active
                    ? "text-foreground font-medium"
                    : "text-muted-foreground hover:text-foreground"
                )}
              >
                {tab.short}
              </button>
            );
          })}
        </div>
      </div>

      <div ref={axisWrapRef} className="px-4 pt-3 pb-4">
        <svg
          width={svgWidth}
          height={axisData.svgH}
          viewBox={`0 0 ${svgWidth} ${axisData.svgH}`}
          className="block overflow-visible"
        >
          <line
            x1={8}
            y1={axisData.axisY}
            x2={svgWidth - 8}
            y2={axisData.axisY}
            stroke="var(--color-foreground)"
            strokeOpacity={0.32}
            strokeWidth={1.5}
            strokeLinecap="round"
          />

          {axisData.points.map((p) => {
            const tl = axisData.topMap.get(p.v.variant_id);
            const bl = axisData.botMap.get(p.v.variant_id);
            if (!tl || !bl) return null;

            const isFoc = p.v.variant_id === focused.variant_id;
            const isPrim = p.v.is_primary;
            const isShown = p.v.variant_id === shown.variant_id;
            const tickHalf = isFoc ? 9 : isPrim || isShown ? 7 : 6;
            const tickStroke = isFoc
              ? "var(--color-primary)"
              : "var(--color-foreground)";
            const tickWidth = isFoc ? 2.5 : isPrim ? 2 : 1.5;
            const topY = axisData.axisY - 14 - tl.row * axisData.rowH;
            const botY = axisData.axisY + 22 + bl.row * axisData.rowH;
            const weight = isFoc || isPrim ? 500 : 400;

            const needTopLeader = Math.abs(tl.lx - p.tx) > 4 || tl.row > 0;
            const needBotLeader = Math.abs(bl.lx - p.tx) > 4 || bl.row > 0;

            return (
              <g
                key={p.v.variant_id}
                className="axis-hit"
                role="button"
                tabIndex={0}
                aria-label={`${p.v.label} ${p.valText}`}
                onMouseEnter={() => setFocusedId(p.v.variant_id)}
                onClick={() => {
                  onPin();
                  if (focusedId === p.v.variant_id && p.v.variant_id !== shown.variant_id) {
                    onApplyToRow(modelId, p.v.variant_id);
                  } else {
                    setFocusedId(p.v.variant_id);
                  }
                }}
                onDoubleClick={() => {
                  onClose();
                  navigate(variantViewerHref(modelId, p.v));
                }}
                onKeyDown={(e) => {
                  if (e.key === "Enter" || e.key === " ") {
                    e.preventDefault();
                    onClose();
                    navigate(variantViewerHref(modelId, p.v));
                  }
                }}
              >
                {needTopLeader && (
                  <line
                    x1={p.tx}
                    y1={axisData.axisY - tickHalf - 1}
                    x2={tl.lx}
                    y2={topY + 4}
                    stroke="var(--color-muted-foreground)"
                    strokeOpacity={0.35}
                    strokeWidth={1}
                  />
                )}
                {needBotLeader && (
                  <line
                    x1={p.tx}
                    y1={axisData.axisY + tickHalf + 1}
                    x2={bl.lx}
                    y2={botY - 12}
                    stroke="var(--color-muted-foreground)"
                    strokeOpacity={0.35}
                    strokeWidth={1}
                  />
                )}
                <line
                  className="axis-tick-line"
                  x1={p.tx}
                  y1={axisData.axisY - tickHalf}
                  x2={p.tx}
                  y2={axisData.axisY + tickHalf}
                  stroke={tickStroke}
                  strokeWidth={tickWidth}
                  strokeLinecap="round"
                  opacity={isFoc ? 1 : 0.72}
                />
                <text
                  className="axis-label-val"
                  x={tl.lx}
                  y={topY}
                  textAnchor="middle"
                  fill={isFoc ? "var(--color-primary)" : "var(--color-foreground)"}
                  fontWeight={weight}
                  opacity={isFoc ? 1 : 0.85}
                >
                  {p.valText}
                </text>
                <text
                  className="axis-label-name"
                  x={bl.lx}
                  y={botY}
                  textAnchor="middle"
                  fill={
                    isFoc
                      ? "var(--color-foreground)"
                      : "var(--color-muted-foreground)"
                  }
                  fontWeight={weight}
                >
                  {p.v.label}
                </text>
                <rect
                  x={p.tx - 10}
                  y={axisData.axisY - 14}
                  width={20}
                  height={28}
                  fill="transparent"
                />
                <rect
                  x={tl.lx - tl.w / 2 - 2}
                  y={topY - 13}
                  width={tl.w + 4}
                  height={18}
                  fill="transparent"
                />
                <rect
                  x={bl.lx - bl.w / 2 - 2}
                  y={botY - 13}
                  width={bl.w + 4}
                  height={18}
                  fill="transparent"
                />
              </g>
            );
          })}
        </svg>
      </div>

      <div className="px-4 py-2.5 border-t border-border flex flex-wrap items-center justify-between gap-x-4 gap-y-2 text-xs">
        <div className="flex flex-wrap items-baseline gap-x-3 gap-y-1 min-w-0 tabular-nums">
          <span className="font-medium text-foreground">{focused.label}</span>
          {focused.is_primary ? (
            <span className="text-muted-foreground">базовый</span>
          ) : (
            <span
              className={cn(
                diff < -0.0001
                  ? "text-success"
                  : diff > 0.0001
                  ? "text-destructive"
                  : "text-muted-foreground"
              )}
            >
              {diff < 0 ? "−" : "+"}
              {Math.abs(diff).toFixed(2)}
            </span>
          )}
          <span className="text-muted-foreground">
            L3 <span className="text-foreground">{focused.l3_per_1k.toFixed(2)}</span>
          </span>
          <span className="text-muted-foreground">
            L2 <span className="text-foreground">{focused.l2_per_1k.toFixed(2)}</span>
          </span>
          <span className="text-muted-foreground">
            L1 <span className="text-foreground">{focused.l1_per_1k.toFixed(2)}</span>
          </span>
          <span className="text-muted-foreground">
            {Math.round(focused.avg_tokens)} ток.
          </span>
        </div>

        <div className="flex items-center gap-3 shrink-0">
          {showSwap && (
            <button
              type="button"
              onClick={() => onApplyToRow(modelId, focused.variant_id)}
              className="text-muted-foreground hover:text-foreground transition-colors duration-150"
            >
              В таблицу
            </button>
          )}
          {showReset && (
            <button
              type="button"
              onClick={() => {
                onResetRow(modelId);
                setFocusedId(primary.variant_id);
              }}
              className="text-muted-foreground hover:text-foreground transition-colors duration-150"
            >
              Сбросить
            </button>
          )}
          <Link
            to={variantViewerHref(modelId, focused)}
            onClick={onClose}
            className="font-medium text-primary hover:underline"
          >
            Трейсы
          </Link>
        </div>
      </div>
    </div>,
    document.body
  );
}
