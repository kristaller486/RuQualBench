import { Fragment, useState, useMemo, useRef, useCallback, useEffect } from "react";
import { Link } from "react-router-dom";
import { toPng } from "html-to-image";
import { ArrowUpDown, ArrowUp, ArrowDown, Search, Camera, X, Download, Sparkles } from "lucide-react";
import type { LeaderboardEntry, VariantSummary } from "@/types";
import { cn, formatWithSE } from "@/lib/utils";
import { ErrorDistributionBar } from "./ErrorDistributionBar";
import { ModelTooltip } from "./ModelTooltip";
import {
  VariantAxisPopover,
  variantViewerHref,
  type VariantMetricKey,
} from "./VariantAxisPopover";

type SortKey =
  | "rank"
  | "display_name"
  | "l3_per_1k"
  | "l2_per_1k"
  | "l1_per_1k"
  | "weighted_per_1k"
  | "weighted_per_avg";

type SortDir = "asc" | "desc";

interface Props {
  data: LeaderboardEntry[];
}

function getEntryPrimaryVariant(entry: LeaderboardEntry): VariantSummary | null {
  const list = entry.variants;
  if (!list || list.length === 0) return null;
  return list.find((v) => v.is_primary) ?? list[0];
}

function getMetricSortKey(sortKey: SortKey): VariantMetricKey {
  if (
    sortKey === "weighted_per_1k" ||
    sortKey === "weighted_per_avg" ||
    sortKey === "l3_per_1k" ||
    sortKey === "l2_per_1k" ||
    sortKey === "l1_per_1k"
  ) {
    return sortKey;
  }
  return "weighted_per_1k";
}

export function LeaderboardTable({ data }: Props) {
  const [search, setSearch] = useState("");
  const [sortKey, setSortKey] = useState<SortKey>("weighted_per_1k");
  const [sortDir, setSortDir] = useState<SortDir>("asc");
  const [screenshotMode, setScreenshotMode] = useState(false);
  const [selected, setSelected] = useState<Set<string>>(new Set());
  const [highlighted, setHighlighted] = useState<Set<string>>(new Set());
  const [expandAllVariants, setExpandAllVariants] = useState(false);
  const [activeRowVariant, setActiveRowVariant] = useState<Record<string, string>>({});
  const [popover, setPopover] = useState<{
    modelId: string;
    pinned: boolean;
    anchorEl: HTMLElement;
  } | null>(null);
  const closeTimerRef = useRef<number | null>(null);
  const tableRef = useRef<HTMLDivElement>(null);

  const hasAnyMultiVariant = useMemo(
    () => data.some((d) => (d.variants?.length ?? 0) > 1),
    [data]
  );

  const clearCloseTimer = useCallback(() => {
    if (closeTimerRef.current !== null) {
      window.clearTimeout(closeTimerRef.current);
      closeTimerRef.current = null;
    }
  }, []);

  const closePopover = useCallback(() => {
    clearCloseTimer();
    setPopover(null);
  }, [clearCloseTimer]);

  const scheduleClosePopover = useCallback(() => {
    clearCloseTimer();
    closeTimerRef.current = window.setTimeout(() => {
      setPopover((prev) => (prev && !prev.pinned ? null : prev));
    }, 150);
  }, [clearCloseTimer]);

  useEffect(() => () => clearCloseTimer(), [clearCloseTimer]);

  const getShownMetrics = useCallback(
    (entry: LeaderboardEntry): {
      shown: LeaderboardEntry | VariantSummary;
      shownVariant: VariantSummary | null;
      primaryVariant: VariantSummary | null;
    } => {
      const primaryVariant = getEntryPrimaryVariant(entry);
      const overrideId = activeRowVariant[entry.model_id];
      const shownVariant =
        (overrideId
          ? entry.variants?.find((v) => v.variant_id === overrideId)
          : undefined) ?? primaryVariant;
      return {
        shown: shownVariant ?? entry,
        shownVariant,
        primaryVariant,
      };
    },
    [activeRowVariant]
  );

  const filtered = useMemo(() => {
    let items = data;
    if (search) {
      const q = search.toLowerCase();
      items = items.filter(
        (d) =>
          d.display_name.toLowerCase().includes(q) ||
          d.original_model.toLowerCase().includes(q) ||
          (d.variants ?? []).some((v) => v.label.toLowerCase().includes(q))
      );
    }
    const dir = sortDir === "asc" ? 1 : -1;
    return [...items].sort((a, b) => {
      if (sortKey === "display_name") {
        return a.display_name.localeCompare(b.display_name, "ru") * dir;
      }
      if (sortKey === "rank") {
        return ((a.rank ?? 0) - (b.rank ?? 0)) * dir;
      }
      const sa = getShownMetrics(a).shown;
      const sb = getShownMetrics(b).shown;
      return ((sa[sortKey] ?? 0) - (sb[sortKey] ?? 0)) * dir;
    });
  }, [data, search, sortKey, sortDir, getShownMetrics]);

  const popoverEntry = useMemo(
    () => (popover ? data.find((d) => d.model_id === popover.modelId) ?? null : null),
    [data, popover]
  );

  const activeMetricKey = getMetricSortKey(sortKey);

  const handleSort = (key: SortKey) => {
    if (sortKey === key) {
      setSortDir((d) => (d === "asc" ? "desc" : "asc"));
    } else {
      setSortKey(key);
      setSortDir("asc");
    }
  };

  const SortIcon = ({ col }: { col: SortKey }) => {
    if (sortKey !== col) return <ArrowUpDown className="w-3 h-3 opacity-30" />;
    return sortDir === "asc" ? (
      <ArrowUp className="w-3 h-3" />
    ) : (
      <ArrowDown className="w-3 h-3" />
    );
  };

  const toggleSelect = (id: string) => {
    setSelected((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  };

  const toggleHighlight = (id: string) => {
    setHighlighted((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  };

  const handleScreenshot = useCallback(async () => {
    if (!tableRef.current) return;
    try {
      const rows = tableRef.current.querySelectorAll<HTMLElement>("tbody tr[data-model-id]");
      const hidden: HTMLElement[] = [];
      if (selected.size > 0) {
        rows.forEach((row) => {
          if (!selected.has(row.dataset.modelId || "")) {
            row.style.display = "none";
            hidden.push(row);
          }
        });
      }

      const controlCells = tableRef.current.querySelectorAll<HTMLElement>("[data-screenshot-hide]");
      controlCells.forEach((el) => (el.style.display = "none"));

      const wrapper = tableRef.current;
      const table = wrapper.querySelector<HTMLElement>("table");
      const prevWrapperWidth = wrapper.style.width;
      const prevTableWidth = table?.style.width ?? "";
      wrapper.style.width = "fit-content";
      if (table) table.style.width = "auto";

      const isDark = document.documentElement.classList.contains("dark");
      const dataUrl = await toPng(wrapper, {
        pixelRatio: 3,
        backgroundColor: isDark ? "#0a0a0a" : "#ffffff",
      });

      wrapper.style.width = prevWrapperWidth;
      if (table) table.style.width = prevTableWidth;
      hidden.forEach((row) => (row.style.display = ""));
      controlCells.forEach((el) => (el.style.display = ""));

      const link = document.createElement("a");
      link.download = `ruqualbench-leaderboard-${Date.now()}.png`;
      link.href = dataUrl;
      link.click();
    } catch (err) {
      console.error("Screenshot error:", err);
    }
  }, [selected]);

  return (
    <div className="space-y-4">
      <div className="flex items-center gap-3 flex-wrap">
        <div className="relative flex-1 min-w-[200px] max-w-md">
          <Search className="absolute left-3 top-1/2 -translate-y-1/2 w-4 h-4 text-muted-foreground" />
          <input
            type="text"
            placeholder="Поиск модели..."
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            className="w-full pl-9 pr-3 py-2 bg-card border border-border rounded-lg text-sm text-foreground placeholder:text-muted-foreground/80 focus:outline-none focus:ring-2 focus:ring-primary/50"
          />
        </div>
        <button
          onClick={() => {
            setScreenshotMode((v) => !v);
            if (screenshotMode) {
              setSelected(new Set());
              setHighlighted(new Set());
            }
          }}
          className={cn(
            "flex items-center gap-2 px-3 py-2 rounded-lg text-sm font-medium transition-colors",
            screenshotMode
              ? "bg-primary text-primary-foreground"
              : "bg-secondary text-secondary-foreground hover:bg-secondary/80"
          )}
        >
          {screenshotMode ? <X className="w-4 h-4" /> : <Camera className="w-4 h-4" />}
          {screenshotMode ? "Выйти" : "Скриншот"}
        </button>
        {screenshotMode && (
          <button
            onClick={handleScreenshot}
            className="flex items-center gap-2 px-3 py-2 rounded-lg text-sm font-medium bg-success text-white hover:bg-success/90 transition-colors"
          >
            <Download className="w-4 h-4" />
            Скачать{selected.size > 0 ? ` (${selected.size})` : ""}
          </button>
        )}
        {hasAnyMultiVariant && (
          <label className="ml-auto inline-flex items-center gap-2 text-xs text-muted-foreground hover:text-foreground cursor-pointer select-none">
            <input
              type="checkbox"
              checked={expandAllVariants}
              onChange={(e) => {
                setExpandAllVariants(e.target.checked);
                closePopover();
              }}
              className="accent-primary"
            />
            <span>Показать все замеры</span>
          </label>
        )}
      </div>

      <div ref={tableRef} className="rounded-xl border border-border overflow-hidden">
        <div className="overflow-x-auto">
          <table className="w-full text-sm border-separate" style={{ borderSpacing: 0 }}>
            <thead>
              <tr className="bg-card border-b border-border">
                {screenshotMode && (
                  <th className="px-2 py-3 text-left font-medium text-muted-foreground w-16" data-screenshot-hide />
                )}
                <th
                  className="px-3 py-3 text-left font-medium text-muted-foreground cursor-pointer hover:text-foreground w-12"
                  onClick={() => handleSort("rank")}
                >
                  <div className="flex items-center gap-1">
                    # <SortIcon col="rank" />
                  </div>
                </th>
                <th
                  className="px-3 py-3 text-left font-medium text-muted-foreground cursor-pointer hover:text-foreground min-w-[200px]"
                  onClick={() => handleSort("display_name")}
                >
                  <div className="flex items-center gap-1">
                    Модель <SortIcon col="display_name" />
                  </div>
                </th>
                <th
                  className="px-3 py-3 text-right font-medium text-muted-foreground cursor-pointer hover:text-foreground whitespace-nowrap"
                  onClick={() => handleSort("weighted_per_1k")}
                >
                  <div className="flex items-center justify-end gap-1">
                    Взвеш./1K <SortIcon col="weighted_per_1k" />
                  </div>
                </th>
                <th
                  className="px-3 py-3 text-right font-medium text-muted-foreground cursor-pointer hover:text-foreground whitespace-nowrap"
                  onClick={() => handleSort("weighted_per_avg")}
                >
                  <div className="flex items-center justify-end gap-1">
                    Взвеш./ответ <SortIcon col="weighted_per_avg" />
                  </div>
                </th>
                <th className="px-3 py-3 text-left font-medium text-muted-foreground min-w-[260px] w-[30%] whitespace-nowrap">
                  <div className="flex items-baseline justify-between gap-2">
                    <span>Типы ошибок</span>
                    <span className="text-[11px] font-normal text-muted-foreground/75 tracking-tight">
                      <span className="text-level-3/80">L3</span>
                      <span className="mx-1 opacity-40">|</span>
                      <span className="text-level-2/80">L2</span>
                      <span className="mx-1 opacity-40">|</span>
                      <span className="text-level-1/80">L1</span>
                    </span>
                  </div>
                </th>
                <th
                  className="px-3 py-3 text-right font-medium text-muted-foreground cursor-pointer hover:text-foreground whitespace-nowrap"
                  onClick={() => handleSort("l3_per_1k")}
                >
                  <div className="flex items-center justify-end gap-1">
                    L3/1K <SortIcon col="l3_per_1k" />
                  </div>
                </th>
                <th
                  className="px-3 py-3 text-right font-medium text-muted-foreground cursor-pointer hover:text-foreground whitespace-nowrap"
                  onClick={() => handleSort("l2_per_1k")}
                >
                  <div className="flex items-center justify-end gap-1">
                    L2/1K <SortIcon col="l2_per_1k" />
                  </div>
                </th>
                <th
                  className="px-3 py-3 text-right font-medium text-muted-foreground cursor-pointer hover:text-foreground whitespace-nowrap"
                  onClick={() => handleSort("l1_per_1k")}
                >
                  <div className="flex items-center justify-end gap-1">
                    L1/1K <SortIcon col="l1_per_1k" />
                  </div>
                </th>
              </tr>
            </thead>
            <tbody>
              {filtered.map((entry, idx) => {
                const isHighlighted = highlighted.has(entry.model_id);
                const variants = entry.variants ?? [];
                const isMulti = variants.length > 1;
                const { shown, shownVariant, primaryVariant } = getShownMetrics(entry);
                const isOverridden =
                  Boolean(shownVariant && primaryVariant && shownVariant.variant_id !== primaryVariant.variant_id);
                const isPopOpen = popover?.modelId === entry.model_id;
                const rowHref = shownVariant
                  ? variantViewerHref(entry.model_id, shownVariant)
                  : `/results/${entry.model_id}`;
                const tooltipEntry: LeaderboardEntry = shownVariant
                  ? {
                      ...entry,
                      original_model: shownVariant.original_model,
                      judge_model: shownVariant.judge_model,
                      dataset: shownVariant.dataset,
                      num_runs: shownVariant.num_runs,
                    }
                  : entry;
                const dir = sortDir === "asc" ? 1 : -1;
                const hasOverrides = Object.keys(activeRowVariant).length > 0;
                const displayRank = hasOverrides ? idx + 1 : entry.rank;

                return (
                  <Fragment key={entry.model_id}>
                    <tr
                      data-model-id={entry.model_id}
                      className={cn(
                        "border-b border-border/50 hover:bg-secondary/50 transition-colors"
                      )}
                      style={
                        isHighlighted
                          ? { boxShadow: "inset 0 0 0 2px #22c55e", borderRadius: "8px" }
                          : undefined
                      }
                    >
                      {screenshotMode && (
                        <td className="px-2 py-2.5" data-screenshot-hide>
                          <div className="flex items-center gap-1">
                            <input
                              type="checkbox"
                              checked={selected.has(entry.model_id)}
                              onChange={() => toggleSelect(entry.model_id)}
                              className="rounded"
                            />
                            <button
                              onClick={() => toggleHighlight(entry.model_id)}
                              title="Выделить рамкой"
                              className={cn(
                                "p-0.5 rounded transition-colors",
                                isHighlighted
                                  ? "text-green-600"
                                  : "text-muted-foreground/40 hover:text-green-600"
                              )}
                            >
                              <Sparkles className="w-3.5 h-3.5" />
                            </button>
                          </div>
                        </td>
                      )}
                      <td className="px-3 py-2.5 font-mono text-muted-foreground tabular-nums">
                        {displayRank}
                      </td>
                      <td className="px-3 py-2.5">
                        <div className="flex items-center flex-wrap gap-y-1">
                          <ModelTooltip entry={tooltipEntry}>
                            <Link
                              to={rowHref}
                              className="text-left font-medium text-primary hover:underline cursor-pointer"
                            >
                              {entry.display_name}
                            </Link>
                          </ModelTooltip>
                          {isMulti && shownVariant && (
                            <button
                              type="button"
                              aria-expanded={isPopOpen}
                              onMouseEnter={(e) => {
                                clearCloseTimer();
                                const target = e.currentTarget;
                                setPopover((prev) => {
                                  if (prev && prev.pinned && prev.modelId !== entry.model_id) {
                                    return prev;
                                  }
                                  return {
                                    modelId: entry.model_id,
                                    pinned: Boolean(prev?.pinned && prev.modelId === entry.model_id),
                                    anchorEl: target,
                                  };
                                });
                              }}
                              onMouseLeave={scheduleClosePopover}
                              onClick={(e) => {
                                e.stopPropagation();
                                clearCloseTimer();
                                const target = e.currentTarget;
                                setPopover((prev) =>
                                  prev && prev.modelId === entry.model_id && prev.pinned
                                    ? null
                                    : { modelId: entry.model_id, pinned: true, anchorEl: target }
                                );
                              }}
                              className={cn(
                                "ml-2 inline-flex items-baseline gap-1.5 px-1.5 py-0.5 rounded-md text-xs tabular-nums transition-colors duration-150",
                                isPopOpen || isOverridden
                                  ? "bg-secondary text-foreground font-medium"
                                  : "text-muted-foreground hover:text-foreground viewer-hover"
                              )}
                            >
                              <span>{shownVariant.label}</span>
                              <span className="opacity-60" data-screenshot-hide>
                                +{variants.length - 1}
                              </span>
                            </button>
                          )}
                        </div>
                      </td>
                      <td className="px-3 py-2.5 text-right font-mono tabular-nums whitespace-nowrap">
                        <span className="text-lg font-bold tracking-tight text-foreground leading-none">
                          {shown.weighted_per_1k.toFixed(2)}
                        </span>
                        {shown.weighted_per_1k_se !== null &&
                          shown.weighted_per_1k_se !== undefined &&
                          shown.weighted_per_1k_se > 0 && (
                            <span className="ml-1.5 text-xs font-normal text-muted-foreground">
                              ± {shown.weighted_per_1k_se.toFixed(2)}
                            </span>
                          )}
                      </td>
                      <td className="px-3 py-2.5 text-right font-mono tabular-nums whitespace-nowrap">
                        {formatWithSE(shown.weighted_per_avg, shown.weighted_per_avg_se)}
                      </td>
                      <td className="px-3 py-2.5">
                        <ErrorDistributionBar
                          errorTypes={shown.error_types}
                          errorTypesByLevel={shown.error_types_by_level}
                        />
                      </td>
                      <td className="px-3 py-2.5 text-right font-mono text-level-3 tabular-nums whitespace-nowrap">
                        {formatWithSE(shown.l3_per_1k, shown.l3_per_1k_se)}
                      </td>
                      <td className="px-3 py-2.5 text-right font-mono text-level-2 tabular-nums whitespace-nowrap">
                        {formatWithSE(shown.l2_per_1k, shown.l2_per_1k_se)}
                      </td>
                      <td className="px-3 py-2.5 text-right font-mono text-level-1 tabular-nums whitespace-nowrap">
                        {formatWithSE(shown.l1_per_1k, shown.l1_per_1k_se)}
                      </td>
                    </tr>

                    {expandAllVariants &&
                      isMulti &&
                      [...variants]
                        .sort((a, b) => (a[activeMetricKey] - b[activeMetricKey]) * dir)
                        .map((v) => {
                          const baseVal = primaryVariant ? primaryVariant[activeMetricKey] : v[activeMetricKey];
                          const diff = v[activeMetricKey] - baseVal;
                          return (
                            <tr
                              key={`${entry.model_id}__${v.variant_id}`}
                              data-model-id={entry.model_id}
                              className="border-b border-border/40 bg-muted/30 hover:bg-secondary/40 transition-colors text-xs"
                            >
                              {screenshotMode && <td className="px-2 py-2" data-screenshot-hide />}
                              <td className="px-3 py-2" />
                              <td className="px-3 py-2 pl-8">
                                <Link
                                  to={variantViewerHref(entry.model_id, v)}
                                  className="text-muted-foreground hover:text-foreground hover:underline"
                                >
                                  {v.label}
                                </Link>
                                <span
                                  className={cn(
                                    "ml-2 tabular-nums",
                                    v.is_primary
                                      ? "text-muted-foreground/60"
                                      : diff < -0.0001
                                      ? "text-success"
                                      : diff > 0.0001
                                      ? "text-destructive"
                                      : "text-muted-foreground"
                                  )}
                                >
                                  {v.is_primary
                                    ? "базовый"
                                    : `${diff < 0 ? "−" : "+"}${Math.abs(diff).toFixed(2)}`}
                                </span>
                              </td>
                              <td className="px-3 py-2 text-right font-mono tabular-nums whitespace-nowrap">
                                <span className="text-sm font-semibold text-foreground/80">
                                  {v.weighted_per_1k.toFixed(2)}
                                </span>
                                {v.weighted_per_1k_se !== null &&
                                  v.weighted_per_1k_se !== undefined &&
                                  v.weighted_per_1k_se > 0 && (
                                    <span className="ml-1 text-[11px] font-normal text-muted-foreground">
                                      ± {v.weighted_per_1k_se.toFixed(2)}
                                    </span>
                                  )}
                              </td>
                              <td className="px-3 py-2 text-right font-mono text-muted-foreground tabular-nums whitespace-nowrap">
                                {formatWithSE(v.weighted_per_avg, v.weighted_per_avg_se)}
                              </td>
                              <td className="px-3 py-2">
                                <ErrorDistributionBar
                                  errorTypes={v.error_types}
                                  errorTypesByLevel={v.error_types_by_level}
                                  height={16}
                                />
                              </td>
                              <td className="px-3 py-2 text-right font-mono text-muted-foreground tabular-nums whitespace-nowrap">
                                {formatWithSE(v.l3_per_1k, v.l3_per_1k_se)}
                              </td>
                              <td className="px-3 py-2 text-right font-mono text-muted-foreground tabular-nums whitespace-nowrap">
                                {formatWithSE(v.l2_per_1k, v.l2_per_1k_se)}
                              </td>
                              <td className="px-3 py-2 text-right font-mono text-muted-foreground tabular-nums whitespace-nowrap">
                                {formatWithSE(v.l1_per_1k, v.l1_per_1k_se)}
                              </td>
                            </tr>
                          );
                        })}
                  </Fragment>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>

      <div className="text-xs text-muted-foreground space-y-1 px-1">
        <p>L3/L2/L1 — ошибки уровня 3 (критичные), 2 (обычные), 1 (незначительные) на 1000 токенов o200k_base.</p>
        <p>Взвеш./1K = L3×2 + L2×1 + L1×0.5 на 1000 токенов. Взвеш./ответ — та же метрика на средний ответ.</p>
        <p>± — стандартная ошибка (SE) по серии прогонов.</p>
        <p className="pt-1 flex items-center flex-wrap gap-x-2 gap-y-1">
          <span>Если хотите предложить модель для добавления — открывайте issue/PR на GitHub.</span>
          <span className="opacity-40">·</span>
          <a
            href="https://github.com/kristaller486/RuQualBench"
            target="_blank"
            rel="noopener noreferrer"
            className="text-primary hover:underline font-medium"
          >
            GitHub
          </a>
          <span className="opacity-40">·</span>
          <a
            href="https://t.me/krists"
            target="_blank"
            rel="noopener noreferrer"
            className="text-primary hover:underline font-medium"
          >
            Telegram
          </a>
        </p>
      </div>

      {popover && popoverEntry && (popoverEntry.variants?.length ?? 0) > 1 && (
        <VariantAxisPopover
          modelId={popoverEntry.model_id}
          modelName={popoverEntry.display_name}
          variants={popoverEntry.variants!}
          shownVariantId={
            getShownMetrics(popoverEntry).shownVariant?.variant_id ??
            popoverEntry.primary_variant_id ??
            popoverEntry.variants![0].variant_id
          }
          initialMetric={activeMetricKey}
          anchorEl={popover.anchorEl}
          onMouseEnter={clearCloseTimer}
          onMouseLeave={scheduleClosePopover}
          onPin={() =>
            setPopover((prev) => (prev ? { ...prev, pinned: true } : prev))
          }
          onClose={closePopover}
          onApplyToRow={(mid, vid) =>
            setActiveRowVariant((prev) => ({ ...prev, [mid]: vid }))
          }
          onResetRow={(mid) =>
            setActiveRowVariant((prev) => {
              const next = { ...prev };
              delete next[mid];
              return next;
            })
          }
        />
      )}
    </div>
  );
}
