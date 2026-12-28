import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Link, useNavigate, useParams, useSearchParams } from "react-router-dom";
import { Monitor, Moon, Search, Sun } from "lucide-react";
import { api } from "@/lib/api";
import { useTheme } from "@/lib/useTheme";
import { cn } from "@/lib/utils";
import type {
  CombinedResults,
  LeaderboardEntry,
  ModelResults,
  RunResults,
} from "@/types";
import { AnswerViewer } from "@/components/viewer/AnswerViewer";
import { Dashboard } from "@/components/viewer/Dashboard";
import { ReasoningModal, ShortcutsModal } from "@/components/viewer/TraceModals";
import { ViewerSelect } from "@/components/viewer/ViewerSelect";
import {
  buildSingleDialogItem,
  buildSummaryDialogItem,
  groupRunsByJudge,
  type ViewerDialogItem,
} from "@/components/viewer/traceUtils";

type Tab = "answers" | "dashboard";
type SortBy = "id" | "errors";

export function ViewerPage() {
  const { modelId } = useParams<{ modelId: string }>();
  const navigate = useNavigate();
  const [searchParams, setSearchParams] = useSearchParams();
  const { theme, setTheme } = useTheme();

  const tab: Tab = searchParams.get("tab") === "dashboard" ? "dashboard" : "answers";
  const variantParam = searchParams.get("variant");
  const judgeParam = searchParams.get("judge");
  const runParam = searchParams.get("run");
  const dialogParam = searchParams.get("dialog");
  const selectedDialogIdParam =
    dialogParam !== null && /^\d+$/.test(dialogParam)
      ? parseInt(dialogParam, 10)
      : null;

  const selectedErrorTypes = useMemo(
    () => searchParams.get("errorTypes")?.split(",").filter(Boolean) ?? [],
    [searchParams]
  );
  const selectedErrorTypeSet = useMemo(
    () => new Set(selectedErrorTypes),
    [selectedErrorTypes]
  );

  const [models, setModels] = useState<LeaderboardEntry[]>([]);
  const [data, setData] = useState<ModelResults | null>(null);
  const [runCache, setRunCache] = useState<Record<number, RunResults>>({});
  const [combinedData, setCombinedData] = useState<CombinedResults | null>(null);
  const [loading, setLoading] = useState(true);
  const [loadingTrace, setLoadingTrace] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const [search, setSearch] = useState("");
  const [sortBy, setSortBy] = useState<SortBy>("id");
  const [showNums, setShowNums] = useState(false);
  const [focusMode, setFocusMode] = useState(false);
  const [onlyConsensus, setOnlyConsensus] = useState(false);
  const [mobileView, setMobileView] = useState<"list" | "detail">("list");
  const [mobileOptsOpen, setMobileOptsOpen] = useState(false);

  const [reasoningTarget, setReasoningTarget] = useState<{
    runIndex: number;
    dialogId: number;
  } | null>(null);
  const [shortcutsOpen, setShortcutsOpen] = useState(false);
  const [stepMistakeSignal, setStepMistakeSignal] = useState<{
    delta: number;
    seq: number;
  } | null>(null);
  const [clearSelectionSignal, setClearSelectionSignal] = useState(0);

  const searchInputRef = useRef<HTMLInputElement>(null);

  const updateParams = useCallback(
    (updates: Record<string, string | undefined>) => {
      setSearchParams(
        (prev) => {
          const next = new URLSearchParams(prev);
          for (const [k, v] of Object.entries(updates)) {
            if (v === undefined) {
              next.delete(k);
            } else {
              next.set(k, v);
            }
          }
          return next;
        },
        { replace: true }
      );
    },
    [setSearchParams]
  );

  useEffect(() => {
    let cancelled = false;
    api
      .getLeaderboard()
      .then((list) => {
        if (!cancelled) setModels(list);
      })
      .catch(() => {
        // Не блокируем просмотр, если список моделей недоступен
      });
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    if (!modelId) return;
    let cancelled = false;
    setLoading(true);
    setError(null);
    setData(null);
    setRunCache({});
    setCombinedData(null);
    setSearch("");
    setReasoningTarget(null);
    setMobileView("list");
    setMobileOptsOpen(false);

    api
      .getModelResults(modelId)
      .then((res) => {
        if (!cancelled) setData(res);
      })
      .catch((e) => {
        if (!cancelled) setError(e.message);
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });

    return () => {
      cancelled = true;
    };
  }, [modelId]);

  const variantsList = useMemo(() => data?.variants ?? [], [data]);
  const primaryVariant = useMemo(() => {
    if (variantsList.length === 0) return null;
    return (
      variantsList.find((v) => v.is_primary) ??
      (data?.primary_variant_id
        ? variantsList.find((v) => v.variant_id === data.primary_variant_id)
        : undefined) ??
      variantsList[0]
    );
  }, [variantsList, data?.primary_variant_id]);

  const activeVariant = useMemo(() => {
    if (variantsList.length === 0) return null;
    if (variantParam) {
      const byId = variantsList.find((v) => v.variant_id === variantParam);
      if (byId) return byId;
      const lower = variantParam.toLowerCase();
      const byLabel = variantsList.find((v) => v.label.toLowerCase() === lower);
      if (byLabel) return byLabel;
    }
    return primaryVariant;
  }, [variantsList, variantParam, primaryVariant]);

  const hasVariantSelector = variantsList.length > 1;

  const variantRuns = useMemo(() => {
    if (!data) return [];
    if (!hasVariantSelector || !activeVariant) return data.runs;
    const filtered = data.runs.filter(
      (r) => (r.variant_id || "default") === activeVariant.variant_id
    );
    return filtered.length > 0 ? filtered : data.runs;
  }, [data, hasVariantSelector, activeVariant]);

  const judgeGroups = useMemo(
    () => groupRunsByJudge(variantRuns),
    [variantRuns]
  );

  const variantDelta = useMemo(() => {
    if (!hasVariantSelector || !activeVariant || !primaryVariant || activeVariant.is_primary) {
      return null;
    }
    const diff = activeVariant.weighted_per_1k - primaryVariant.weighted_per_1k;
    const sign = diff < 0 ? "−" : "+";
    const tone: "good" | "bad" | "neutral" =
      diff < -0.0001 ? "good" : diff > 0.0001 ? "bad" : "neutral";
    return {
      text: `${sign}${Math.abs(diff).toFixed(2)} к ${primaryVariant.label}`,
      tone,
    };
  }, [hasVariantSelector, activeVariant, primaryVariant]);

  const activeJudge = useMemo(() => {
    if (judgeGroups.length === 0) return null;
    if (judgeParam) {
      const matched = judgeGroups.find((g) => g.key === judgeParam);
      if (matched) return matched;
    }
    return judgeGroups[0];
  }, [judgeGroups, judgeParam]);

  const runMode: "summary" | number = useMemo(() => {
    if (!activeJudge) return 0;
    if (runParam === "summary" && activeJudge.supportsSummary) {
      return "summary";
    }
    if (runParam !== null && /^\d+$/.test(runParam)) {
      const parsed = parseInt(runParam, 10);
      if (parsed >= 0 && parsed < activeJudge.runs.length) {
        return parsed;
      }
      const byGlobal = activeJudge.runs.findIndex((r) => r.run_index === parsed);
      if (byGlobal >= 0) return byGlobal;
    }
    return activeJudge.supportsSummary ? "summary" : 0;
  }, [activeJudge, runParam]);

  const activeGlobalRunIndex = useMemo(() => {
    if (!activeJudge || runMode === "summary") return null;
    return activeJudge.runs[runMode]?.run_index ?? null;
  }, [activeJudge, runMode]);

  useEffect(() => {
    if (!modelId || tab !== "answers" || !activeJudge) return;

    if (runMode === "summary") {
      if (combinedData && combinedData.model_id === modelId) {
        setLoadingTrace(false);
        return;
      }
      let cancelled = false;
      setLoadingTrace(true);
      api
        .getCombinedResults(modelId)
        .then((res) => {
          if (!cancelled) setCombinedData(res);
        })
        .catch((e) => {
          if (!cancelled) setError(e.message);
        })
        .finally(() => {
          if (!cancelled) setLoadingTrace(false);
        });
      return () => {
        cancelled = true;
      };
    }

    if (activeGlobalRunIndex === null) return;
    if (
      (combinedData && combinedData.model_id === modelId) ||
      runCache[activeGlobalRunIndex]
    ) {
      setLoadingTrace(false);
      return;
    }

    let cancelled = false;
    setLoadingTrace(true);
    api
      .getRunResults(modelId, activeGlobalRunIndex)
      .then((res) => {
        if (!cancelled) {
          setRunCache((prev) => ({ ...prev, [activeGlobalRunIndex]: res }));
        }
      })
      .catch((e) => {
        if (!cancelled) setError(e.message);
      })
      .finally(() => {
        if (!cancelled) setLoadingTrace(false);
      });

    return () => {
      cancelled = true;
    };
  }, [modelId, tab, activeJudge, runMode, activeGlobalRunIndex, combinedData, runCache]);

  const dialogItems = useMemo<ViewerDialogItem[]>(() => {
    if (!activeJudge) return [];

    if (runMode === "summary") {
      if (!combinedData || combinedData.model_id !== modelId) return [];
      return combinedData.results.map((entry) =>
        buildSummaryDialogItem(
          entry.dialog_id,
          entry.dialog,
          activeJudge.runs,
          entry.runs
        )
      );
    }

    if (activeGlobalRunIndex === null) return [];
    const summary = activeJudge.runs[runMode];

    if (runCache[activeGlobalRunIndex]) {
      const rr = runCache[activeGlobalRunIndex];
      const hasR = Boolean(rr.has_reasoning || summary?.has_reasoning);
      return rr.results.map((r) =>
        buildSingleDialogItem(r, activeGlobalRunIndex, hasR)
      );
    }

    if (combinedData && combinedData.model_id === modelId) {
      const list: ViewerDialogItem[] = [];
      for (const row of combinedData.results) {
        const entry = row.runs.find((r) => r.run_index === activeGlobalRunIndex);
        if (!entry) continue;
        list.push(
          buildSingleDialogItem(
            {
              dialog_id: row.dialog_id,
              dialog: row.dialog,
              answer: entry.answer,
              tokens: entry.tokens,
              error: entry.error,
              judge_error: entry.judge_error,
              generation_metadata: entry.generation_metadata,
              mistakes: entry.mistakes,
              mistakes_count: entry.mistakes_count,
              splitted_answer: entry.splitted_answer,
              judge_passes_meta: entry.judge_passes_meta,
            },
            activeGlobalRunIndex,
            Boolean(entry.has_reasoning || summary?.has_reasoning)
          )
        );
      }
      return list;
    }

    return [];
  }, [activeJudge, runMode, activeGlobalRunIndex, combinedData, runCache, modelId]);

  const visibleDialogs = useMemo(() => {
    const q = search.trim().toLowerCase();
    let list = dialogItems;

    if (selectedErrorTypeSet.size > 0) {
      list = list.filter((item) =>
        item.mistakes.some((m) => selectedErrorTypeSet.has(m.type))
      );
    }

    if (q) {
      list = list.filter((item) => {
        const numStr = String(item.dialog_id + 1);
        return (
          `#${numStr}`.includes(q) ||
          numStr.includes(q) ||
          item.prompt.toLowerCase().includes(q) ||
          item.answer.toLowerCase().includes(q)
        );
      });
    }

    const sorted = [...list];
    if (sortBy === "errors") {
      sorted.sort((a, b) => {
        const aFail = Boolean(a.error || a.judge_error);
        const bFail = Boolean(b.error || b.judge_error);
        if (aFail !== bFail) return bFail ? 1 : -1;
        const aCnt =
          selectedErrorTypeSet.size > 0
            ? a.mistakes.filter((m) => selectedErrorTypeSet.has(m.type)).length
            : a.mistakes.length;
        const bCnt =
          selectedErrorTypeSet.size > 0
            ? b.mistakes.filter((m) => selectedErrorTypeSet.has(m.type)).length
            : b.mistakes.length;
        return bCnt - aCnt || a.dialog_id - b.dialog_id;
      });
    } else {
      sorted.sort((a, b) => a.dialog_id - b.dialog_id);
    }

    return sorted;
  }, [dialogItems, search, sortBy, selectedErrorTypeSet]);

  const selectedItem = useMemo(() => {
    if (dialogItems.length === 0) return null;
    const pool = selectedErrorTypeSet.size > 0 ? visibleDialogs : dialogItems;
    if (pool.length === 0) return null;
    if (selectedDialogIdParam !== null) {
      const byId = pool.find((d) => d.dialog_id === selectedDialogIdParam);
      if (byId) return byId;
      if (selectedErrorTypeSet.size === 0 && selectedDialogIdParam < dialogItems.length) {
        return dialogItems[selectedDialogIdParam];
      }
    }
    return visibleDialogs[0] ?? pool[0];
  }, [dialogItems, visibleDialogs, selectedDialogIdParam, selectedErrorTypeSet]);

  const selectDialog = useCallback(
    (dialogId: number) => {
      const isFirst = dialogItems[0]?.dialog_id === dialogId;
      updateParams({ dialog: isFirst ? undefined : String(dialogId) });
    },
    [dialogItems, updateParams]
  );

  const stepDialog = useCallback(
    (delta: number) => {
      if (visibleDialogs.length === 0) return;
      const cur = selectedItem
        ? visibleDialogs.findIndex((d) => d.dialog_id === selectedItem.dialog_id)
        : 0;
      const nextIdx = Math.max(
        0,
        Math.min(visibleDialogs.length - 1, (cur === -1 ? 0 : cur) + delta)
      );
      selectDialog(visibleDialogs[nextIdx].dialog_id);
    },
    [visibleDialogs, selectedItem, selectDialog]
  );

  useEffect(() => {
    if (tab !== "answers") return;
    const onKeyDown = (e: KeyboardEvent) => {
      const tag = document.activeElement?.tagName;
      const inInput = tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT";

      if (e.key === "Escape") {
        setReasoningTarget(null);
        setShortcutsOpen(false);
        setClearSelectionSignal((n) => n + 1);
        return;
      }
      if (
        inInput ||
        reasoningTarget !== null ||
        shortcutsOpen ||
        e.metaKey ||
        e.ctrlKey ||
        e.altKey
      ) {
        return;
      }

      if (e.key === "/") {
        e.preventDefault();
        searchInputRef.current?.focus();
      } else if (e.key === "ArrowDown" || e.key === "j" || e.key === "J") {
        e.preventDefault();
        stepDialog(1);
      } else if (e.key === "ArrowUp" || e.key === "k" || e.key === "K") {
        e.preventDefault();
        stepDialog(-1);
      } else if (e.key === "]") {
        e.preventDefault();
        setStepMistakeSignal((prev) => ({ delta: 1, seq: (prev?.seq ?? 0) + 1 }));
      } else if (e.key === "[") {
        e.preventDefault();
        setStepMistakeSignal((prev) => ({ delta: -1, seq: (prev?.seq ?? 0) + 1 }));
      } else if (e.key === "n" || e.key === "N") {
        setShowNums((v) => !v);
      } else if (e.key === "f" || e.key === "F") {
        setFocusMode((v) => !v);
      } else if (e.key === "?") {
        setShortcutsOpen((v) => !v);
      }
    };

    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [tab, stepDialog, reasoningTarget, shortcutsOpen]);

  const modelOptions = useMemo(() => {
    if (!data) return [];
    const list = models.map((m) => ({
      value: m.model_id,
      label: m.display_name,
      prefix: m.rank ? `#${m.rank}` : undefined,
      meta:
        typeof m.weighted_per_1k === "number"
          ? m.weighted_per_1k.toFixed(2)
          : undefined,
    }));
    if (!list.some((m) => m.value === data.model_id)) {
      list.unshift({
        value: data.model_id,
        label: data.display_name,
        prefix: undefined,
        meta: undefined,
      });
    }
    return list;
  }, [models, data]);

  const cycleTheme = () => {
    const order = ["light", "dark", "system"] as const;
    const next = order[(order.indexOf(theme) + 1) % order.length];
    setTheme(next);
  };

  const ThemeIcon = theme === "dark" ? Moon : theme === "light" ? Sun : Monitor;
  const themeTitle =
    theme === "dark"
      ? "Тема: тёмная"
      : theme === "light"
      ? "Тема: светлая"
      : "Тема: системная";

  const setTab = (nextTab: Tab) => {
    updateParams({ tab: nextTab === "answers" ? undefined : "dashboard" });
  };

  const handleVariantChange = (nextVariantId: string) => {
    updateParams({
      variant:
        nextVariantId === primaryVariant?.variant_id ? undefined : nextVariantId,
      run: undefined,
    });
  };

  const handleJudgeChange = (nextJudgeKey: string) => {
    updateParams({
      judge: nextJudgeKey === judgeGroups[0]?.key ? undefined : nextJudgeKey,
      run: undefined,
    });
  };

  const handleRunChange = (nextMode: "summary" | number) => {
    if (!activeJudge) return;
    const isDefault = activeJudge.supportsSummary
      ? nextMode === "summary"
      : nextMode === 0;
    updateParams({
      run: isDefault ? undefined : String(nextMode),
    });
  };

  const clearExternalErrorTypes = useCallback(() => {
    updateParams({ errorTypes: undefined });
  }, [updateParams]);

  const hasRunSelector = Boolean(activeJudge && activeJudge.runs.length > 1);
  const hasJudgeSelector = judgeGroups.length > 1;
  const hasMobileOpts =
    hasVariantSelector || (tab === "answers" && (hasRunSelector || hasJudgeSelector));

  const renderRunButtons = () => {
    if (!activeJudge || activeJudge.runs.length <= 1) return null;
    const options: { val: "summary" | number; label: string }[] = [];
    if (activeJudge.supportsSummary) {
      options.push({ val: "summary", label: `Все ${activeJudge.runs.length}` });
    }
    activeJudge.runs.forEach((_, idx) => {
      options.push({ val: idx, label: String(idx + 1) });
    });
    return options.map((opt) => {
      const active = runMode === opt.val;
      return (
        <button
          key={String(opt.val)}
          type="button"
          onClick={() => handleRunChange(opt.val)}
          className={cn(
            "px-2 py-1 rounded-md tabular-nums transition-colors duration-150",
            active
              ? "bg-secondary text-foreground font-medium"
              : "text-muted-foreground hover:text-foreground viewer-hover"
          )}
        >
          {opt.label}
        </button>
      );
    });
  };

  if (loading) {
    return (
      <div className="h-screen flex items-center justify-center bg-background text-xs text-muted-foreground">
        Загрузка...
      </div>
    );
  }

  if (error || !data) {
    return (
      <div className="h-screen flex flex-col items-center justify-center gap-3 bg-background text-sm">
        <div className="text-destructive">{error || "Данные не найдены"}</div>
        <Link
          to="/"
          className="text-xs text-muted-foreground hover:text-foreground transition-colors duration-150"
        >
          Лидерборд
        </Link>
      </div>
    );
  }

  const tagEntries = Object.entries(data.tags || {}).filter(([, v]) => Boolean(v));

  return (
    <div className="h-screen flex flex-col overflow-hidden bg-background text-foreground">
      {/* Единая верхняя панель */}
      <header className="shrink-0 border-b border-border bg-background">
        <div className="h-12 px-3 sm:px-4 flex items-center gap-2 sm:gap-3 min-w-0">
          {tab === "answers" && mobileView === "detail" && (
            <button
              type="button"
              onClick={() => setMobileView("list")}
              className="md:hidden text-xs font-medium px-2 py-1.5 -ml-1.5 rounded-md text-muted-foreground hover:text-foreground viewer-hover shrink-0"
            >
              Промпты
            </button>
          )}

          <Link
            to="/"
            className={cn(
              "text-xs text-muted-foreground hover:text-foreground transition-colors duration-150 shrink-0",
              tab === "answers" && mobileView === "detail" && "hidden md:inline-block"
            )}
          >
            Лидерборд
          </Link>

          <span className="h-4 w-px bg-border shrink-0" aria-hidden="true" />

          {modelOptions.length > 1 ? (
            <ViewerSelect
              ariaLabel="Модель"
              value={data.model_id}
              options={modelOptions}
              searchable
              searchPlaceholder="Найти модель..."
              menuWidthClass="w-[290px]"
              onChange={(nextId) => {
                const qs = tab === "dashboard" ? "?tab=dashboard" : "";
                navigate(`/results/${nextId}${qs}`);
              }}
              triggerClassName="text-sm font-medium text-foreground px-2 py-1.5 viewer-hover flex-1 sm:flex-initial min-w-0 max-w-full sm:max-w-[260px]"
            />
          ) : (
            <span className="text-sm font-medium text-foreground truncate flex-1 sm:flex-initial min-w-0 sm:max-w-[240px]">
              {data.display_name}
            </span>
          )}

          {hasVariantSelector && activeVariant && (
            <>
              <span className="hidden sm:block h-4 w-px bg-border shrink-0" aria-hidden="true" />
              <div className="hidden sm:block shrink-0">
                <ViewerSelect
                  ariaLabel="Вариант замера"
                  value={activeVariant.variant_id}
                  options={variantsList.map((v) => ({
                    value: v.variant_id,
                    label: v.label,
                    meta: v.weighted_per_1k.toFixed(2),
                  }))}
                  menuWidthClass="min-w-[180px] max-w-[260px]"
                  onChange={handleVariantChange}
                  triggerClassName="bg-secondary text-xs font-medium text-foreground px-2.5 py-1 max-w-[150px] sm:max-w-[190px]"
                />
              </div>
            </>
          )}

          <span className="hidden sm:block h-4 w-px bg-border shrink-0" aria-hidden="true" />

          <div className="hidden sm:flex items-center gap-1 text-xs shrink-0">
            <button
              type="button"
              onClick={() => setTab("answers")}
              className={cn(
                "px-2 py-1 rounded-md transition-colors duration-150",
                tab === "answers"
                  ? "bg-secondary text-foreground font-medium"
                  : "text-muted-foreground hover:text-foreground viewer-hover"
              )}
            >
              Ответы
            </button>
            <button
              type="button"
              onClick={() => setTab("dashboard")}
              className={cn(
                "px-2 py-1 rounded-md transition-colors duration-150",
                tab === "dashboard"
                  ? "bg-secondary text-foreground font-medium"
                  : "text-muted-foreground hover:text-foreground viewer-hover"
              )}
            >
              Дашборд
            </button>
          </div>

          <div className="ml-auto flex items-center gap-3 shrink-0">
            {tab === "answers" && hasRunSelector && (
              <div className="hidden sm:flex items-center gap-1 text-xs">
                {renderRunButtons()}
              </div>
            )}

            {tab === "answers" && hasRunSelector && hasJudgeSelector && (
              <span className="hidden sm:block h-4 w-px bg-border shrink-0" aria-hidden="true" />
            )}

            {tab === "answers" && hasJudgeSelector && activeJudge && (
              <div className="hidden sm:flex items-center gap-2 shrink-0">
                <label
                  htmlFor="viewerJudgeSelect"
                  className="hidden lg:inline text-xs text-muted-foreground"
                >
                  Судья
                </label>
                <ViewerSelect
                  id="viewerJudgeSelect"
                  ariaLabel="Судья"
                  value={activeJudge.key}
                  align="right"
                  options={judgeGroups.map((g) => ({
                    value: g.key,
                    label: g.label,
                  }))}
                  menuWidthClass="min-w-[200px] max-w-[280px]"
                  onChange={handleJudgeChange}
                  triggerClassName="text-xs font-medium text-foreground px-2 py-1.5 viewer-hover max-w-[190px]"
                />
              </div>
            )}

            <button
              type="button"
              onClick={cycleTheme}
              aria-label={themeTitle}
              title={themeTitle}
              className="p-1.5 -mr-1.5 rounded-md text-muted-foreground hover:text-foreground viewer-hover shrink-0"
            >
              <ThemeIcon className="w-4 h-4" />
            </button>
          </div>
        </div>

        <div className="sm:hidden h-10 px-3 border-t border-border/60 flex items-center justify-between gap-2">
          <div className="flex items-center gap-1 text-xs">
            <button
              type="button"
              onClick={() => setTab("answers")}
              className={cn(
                "px-2.5 py-1 rounded-md transition-colors duration-150",
                tab === "answers"
                  ? "bg-secondary text-foreground font-medium"
                  : "text-muted-foreground hover:text-foreground viewer-hover"
              )}
            >
              Ответы
            </button>
            <button
              type="button"
              onClick={() => setTab("dashboard")}
              className={cn(
                "px-2.5 py-1 rounded-md transition-colors duration-150",
                tab === "dashboard"
                  ? "bg-secondary text-foreground font-medium"
                  : "text-muted-foreground hover:text-foreground viewer-hover"
              )}
            >
              Дашборд
            </button>
          </div>

          {hasMobileOpts && (
            <button
              type="button"
              onClick={() => setMobileOptsOpen((v) => !v)}
              className={cn(
                "text-xs font-medium px-2.5 py-1 rounded-md transition-colors shrink-0",
                mobileOptsOpen
                  ? "bg-primary text-primary-foreground"
                  : "bg-secondary text-foreground"
              )}
            >
              Параметры
            </button>
          )}
        </div>

        {hasMobileOpts && mobileOptsOpen && (
          <div className="sm:hidden px-4 py-3 border-t border-border space-y-3">
            {hasVariantSelector && activeVariant && (
              <div className="flex items-center justify-between gap-4">
                <label
                  htmlFor="viewerVariantSelectMobile"
                  className="text-xs text-muted-foreground"
                >
                  Вариант
                </label>
                <ViewerSelect
                  id="viewerVariantSelectMobile"
                  ariaLabel="Вариант"
                  value={activeVariant.variant_id}
                  align="right"
                  options={variantsList.map((v) => ({
                    value: v.variant_id,
                    label: v.label,
                    meta: v.weighted_per_1k.toFixed(2),
                  }))}
                  menuWidthClass="min-w-[180px] max-w-[240px]"
                  onChange={handleVariantChange}
                  triggerClassName="text-xs font-medium bg-secondary text-foreground px-2.5 py-1.5 max-w-[200px]"
                />
              </div>
            )}
            {tab === "answers" && hasRunSelector && (
              <div className="flex items-center justify-between gap-4">
                <span className="text-xs text-muted-foreground">Прогон</span>
                <div className="flex items-center gap-1 text-xs">
                  {renderRunButtons()}
                </div>
              </div>
            )}
            {tab === "answers" && hasJudgeSelector && activeJudge && (
              <div className="flex items-center justify-between gap-4">
                <label
                  htmlFor="viewerJudgeSelectMobile"
                  className="text-xs text-muted-foreground"
                >
                  Судья
                </label>
                <ViewerSelect
                  id="viewerJudgeSelectMobile"
                  ariaLabel="Судья"
                  value={activeJudge.key}
                  align="right"
                  options={judgeGroups.map((g) => ({
                    value: g.key,
                    label: g.label,
                  }))}
                  menuWidthClass="min-w-[180px] max-w-[240px]"
                  onChange={handleJudgeChange}
                  triggerClassName="text-xs font-medium bg-secondary text-foreground px-2.5 py-1.5 max-w-[200px]"
                />
              </div>
            )}
          </div>
        )}
      </header>

      {tab === "dashboard" ? (
        <div className="flex-1 overflow-y-auto">
          <div className="max-w-[1280px] mx-auto px-6 py-8 space-y-6">
            {tagEntries.length > 0 && (
              <div className="flex flex-wrap items-center gap-2">
                {tagEntries.map(([k, v]) => (
                  <span
                    key={k}
                    className="text-xs px-2 py-1 rounded-md bg-secondary text-secondary-foreground"
                  >
                    {k}: {v}
                  </span>
                ))}
              </div>
            )}
            <Dashboard data={data} summary={activeVariant ?? undefined} />
          </div>
        </div>
      ) : (
        <div className="flex-1 flex min-h-0 overflow-hidden">
          {/* Список промптов */}
          <aside
            className={cn(
              "w-full md:w-64 shrink-0 border-r border-border bg-background flex-col min-h-0",
              mobileView === "detail" ? "hidden md:flex" : "flex"
            )}
          >
            <div className="h-12 px-4 border-b border-border flex items-center gap-2 shrink-0">
              <Search
                className="w-4 h-4 text-muted-foreground shrink-0"
                aria-hidden="true"
              />
              <input
                ref={searchInputRef}
                type="text"
                value={search}
                onChange={(e) => setSearch(e.target.value)}
                placeholder="Поиск"
                aria-label="Поиск"
                className="flex-1 min-w-0 bg-transparent text-xs text-foreground placeholder:text-muted-foreground/70 focus:outline-none py-1.5"
              />
              {search && (
                <button
                  type="button"
                  onClick={() => setSearch("")}
                  aria-label="Очистить поиск"
                  className="text-xs text-muted-foreground hover:text-foreground px-1.5 py-1 rounded-md viewer-hover shrink-0"
                >
                  ×
                </button>
              )}
              <button
                type="button"
                aria-pressed={sortBy === "errors"}
                aria-label={
                  sortBy === "errors"
                    ? "Сортировать по номеру"
                    : "Сортировать по числу ошибок"
                }
                title={
                  sortBy === "errors"
                    ? "Сортировка по ошибкам"
                    : "Сортировка по номеру"
                }
                onClick={() =>
                  setSortBy((prev) => (prev === "id" ? "errors" : "id"))
                }
                className={cn(
                  "shrink-0 p-1.5 -mr-1.5 rounded-md transition-colors duration-150",
                  sortBy === "errors"
                    ? "bg-secondary text-foreground"
                    : "text-muted-foreground hover:text-foreground viewer-hover"
                )}
              >
                <svg
                  className="w-4 h-4"
                  viewBox="0 0 24 24"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="1.75"
                  aria-hidden="true"
                >
                  <path d="M4 7h16M4 12h10M4 17h5" />
                </svg>
              </button>
            </div>

            <nav aria-label="Промпты" className="flex-1 overflow-y-auto py-2 min-h-0">
              {loadingTrace && dialogItems.length === 0 ? (
                <div className="px-4 py-8 text-xs text-muted-foreground">
                  Загрузка...
                </div>
              ) : visibleDialogs.length === 0 ? (
                <div className="px-4 py-8 text-xs text-muted-foreground">
                  Ничего не найдено
                </div>
              ) : (
                visibleDialogs.map((item) => {
                  const active = selectedItem?.dialog_id === item.dialog_id;
                  const rowMistakes =
                    selectedErrorTypeSet.size > 0
                      ? item.mistakes.filter((m) => selectedErrorTypeSet.has(m.type))
                      : item.mistakes;
                  const hasL3 = rowMistakes.some((m) => m.level === 3);
                  const isCycle = item.error === "generation_cycle_detected";
                  const isFail = Boolean(item.error || item.judge_error);

                  return (
                    <button
                      key={item.dialog_id}
                      type="button"
                      onClick={() => {
                        selectDialog(item.dialog_id);
                        setMobileView("detail");
                      }}
                      className={cn(
                        "w-full text-left px-4 py-3 flex items-baseline gap-2",
                        active ? "viewer-active" : "viewer-hover"
                      )}
                    >
                      <span className="w-8 shrink-0 text-xs tabular-nums text-muted-foreground">
                        #{item.dialog_id + 1}
                      </span>
                      <span
                        className={cn(
                          "flex-1 min-w-0 text-xs leading-snug line-clamp-2 text-foreground",
                          active && "font-medium"
                        )}
                      >
                        {item.prompt || `Диалог #${item.dialog_id + 1}`}
                      </span>
                      {isCycle ? (
                        <span className="text-xs shrink-0 pl-2 viewer-lvl-3">
                          цикл
                        </span>
                      ) : isFail ? (
                        <span className="text-xs shrink-0 pl-2 viewer-lvl-3">
                          сбой
                        </span>
                      ) : rowMistakes.length === 0 ? (
                        <span className="text-xs tabular-nums shrink-0 pl-2 text-muted-foreground opacity-45">
                          0
                        </span>
                      ) : (
                        <span
                          className={cn(
                            "text-xs tabular-nums shrink-0 pl-2 font-medium",
                            hasL3 ? "viewer-lvl-3" : "text-foreground"
                          )}
                        >
                          {rowMistakes.length}
                        </span>
                      )}
                    </button>
                  );
                })
              )}
            </nav>
          </aside>

          {/* Детали выбранного диалога */}
          <main
            className={cn(
              "flex-1 flex-col min-w-0 min-h-0 overflow-hidden bg-background",
              mobileView === "detail" ? "flex" : "hidden md:flex"
            )}
          >
            {loadingTrace && !selectedItem ? (
              <div className="flex-1 flex items-center justify-center text-xs text-muted-foreground">
                Загрузка...
              </div>
            ) : selectedItem ? (
              <AnswerViewer
                item={selectedItem}
                viewKey={`${activeVariant?.variant_id ?? ""}:${activeJudge?.key ?? ""}:${String(runMode)}`}
                showNums={showNums}
                onToggleNums={() => setShowNums((v) => !v)}
                focusMode={focusMode}
                onToggleFocus={() => setFocusMode((v) => !v)}
                onlyConsensus={onlyConsensus}
                onToggleConsensus={setOnlyConsensus}
                selectedErrorTypes={selectedErrorTypes}
                onClearExternalErrorTypes={clearExternalErrorTypes}
                singleJudgeLabel={!hasJudgeSelector ? activeJudge?.label ?? null : null}
                variantDelta={variantDelta}
                onOpenReasoning={(runIndex, dialogId) =>
                  setReasoningTarget({ runIndex, dialogId })
                }
                stepMistakeSignal={stepMistakeSignal}
                clearSelectionSignal={clearSelectionSignal}
              />
            ) : (
              <div className="flex-1 flex items-center justify-center text-xs text-muted-foreground">
                Выберите промпт
              </div>
            )}
          </main>
        </div>
      )}

      <ReasoningModal
        open={reasoningTarget !== null}
        modelId={data.model_id}
        runIndex={reasoningTarget?.runIndex ?? null}
        dialogId={reasoningTarget?.dialogId ?? 0}
        onClose={() => setReasoningTarget(null)}
      />

      <ShortcutsModal
        open={shortcutsOpen}
        onClose={() => setShortcutsOpen(false)}
      />
    </div>
  );
}
