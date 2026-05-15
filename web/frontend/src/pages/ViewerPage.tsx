import { useEffect, useState, useCallback, useMemo } from "react";
import { useParams, Link, useSearchParams } from "react-router-dom";
import { ArrowLeft } from "lucide-react";
import { api } from "@/lib/api";
import type { ModelResults, RunResults, DialogResult } from "@/types";
import { cn, ERROR_TYPE_COLORS, ERROR_TYPE_LABELS } from "@/lib/utils";
import { Dashboard } from "@/components/viewer/Dashboard";
import { AnswerViewer } from "@/components/viewer/AnswerViewer";

type Tab = "dashboard" | "answers";

export function ViewerPage() {
  const { modelId } = useParams<{ modelId: string }>();
  const [searchParams, setSearchParams] = useSearchParams();

  const tab = (searchParams.get("tab") as Tab) || "dashboard";
  const selectedRun = parseInt(searchParams.get("run") || "0", 10);
  const selectedDialog = parseInt(searchParams.get("dialog") || "0", 10);
  const selectedErrorTypes = useMemo(
    () => searchParams.get("errorTypes")?.split(",").filter(Boolean) ?? [],
    [searchParams]
  );
  const selectedErrorTypeSet = useMemo(
    () => new Set(selectedErrorTypes),
    [selectedErrorTypes]
  );

  const [data, setData] = useState<ModelResults | null>(null);
  const [runData, setRunData] = useState<RunResults | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [loadingRun, setLoadingRun] = useState(false);

  const updateParams = useCallback(
    (updates: Record<string, string | undefined>) => {
      setSearchParams((prev) => {
        const next = new URLSearchParams(prev);
        for (const [k, v] of Object.entries(updates)) {
          if (v === undefined || v === "0" && k !== "tab") {
            next.delete(k);
          } else {
            next.set(k, v);
          }
        }
        return next;
      }, { replace: true });
    },
    [setSearchParams]
  );

  const setTab = useCallback(
    (t: Tab) => {
      if (t === "dashboard") {
        updateParams({ tab: undefined, run: undefined, dialog: undefined, errorTypes: undefined });
      } else {
        updateParams({ tab: t });
      }
    },
    [updateParams]
  );

  const setSelectedRun = useCallback(
    (r: number) => updateParams({ run: r === 0 ? undefined : String(r), dialog: undefined }),
    [updateParams]
  );

  const setSelectedDialog = useCallback(
    (d: number) => updateParams({ dialog: d === 0 ? undefined : String(d) }),
    [updateParams]
  );

  const toggleErrorType = useCallback(
    (type: string) => {
      const next = selectedErrorTypes.includes(type)
        ? selectedErrorTypes.filter((t) => t !== type)
        : [...selectedErrorTypes, type];

      updateParams({
        errorTypes: next.length > 0 ? next.join(",") : undefined,
        dialog: undefined,
      });
    },
    [selectedErrorTypes, updateParams]
  );

  const clearErrorTypes = useCallback(
    () => updateParams({ errorTypes: undefined, dialog: undefined }),
    [updateParams]
  );

  useEffect(() => {
    if (!modelId) return;
    api
      .getModelResults(modelId)
      .then(setData)
      .catch((e) => setError(e.message))
      .finally(() => setLoading(false));
  }, [modelId]);

  useEffect(() => {
    if (!modelId || tab !== "answers") return;
    setLoadingRun(true);
    api
      .getRunResults(modelId, selectedRun)
      .then(setRunData)
      .catch((e) => setError(e.message))
      .finally(() => setLoadingRun(false));
  }, [modelId, selectedRun, tab]);

  const errorTypeCounts = useMemo(() => {
    const counts = new Map<string, number>();

    for (const result of runData?.results ?? []) {
      for (const mistake of result.mistakes) {
        counts.set(mistake.type, (counts.get(mistake.type) ?? 0) + 1);
      }
    }

    return Array.from(counts.entries()).sort(([aType, aCount], [bType, bCount]) => {
      if (aCount !== bCount) return bCount - aCount;
      return (ERROR_TYPE_LABELS[aType] || aType).localeCompare(ERROR_TYPE_LABELS[bType] || bType);
    });
  }, [runData]);

  const filteredResults = useMemo(() => {
    const results = runData?.results ?? [];
    const indexedResults = results.map((result, index) => ({ result, index }));

    if (selectedErrorTypeSet.size === 0) {
      return indexedResults;
    }

    return indexedResults.filter(({ result }) =>
      result.mistakes.some((mistake) => selectedErrorTypeSet.has(mistake.type))
    );
  }, [runData, selectedErrorTypeSet]);

  useEffect(() => {
    if (tab !== "answers" || loadingRun || !runData?.results.length || filteredResults.length === 0) {
      return;
    }

    const selectedVisible = filteredResults.some(({ index }) => index === selectedDialog);
    if (!selectedVisible) {
      setSelectedDialog(filteredResults[0].index);
    }
  }, [filteredResults, loadingRun, runData, selectedDialog, setSelectedDialog, tab]);

  if (loading) {
    return (
      <div className="flex items-center justify-center h-64 text-muted-foreground">
        Загрузка...
      </div>
    );
  }

  if (error || !data) {
    return (
      <div className="flex items-center justify-center h-64 text-destructive">
        Ошибка: {error || "Данные не найдены"}
      </div>
    );
  }

  const currentResult: DialogResult | null =
    runData?.results?.[selectedDialog] ?? null;
  const currentResultMatchesFilter =
    !!currentResult &&
    (selectedErrorTypeSet.size === 0 ||
      currentResult.mistakes.some((mistake) => selectedErrorTypeSet.has(mistake.type)));

  return (
    <div className="max-w-[1600px] mx-auto px-6 py-6 flex flex-col h-[calc(100vh-57px)]">
      <div className="flex items-center gap-4 mb-4 flex-shrink-0">
        <Link
          to="/"
          className="flex items-center gap-1 text-sm text-muted-foreground hover:text-foreground transition-colors"
        >
          <ArrowLeft className="w-4 h-4" /> Назад
        </Link>
        <h1 className="text-xl font-bold">{data.display_name}</h1>
        {data.tags &&
          Object.entries(data.tags).map(
            ([k, v]) =>
              v && (
                <span
                  key={k}
                  className="text-xs px-2 py-0.5 rounded bg-secondary text-secondary-foreground"
                >
                  {k}: {v}
                </span>
              )
          )}
      </div>

      <div className="flex items-center gap-2 mb-4 flex-shrink-0 overflow-hidden">
        <button
          onClick={() => setTab("dashboard")}
          className={cn(
            "px-3 py-1.5 rounded-md text-sm font-medium transition-colors",
            tab === "dashboard"
              ? "bg-primary text-primary-foreground"
              : "text-muted-foreground hover:text-foreground hover:bg-secondary"
          )}
        >
          Дашборд
        </button>
        <button
          onClick={() => setTab("answers")}
          className={cn(
            "px-3 py-1.5 rounded-md text-sm font-medium transition-colors",
            tab === "answers"
              ? "bg-primary text-primary-foreground"
              : "text-muted-foreground hover:text-foreground hover:bg-secondary"
          )}
        >
          Ответы
        </button>

        {tab === "answers" && data.runs.length > 1 && (
          <div className="flex items-center gap-1 ml-4">
            <span className="text-xs text-muted-foreground">Прогон:</span>
            {data.runs.map((_, i) => (
              <button
                key={i}
                onClick={() => setSelectedRun(i)}
                className={cn(
                  "px-2 py-0.5 rounded text-xs font-medium transition-colors",
                  selectedRun === i
                    ? "bg-secondary text-foreground"
                    : "text-muted-foreground hover:text-foreground"
                )}
              >
                #{i + 1}
              </button>
            ))}
          </div>
        )}

        {tab === "answers" && (
          <div className="scrollbar-hidden flex min-w-0 flex-1 items-center gap-1 ml-auto overflow-x-auto whitespace-nowrap">
            <span className="text-xs text-muted-foreground mr-1 shrink-0">Тип ошибки:</span>
            {loadingRun ? (
              <span className="text-xs text-muted-foreground shrink-0">загрузка...</span>
            ) : errorTypeCounts.length === 0 ? (
              <span className="text-xs text-muted-foreground shrink-0">ошибок нет</span>
            ) : (
              errorTypeCounts.map(([type, count]) => {
                const active = selectedErrorTypeSet.has(type);

                return (
                  <button
                    key={type}
                    onClick={() => toggleErrorType(type)}
                    className={cn(
                      "shrink-0 px-2 py-0.5 rounded-full border text-xs font-medium transition-colors",
                      active
                        ? "border-transparent text-white"
                        : "border-border text-muted-foreground hover:text-foreground hover:bg-secondary"
                    )}
                    style={
                      active
                        ? { backgroundColor: ERROR_TYPE_COLORS[type] || "#6b7280" }
                        : undefined
                    }
                  >
                    {ERROR_TYPE_LABELS[type] || type} · {count}
                  </button>
                );
              })
            )}
            {selectedErrorTypes.length > 0 && (
              <button
                onClick={clearErrorTypes}
                className="shrink-0 px-2 py-0.5 rounded-full text-xs text-muted-foreground hover:text-foreground hover:bg-secondary transition-colors"
              >
                Сбросить
              </button>
            )}
          </div>
        )}
      </div>

      {tab === "dashboard" && <Dashboard data={data} />}

      {tab === "answers" && (
        <div className="flex-1 flex gap-4 overflow-hidden min-h-0">
          <div
            className="w-[200px] flex-shrink-0 bg-card border border-border rounded-lg overflow-auto outline-none focus:ring-2 focus:ring-primary/30"
            tabIndex={0}
            onKeyDown={(e) => {
              const count = filteredResults.length;
              if (count === 0) return;
              const currentFilteredIndex = filteredResults.findIndex(
                ({ index }) => index === selectedDialog
              );
              const cursorIndex = currentFilteredIndex === -1 ? 0 : currentFilteredIndex;

              if (e.key === "ArrowDown") {
                e.preventDefault();
                setSelectedDialog(filteredResults[Math.min(cursorIndex + 1, count - 1)].index);
              } else if (e.key === "ArrowUp") {
                e.preventDefault();
                setSelectedDialog(filteredResults[Math.max(cursorIndex - 1, 0)].index);
              }
            }}
          >
            <div className="p-2 text-xs font-bold uppercase text-muted-foreground border-b border-border">
              Промпты
            </div>
            <div className="p-1">
              {loadingRun ? (
                <div className="p-4 text-xs text-muted-foreground">Загрузка...</div>
              ) : filteredResults.length === 0 ? (
                <div className="p-4 text-xs text-muted-foreground">
                  {selectedErrorTypes.length > 0
                    ? "Нет промптов с выбранными типами ошибок"
                    : "Промптов нет"}
                </div>
              ) : (
                filteredResults.map(({ result: r, index: i }) => {
                  const visibleMistakes = selectedErrorTypeSet.size === 0
                    ? r.mistakes
                    : r.mistakes.filter((mistake) => selectedErrorTypeSet.has(mistake.type));
                  const total = visibleMistakes.length;
                  const hasL3 = visibleMistakes.some((mistake) => mistake.level === 3);
                  const hasL2 = visibleMistakes.some((mistake) => mistake.level === 2);

                  return (
                    <button
                      key={i}
                      onClick={() => setSelectedDialog(i)}
                      className={cn(
                        "w-full text-left px-2 py-1.5 rounded text-xs transition-colors mb-0.5",
                        selectedDialog === i
                          ? "bg-primary/20 text-primary"
                          : "hover:bg-secondary text-muted-foreground hover:text-foreground",
                        r.error && "text-destructive"
                      )}
                    >
                      <div className="flex items-center justify-between">
                        <span>#{r.dialog_id + 1}</span>
                        {total > 0 && (
                          <span
                            className={cn(
                              "font-bold",
                              hasL3
                                ? "text-red-600"
                                : hasL2
                                ? "text-amber-600"
                                : "text-yellow-600"
                            )}
                          >
                            {total}
                          </span>
                        )}
                      </div>
                    </button>
                  );
                })
              )}
            </div>
          </div>

          <div className="flex-1 overflow-auto">
            {currentResult && currentResultMatchesFilter ? (
              <AnswerViewer result={currentResult} selectedErrorTypes={selectedErrorTypes} />
            ) : (
              <div className="text-muted-foreground text-center py-16">
                {selectedErrorTypes.length > 0
                  ? "Нет промптов с выбранными типами ошибок"
                  : "Выберите промпт слева"}
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
