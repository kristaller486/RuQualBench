import { Fragment, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { cn } from "@/lib/utils";
import {
  formatMistakeType,
  parseAnswerParagraphs,
  type DisplayMistake,
  type ViewerDialogItem,
} from "./traceUtils";
import { ViewerSelect } from "./ViewerSelect";

interface Props {
  item: ViewerDialogItem;
  viewKey: string;
  showNums: boolean;
  onToggleNums: () => void;
  focusMode: boolean;
  onToggleFocus: () => void;
  onlyConsensus: boolean;
  onToggleConsensus: (checked: boolean) => void;
  selectedErrorTypes?: string[];
  onClearExternalErrorTypes?: () => void;
  singleJudgeLabel?: string | null;
  variantDelta?: { text: string; tone: "good" | "bad" | "neutral" } | null;
  onOpenReasoning?: (runIndex: number, dialogId: number) => void;
  stepMistakeSignal?: { delta: number; seq: number } | null;
  clearSelectionSignal?: number;
}

const EMPTY_TYPES: string[] = [];

function TextWithBreaks({ text }: { text: string }) {
  if (!text.includes("\n")) return <>{text}</>;
  const lines = text.split("\n");
  return (
    <>
      {lines.map((line, i) => (
        <Fragment key={i}>
          {line}
          {i < lines.length - 1 && <br />}
        </Fragment>
      ))}
    </>
  );
}

export function AnswerViewer({
  item,
  viewKey,
  showNums,
  onToggleNums,
  focusMode,
  onToggleFocus,
  onlyConsensus,
  onToggleConsensus,
  selectedErrorTypes = EMPTY_TYPES,
  onClearExternalErrorTypes,
  singleJudgeLabel,
  variantDelta,
  onOpenReasoning,
  stepMistakeSignal,
  clearSelectionSignal,
}: Props) {
  const [historyOpen, setHistoryOpen] = useState(false);
  const [levelFilter, setLevelFilter] = useState<"all" | 1 | 2 | 3>("all");
  const [typeFilter, setTypeFilter] = useState<string>("all");
  const [selectedSentence, setSelectedSentence] = useState<number | null>(null);
  const [selectedMistakeId, setSelectedMistakeId] = useState<string | null>(null);
  const [hoveredMistakeId, setHoveredMistakeId] = useState<string | null>(null);
  const [mobileSubTab, setMobileSubTab] = useState<"answer" | "errors">("answer");

  const readerRef = useRef<HTMLElement>(null);
  const answerRef = useRef<HTMLElement>(null);
  const mistakesListRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    setHistoryOpen(false);
    setLevelFilter("all");
    setTypeFilter("all");
    setSelectedSentence(null);
    setSelectedMistakeId(null);
    setHoveredMistakeId(null);
    if (readerRef.current) readerRef.current.scrollTop = 0;
  }, [item.dialog_id]);

  useEffect(() => {
    setLevelFilter("all");
    setTypeFilter("all");
    setSelectedSentence(null);
    setSelectedMistakeId(null);
    setHoveredMistakeId(null);
  }, [viewKey]);

  useEffect(() => {
    if (!clearSelectionSignal) return;
    setSelectedSentence(null);
    setSelectedMistakeId(null);
    setHoveredMistakeId(null);
  }, [clearSelectionSignal]);

  const externalTypeSet = useMemo(
    () => new Set(selectedErrorTypes),
    [selectedErrorTypes]
  );

  const baseMistakes = useMemo(() => {
    let list = item.mistakes;
    if (externalTypeSet.size > 0) {
      list = list.filter((m) => externalTypeSet.has(m.type));
    }
    if (item.isSummary && onlyConsensus) {
      list = list.filter((m) => (m.runs?.length ?? 1) >= 2);
    }
    return list;
  }, [item.mistakes, item.isSummary, onlyConsensus, externalTypeSet]);

  const countsByLevel = useMemo(
    () =>
      ([3, 2, 1] as const)
        .map((lvl) => ({
          lvl,
          count: baseMistakes.filter((m) => m.level === lvl).length,
        }))
        .filter((x) => x.count > 0),
    [baseMistakes]
  );

  const typeCounts = useMemo(() => {
    const map = new Map<string, number>();
    for (const m of baseMistakes) {
      map.set(m.type, (map.get(m.type) ?? 0) + 1);
    }
    return Array.from(map.entries()).sort((a, b) => {
      if (a[1] !== b[1]) return b[1] - a[1];
      return formatMistakeType(a[0]).localeCompare(formatMistakeType(b[0]), "ru");
    });
  }, [baseMistakes]);

  const activeLevelFilter =
    levelFilter !== "all" && !countsByLevel.some((x) => x.lvl === levelFilter)
      ? "all"
      : levelFilter;
  const activeTypeFilter =
    typeFilter !== "all" && !typeCounts.some(([t]) => t === typeFilter)
      ? "all"
      : typeFilter;

  const canvasMistakes = useMemo(() => {
    let list = baseMistakes;
    if (activeLevelFilter !== "all") {
      list = list.filter((m) => m.level === activeLevelFilter);
    }
    if (activeTypeFilter !== "all") {
      list = list.filter((m) => m.type === activeTypeFilter);
    }
    return list;
  }, [baseMistakes, activeLevelFilter, activeTypeFilter]);

  const visibleMistakes = useMemo(() => {
    if (selectedSentence === null) return canvasMistakes;
    return canvasMistakes.filter((m) => m.position.includes(selectedSentence));
  }, [canvasMistakes, selectedSentence]);

  const mistakesBySentence = useMemo(() => {
    const map = new Map<number, DisplayMistake[]>();
    for (const m of canvasMistakes) {
      for (const pos of m.position) {
        const list = map.get(pos);
        if (list) list.push(m);
        else map.set(pos, [m]);
      }
    }
    return map;
  }, [canvasMistakes]);

  const paragraphs = useMemo(
    () => parseAnswerParagraphs(item.splitted_answer, item.answer),
    [item.splitted_answer, item.answer]
  );

  const scrollToSentence = useCallback((sentenceNum: number) => {
    const el = answerRef.current?.querySelector<HTMLElement>(
      `[data-sent="${sentenceNum}"]`
    );
    if (el) {
      el.scrollIntoView({ behavior: "smooth", block: "center" });
    }
  }, []);

  const scrollToMistakeRow = useCallback((mid: string) => {
    const el = mistakesListRef.current?.querySelector<HTMLElement>(
      `[data-mid="${CSS.escape(mid)}"]`
    );
    if (el) {
      el.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }
  }, []);

  const lastStepSeq = useRef(0);
  useEffect(() => {
    if (!stepMistakeSignal || stepMistakeSignal.seq === lastStepSeq.current) return;
    lastStepSeq.current = stepMistakeSignal.seq;
    if (canvasMistakes.length === 0) return;

    setSelectedSentence(null);
    const cur = canvasMistakes.findIndex((m) => m.id === selectedMistakeId);
    const nextIdx =
      cur === -1
        ? stepMistakeSignal.delta > 0
          ? 0
          : canvasMistakes.length - 1
        : (cur + stepMistakeSignal.delta + canvasMistakes.length) %
          canvasMistakes.length;
    const mk = canvasMistakes[nextIdx];
    setSelectedMistakeId(mk.id);
    if (mk.position.length > 0) {
      scrollToSentence(mk.position[0]);
    }
    requestAnimationFrame(() => scrollToMistakeRow(mk.id));
  }, [stepMistakeSignal, canvasMistakes, selectedMistakeId, scrollToSentence, scrollToMistakeRow]);

  const activeId = hoveredMistakeId || selectedMistakeId;
  const activeObj = activeId
    ? canvasMistakes.find((m) => m.id === activeId) ?? null
    : null;
  const activePosSet = useMemo(() => {
    if (activeObj) return new Set(activeObj.position);
    if (selectedSentence !== null) return new Set([selectedSentence]);
    return new Set<number>();
  }, [activeObj, selectedSentence]);
  const hasSpotlight = activePosSet.size > 0;

  const isCycleError = item.error === "generation_cycle_detected";
  const cycleMeta = item.generation_metadata?.cycle_detection;
  const rate =
    item.tokens > 0
      ? ((item.mistakes.length / item.tokens) * 1000).toFixed(1)
      : "0.0";

  const showConsensus =
    item.isSummary && !item.error && !item.judge_error && item.mistakes.length > 0;
  const showLevelTabs = !item.error && !item.judge_error && countsByLevel.length >= 2;
  const showTypeSelect =
    !item.error &&
    !item.judge_error &&
    externalTypeSet.size === 0 &&
    baseMistakes.length >= 6 &&
    typeCounts.length >= 2;
  const showExternalClear =
    externalTypeSet.size > 0 && Boolean(onClearExternalErrorTypes);
  const showFilterBar = showLevelTabs || showTypeSelect || showExternalClear;

  const hasReasoning = item.reasoningRunIndex !== null && Boolean(onOpenReasoning);
  const showFooter = hasReasoning || Boolean(singleJudgeLabel);

  const handleSentenceClick = (sentenceNum: number) => {
    if (selectedSentence === sentenceNum) {
      setSelectedSentence(null);
      setSelectedMistakeId(null);
      return;
    }
    setSelectedSentence(sentenceNum);
    const list = mistakesBySentence.get(sentenceNum) || [];
    const nextId = list.length === 1 ? list[0].id : null;
    setSelectedMistakeId(nextId);
    if (window.innerWidth < 1024) {
      setMobileSubTab("errors");
    }
    if (nextId) {
      requestAnimationFrame(() => scrollToMistakeRow(nextId));
    }
  };

  const handleMistakeActivate = (mk: DisplayMistake) => {
    const nextId = selectedMistakeId === mk.id ? null : mk.id;
    setSelectedMistakeId(nextId);
    if (window.innerWidth < 1024) {
      setMobileSubTab("answer");
    }
    if (nextId && mk.position.length > 0) {
      requestAnimationFrame(() => scrollToSentence(mk.position[0]));
    }
  };

  return (
    <div className="flex-1 flex flex-col min-w-0 min-h-0 overflow-hidden bg-background">
      {/* Вкладки для экранов < 1024px */}
      <div className="lg:hidden shrink-0 h-12 px-4 flex items-center gap-4 border-b border-border text-xs">
        <button
          type="button"
          onClick={() => setMobileSubTab("answer")}
          className={cn(
            "h-full border-b-2 transition-colors duration-150",
            mobileSubTab === "answer"
              ? "border-foreground font-medium text-foreground"
              : "border-transparent text-muted-foreground"
          )}
        >
          Ответ
        </button>
        <button
          type="button"
          onClick={() => setMobileSubTab("errors")}
          className={cn(
            "h-full border-b-2 transition-colors duration-150",
            mobileSubTab === "errors"
              ? "border-foreground font-medium text-foreground"
              : "border-transparent text-muted-foreground"
          )}
        >
          Ошибки{" "}
          <span className="tabular-nums ml-1">
            {item.error || item.judge_error ? 0 : visibleMistakes.length}
          </span>
        </button>
      </div>

      <div className="flex-1 flex min-h-0 overflow-hidden">
        {/* Текст промпта и ответа */}
        <section
          ref={readerRef}
          className={cn(
            "flex-1 overflow-y-auto min-w-0",
            mobileSubTab === "errors" && "hidden lg:block"
          )}
        >
          <div className="max-w-[640px] mx-auto px-6 sm:px-8 pt-8 pb-16">
            <div className="pb-6 border-b border-border">
              <p className="text-base font-medium leading-relaxed text-foreground m-0 whitespace-pre-wrap">
                <span className="text-sm font-normal text-muted-foreground tabular-nums mr-2">
                  #{item.dialog_id + 1}
                </span>
                {item.prompt}
              </p>

              {item.history.length > 0 && (
                <>
                  <button
                    type="button"
                    onClick={() => setHistoryOpen((v) => !v)}
                    className="mt-3 text-xs text-muted-foreground hover:text-foreground transition-colors duration-150"
                  >
                    {historyOpen ? "Скрыть историю" : `История (${item.history.length})`}
                  </button>
                  {historyOpen && (
                    <div className="mt-4 space-y-3 border-l border-border pl-4 text-xs leading-relaxed">
                      {item.history.map((turn, idx) => (
                        <div key={idx} className="space-y-1">
                          <div className="font-medium text-muted-foreground">
                            {turn.role === "user"
                              ? "Пользователь"
                              : turn.role === "system"
                              ? "Система"
                              : "Ассистент"}
                          </div>
                          <div className="text-foreground whitespace-pre-wrap">
                            {turn.content}
                          </div>
                        </div>
                      ))}
                    </div>
                  )}
                </>
              )}
            </div>

            {item.error ? (
              <div className="pt-8 space-y-2">
                <div className="text-sm font-medium text-foreground">
                  {isCycleError ? "Цикл генерации" : "Ошибка генерации"}
                </div>
                <p className="text-sm text-muted-foreground m-0">
                  {isCycleError
                    ? "Ответ исключён до отправки судье."
                    : item.error}
                </p>
                {isCycleError &&
                  cycleMeta &&
                  (cycleMeta.compression_ratio !== undefined ||
                    cycleMeta.best_tail_tokens !== undefined) && (
                    <div className="flex items-center gap-4 pt-2 text-xs text-muted-foreground tabular-nums">
                      {cycleMeta.compression_ratio !== undefined && (
                        <span>Сжатие {Number(cycleMeta.compression_ratio).toFixed(3)}</span>
                      )}
                      {cycleMeta.best_tail_tokens !== undefined && (
                        <span>Хвост {cycleMeta.best_tail_tokens} токенов</span>
                      )}
                    </div>
                  )}
              </div>
            ) : (
              <>
                <div className="flex items-center justify-between gap-4 py-4 text-xs text-muted-foreground">
                  <div className="flex items-center gap-4 tabular-nums min-w-0">
                    <span>{item.tokens} токенов</span>
                    {!item.judge_error && <span>{rate} на 1k</span>}
                  </div>
                  <div className="flex items-center gap-4 shrink-0">
                    <button
                      type="button"
                      aria-pressed={showNums}
                      onClick={onToggleNums}
                      className={cn(
                        "transition-colors duration-150",
                        showNums
                          ? "font-medium text-foreground"
                          : "text-muted-foreground hover:text-foreground"
                      )}
                    >
                      Номера
                    </button>
                    <button
                      type="button"
                      aria-pressed={focusMode}
                      onClick={onToggleFocus}
                      className={cn(
                        "transition-colors duration-150",
                        focusMode
                          ? "font-medium text-foreground"
                          : "text-muted-foreground hover:text-foreground"
                      )}
                    >
                      Только ошибки
                    </button>
                  </div>
                </div>

                <article
                  ref={answerRef}
                  onClick={() => {
                    if (selectedSentence !== null || selectedMistakeId !== null) {
                      setSelectedSentence(null);
                      setSelectedMistakeId(null);
                    }
                  }}
                  className={cn(
                    "pt-2 text-[15px] leading-[1.8] text-foreground space-y-5 break-words",
                    !showNums && "hide-nums",
                    focusMode && "focus-mode"
                  )}
                >
                  {paragraphs.length === 0 ? (
                    <p className="text-sm text-muted-foreground m-0">Пустой ответ</p>
                  ) : (
                    paragraphs.map((para, pIdx) => (
                      <p key={pIdx} className="m-0">
                        {para.map((seg, sIdx) => {
                          if (seg.kind === "text") {
                            return <TextWithBreaks key={`t_${sIdx}`} text={seg.text} />;
                          }
                          const list = mistakesBySentence.get(seg.num) || [];
                          if (list.length === 0) {
                            return (
                              <span
                                key={`s_${seg.num}_${sIdx}`}
                                data-sent={seg.num}
                                className={cn("sent-clean", hasSpotlight && "sent-dim")}
                              >
                                <span className="sent-num">[{seg.num}]</span>
                                <TextWithBreaks text={seg.text} />
                              </span>
                            );
                          }
                          const maxLvl = Math.max(...list.map((m) => m.level)) as 1 | 2 | 3;
                          const isAct = activePosSet.has(seg.num);
                          return (
                            <span
                              key={`s_${seg.num}_${sIdx}`}
                              data-sent={seg.num}
                              className={cn(
                                "sent-err",
                                `sent-l${maxLvl}`,
                                isAct && "sent-active",
                                hasSpotlight && !isAct && "sent-dim"
                              )}
                              onClick={(e) => {
                                e.stopPropagation();
                                handleSentenceClick(seg.num);
                              }}
                            >
                              <span className="sent-num">[{seg.num}]</span>
                              <TextWithBreaks text={seg.text} />
                            </span>
                          );
                        })}
                      </p>
                    ))
                  )}
                </article>
              </>
            )}
          </div>
        </section>

        {/* Список ошибок */}
        <aside
          className={cn(
            "w-full lg:w-80 shrink-0 border-l border-border bg-background flex-col min-h-0",
            mobileSubTab === "errors" ? "flex" : "hidden lg:flex"
          )}
        >
          <div className="h-12 px-4 border-b border-border flex items-center justify-between gap-2 shrink-0">
            <div className="flex items-center gap-2 min-w-0">
              <h2 className="text-xs font-medium text-foreground m-0">Ошибки</h2>
              <span className="text-xs tabular-nums text-muted-foreground">
                {item.error || item.judge_error ? 0 : visibleMistakes.length}
              </span>
              {selectedSentence !== null && (
                <button
                  type="button"
                  onClick={() => {
                    setSelectedSentence(null);
                    setSelectedMistakeId(null);
                  }}
                  aria-label={`Снять фильтр по предложению ${selectedSentence}`}
                  className="px-2 py-0.5 rounded-md bg-secondary text-xs text-foreground hover:opacity-80 transition-opacity duration-150 tabular-nums shrink-0"
                >
                  [{selectedSentence}] ×
                </button>
              )}
            </div>
            {(variantDelta || showConsensus) && (
              <div className="flex items-center gap-3 shrink-0">
                {variantDelta && (
                  <span
                    title={variantDelta.text}
                    className={cn(
                      "text-xs tabular-nums truncate max-w-[120px]",
                      variantDelta.tone === "good"
                        ? "text-success"
                        : variantDelta.tone === "bad"
                        ? "text-destructive"
                        : "text-muted-foreground"
                    )}
                  >
                    {variantDelta.text}
                  </span>
                )}
                {showConsensus && (
                  <label className="inline-flex items-center gap-1.5 text-xs text-muted-foreground hover:text-foreground cursor-pointer select-none shrink-0">
                    <input
                      type="checkbox"
                      checked={onlyConsensus}
                      onChange={(e) => {
                        setSelectedMistakeId(null);
                        onToggleConsensus(e.target.checked);
                      }}
                      className="accent-primary"
                    />
                    <span className="tabular-nums">≥2/{item.totalValidRuns}</span>
                  </label>
                )}
              </div>
            )}
          </div>

          {showFilterBar && (
            <div className="px-4 py-2 border-b border-border flex items-center justify-between gap-2 text-xs shrink-0">
              <div className="flex items-center gap-3 min-w-0 overflow-x-auto scrollbar-hidden">
                {showLevelTabs && (
                  <>
                    <button
                      type="button"
                      onClick={() => {
                        setLevelFilter("all");
                        setSelectedMistakeId(null);
                      }}
                      className={cn(
                        "shrink-0 py-0.5 transition-colors duration-150",
                        activeLevelFilter === "all"
                          ? "font-medium text-foreground"
                          : "text-muted-foreground hover:text-foreground"
                      )}
                    >
                      Все
                    </button>
                    {countsByLevel.map(({ lvl, count }) => (
                      <button
                        key={lvl}
                        type="button"
                        onClick={() => {
                          setLevelFilter(lvl);
                          setSelectedMistakeId(null);
                        }}
                        className={cn(
                          "tabular-nums shrink-0 py-0.5 transition-colors duration-150",
                          activeLevelFilter === lvl
                            ? "font-medium text-foreground"
                            : "text-muted-foreground hover:text-foreground"
                        )}
                      >
                        L{lvl} {count}
                      </button>
                    ))}
                  </>
                )}
              </div>

              {showExternalClear ? (
                <button
                  type="button"
                  onClick={onClearExternalErrorTypes}
                  className="shrink-0 text-xs text-muted-foreground hover:text-foreground transition-colors duration-150"
                >
                  Сбросить тип
                </button>
              ) : (
                showTypeSelect && (
                  <ViewerSelect
                    ariaLabel="Тип ошибки"
                    value={activeTypeFilter}
                    align="right"
                    menuWidthClass="min-w-[190px] max-w-[240px]"
                    options={[
                      { value: "all", label: "Все типы" },
                      ...typeCounts.map(([type, count]) => ({
                        value: type,
                        label: formatMistakeType(type),
                        meta: String(count),
                      })),
                    ]}
                    onChange={(nextType) => {
                      setTypeFilter(nextType);
                      setSelectedMistakeId(null);
                    }}
                    triggerClassName="text-xs text-muted-foreground hover:text-foreground px-1.5 py-0.5 -mr-1.5 viewer-hover max-w-[155px]"
                  />
                )
              )}
            </div>
          )}

          <div
            ref={mistakesListRef}
            className="flex-1 overflow-y-auto divide-y divide-border min-h-0"
          >
            {item.error ? (
              <div className="px-4 py-8 text-xs text-muted-foreground">
                Не оценивался
              </div>
            ) : item.judge_error ? (
              <div className="px-4 py-8 space-y-2 text-xs">
                <div className="font-medium text-foreground">Ошибка оценки судьи</div>
                <p className="text-muted-foreground m-0 break-words">{item.judge_error}</p>
              </div>
            ) : visibleMistakes.length === 0 ? (
              <div className="px-4 py-8 text-xs text-muted-foreground">
                {item.mistakes.length === 0
                  ? "Ошибок не найдено"
                  : "Нет совпадений по фильтру"}
              </div>
            ) : (
              visibleMistakes.map((mk) => {
                const isAct = activeId === mk.id;
                const posText =
                  mk.position.length > 0 ? `[${mk.position.join(", ")}]` : "";
                return (
                  <div
                    key={mk.id}
                    role="button"
                    tabIndex={0}
                    data-mid={mk.id}
                    onMouseEnter={() => setHoveredMistakeId(mk.id)}
                    onMouseLeave={() => setHoveredMistakeId(null)}
                    onClick={() => handleMistakeActivate(mk)}
                    onKeyDown={(e) => {
                      if (e.key === "Enter" || e.key === " ") {
                        e.preventDefault();
                        handleMistakeActivate(mk);
                      }
                    }}
                    className={cn(
                      "px-4 py-4 space-y-1.5 cursor-pointer focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-inset focus-visible:ring-primary",
                      isAct ? "viewer-active" : "viewer-hover"
                    )}
                  >
                    <div className="flex items-baseline gap-2 text-xs">
                      <span
                        className={cn(
                          `viewer-lvl-${mk.level}`,
                          "font-medium tabular-nums shrink-0"
                        )}
                      >
                        L{mk.level}
                      </span>
                      <span className="font-medium text-foreground truncate">
                        {formatMistakeType(mk.type)}
                      </span>
                      <span className="ml-auto flex items-baseline gap-2 text-muted-foreground tabular-nums shrink-0">
                        {item.isSummary && mk.runs && mk.totalRuns && (
                          <span title={`Прогоны: ${mk.runs.join(", ")}`}>
                            {mk.runs.length}/{mk.totalRuns}
                          </span>
                        )}
                        {posText && <span>{posText}</span>}
                      </span>
                    </div>
                    {mk.quote && (
                      <div className="text-xs text-foreground leading-snug">
                        «{mk.quote}»
                      </div>
                    )}
                    <p className="text-xs text-muted-foreground leading-relaxed m-0">
                      {mk.explanation}
                    </p>
                  </div>
                );
              })
            )}
          </div>

          {showFooter && (
            <div className="h-10 px-4 border-t border-border flex items-center justify-between gap-2 text-xs shrink-0">
              {hasReasoning ? (
                <button
                  type="button"
                  onClick={() =>
                    onOpenReasoning!(item.reasoningRunIndex!, item.dialog_id)
                  }
                  className="text-xs text-muted-foreground hover:text-foreground transition-colors duration-150"
                >
                  Рассуждения судьи
                </button>
              ) : (
                <span />
              )}
              {singleJudgeLabel && (
                <span className="text-xs text-muted-foreground truncate">
                  {singleJudgeLabel}
                </span>
              )}
            </div>
          )}
        </aside>
      </div>
    </div>
  );
}
