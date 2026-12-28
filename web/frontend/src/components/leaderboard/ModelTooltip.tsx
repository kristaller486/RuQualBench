import { useState, useRef, useEffect, useCallback } from "react";
import { createPortal } from "react-dom";
import type { LeaderboardEntry } from "@/types";

interface Props {
  entry: LeaderboardEntry;
  children: React.ReactNode;
}

const TAG_LABELS: Record<string, string> = {
  params: "Параметры",
  license: "Лицензия",
  api: "API",
  engine: "Движок",
  hf_url: "HuggingFace",
  notes: "Заметки",
};

const TAG_ORDER = ["params", "license", "api", "engine", "hf_url", "notes"];

function formatUrlLabel(url: string): string {
  return url.replace(/^https?:\/\/(www\.)?huggingface\.co\//, "");
}

export function ModelTooltip({ entry, children }: Props) {
  const [show, setShow] = useState(false);
  const triggerRef = useRef<HTMLDivElement>(null);
  const tooltipRef = useRef<HTMLDivElement>(null);
  const closeTimerRef = useRef<number | null>(null);
  const [pos, setPos] = useState<{ top: number; left: number } | null>(null);

  const clearCloseTimer = useCallback(() => {
    if (closeTimerRef.current !== null) {
      window.clearTimeout(closeTimerRef.current);
      closeTimerRef.current = null;
    }
  }, []);

  const openTooltip = useCallback(() => {
    clearCloseTimer();
    setShow(true);
  }, [clearCloseTimer]);

  const scheduleClose = useCallback(() => {
    clearCloseTimer();
    closeTimerRef.current = window.setTimeout(() => {
      setShow(false);
    }, 120);
  }, [clearCloseTimer]);

  useEffect(() => () => clearCloseTimer(), [clearCloseTimer]);

  const updatePosition = useCallback(() => {
    if (!triggerRef.current || !tooltipRef.current) return;
    const rect = triggerRef.current.getBoundingClientRect();
    const tip = tooltipRef.current.getBoundingClientRect();
    const spaceBelow = window.innerHeight - rect.bottom;
    const goUp = spaceBelow < tip.height + 8;

    setPos({
      top: goUp ? rect.top - tip.height - 4 : rect.bottom + 4,
      left: Math.max(8, Math.min(rect.left, window.innerWidth - tip.width - 8)),
    });
  }, []);

  useEffect(() => {
    if (!show) return;
    requestAnimationFrame(updatePosition);
  }, [show, updatePosition]);

  const tags = entry.tags || {};
  const orderedTags = Object.entries(tags)
    .filter(([, v]) => Boolean(v))
    .sort(([a], [b]) => {
      const ia = TAG_ORDER.indexOf(a);
      const ib = TAG_ORDER.indexOf(b);
      return (ia === -1 ? 99 : ia) - (ib === -1 ? 99 : ib);
    });

  const hasInfo =
    orderedTags.length > 0 ||
    Boolean(entry.original_model) ||
    Boolean(entry.judge_model);

  return (
    <div
      className="relative inline-block"
      ref={triggerRef}
      onMouseEnter={openTooltip}
      onMouseLeave={scheduleClose}
    >
      {children}
      {show &&
        hasInfo &&
        createPortal(
          <div
            ref={(el) => {
              (tooltipRef as React.MutableRefObject<HTMLDivElement | null>).current = el;
              if (el) requestAnimationFrame(updatePosition);
            }}
            onMouseEnter={openTooltip}
            onMouseLeave={scheduleClose}
            className="fixed z-[9999] bg-card border border-border rounded-lg px-3 py-2 text-xs shadow-xl min-w-[240px] max-w-[380px]"
            style={pos ? { top: pos.top, left: pos.left } : { visibility: "hidden", top: 0, left: 0 }}
          >
            <div className="space-y-1">
              <div className="text-muted-foreground">
                Модель: <span className="text-foreground font-mono">{entry.original_model}</span>
              </div>
              <div className="text-muted-foreground">
                Судья: <span className="text-foreground font-mono">{entry.judge_model}</span>
              </div>
              <div className="text-muted-foreground">
                Датасет: <span className="text-foreground">{entry.dataset}</span> · Прогонов: {entry.num_runs}
              </div>
              {orderedTags.map(([k, v]) => (
                <div key={k} className="text-muted-foreground">
                  {TAG_LABELS[k] || k}:{" "}
                  {v.startsWith("http") ? (
                    <a
                      href={v}
                      target="_blank"
                      rel="noopener noreferrer"
                      className="text-primary hover:underline font-mono"
                    >
                      {formatUrlLabel(v)}
                    </a>
                  ) : (
                    <span className="text-foreground">{v}</span>
                  )}
                </div>
              ))}
            </div>
          </div>,
          document.body
        )}
    </div>
  );
}
