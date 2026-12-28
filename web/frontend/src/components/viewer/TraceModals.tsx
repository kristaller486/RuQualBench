import { useEffect, useState } from "react";
import { api } from "@/lib/api";
import type { ReasoningPass } from "@/types";
import { cn } from "@/lib/utils";

interface ReasoningModalProps {
  open: boolean;
  modelId: string;
  runIndex: number | null;
  dialogId: number;
  onClose: () => void;
}

export function ReasoningModal({
  open,
  modelId,
  runIndex,
  dialogId,
  onClose,
}: ReasoningModalProps) {
  const [passes, setPasses] = useState<ReasoningPass[]>([]);
  const [activeKey, setActiveKey] = useState<string>("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!open || runIndex === null) return;
    let cancelled = false;
    setLoading(true);
    setError(null);
    setPasses([]);
    setActiveKey("");

    api
      .getDialogReasoning(modelId, runIndex, dialogId)
      .then((res) => {
        if (cancelled) return;
        setPasses(res.passes);
        setActiveKey(res.passes[0]?.key || "");
      })
      .catch(() => {
        if (cancelled) return;
        setError("Файлы рассуждений для этого диалога не найдены.");
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });

    return () => {
      cancelled = true;
    };
  }, [open, modelId, runIndex, dialogId]);

  if (!open) return null;

  const activePass = passes.find((p) => p.key === activeKey) ?? passes[0] ?? null;
  const elapsedLabel =
    activePass?.meta?.elapsed_sec !== undefined && activePass.meta.elapsed_sec !== null
      ? `${activePass.meta.elapsed_sec} с`
      : "";

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-labelledby="reasoningModalTitle"
      className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/40"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="w-full max-w-2xl max-h-[80vh] rounded-md border border-border bg-card viewer-dialog-shadow flex flex-col overflow-hidden">
        <div className="h-12 px-4 border-b border-border flex items-center justify-between gap-2 shrink-0">
          <span id="reasoningModalTitle" className="text-sm font-medium text-foreground">
            Рассуждения судьи
          </span>
          <button
            type="button"
            onClick={onClose}
            aria-label="Закрыть"
            className="px-2 py-1 -mr-2 rounded-md text-sm text-muted-foreground hover:text-foreground viewer-hover"
          >
            ×
          </button>
        </div>

        {loading ? (
          <div className="px-4 py-8 text-xs text-muted-foreground">Загрузка...</div>
        ) : error ? (
          <div className="px-4 py-8 text-xs text-muted-foreground">{error}</div>
        ) : (
          <>
            <div className="px-4 py-2 border-b border-border flex items-center justify-between gap-4 text-xs shrink-0">
              <div className="flex items-center gap-1 overflow-x-auto scrollbar-hidden">
                {passes.map((p) => {
                  const active = p.key === activePass?.key;
                  return (
                    <button
                      key={p.key}
                      type="button"
                      onClick={() => setActiveKey(p.key)}
                      className={cn(
                        "px-2 py-1 rounded-md shrink-0 transition-colors duration-150",
                        active
                          ? "bg-secondary text-foreground font-medium"
                          : "text-muted-foreground hover:text-foreground viewer-hover"
                      )}
                    >
                      {p.label}
                    </button>
                  );
                })}
              </div>
              {elapsedLabel && (
                <span className="text-xs text-muted-foreground tabular-nums shrink-0">
                  {elapsedLabel}
                </span>
              )}
            </div>
            <pre className="flex-1 overflow-y-auto p-4 text-xs leading-relaxed font-mono whitespace-pre-wrap text-foreground bg-background m-0">
              {activePass?.content || ""}
            </pre>
          </>
        )}
      </div>
    </div>
  );
}

interface ShortcutsModalProps {
  open: boolean;
  onClose: () => void;
}

export function ShortcutsModal({ open, onClose }: ShortcutsModalProps) {
  if (!open) return null;

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-labelledby="shortcutsModalTitle"
      className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/40"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="w-full max-w-sm rounded-md border border-border bg-card viewer-dialog-shadow p-4 space-y-4">
        <div className="flex items-center justify-between">
          <span id="shortcutsModalTitle" className="text-sm font-medium text-foreground">
            Горячие клавиши
          </span>
          <button
            type="button"
            onClick={onClose}
            aria-label="Закрыть"
            className="px-2 py-1 -mr-2 rounded-md text-sm text-muted-foreground hover:text-foreground viewer-hover"
          >
            ×
          </button>
        </div>
        <div className="space-y-2 text-xs">
          <div className="flex items-center justify-between">
            <span className="text-muted-foreground">Промпты</span>
            <span className="flex gap-1">
              <kbd className="viewer-kbd">J</kbd>
              <kbd className="viewer-kbd">K</kbd>
            </span>
          </div>
          <div className="flex items-center justify-between">
            <span className="text-muted-foreground">Ошибки</span>
            <span className="flex gap-1">
              <kbd className="viewer-kbd">[</kbd>
              <kbd className="viewer-kbd">]</kbd>
            </span>
          </div>
          <div className="flex items-center justify-between">
            <span className="text-muted-foreground">Номера предложений</span>
            <kbd className="viewer-kbd">N</kbd>
          </div>
          <div className="flex items-center justify-between">
            <span className="text-muted-foreground">Только ошибки</span>
            <kbd className="viewer-kbd">F</kbd>
          </div>
          <div className="flex items-center justify-between">
            <span className="text-muted-foreground">Поиск</span>
            <kbd className="viewer-kbd">/</kbd>
          </div>
          <div className="flex items-center justify-between">
            <span className="text-muted-foreground">Сбросить выбор</span>
            <kbd className="viewer-kbd">Esc</kbd>
          </div>
        </div>
      </div>
    </div>
  );
}
