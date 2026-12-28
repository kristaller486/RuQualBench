import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { Check, ChevronDown, Search } from "lucide-react";
import { cn } from "@/lib/utils";

export interface ViewerSelectOption {
  value: string;
  label: string;
  prefix?: string;
  meta?: string;
}

interface ViewerSelectProps {
  value: string;
  options: ViewerSelectOption[];
  onChange: (value: string) => void;
  ariaLabel: string;
  searchable?: boolean;
  searchPlaceholder?: string;
  align?: "left" | "right";
  menuWidthClass?: string;
  triggerClassName?: string;
  id?: string;
}

export function ViewerSelect({
  value,
  options,
  onChange,
  ariaLabel,
  searchable = false,
  searchPlaceholder = "Поиск...",
  align = "left",
  menuWidthClass = "min-w-[220px] max-w-[320px]",
  triggerClassName,
  id,
}: ViewerSelectProps) {
  const [open, setOpen] = useState(false);
  const [query, setQuery] = useState("");
  const [highlightIdx, setHighlightIdx] = useState(0);
  const [pos, setPos] = useState<{ top: number; left: number; width: number } | null>(null);

  const triggerRef = useRef<HTMLButtonElement>(null);
  const menuRef = useRef<HTMLDivElement>(null);
  const searchRef = useRef<HTMLInputElement>(null);
  const listRef = useRef<HTMLDivElement>(null);

  const selected = useMemo(
    () => options.find((o) => o.value === value) ?? options[0] ?? null,
    [options, value]
  );

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return options;
    return options.filter(
      (o) =>
        o.label.toLowerCase().includes(q) ||
        (o.prefix && o.prefix.toLowerCase().includes(q)) ||
        (o.meta && o.meta.toLowerCase().includes(q))
    );
  }, [options, query]);

  const updatePosition = useCallback(() => {
    const btn = triggerRef.current;
    const menu = menuRef.current;
    if (!btn || !menu) return;

    const rect = btn.getBoundingClientRect();
    const menuRect = menu.getBoundingClientRect();
    const margin = 8;
    const gap = 6;

    const maxMenuWidth = Math.max(160, window.innerWidth - margin * 2);
    const width = Math.min(Math.max(menuRect.width, rect.width), maxMenuWidth);
    let left = align === "right" ? rect.right - width : rect.left;
    left = Math.max(margin, Math.min(left, window.innerWidth - width - margin));

    const spaceBelow = window.innerHeight - rect.bottom - margin;
    const spaceAbove = rect.top - margin;
    const openUp = spaceBelow < Math.min(menuRect.height, 260) && spaceAbove > spaceBelow;
    const top = openUp
      ? Math.max(margin, rect.top - menuRect.height - gap)
      : rect.bottom + gap;

    setPos({ top, left, width: rect.width });
  }, [align]);

  useLayoutEffect(() => {
    if (!open) return;
    updatePosition();
  }, [open, filtered.length, updatePosition]);

  useEffect(() => {
    if (!open) {
      setQuery("");
      setPos(null);
      return;
    }

    const activeIdx = Math.max(
      0,
      options.findIndex((o) => o.value === value)
    );
    setHighlightIdx(activeIdx);

    const frame = requestAnimationFrame(() => {
      updatePosition();
      if (searchable) {
        searchRef.current?.focus();
      }
      const activeEl = listRef.current?.querySelector<HTMLElement>('[data-selected="true"]');
      activeEl?.scrollIntoView({ block: "nearest" });
    });

    const onPointerDown = (e: MouseEvent) => {
      const target = e.target as Node | null;
      if (
        target &&
        (triggerRef.current?.contains(target) || menuRef.current?.contains(target))
      ) {
        return;
      }
      setOpen(false);
    };

    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        e.stopPropagation();
        setOpen(false);
        triggerRef.current?.focus();
      }
    };

    const onViewportChange = () => updatePosition();

    document.addEventListener("mousedown", onPointerDown);
    window.addEventListener("keydown", onKeyDown, true);
    window.addEventListener("resize", onViewportChange);
    window.addEventListener("scroll", onViewportChange, true);

    return () => {
      cancelAnimationFrame(frame);
      document.removeEventListener("mousedown", onPointerDown);
      window.removeEventListener("keydown", onKeyDown, true);
      window.removeEventListener("resize", onViewportChange);
      window.removeEventListener("scroll", onViewportChange, true);
    };
  }, [open, options, value, searchable, updatePosition]);

  useEffect(() => {
    if (!open) return;
    setHighlightIdx(0);
  }, [query, open]);

  const handleSelect = (nextValue: string) => {
    setOpen(false);
    if (nextValue !== value) {
      onChange(nextValue);
    }
    triggerRef.current?.focus();
  };

  const handleMenuKeyDown = (e: React.KeyboardEvent) => {
    if (filtered.length === 0) return;
    if (e.key === "ArrowDown") {
      e.preventDefault();
      setHighlightIdx((i) => {
        const next = Math.min(filtered.length - 1, i + 1);
        listRef.current
          ?.querySelectorAll<HTMLElement>("[data-opt-idx]")
          [next]?.scrollIntoView({ block: "nearest" });
        return next;
      });
    } else if (e.key === "ArrowUp") {
      e.preventDefault();
      setHighlightIdx((i) => {
        const next = Math.max(0, i - 1);
        listRef.current
          ?.querySelectorAll<HTMLElement>("[data-opt-idx]")
          [next]?.scrollIntoView({ block: "nearest" });
        return next;
      });
    } else if (e.key === "Enter") {
      e.preventDefault();
      const item = filtered[highlightIdx];
      if (item) handleSelect(item.value);
    }
  };

  return (
    <>
      <button
        ref={triggerRef}
        id={id}
        type="button"
        aria-label={ariaLabel}
        aria-haspopup="listbox"
        aria-expanded={open}
        onClick={() => setOpen((v) => !v)}
        className={cn(
          "inline-flex items-center gap-1.5 rounded-md transition-colors duration-150 cursor-pointer select-none min-w-0",
          open && "bg-secondary/80 text-foreground",
          triggerClassName
        )}
      >
        <span className="truncate">{selected?.label ?? ""}</span>
        <ChevronDown
          className={cn(
            "w-3.5 h-3.5 shrink-0 text-muted-foreground transition-transform duration-150",
            open && "rotate-180 text-foreground"
          )}
        />
      </button>

      {open &&
        createPortal(
          <div
            ref={menuRef}
            role="listbox"
            aria-label={ariaLabel}
            onKeyDown={handleMenuKeyDown}
            style={
              pos
                ? { top: pos.top, left: pos.left }
                : { top: -9999, left: -9999, visibility: "hidden" }
            }
            className={cn(
              "fixed z-[9999] rounded-lg border border-border bg-card text-card-foreground viewer-dialog-shadow overflow-hidden flex flex-col max-w-[calc(100vw-16px)]",
              menuWidthClass
            )}
          >
            {searchable && (
              <div className="p-2 border-b border-border shrink-0">
                <div className="relative">
                  <Search className="w-3.5 h-3.5 text-muted-foreground absolute left-2.5 top-1/2 -translate-y-1/2 pointer-events-none" />
                  <input
                    ref={searchRef}
                    type="text"
                    value={query}
                    onChange={(e) => setQuery(e.target.value)}
                    placeholder={searchPlaceholder}
                    className="w-full pl-7 pr-2.5 py-1.5 text-xs rounded-md bg-secondary/70 text-foreground placeholder:text-muted-foreground border border-transparent focus:border-border focus:bg-background focus:outline-none transition-colors"
                  />
                </div>
              </div>
            )}

            <div
              ref={listRef}
              className="overflow-y-auto p-1 max-h-[min(360px,calc(100vh-110px))]"
            >
              {filtered.length === 0 ? (
                <div className="px-3 py-4 text-center text-xs text-muted-foreground">
                  Ничего не найдено
                </div>
              ) : (
                filtered.map((opt, idx) => {
                  const isSelected = opt.value === value;
                  const isHighlighted = idx === highlightIdx;
                  return (
                    <button
                      key={opt.value}
                      type="button"
                      role="option"
                      data-opt-idx={idx}
                      data-selected={isSelected ? "true" : undefined}
                      aria-selected={isSelected}
                      onMouseEnter={() => setHighlightIdx(idx)}
                      onClick={() => handleSelect(opt.value)}
                      className={cn(
                        "w-full flex items-center gap-2 px-2.5 py-1.5 rounded-md text-left text-xs transition-colors duration-100 cursor-pointer",
                        isSelected
                          ? "bg-secondary text-foreground font-medium"
                          : isHighlighted
                          ? "viewer-hover bg-secondary/60 text-foreground"
                          : "text-foreground/90 viewer-hover"
                      )}
                    >
                      <span className="w-3.5 shrink-0 flex items-center justify-center">
                        {isSelected && <Check className="w-3.5 h-3.5 text-primary" />}
                      </span>
                      {opt.prefix && (
                        <span className="text-[11px] tabular-nums text-muted-foreground shrink-0 w-5 text-right">
                          {opt.prefix}
                        </span>
                      )}
                      <span className="truncate flex-1">{opt.label}</span>
                      {opt.meta && (
                        <span className="text-[11px] tabular-nums text-muted-foreground shrink-0 pl-2">
                          {opt.meta}
                        </span>
                      )}
                    </button>
                  );
                })
              )}
            </div>
          </div>,
          document.body
        )}
    </>
  );
}
