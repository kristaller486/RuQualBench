import { Fragment, useMemo, useState } from "react";
import type { ErrorTypes, ErrorTypesByLevel } from "@/types";
import { ERROR_TYPE_COLORS, ERROR_TYPE_LABELS, LEVEL_COLORS } from "@/lib/utils";

interface Props {
  errorTypes: ErrorTypes;
  errorTypesByLevel?: ErrorTypesByLevel;
  width?: number;
  height?: number;
}

type LevelNum = 3 | 2 | 1;

const LEVEL_ORDER: LevelNum[] = [3, 2, 1];

const TYPE_ORDER: string[] = [
  "incorrect_agreement",
  "other_language_insert",
  "syntax",
  "grammatical_gender_change",
  "calque",
  "made_up_words",
  "lexical",
  "spelling",
  "punctuation",
  "wrong_capitalization",
  "tautology",
  "other",
];

const DEFAULT_LEVEL_BY_TYPE: Record<string, LevelNum> = {
  incorrect_agreement: 3,
  other_language_insert: 3,
  syntax: 3,
  grammatical_gender_change: 3,
  calque: 2,
  made_up_words: 2,
  lexical: 2,
  other: 2,
  spelling: 1,
  punctuation: 1,
  wrong_capitalization: 1,
  tautology: 1,
};

interface Segment {
  type: string;
  count: number;
}

interface LevelGroup {
  level: LevelNum;
  total: number;
  segments: Segment[];
}

interface HoveredInfo {
  level: LevelNum;
  type: string;
  count: number;
  groupTotal: number;
}

function typeSortIndex(type: string): number {
  const idx = TYPE_ORDER.indexOf(type);
  return idx === -1 ? TYPE_ORDER.length - 0.5 : idx;
}

export function ErrorDistributionBar({
  errorTypes,
  errorTypesByLevel,
  width,
  height = 22,
}: Props) {
  const [hovered, setHovered] = useState<HoveredInfo | null>(null);

  const { groups, total } = useMemo(() => {
    const byLevel: Record<LevelNum, Map<string, number>> = {
      3: new Map(),
      2: new Map(),
      1: new Map(),
    };

    let sum = 0;

    if (errorTypesByLevel && Object.keys(errorTypesByLevel).length > 0) {
      for (const [type, counts] of Object.entries(errorTypesByLevel)) {
        if (!counts) continue;
        for (const lvl of LEVEL_ORDER) {
          const val = counts[String(lvl) as "1" | "2" | "3"] ?? 0;
          if (val > 0) {
            byLevel[lvl].set(type, (byLevel[lvl].get(type) ?? 0) + val);
            sum += val;
          }
        }
      }
    }

    if (sum === 0) {
      for (const [type, val] of Object.entries(errorTypes)) {
        if (val > 0) {
          const lvl = DEFAULT_LEVEL_BY_TYPE[type] ?? 2;
          byLevel[lvl].set(type, (byLevel[lvl].get(type) ?? 0) + val);
          sum += val;
        }
      }
    }

    const builtGroups: LevelGroup[] = [];
    for (const lvl of LEVEL_ORDER) {
      const entries = Array.from(byLevel[lvl].entries())
        .filter(([, count]) => count > 0)
        .sort(([a], [b]) => typeSortIndex(a) - typeSortIndex(b))
        .map(([type, count]) => ({ type, count }));
      const groupTotal = entries.reduce((acc, s) => acc + s.count, 0);
      if (groupTotal > 0) {
        builtGroups.push({ level: lvl, total: groupTotal, segments: entries });
      }
    }

    return { groups: builtGroups, total: sum };
  }, [errorTypes, errorTypesByLevel]);

  const containerStyle = width ? { width } : undefined;
  const containerWidthClass = width ? "" : "w-full min-w-[240px]";

  if (total === 0) {
    return (
      <div
        style={{ ...containerStyle, height }}
        className={`${containerWidthClass} rounded bg-muted flex items-center justify-center text-xs text-muted-foreground`}
      >
        0
      </div>
    );
  }

  const hoveredKey = hovered ? `${hovered.level}:${hovered.type}` : null;

  return (
    <div className={`relative ${containerWidthClass}`} style={containerStyle}>
      <div className="flex items-center gap-[4px] w-full" style={{ height }}>
        {groups.map((group, gi) => (
          <Fragment key={group.level}>
            {gi > 0 && (
              <div
                aria-hidden="true"
                className="w-px shrink-0 rounded-full bg-border dark:bg-white/12"
                style={{ height: height + 2 }}
              />
            )}
            <div
              className="flex h-full rounded-[4px] overflow-hidden"
              style={{
                flex: `${group.total} 1 0%`,
                minWidth: 3,
              }}
            >
              {group.segments.map((seg) => {
                const segKey = `${group.level}:${seg.type}`;
                return (
                  <div
                    key={segKey}
                    style={{
                      flex: `${seg.count} 1 0%`,
                      backgroundColor: ERROR_TYPE_COLORS[seg.type] || "#6b7280",
                      opacity: hoveredKey && hoveredKey !== segKey ? 0.35 : 1,
                      transition: "opacity 0.15s",
                    }}
                    className="h-full cursor-default"
                    onMouseEnter={() =>
                      setHovered({
                        level: group.level,
                        type: seg.type,
                        count: seg.count,
                        groupTotal: group.total,
                      })
                    }
                    onMouseLeave={() => setHovered(null)}
                  />
                );
              })}
            </div>
          </Fragment>
        ))}
      </div>
      {hovered && (
        <div className="pointer-events-none absolute z-50 bottom-full mb-1.5 left-1/2 -translate-x-1/2 bg-card border border-border rounded-md px-2.5 py-1 text-xs whitespace-nowrap shadow-lg flex items-center gap-1.5">
          <span
            className="w-2 h-2 rounded-full shrink-0"
            style={{ backgroundColor: ERROR_TYPE_COLORS[hovered.type] || "#6b7280" }}
          />
          <span
            className="font-mono font-semibold text-[11px]"
            style={{ color: LEVEL_COLORS[hovered.level] }}
          >
            L{hovered.level}
          </span>
          <span className="font-medium text-foreground">
            {ERROR_TYPE_LABELS[hovered.type] || hovered.type}:
          </span>
          <span className="font-mono tabular-nums text-foreground">
            {hovered.count}
          </span>
          <span className="text-muted-foreground tabular-nums">
            ({((hovered.count / total) * 100).toFixed(0)}%)
          </span>
        </div>
      )}
    </div>
  );
}
