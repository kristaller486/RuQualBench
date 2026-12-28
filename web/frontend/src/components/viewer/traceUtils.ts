import type {
  CombinedRunEntry,
  DialogResult,
  GenerationMetadata,
  Mistake,
  RunSummary,
} from "@/types";
import { ERROR_TYPE_LABELS } from "@/lib/utils";

export const MISTAKE_TYPE_SINGULAR: Record<string, string> = {
  ...ERROR_TYPE_LABELS,
  other_language_insert: "Иноязычная вставка",
  calque: "Калька",
  made_up_words: "Выдуманное слово",
};

export function formatMistakeType(type: string): string {
  return MISTAKE_TYPE_SINGULAR[type] || ERROR_TYPE_LABELS[type] || type;
}

export function normalizeLevel(level: number): 1 | 2 | 3 {
  if (level >= 3) return 3;
  if (level === 2) return 2;
  return 1;
}

export interface DisplayMistake {
  id: string;
  position: number[];
  level: 1 | 2 | 3;
  type: string;
  explanation: string;
  quote?: string;
  runs?: number[];
  totalRuns?: number;
}

export interface ViewerDialogItem {
  dialog_id: number;
  dialog: { role: string; content: string }[];
  history: { role: string; content: string }[];
  prompt: string;
  answer: string;
  splitted_answer: string;
  tokens: number;
  error: string | null;
  judge_error: string | null;
  generation_metadata?: GenerationMetadata | null;
  mistakes: DisplayMistake[];
  isSummary: boolean;
  totalValidRuns: number;
  reasoningRunIndex: number | null;
}

export interface JudgeGroup {
  key: string;
  label: string;
  runs: RunSummary[];
  supportsSummary: boolean;
}

export function getJudgeKey(run: {
  judge_profile?: string | null;
  judge_model?: string | null;
}): string {
  const profile = run.judge_profile?.trim();
  if (profile) return profile;
  const model = run.judge_model?.trim();
  return model || "default";
}

export function getJudgeLabel(run: {
  judge_profile?: string | null;
  judge_model?: string | null;
}): string {
  const profile = run.judge_profile?.trim();
  if (profile) return profile;
  let model = (run.judge_model || "").trim();
  if (!model) return "default";
  for (const prefix of ["litellm_proxy/", "openrouter/", "openai/", "anthropic/", "google/"]) {
    if (model.startsWith(prefix) && model.length > prefix.length) {
      model = model.slice(prefix.length);
      break;
    }
  }
  return model;
}

export function groupRunsByJudge(runs: RunSummary[]): JudgeGroup[] {
  const map = new Map<string, JudgeGroup>();
  for (const run of runs) {
    const key = getJudgeKey(run);
    let group = map.get(key);
    if (!group) {
      group = {
        key,
        label: getJudgeLabel(run),
        runs: [],
        supportsSummary: false,
      };
      map.set(key, group);
    }
    group.runs.push(run);
  }

  for (const group of map.values()) {
    const firstGen = group.runs[0]?.generation_id;
    group.supportsSummary =
      group.runs.length > 1 &&
      Boolean(firstGen) &&
      group.runs.every((r) => r.generation_id === firstGen);
  }

  return Array.from(map.values());
}

export function splitDialogTurns(dialog: { role: string; content: string }[]): {
  history: { role: string; content: string }[];
  prompt: string;
} {
  if (!dialog || dialog.length === 0) {
    return { history: [], prompt: "" };
  }
  let lastUserIdx = -1;
  for (let i = dialog.length - 1; i >= 0; i--) {
    if (dialog[i].role === "user") {
      lastUserIdx = i;
      break;
    }
  }
  const promptIdx = lastUserIdx >= 0 ? lastUserIdx : dialog.length - 1;
  return {
    history: dialog.slice(0, promptIdx),
    prompt: dialog[promptIdx]?.content || "",
  };
}

function firstPos(pos: number[]): number {
  return pos.length > 0 ? Math.min(...pos) : Number.MAX_SAFE_INTEGER;
}

function sortDisplayMistakes(list: DisplayMistake[]): DisplayMistake[] {
  return [...list].sort((a, b) => {
    const diff = firstPos(a.position) - firstPos(b.position);
    if (diff !== 0) return diff;
    return b.level - a.level;
  });
}

export function normalizePosition(pos: unknown): number[] {
  if (Array.isArray(pos)) {
    return pos
      .map((v) => Number(v))
      .filter((v) => Number.isFinite(v) && v > 0);
  }
  if (typeof pos === "number" && Number.isFinite(pos) && pos > 0) {
    return [pos];
  }
  if (typeof pos === "string" && /^\d+$/.test(pos.trim())) {
    const n = Number(pos.trim());
    return n > 0 ? [n] : [];
  }
  return [];
}

export function normalizeSingleMistakes(mistakes: Mistake[]): DisplayMistake[] {
  const mapped: DisplayMistake[] = (mistakes || []).map((m, idx) => {
    const pos = normalizePosition(m.position);
    return {
      id: `m_${idx}_${m.type}_${pos.join("_")}`,
      position: pos,
      level: normalizeLevel(m.level),
      type: m.type || "other",
      explanation: m.explanation || "",
      quote: m.quote,
    };
  });
  return sortDisplayMistakes(mapped);
}

export function mergeSummaryMistakes(
  runEntries: { displayRunNum: number; mistakes: Mistake[] }[],
  totalValidRuns: number
): DisplayMistake[] {
  const merged = new Map<string, DisplayMistake>();

  for (const { displayRunNum, mistakes } of runEntries) {
    const seenInRun = new Map<string, number>();
    const ordered = [...(mistakes || [])].sort((a, b) => {
      const diff = firstPos(normalizePosition(a.position)) - firstPos(normalizePosition(b.position));
      if (diff !== 0) return diff;
      return normalizeLevel(b.level) - normalizeLevel(a.level);
    });

    for (const m of ordered) {
      const pos = normalizePosition(m.position);
      const sortedPos = [...pos].sort((a, b) => a - b).join(",");
      const type = m.type || "other";
      const baseKey = `${sortedPos}|${type}`;
      const occ = seenInRun.get(baseKey) ?? 0;
      seenInRun.set(baseKey, occ + 1);
      const key = `${baseKey}|${occ}`;

      const existing = merged.get(key);
      const lvl = normalizeLevel(m.level);
      if (existing) {
        if (!existing.runs!.includes(displayRunNum)) {
          existing.runs!.push(displayRunNum);
        }
        if (lvl > existing.level) {
          existing.level = lvl;
        }
        if (!existing.explanation && m.explanation) {
          existing.explanation = m.explanation;
        }
        if (!existing.quote && m.quote) {
          existing.quote = m.quote;
        }
      } else {
        merged.set(key, {
          id: `s_${key}`,
          position: pos,
          level: lvl,
          type,
          explanation: m.explanation || "",
          quote: m.quote,
          runs: [displayRunNum],
          totalRuns: totalValidRuns,
        });
      }
    }
  }

  return sortDisplayMistakes(Array.from(merged.values()));
}

export function buildSingleDialogItem(
  r: DialogResult,
  runIndex: number,
  hasReasoning: boolean
): ViewerDialogItem {
  const { history, prompt } = splitDialogTurns(r.dialog || []);
  return {
    dialog_id: r.dialog_id,
    dialog: r.dialog || [],
    history,
    prompt,
    answer: r.answer || "",
    splitted_answer: r.splitted_answer || "",
    tokens: r.tokens || 0,
    error: r.error ?? null,
    judge_error: r.judge_error ?? null,
    generation_metadata: r.generation_metadata ?? null,
    mistakes: normalizeSingleMistakes(r.mistakes || []),
    isSummary: false,
    totalValidRuns: 1,
    reasoningRunIndex: hasReasoning && !r.error ? runIndex : null,
  };
}

export function buildSummaryDialogItem(
  dialogId: number,
  dialog: { role: string; content: string }[],
  judgeRuns: RunSummary[],
  combinedRuns: CombinedRunEntry[]
): ViewerDialogItem {
  const { history, prompt } = splitDialogTurns(dialog || []);
  const byRunIndex = new Map<number, CombinedRunEntry>();
  for (const entry of combinedRuns) {
    byRunIndex.set(entry.run_index, entry);
  }

  const orderedEntries: { displayRunNum: number; summary: RunSummary; entry: CombinedRunEntry }[] = [];
  judgeRuns.forEach((summary, localIdx) => {
    const entry = byRunIndex.get(summary.run_index);
    if (entry) {
      orderedEntries.push({ displayRunNum: localIdx + 1, summary, entry });
    }
  });

  const primary =
    orderedEntries.find((x) => !x.entry.error && !x.entry.judge_error)?.entry ??
    orderedEntries.find((x) => !x.entry.error)?.entry ??
    orderedEntries[0]?.entry;

  const validEntries = orderedEntries.filter(
    (x) => !x.entry.error && !x.entry.judge_error
  );
  const allJudgeFailed =
    orderedEntries.length > 0 &&
    orderedEntries.every((x) => !x.entry.error && Boolean(x.entry.judge_error));

  const reasoningCandidate = orderedEntries.find(
    (x) => (x.entry.has_reasoning || x.summary.has_reasoning) && !x.entry.error
  );

  return {
    dialog_id: dialogId,
    dialog: dialog || [],
    history,
    prompt,
    answer: primary?.answer || "",
    splitted_answer: primary?.splitted_answer || "",
    tokens: primary?.tokens || 0,
    error: primary?.error ?? null,
    judge_error: allJudgeFailed ? primary?.judge_error ?? "Ошибка оценки" : null,
    generation_metadata: primary?.generation_metadata ?? null,
    mistakes: mergeSummaryMistakes(
      validEntries.map((x) => ({
        displayRunNum: x.displayRunNum,
        mistakes: x.entry.mistakes || [],
      })),
      validEntries.length
    ),
    isSummary: validEntries.length > 1,
    totalValidRuns: validEntries.length,
    reasoningRunIndex: reasoningCandidate ? reasoningCandidate.summary.run_index : null,
  };
}

export type AnswerSegment =
  | { kind: "text"; text: string }
  | { kind: "sentence"; num: number; text: string };

/**
 * Разбирает splitted_answer на абзацы с пронумерованными предложениями.
 * Ищет маркеры [1] , [2] , ... строго последовательно, чтобы не ломаться
 * на произвольных квадратных скобках внутри ответа модели, и выносит
 * хвостовые пробелы/переносы за пределы подчёркиваемого span.
 */
export function parseAnswerParagraphs(
  splitted: string,
  fallbackAnswer: string
): AnswerSegment[][] {
  const source = splitted || "";
  if (!source) {
    if (!fallbackAnswer) return [];
    return fallbackAnswer
      .split(/\r?\n[ \t]*\r?\n/)
      .filter((p) => p.length > 0)
      .map((p) => [{ kind: "text", text: p }]);
  }

  const normalized = source.replace(/\r\n/g, "\n");
  const markers: { num: number; start: number; contentStart: number }[] = [];
  let cursor = 0;
  let expected = 1;

  while (cursor < normalized.length) {
    const token = `[${expected}] `;
    const idx = normalized.indexOf(token, cursor);
    if (idx === -1) break;
    markers.push({ num: expected, start: idx, contentStart: idx + token.length });
    cursor = idx + token.length;
    expected += 1;
  }

  if (markers.length === 0) {
    const plain = fallbackAnswer || normalized;
    return plain
      .replace(/\r\n/g, "\n")
      .split(/\n[ \t]*\n/)
      .filter((p) => p.length > 0)
      .map((p) => [{ kind: "text", text: p }]);
  }

  const flat: AnswerSegment[] = [];
  if (markers[0].start > 0) {
    flat.push({ kind: "text", text: normalized.slice(0, markers[0].start) });
  }

  for (let i = 0; i < markers.length; i++) {
    const m = markers[i];
    const end = i + 1 < markers.length ? markers[i + 1].start : normalized.length;
    const raw = normalized.slice(m.contentStart, end);
    const trailingMatch = raw.match(/(\s+)$/);
    if (trailingMatch) {
      const body = raw.slice(0, raw.length - trailingMatch[1].length);
      if (body.length > 0) {
        flat.push({ kind: "sentence", num: m.num, text: body });
      }
      flat.push({ kind: "text", text: trailingMatch[1] });
    } else if (raw.length > 0) {
      flat.push({ kind: "sentence", num: m.num, text: raw });
    }
  }

  const paragraphs: AnswerSegment[][] = [[]];
  for (const seg of flat) {
    if (seg.kind === "sentence") {
      paragraphs[paragraphs.length - 1].push(seg);
      continue;
    }
    const parts = seg.text.split(/\n[ \t]*\n+/);
    parts.forEach((part, idx) => {
      if (idx > 0) {
        paragraphs.push([]);
      }
      if (part.length > 0) {
        paragraphs[paragraphs.length - 1].push({ kind: "text", text: part });
      }
    });
  }

  return paragraphs
    .map((p) => {
      const trimmed = [...p];
      while (trimmed.length > 0 && trimmed[0].kind === "text" && trimmed[0].text.trim() === "") {
        trimmed.shift();
      }
      while (
        trimmed.length > 0 &&
        trimmed[trimmed.length - 1].kind === "text" &&
        trimmed[trimmed.length - 1].text.trim() === ""
      ) {
        trimmed.pop();
      }
      return trimmed;
    })
    .filter((p) => p.length > 0);
}
