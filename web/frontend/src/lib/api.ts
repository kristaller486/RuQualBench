import type {
  LeaderboardEntry,
  ModelResults,
  RunResults,
  CombinedResults,
  CombinedRunEntry,
  DialogResult,
  ReasoningResponse,
  TagType,
} from "@/types";

const BASE = "";
export const IS_STATIC_MODE = import.meta.env.VITE_STATIC_MODE === "true";

const SPACE_DATA_BASE = (
  import.meta.env.VITE_SPACE_DATA_BASE_URL || "./data"
).replace(/\/+$/, "");

const RESULTS_BASE = (
  import.meta.env.VITE_RESULTS_BASE_URL || "./data/results"
).replace(/\/+$/, "");

type StaticDatasetPayload = {
  default: string;
  datasets: Record<string, { role: string; content: string }[][]>;
};

let datasetCachePromise: Promise<StaticDatasetPayload> | null = null;

async function fetchJSON<T>(url: string, options?: RequestInit): Promise<T> {
  const res = await fetch(BASE + url, options);
  if (!res.ok) {
    const text = await res.text();
    throw new Error(`${res.status}: ${text}`);
  }
  return res.json();
}

async function fetchGzipJSON<T>(url: string): Promise<T> {
  const res = await fetch(url);
  if (!res.ok) {
    const text = await res.text();
    throw new Error(`${res.status}: ${text}`);
  }

  const buf = await res.arrayBuffer();
  const bytes = new Uint8Array(buf);

  // Check gzip magic header (0x1f 0x8b); if CDN already decompressed transparently, parse directly
  if (bytes.length >= 2 && bytes[0] === 0x1f && bytes[1] === 0x8b) {
    if (typeof DecompressionStream === "undefined") {
      throw new Error("Браузер не поддерживает DecompressionStream для распаковки трейсов");
    }
    const stream = new Blob([bytes])
      .stream()
      .pipeThrough(new DecompressionStream("gzip"));
    const text = await new Response(stream).text();
    return JSON.parse(text) as T;
  }

  const text = new TextDecoder("utf-8").decode(bytes);
  return JSON.parse(text) as T;
}

function getStaticDatasets(): Promise<StaticDatasetPayload> {
  if (!datasetCachePromise) {
    datasetCachePromise = fetchJSON<StaticDatasetPayload>(
      `${SPACE_DATA_BASE}/dataset.json`
    ).catch((err) => {
      datasetCachePromise = null;
      throw err;
    });
  }
  return datasetCachePromise;
}

function stripSentenceMarkers(splitted: string): string {
  return splitted.replace(/(^|\s)\[\d+\] /g, "$1");
}

function hydrateStaticRun(
  raw: RunResults & { dataset_key?: string },
  dsPayload: StaticDatasetPayload
): RunResults {
  const key = raw.dataset_key || dsPayload.default;
  const dialogs = dsPayload.datasets[key] || dsPayload.datasets[dsPayload.default] || [];

  const hydratedResults: DialogResult[] = (raw.results || []).map((r) => {
    const did = Number(r.dialog_id ?? 0);
    const splitted = r.splitted_answer || "";
    const answer = r.answer || (splitted ? stripSentenceMarkers(splitted) : "");
    return {
      ...r,
      dialog: r.dialog && r.dialog.length > 0 ? r.dialog : dialogs[did] || [],
      answer,
      splitted_answer: splitted,
    };
  });

  return {
    ...raw,
    has_reasoning: false,
    results: hydratedResults,
  };
}

function adminHeaders(): HeadersInit {
  const token = localStorage.getItem("admin_token") || "";
  return {
    "Content-Type": "application/json",
    "X-Admin-Token": token,
  };
}

export const api = {
  getLeaderboard: () =>
    IS_STATIC_MODE
      ? fetchJSON<LeaderboardEntry[]>(`${SPACE_DATA_BASE}/leaderboard.json`, {
          cache: "no-cache",
        })
      : fetchJSON<LeaderboardEntry[]>("/api/leaderboard"),

  getLeaderboardAll: () => fetchJSON<LeaderboardEntry[]>("/api/leaderboard/all"),

  getModelResults: (modelId: string) =>
    IS_STATIC_MODE
      ? fetchJSON<ModelResults>(
          `${RESULTS_BASE}/${encodeURIComponent(modelId)}/summary.json`,
          { cache: "no-cache" }
        )
      : fetchJSON<ModelResults>(`/api/results/${modelId}`),

  getRunResults: async (modelId: string, runIndex: number): Promise<RunResults> => {
    if (!IS_STATIC_MODE) {
      return fetchJSON<RunResults>(`/api/results/${modelId}/run/${runIndex}`);
    }
    const [rawRun, dsPayload] = await Promise.all([
      fetchGzipJSON<RunResults & { dataset_key?: string }>(
        `${RESULTS_BASE}/${encodeURIComponent(modelId)}/run_${runIndex}.json.gz`
      ),
      getStaticDatasets(),
    ]);
    return hydrateStaticRun(rawRun, dsPayload);
  },

  getCombinedResults: async (modelId: string): Promise<CombinedResults> => {
    if (!IS_STATIC_MODE) {
      return fetchJSON<CombinedResults>(`/api/results/${modelId}/combined`);
    }
    const summary = await api.getModelResults(modelId);
    const runs = await Promise.all(
      summary.runs.map((r) => api.getRunResults(modelId, r.run_index))
    );

    const byDialog = new Map<number, CombinedRunEntry[]>();
    const dialogsById = new Map<number, { role: string; content: string }[]>();

    for (const run of runs) {
      for (const r of run.results) {
        const did = Number(r.dialog_id ?? 0);
        if (!dialogsById.has(did) && r.dialog) {
          dialogsById.set(did, r.dialog);
        }
        const arr = byDialog.get(did) || [];
        arr.push({
          run_index: run.run_index,
          variant_id: run.variant_id,
          variant_label: run.variant_label,
          is_primary_variant: run.is_primary_variant,
          generation_id: run.generation_id,
          evaluation_id: run.evaluation_id,
          judge_model: run.judge_model,
          judge_profile: run.judge_profile,
          has_reasoning: false,
          answer: r.answer,
          tokens: r.tokens,
          error: r.error,
          judge_error: r.judge_error,
          generation_metadata: r.generation_metadata,
          mistakes: r.mistakes,
          mistakes_count: r.mistakes_count,
          splitted_answer: r.splitted_answer,
          judge_passes_meta: r.judge_passes_meta,
        });
        byDialog.set(did, arr);
      }
    }

    const results: CombinedResults["results"] = Array.from(byDialog.keys())
      .sort((a, b) => a - b)
      .map((did) => ({
        dialog_id: did,
        dialog: dialogsById.get(did) || [],
        runs: byDialog.get(did) || [],
      }));

    return {
      model_id: summary.model_id,
      display_name: summary.display_name,
      num_runs: runs.length,
      results,
    };
  },

  getDialogReasoning: (modelId: string, runIndex: number, dialogId: number) =>
    IS_STATIC_MODE
      ? Promise.reject(new Error("Рассуждения судьи недоступны в статической версии"))
      : fetchJSON<ReasoningResponse>(
          `/api/results/${modelId}/run/${runIndex}/reasoning/${dialogId}`
        ),

  toggleModel: (modelId: string, enabled: boolean) =>
    fetchJSON<{ ok: boolean }>(`/api/admin/models/${modelId}/toggle`, {
      method: "POST",
      headers: adminHeaders(),
      body: JSON.stringify({ enabled }),
    }),

  updateModelTags: (modelId: string, tags: Record<string, string>) =>
    fetchJSON<{ ok: boolean }>(`/api/admin/models/${modelId}/tags`, {
      method: "POST",
      headers: adminHeaders(),
      body: JSON.stringify({ tags }),
    }),

  getTagTypes: () =>
    fetchJSON<TagType[]>("/api/admin/tag-types", {
      headers: adminHeaders(),
    }),

  addTagType: (key: string, label: string, description: string) =>
    fetchJSON<{ ok: boolean }>("/api/admin/tag-types", {
      method: "POST",
      headers: adminHeaders(),
      body: JSON.stringify({ key, label, description }),
    }),

  deleteTagType: (key: string) =>
    fetchJSON<{ ok: boolean }>(`/api/admin/tag-types/${key}`, {
      method: "DELETE",
      headers: adminHeaders(),
    }),

  sync: () =>
    fetchJSON<{ ok: boolean; output: string }>("/api/admin/sync", {
      method: "POST",
      headers: adminHeaders(),
    }),

  getAdminStatus: () =>
    fetchJSON<{
      sync: {
        last_sync: string | null;
        last_output: string;
        is_syncing: boolean;
        source: "local" | "github";
        repo_path: string;
        repo_url: string;
        branch: string;
      };
      total_models: number;
      leaderboard_entries: number;
    }>("/api/admin/status", {
      headers: adminHeaders(),
    }),

  health: () =>
    IS_STATIC_MODE
      ? Promise.resolve({ status: "ok" })
      : fetchJSON<{ status: string }>("/api/health"),
};
