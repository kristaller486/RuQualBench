export interface ErrorTypes {
  incorrect_agreement: number;
  other_language_insert: number;
  syntax: number;
  calque: number;
  made_up_words: number;
  lexical: number;
  spelling: number;
  punctuation: number;
  wrong_capitalization: number;
  tautology: number;
  grammatical_gender_change: number;
  other: number;
}

export interface ErrorTypesByLevel {
  [type: string]: { "1": number; "2": number; "3": number };
}

export interface VariantSummary {
  variant_id: string;
  label: string;
  is_primary: boolean;
  original_model: string;
  judge_model: string;
  dataset: string;
  num_runs: number;
  l3_per_1k: number;
  l3_per_1k_se: number | null;
  l2_per_1k: number;
  l2_per_1k_se: number | null;
  l1_per_1k: number;
  l1_per_1k_se: number | null;
  weighted_per_1k: number;
  weighted_per_1k_se: number | null;
  weighted_per_avg: number;
  weighted_per_avg_se: number | null;
  avg_tokens: number;
  total_tokens: number;
  error_types: ErrorTypes;
  error_types_by_level: ErrorTypesByLevel;
  files: string[];
  test_provider?: string | null;
  test_temperature?: number | null;
}

export interface LeaderboardEntry {
  rank: number;
  model_id: string;
  display_name: string;
  original_model: string;
  judge_model: string;
  dataset: string;
  num_runs: number;
  l3_per_1k: number;
  l3_per_1k_se: number | null;
  l2_per_1k: number;
  l2_per_1k_se: number | null;
  l1_per_1k: number;
  l1_per_1k_se: number | null;
  weighted_per_1k: number;
  weighted_per_1k_se: number | null;
  weighted_per_avg: number;
  weighted_per_avg_se: number | null;
  avg_tokens: number;
  total_tokens: number;
  error_types: ErrorTypes;
  error_types_by_level: ErrorTypesByLevel;
  files: string[];
  tags: Record<string, string>;
  enabled?: boolean;
  primary_variant_id?: string;
  primary_variant_label?: string;
  variants?: VariantSummary[];
}

export interface Mistake {
  position: number[];
  level: 1 | 2 | 3;
  type: string;
  explanation: string;
  quote?: string;
}

export interface JudgePassMeta {
  pass: string;
  in_count?: number;
  out_count?: number;
  added_count?: number;
  elapsed_sec?: number;
  cached_tokens?: number | null;
}

export interface CycleDetectionMeta {
  is_generation_cycle?: boolean;
  compression_ratio?: number;
  best_tail_tokens?: number;
  [key: string]: unknown;
}

export interface GenerationMetadata {
  cycle_detection?: CycleDetectionMeta;
  [key: string]: unknown;
}

export interface DialogResult {
  dialog_id: number;
  dialog: { role: string; content: string }[];
  answer: string;
  tokens: number;
  error: string | null;
  judge_error?: string | null;
  generation_metadata?: GenerationMetadata | null;
  mistakes: Mistake[];
  mistakes_count: { "1": number; "2": number; "3": number };
  splitted_answer: string;
  judge_passes_meta?: JudgePassMeta[] | null;
}

export interface RunSummary {
  run_index: number;
  file: string;
  timestamp: string;
  run_number: number;
  dataset: string;
  variant_id?: string;
  variant_label?: string;
  is_primary_variant?: boolean;
  judge_model: string;
  judge_profile?: string | null;
  judge_mode?: string | null;
  judge_temperature?: number | null;
  test_provider?: string | null;
  test_temperature?: number | null;
  generation_id?: string | null;
  evaluation_id?: string | null;
  has_reasoning?: boolean;
  total_tokens: number;
  avg_tokens: number;
  total_dialogs: number;
  successful_dialogs: number;
  level_3: number;
  level_2: number;
  level_1: number;
  l3_per_1k: number;
  l2_per_1k: number;
  l1_per_1k: number;
  weighted_per_1k: number;
  weighted_per_avg: number;
  error_types: ErrorTypes;
  error_types_by_level: ErrorTypesByLevel;
}

export interface ModelResults {
  model_id: string;
  display_name: string;
  tags: Record<string, string>;
  primary_variant_id?: string;
  primary_variant_label?: string;
  variants?: VariantSummary[];
  aggregated: LeaderboardEntry;
  runs: RunSummary[];
}

export interface RunResults {
  model_id: string;
  display_name: string;
  run_index: number;
  file: string;
  evaluation_id?: string | null;
  generation_id?: string | null;
  generation_file?: string | null;
  timestamp: string;
  dataset: string;
  variant_id?: string;
  variant_label?: string;
  is_primary_variant?: boolean;
  judge_model: string;
  judge_profile?: string | null;
  judge_mode?: string | null;
  has_reasoning?: boolean;
  results: DialogResult[];
}

export interface CombinedRunEntry {
  run_index: number;
  variant_id?: string;
  variant_label?: string;
  is_primary_variant?: boolean;
  generation_id?: string | null;
  evaluation_id?: string | null;
  judge_model?: string;
  judge_profile?: string | null;
  has_reasoning?: boolean;
  answer: string;
  tokens: number;
  error: string | null;
  judge_error?: string | null;
  generation_metadata?: GenerationMetadata | null;
  mistakes: Mistake[];
  mistakes_count: { "1": number; "2": number; "3": number };
  splitted_answer: string;
  judge_passes_meta?: JudgePassMeta[] | null;
}

export interface CombinedResults {
  model_id: string;
  display_name: string;
  num_runs: number;
  results: {
    dialog_id: number;
    dialog: { role: string; content: string }[];
    runs: CombinedRunEntry[];
  }[];
}

export interface ReasoningPass {
  key: string;
  label: string;
  content: string;
  meta?: JudgePassMeta | null;
}

export interface ReasoningResponse {
  dialog_id: number;
  passes: ReasoningPass[];
}

export interface TagType {
  key: string;
  label: string;
  description: string;
}
