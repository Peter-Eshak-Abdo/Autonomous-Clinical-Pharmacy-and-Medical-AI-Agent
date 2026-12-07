export type PromptMode = "zero_shot" | "one_shot" | "few_shot" | "cot";

export interface PatientSummary {
  patient_id: string;
  display_name: string;
  age_years: number;
  sex: string;
  weight_kg: number;
  serum_creatinine_mg_dl: number | null;
  egfr_ml_min_1_73m2: number | null;
  pregnancy_status: string;
  notes: string;
  medication_count: number;
  allergies: string[];
}

export interface Source {
  chunk_id: string;
  source: string;
  title: string;
  drug_name: string;
  drug_class: string;
  category: string;
  section: string;
  similarity: number;
  snippet: string;
  text: string;
}

export interface ToolResult {
  server: string | null;
  tool: string;
  args: Record<string, unknown>;
  ok: boolean;
  output: Record<string, unknown>;
  latency_ms: number;
  loop?: number;
  requested_by?: string;
}

export interface Usage {
  prompt_tokens: number;
  completion_tokens: number;
  total_tokens: number;
  cost_usd: number;
  calls: number;
}

export interface ContextStats {
  tokens_before?: number;
  tokens_after?: number;
  budget?: number;
  strategy?: string;
  compression_ratio?: number;
  utilisation?: number;
  messages_before?: number;
  messages_after?: number;
  evidence_pack?: { tokens_before: number; tokens_after: number; budget: number };
}

export interface Alert {
  source: string;
  severity: string;
  title: string;
  detail: string;
}

export interface SafetyInfo {
  safety_score: number;
  safety_breakdown: Record<string, number>;
  evidence_gaps: { type: string; detail: string }[];
  loop_count: number;
  loop_requested: boolean;
  alerts: Alert[];
}

export interface ChatResult {
  thread_id: string;
  answer: string;
  intent: string | null;
  intent_reason: string | null;
  language: string | null;
  safety_score: number | null;
  loop_count: number;
  alerts: Alert[];
  sources: Source[];
  tool_results: ToolResult[];
  token_usage: Usage;
  context_stats: ContextStats;
  node_trace: string[];
}

export interface McpTool {
  name: string;
  description: string;
  input_schema: { properties?: Record<string, { type?: string; description?: string; items?: { type?: string } }>; required?: string[] };
}

export interface McpServer {
  name: string;
  status: string;
  error: string | null;
  description: string;
  transport: string;
  command: string;
  tools: McpTool[];
}

export interface Health {
  status: string;
  llm: { provider: string; model: string | null; configured: boolean; mode: string; price_usd_per_1m: { input: number; output: number } };
  mcp: { servers: Record<string, string>; tools: number };
  kb: { chunks: number; embedding_backend: string };
  db: { patients: number };
  checkpointer: string;
  langsmith_tracing: boolean;
  graph: { nodes: string[]; safety_threshold: number; max_safety_loops: number };
}

export interface TechniqueResult {
  technique: PromptMode;
  label: string;
  output: {
    answer: string;
    risk_level: string;
    key_findings: string[];
    recommendations: string[];
    reasoning_steps: string[];
    confidence: number;
  } | null;
  error: string | null;
  latency_ms: number;
  prompt_tokens: number;
  completion_tokens: number;
  total_tokens: number;
  cost_usd: number;
}

export interface PromptPreview {
  technique: PromptMode;
  label: string;
  message_count: number;
  prompt_tokens_estimate: number;
  messages: { role: string; content: string }[];
}
