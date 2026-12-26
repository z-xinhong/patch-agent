import { SseDecoder } from "./sse";

type GoalAction = "track" | "return" | "cancel";
export type ReturnKind = "quality" | "no_reason";

export type Goal = {
  action: GoalAction;
  line_id: string;
  return_kind?: ReturnKind;
};

export type GoalInput = {
  goal_index: number;
  return_kind?: ReturnKind;
  proof_reference?: string;
  resalable?: boolean;
};

type Citation = { chunk_id: string; title: string; section: string | null };
type Line = { line_id: string; name: string; tracking_no: string | null };
type RefundLine = { line_id: string; action: "return" | "cancel"; refund_cents: number };

export type NodeProgress = {
  node_id: string;
  state: "running" | "completed" | "waiting_information" | "failed" | "blocked";
};

export type AftersaleWorkflow = {
  workflow_id: string;
  revision: number;
  status: "needs_input" | "needs_retry" | "needs_review" | "ready" | "complete" | "confirmed";
  message: string | null;
  preview: {
    order: { order_id: string; lines: Line[]; tracking_no: string | null };
    plan: {
      route: "direct" | "template" | "dag";
      source: "rules" | "model" | "fallback";
      nodes: Array<{ id: string; kind: "load_order" | "check_goals" | "collect"; goal_indices: number[]; depends_on: string[] }>;
    };
    goals: Array<{
      goal_index: number;
      goal: Goal;
      line: Line;
      status: "facts_loaded" | "evidence_found" | "evidence_missing" | "retrieval_failed" | "failed" | "blocked";
      decision: { explanation: string; citations: Citation[] } | null;
      evidence: Array<{ citation: Citation; excerpt: string }>;
      blocked_by: number[];
    }>;
    follow_ups: Array<{ goal_index: number; line_id: string; fields: string[]; question: string }>;
  };
  progress: NodeProgress[];
  quote: { lines: RefundLine[]; total_cents: number } | null;
  receipt: { items: Array<RefundLine & { case_id: string; status: "cancelled" | "return_requested" }> } | null;
};

const API_BASE = import.meta.env.VITE_API_BASE ?? "";
const USER_ID = "u_demo";
const PATH = `${API_BASE}/api/v1/aftersales/workflows`;

async function request(path: string, payload?: object, signal?: AbortSignal): Promise<AftersaleWorkflow> {
  const response = await fetch(`${PATH}${path}`, {
    method: payload ? "POST" : "GET",
    headers: payload ? { "Content-Type": "application/json" } : undefined,
    body: payload ? JSON.stringify(payload) : undefined,
    signal,
  });
  if (!response.ok) {
    const error = await response.json().catch(() => null) as { message?: string; detail?: string } | null;
    throw new Error(error?.message ?? error?.detail ?? `请求失败（${response.status}）`);
  }
  return await response.json() as AftersaleWorkflow;
}

type WorkflowEvent =
  | { event: "progress"; data: NodeProgress }
  | { event: "workflow"; data: AftersaleWorkflow }
  | { event: "error"; message: string };

async function stream(
  path: string, payload: object, observe: (progress: NodeProgress) => void,
): Promise<AftersaleWorkflow> {
  const response = await fetch(`${PATH}${path}`, {
    method: "POST",
    headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
    body: JSON.stringify(payload),
  });
  if (!response.ok || !response.body) {
    const error = await response.json().catch(() => null) as { message?: string } | null;
    throw new Error(error?.message ?? `售后请求失败（${response.status}）`);
  }
  const reader = response.body.getReader();
  const decoder = new SseDecoder<WorkflowEvent>();
  try {
    while (true) {
      const { done, value } = await reader.read();
      for (const event of done ? decoder.finish() : decoder.feed(value)) {
        if (event.event === "progress") observe(event.data);
        if (event.event === "workflow") return event.data;
        if (event.event === "error") throw new Error(event.message);
      }
      if (done) throw new Error("连接已结束，请刷新任务状态。");
    }
  } finally {
    reader.releaseLock();
  }
}

export function startAftersale(
  orderId: string, input: { goals: Goal[] } | { message: string }, observe: (progress: NodeProgress) => void,
) {
  return stream("/stream", { order_id: orderId, user_id: USER_ID, ...input }, observe);
}

export function loadAftersale(id: string, signal?: AbortSignal) {
  return request(`/${encodeURIComponent(id)}?user_id=${USER_ID}`, undefined, signal);
}

export function resumeAftersale(workflow: AftersaleWorkflow, inputs: GoalInput[], observe: (progress: NodeProgress) => void) {
  return stream(`/${encodeURIComponent(workflow.workflow_id)}/resume/stream`, {
    user_id: USER_ID, revision: workflow.revision, inputs,
  }, observe);
}

export function confirmAftersale(workflow: AftersaleWorkflow) {
  return request(`/${encodeURIComponent(workflow.workflow_id)}/confirm`, {
    user_id: USER_ID, revision: workflow.revision,
  });
}
