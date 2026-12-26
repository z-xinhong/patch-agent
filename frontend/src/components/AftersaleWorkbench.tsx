import { type FormEvent, useEffect, useState } from "react";
import {
  type AftersaleWorkflow, type Goal, type GoalInput, type NodeProgress,
  confirmAftersale, loadAftersale, resumeAftersale, startAftersale,
} from "../lib/aftersales";

const LAST_WORKFLOW = "adaptive-rag-aftersale";
const DEMO_ORDER = "ORD20001";
const ACTION = { track: "查物流", return: "退货", cancel: "取消" };
const STAGE = { direct: "直接处理", template: "固定流程", dag: "动态 DAG" };
const WORKFLOW_STATUS = {
  needs_input: "待补充", needs_retry: "待重试", needs_review: "待商城核实",
  ready: "待确认", complete: "核查完成", confirmed: "已提交",
};
const NODE_STATUS = {
  running: "执行中", completed: "已完成", waiting_information: "待补充",
  failed: "失败", blocked: "等待前置任务",
};
const CNY = new Intl.NumberFormat("zh-CN", { style: "currency", currency: "CNY" });

const returned: Goal = { action: "return", line_id: "SKU-HEADSET", return_kind: "quality" };
const DEMOS = {
  combo: [returned, { action: "cancel", line_id: "SKU-CASE" }],
  template: [returned],
  direct: [{ action: "track", line_id: "SKU-HEADSET" }, { action: "track", line_id: "SKU-CASE" }],
} satisfies Record<string, Goal[]>;

function amount(cents: number) {
  return CNY.format(cents / 100);
}

export function AftersaleWorkbench() {
  const [mode, setMode] = useState<keyof typeof DEMOS | "message">("combo");
  const [workflow, setWorkflow] = useState<AftersaleWorkflow | null>(null);
  const [busy, setBusy] = useState("");
  const [error, setError] = useState("");
  const [progress, setProgress] = useState<Record<string, NodeProgress>>({});

  useEffect(() => {
    const stored = localStorage.getItem(LAST_WORKFLOW);
    if (!stored) return;
    const controller = new AbortController();
    setBusy("读取上次任务…");
    void loadAftersale(stored, controller.signal)
      .then(setWorkflow)
      .catch((reason: unknown) => {
        if (!controller.signal.aborted) setError(reason instanceof Error ? reason.message : "读取失败。");
      })
      .finally(() => { if (!controller.signal.aborted) setBusy(""); });
    return () => controller.abort();
  }, []);

  async function run(label: string, operation: () => Promise<AftersaleWorkflow>) {
    setBusy(label);
    setError("");
    setProgress({});
    try {
      const next = await operation();
      setWorkflow(next);
      localStorage.setItem(LAST_WORKFLOW, next.workflow_id);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "请求失败，请刷新任务后重试。");
    } finally {
      setBusy("");
    }
  }

  function observe(node: NodeProgress) {
    setProgress((previous) => ({ ...previous, [node.node_id]: node }));
  }

  function start(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const form = new FormData(event.currentTarget);
    const orderId = String(form.get("order_id") ?? "").trim();
    const input = mode === "message"
      ? { message: String(form.get("message") ?? "").trim() }
      : { goals: DEMOS[mode] };
    void run("正在查单并核查政策…", () => startAftersale(orderId, input, observe));
  }

  function supply(event: FormEvent<HTMLFormElement>, current: AftersaleWorkflow) {
    event.preventDefault();
    const form = new FormData(event.currentTarget);
    const inputs = current.preview.follow_ups.flatMap(({ goal_index }) => {
      const input: GoalInput = { goal_index };
      const proof = String(form.get(`${goal_index}-proof_reference`) ?? "").trim();
      const kind = form.get(`${goal_index}-return_kind`);
      const resalable = form.get(`${goal_index}-resalable`);
      if (proof) input.proof_reference = proof;
      if (kind === "quality" || kind === "no_reason") input.return_kind = kind;
      if (resalable === "yes" || resalable === "no") input.resalable = resalable === "yes";
      return Object.keys(input).length > 1 ? [input] : [];
    });
    void run("正在继续受影响的任务…", () => resumeAftersale(current, inputs, observe));
  }

  const names = new Map(workflow?.preview.order.lines.map((line) => [line.line_id, line.name]));
  return <section className="aftersale-workbench" aria-labelledby="aftersale-heading">
    <h1 id="aftersale-heading">组合售后工作台</h1>
    <form className="aftersale-card aftersale-start" onSubmit={start}>
      <label>订单号<input name="order_id" defaultValue={DEMO_ORDER} required maxLength={32} /></label>
      <label>处理请求<select value={mode} onChange={(event) => setMode(event.target.value as typeof mode)}>
        <option value="combo">耳机退货、保护套取消</option>
        <option value="template">耳机质量问题退货</option>
        <option value="direct">查询两件商品物流</option>
        <option value="message">自然语言输入</option>
      </select></label>
      {mode === "message" && <label className="aftersale-full">售后诉求<textarea name="message" required maxLength={2000} rows={3} /></label>}
      <button className="aftersale-primary" disabled={!!busy}>开始核查</button>
    </form>
    {busy && <p className="aftersale-info" role="status">{busy}</p>}
    {busy && Object.values(progress).length > 0 && <ul className="aftersale-progress" aria-label="实时任务进度" aria-live="polite">
      {Object.values(progress).map((node) => <li key={node.node_id}>
        <span>{node.node_id === "order" ? "核查订单" : node.node_id === "collect" ? "汇总核查结果"
          : node.node_id === "check" ? "核查诉求" : `核查诉求 ${node.node_id.replace("check-", "")}`}</span>
        <small>{NODE_STATUS[node.state]}</small>
      </li>)}
    </ul>}
    {error && <p className="aftersale-error" role="alert">{error}</p>}
    {workflow && <>
      <section className="aftersale-card">
        <div className="aftersale-title"><h2>{workflow.preview.order.order_id} · {STAGE[workflow.preview.plan.route]}</h2>
          <span>{WORKFLOW_STATUS[workflow.status]}</span></div>
        {workflow.message && <p className="aftersale-info">{workflow.message}</p>}
        <ul className="aftersale-progress" aria-label="任务进度">
          {workflow.preview.plan.nodes.map((node) => {
            const progress = workflow.progress.find((item) => item.node_id === node.id);
            const label = node.kind === "load_order" ? "核查订单"
              : node.kind === "collect" ? "汇总核查结果"
              : node.goal_indices.map((index) => {
                const goal = workflow.preview.goals[index];
                return goal ? `${ACTION[goal.goal.action]} · ${goal.line.name}` : "";
              }).join(" / ");
            return <li key={node.id}><span>{label}</span>
              <small>{progress ? NODE_STATUS[progress.state] : ""}</small></li>;
          })}
        </ul>
        <div className="aftersale-goals">{workflow.preview.goals.map((goal) => <article key={goal.goal_index}>
          <h3>{goal.line.name} · {ACTION[goal.goal.action]}</h3>
          <p>{goal.decision?.explanation
            ?? (goal.status === "blocked" ? "等待前置目标满足资格。"
              : goal.status === "failed" ? "本项核查失败，可单独重试。"
              : `物流单号 ${goal.line.tracking_no ?? "暂无"}`)}</p>
          {goal.evidence.length > 0 && <details><summary>政策依据</summary>
            <ul>{goal.evidence.map(({ citation, excerpt }) => <li key={citation.chunk_id}>
              <strong>{citation.section ?? citation.title}</strong><p>{excerpt}</p>
            </li>)}</ul>
          </details>}
        </article>)}</div>
        <div className="aftersale-actions">
          <button type="button" disabled={!!busy} onClick={() => void run("读取任务…", () => loadAftersale(workflow.workflow_id))}>刷新状态</button>
          {!workflow.receipt && <button type="button" disabled={!!busy} onClick={() => void run("正在重新核查…", () => resumeAftersale(workflow, [], observe))}>
            {workflow.status === "needs_retry" ? "重试失败分支" : "重新核查"}
          </button>}
        </div>
      </section>
      {workflow.preview.follow_ups.length > 0 && !workflow.receipt && <form key={workflow.revision} className="aftersale-card" onSubmit={(event) => supply(event, workflow)}>
        <h2>补充信息</h2>
        {workflow.preview.follow_ups.map(({ goal_index, fields, question, line_id }) => <fieldset key={goal_index}>
          <legend>{names.get(line_id) ?? line_id}</legend><p>{question}</p>
          {fields.includes("proof_reference") && <label>质量凭证编号<input name={`${goal_index}-proof_reference`} maxLength={256} placeholder="如 DEMO-PROOF-001" /></label>}
          {fields.includes("return_kind") && <label>退货原因<select name={`${goal_index}-return_kind`}>
            <option value="">请选择</option><option value="quality">质量问题</option><option value="no_reason">无理由退货</option>
          </select></label>}
          {fields.includes("resalable") && <label>是否可以二次销售<select name={`${goal_index}-resalable`}>
            <option value="">请选择</option><option value="yes">可以</option><option value="no">不可以</option>
          </select></label>}
        </fieldset>)}
        {workflow.preview.follow_ups.some(({ fields }) => fields.some((field) => ["proof_reference", "return_kind", "resalable"].includes(field)))
          && <button className="aftersale-primary" disabled={!!busy}>提交补充并继续</button>}
      </form>}
      {workflow.quote && <section className="aftersale-card">
        <div className="aftersale-title"><h2>商品款报价</h2><strong>{amount(workflow.quote.total_cents)}</strong></div>
        <ul className="aftersale-progress">{workflow.quote.lines.map((line) => <li key={line.line_id}>
          <span>{names.get(line.line_id) ?? line.line_id} · {ACTION[line.action]}</span><strong>{amount(line.refund_cents)}</strong>
        </li>)}</ul>
        <p className="aftersale-info">含支付时分摊的优惠。退货金额需审核，运费另行处理。</p>
        {workflow.status === "ready" && <button className="aftersale-primary" disabled={!!busy}
          onClick={() => void run("正在复核并提交…", () => confirmAftersale(workflow))}>确认提交模拟售后</button>}
      </section>}
      {workflow.receipt && <section className="aftersale-card">
        <h2>提交结果</h2>
        <ul className="aftersale-progress">{workflow.receipt.items.map((item) => <li key={item.case_id}>
          <span>{names.get(item.line_id) ?? item.line_id} · {item.status === "cancelled" ? "已取消并记账" : "退货已申请，待审核"}</span>
          <small>{item.case_id}</small>
        </li>)}</ul>
      </section>}
    </>}
  </section>;
}
