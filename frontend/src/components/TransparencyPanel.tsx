import React, { useEffect, useState } from 'react'
import {
  CheckCircle2,
  Code2,
  Edit3,
  History,
  Layers,
  Play,
  Sliders,
  Wrench,
  X,
  XCircle,
} from 'lucide-react'
import type {
  ConservationItem,
  HistoryItem,
  JobMetric,
  ParetoPoint,
  ParsedPayload,
  RelaxationOption,
  RetryTraceItem,
  ShopState,
  SolutionData,
  ValidationState,
} from '../types'

interface TransparencyPanelProps {
  validation: ValidationState
  conservation: ConservationItem[]
  lastJson: ParsedPayload
  retryTrace: RetryTraceItem[]
  state: ShopState
  solution: SolutionData
  paretoPoints: ParetoPoint[]
  history: HistoryItem[]
  loading: boolean
  onRelax: (opt: RelaxationOption) => void
  onUpdateObjective: (params: {
    mode: 'WEIGHTED_SUM' | 'EPSILON_CONSTRAINT'
    alpha: number
    beta: number
    makespan_ub: number | null
  }) => void
  onSubmitJson: (payload: Record<string, unknown>, resetFirst: boolean) => Promise<void> | void
}

type TabId = 'json' | 'epsilon' | 'jobs'

function CompactLayerLight({ label, status }: { label: string; status: string }) {
  const cfg =
    status === 'pass'
      ? { dot: 'bg-[#16794F]', text: 'text-[#16794F]', tag: 'PASS' }
      : status === 'fail'
        ? { dot: 'bg-[#D94F1E]', text: 'text-[#D94F1E]', tag: 'BLOCK' }
        : status === 'bypassed'
          ? { dot: 'bg-[#D94F1E]', text: 'text-[#D94F1E]', tag: 'BYPASS' }
          : { dot: 'bg-[#8C8F94]', text: 'text-[#5F6268]', tag: status.toUpperCase() }

  return (
    <span className="inline-flex items-center gap-1 font-mono-num text-[10px]">
      <span className={`w-1.5 h-1.5 rounded-full ${cfg.dot}`} />
      <span className="text-[#18191B] font-medium">{label}</span>
      <span className={`font-semibold ${cfg.text}`}>{cfg.tag}</span>
    </span>
  )
}

function renderJsonHighlighted(obj: unknown): React.ReactNode {
  const text = JSON.stringify(obj, null, 2)
  return text.split('\n').map((line, i) => {
    const keyMatch = line.match(/^(\s*)"([^"]+)":(.*)$/)
    if (keyMatch) {
      const [, indent, key, rest] = keyMatch
      return (
        <div key={i} className="leading-[1.42]">
          <span>{indent}</span>
          <span className="text-[#1D5CE5]">"{key}"</span>
          <span className="text-[#5F6268]">:</span>
          <span
            className={
              rest.includes('"')
                ? 'text-[#16794F]'
                : /\d/.test(rest)
                  ? 'text-[#D94F1E]'
                  : 'text-[#18191B]'
            }
          >
            {rest}
          </span>
        </div>
      )
    }
    return (
      <div key={i} className="leading-[1.42] text-[#5F6268]">
        {line}
      </div>
    )
  })
}

function traceStatusStyle(status: string): string {
  if (status === 'PASS' || status.startsWith('SOLVED_')) {
    return 'bg-[#16794F]/12 text-[#16794F]'
  }
  if (status.startsWith('FAIL_')) {
    return 'bg-[#D94F1E]/14 text-[#D94F1E]'
  }
  if (status.startsWith('HANDOFF_') || status === 'BYPASSED') {
    return 'border border-[#D94F1E]/60 text-[#D94F1E] bg-[#FFFFFF]'
  }
  return 'bg-[#ECE9E2] text-[#5F6268]'
}

export const TransparencyPanel: React.FC<TransparencyPanelProps> = ({
  validation,
  conservation,
  lastJson,
  retryTrace,
  state,
  solution,
  paretoPoints,
  history,
  loading,
  onRelax,
  onUpdateObjective,
  onSubmitJson,
}) => {
  const [tab, setTab] = useState<TabId>('json')
  const [objMode, setObjMode] = useState<'WEIGHTED_SUM' | 'EPSILON_CONSTRAINT'>(state.objective.mode)
  const [alpha, setAlpha] = useState<number>(state.objective.alpha ?? 1)
  const [beta, setBeta] = useState<number>(state.objective.beta ?? 2)
  const [epsUb, setEpsUb] = useState<number>(state.objective.makespan_ub ?? (solution.makespan || 37))

  // Online JSON Editor state
  const [editingJson, setEditingJson] = useState<boolean>(false)
  const [jsonDraft, setJsonDraft] = useState<string>('')
  const [jsonResetFirst, setJsonResetFirst] = useState<boolean>(true)
  const [jsonParseError, setJsonParseError] = useState<string | null>(null)

  useEffect(() => {
    setObjMode(state.objective.mode)
    setAlpha(state.objective.alpha ?? 1)
    setBeta(state.objective.beta ?? 2)
    if (state.objective.makespan_ub !== null) {
      setEpsUb(state.objective.makespan_ub)
    } else if (solution.makespan !== null) {
      setEpsUb(solution.makespan)
    }
  }, [state.objective, solution.makespan])

  const enterEditMode = () => {
    const initialObj = {
      request_id: lastJson.request_id,
      intent_summary: lastJson.intent_summary,
      clarification_needed: [],
      operations: lastJson.operations || [],
    }
    setJsonDraft(JSON.stringify(initialObj, null, 2))
    setJsonParseError(null)
    setJsonResetFirst(true)
    setEditingJson(true)
  }

  const handleSubmitDraftJson = async () => {
    let parsed: unknown
    try {
      parsed = JSON.parse(jsonDraft)
    } catch (e) {
      setJsonParseError(`JSON 语法错误：${e instanceof Error ? e.message : String(e)}`)
      return
    }
    if (
      typeof parsed !== 'object' ||
      parsed === null ||
      Array.isArray(parsed) ||
      !Array.isArray((parsed as Record<string, unknown>).operations)
    ) {
      setJsonParseError('JSON 结构错误：根对象必须包含 operations 数组')
      return
    }
    setJsonParseError(null)
    await onSubmitJson(parsed as Record<string, unknown>, jsonResetFirst)
    setEditingJson(false)
  }

  const minC = paretoPoints.length > 0 ? Math.min(...paretoPoints.map((p) => p.makespan)) : 28
  const maxC = paretoPoints.length > 0 ? Math.max(...paretoPoints.map((p) => p.makespan)) : 55
  const sliderMin = Math.max(20, minC - 2)
  const sliderMax = Math.max(sliderMin + 15, maxC + 14)

  const hasAlerts =
    validation.layer1.errors.length > 0 ||
    validation.layer2.errors.length > 0 ||
    validation.layer3.status === 'fail'

  return (
    <section className="h-full flex flex-col min-h-0 bg-[#FFFFFF] border border-[#DEDBD4] rounded-[4px]">
      {/* Card Header + Inline 3-Layer Lights */}
      <div className="shrink-0 px-2.5 py-2 border-b border-[#ECE9E2] flex items-center justify-between gap-1.5">
        <div className="flex items-center gap-1 min-w-0">
          <Layers className="w-3.5 h-3.5 text-[#18191B] shrink-0" />
          <span className="text-[12px] font-semibold text-[#18191B] truncate">算法透明</span>
        </div>

        <div className="flex items-center gap-2 px-1.5 py-0.5 bg-[#F5F3EE] rounded-[3px] shrink-0">
          <CompactLayerLight label="L1" status={validation.layer1.status} />
          <CompactLayerLight label="L2" status={validation.layer2.status} />
          <CompactLayerLight label="L3" status={validation.layer3.status} />
        </div>

        <span className="font-mono-num text-[10px] text-[#5F6268] shrink-0">
          {lastJson.request_id}
        </span>
      </div>

      {/* Sub-Tabs + Action Toggle */}
      <div className="shrink-0 flex items-center justify-between px-2.5 border-b border-[#ECE9E2] gap-1">
        <div className="flex items-center gap-2 min-w-0">
          {[
            { id: 'json' as const, label: 'JSON 检视', icon: Code2 },
            { id: 'epsilon' as const, label: 'ε-帕累托', icon: Sliders },
            { id: 'jobs' as const, label: '轨迹 & 工件', icon: History },
          ].map((t) => {
            const Icon = t.icon
            const active = tab === t.id
            return (
              <button
                key={t.id}
                type="button"
                onClick={() => setTab(t.id)}
                className={`py-1.5 text-[11px] font-medium border-b-2 transition-colors flex items-center gap-1 cursor-pointer whitespace-nowrap ${
                  active
                    ? 'border-[#18191B] text-[#18191B]'
                    : 'border-transparent text-[#5F6268] hover:text-[#18191B]'
                }`}
              >
                <Icon className="w-3 h-3" />
                <span>{t.label}</span>
              </button>
            )
          })}
        </div>

        <div className="shrink-0 flex items-center gap-1.5">
          {tab === 'json' ? (
            editingJson ? (
              <button
                type="button"
                onClick={() => {
                  setEditingJson(false)
                  setJsonParseError(null)
                }}
                className="flex items-center gap-1 px-2 py-0.5 text-[10.5px] font-medium text-[#5F6268] hover:text-[#18191B] bg-[#F5F3EE] rounded-[3px] cursor-pointer"
              >
                <X className="w-3 h-3" />
                <span>取消编辑</span>
              </button>
            ) : (
              <button
                type="button"
                onClick={enterEditMode}
                className="flex items-center gap-1 px-2 py-0.5 text-[10.5px] font-medium text-[#1D5CE5] hover:bg-[#1D5CE5]/10 bg-[#F5F3EE] rounded-[3px] cursor-pointer"
              >
                <Edit3 className="w-3 h-3" />
                <span>编辑 JSON</span>
              </button>
            )
          ) : (
            <span className="text-[10px] font-mono-num">
              {conservation.every((c) => c.ok) ? (
                <span className="flex items-center gap-1 text-[#16794F]">
                  <CheckCircle2 className="w-3 h-3" /> 守恒正常
                </span>
              ) : (
                <span className="text-[#D94F1E]">存在缺口</span>
              )}
            </span>
          )}
        </div>
      </div>

      {/* Scrollable Card Body */}
      <div className="flex-1 min-h-0 overflow-y-auto p-2.5 space-y-2">
        {/* Conditional Interception / Conflict Core + Relaxation Block */}
        {hasAlerts && (
          <div className="bg-[#D94F1E]/[0.06] border-t border-b border-[#D94F1E]/30 px-2.5 py-2 space-y-1.5">
            {validation.layer1.errors.length > 0 && (
              <div className="space-y-0.5">
                <div className="text-[11px] font-semibold text-[#D94F1E] flex items-center gap-1">
                  <XCircle className="w-3.5 h-3.5" />
                  <span>第 1 层 Schema 拦截</span>
                </div>
                {validation.layer1.errors.map((e, i) => (
                  <div key={i} className="text-[11px] font-mono-num text-[#18191B]">
                    [{e.cid}] {e.message}
                  </div>
                ))}
              </div>
            )}

            {validation.layer2.errors.length > 0 && (
              <div className="space-y-1">
                <div className="text-[11px] font-semibold text-[#D94F1E] flex items-center gap-1">
                  <XCircle className="w-3.5 h-3.5" />
                  <span>第 2 层校验拦截（缺料可在右侧沙盘点击补料）</span>
                </div>
                {validation.layer2.errors.map((e, i) => (
                  <div key={i} className="text-[11px] text-[#18191B]">
                    <span className="font-mono-num font-semibold text-[#D94F1E]">[{e.cid}]</span> {e.message}
                    {e.suggestion && <div className="text-[#5F6268] ml-2 text-[10.5px]">→ {e.suggestion}</div>}
                  </div>
                ))}
                <div className="flex flex-wrap gap-1 pt-0.5">
                  {conservation.map((c) => (
                    <span
                      key={c.material_id}
                      className={`px-1.5 py-0.5 rounded-[2px] font-mono-num text-[10px] ${
                        c.ok
                          ? 'bg-[#FFFFFF] text-[#5F6268]'
                          : 'bg-[#D94F1E]/15 text-[#D94F1E] font-semibold'
                      }`}
                    >
                      {c.material_id}: {c.total_supply}/{c.total_demand}
                      {c.deficit > 0 ? ` (-${c.deficit})` : ''}
                    </span>
                  ))}
                </div>
              </div>
            )}

            {validation.layer3.status === 'fail' && (
              <div className="space-y-1.5">
                <div className="flex items-center justify-between">
                  <div className="text-[11px] font-semibold text-[#D94F1E] flex items-center gap-1">
                    <Wrench className="w-3.5 h-3.5" />
                    <span>CP-SAT 最小冲突核心</span>
                  </div>
                  <span className="font-mono-num text-[10px] text-[#D94F1E]">
                    {validation.layer3.conflict_core.length} 项冲突约束
                  </span>
                </div>
                <div className="flex flex-wrap gap-1">
                  {validation.layer3.conflict_core.map((c) => (
                    <span
                      key={c.cid}
                      className="px-1.5 py-0.5 bg-[#FFFFFF] rounded-[2px] text-[10.5px] font-mono-num text-[#18191B]"
                    >
                      <strong className="text-[#D94F1E]">{c.cid}</strong> · {c.desc.replace(`${c.cid}: `, '')}
                    </span>
                  ))}
                </div>
                <div className="pt-1 border-t border-[#D94F1E]/20 flex flex-wrap gap-1.5">
                  {validation.layer3.relaxation_options.map((opt) => (
                    <button
                      key={opt.action_id}
                      type="button"
                      disabled={loading}
                      onClick={() => onRelax(opt)}
                      className="px-2 py-1 bg-[#FFFFFF] hover:bg-[#18191B] hover:text-[#F5F3EE] text-[#18191B] border border-[#18191B] rounded-[3px] text-[10.5px] font-medium transition-colors cursor-pointer disabled:opacity-50"
                    >
                      {opt.label}
                    </button>
                  ))}
                </div>
              </div>
            )}
          </div>
        )}

        {/* TAB 1: JSON Inspector & Inline Editor */}
        {tab === 'json' && !editingJson && (
          <div className="space-y-2">
            {lastJson.operations && lastJson.operations.length > 0 && (
              <div className="flex flex-wrap gap-1">
                {lastJson.operations.map((op, i) => {
                  const cid = String(op.cid || `C${i + 1}`)
                  const opType = String(op.op_type || '')
                  const isConflict = validation.layer3.conflict_core.some((c) => c.cid === cid)
                  return (
                    <span
                      key={`${cid}-${i}`}
                      className={`px-1.5 py-0.5 rounded-[2px] font-mono-num text-[10px] ${
                        isConflict
                          ? 'bg-[#D94F1E]/15 text-[#D94F1E] font-semibold'
                          : 'bg-[#F5F3EE] text-[#18191B]'
                      }`}
                    >
                      <strong>{cid}</strong> · {opType}
                    </span>
                  )
                })}
              </div>
            )}
            <div className="bg-[#F5F3EE]/65 rounded-[3px] p-2 font-mono-num text-[10.5px]">
              {renderJsonHighlighted(lastJson)}
            </div>
          </div>
        )}

        {tab === 'json' && editingJson && (
          <div className="space-y-1.5">
            <textarea
              value={jsonDraft}
              onChange={(e) => {
                setJsonDraft(e.target.value)
                if (jsonParseError) setJsonParseError(null)
              }}
              spellCheck={false}
              className="w-full h-[112px] p-2 font-mono-num text-[11px] leading-snug bg-[#F5F3EE]/60 border border-[#DEDBD4] rounded-[3px] focus:outline-none focus:bg-[#FFFFFF] focus:border-[#1D5CE5]"
            />

            <div className="text-[9.5px] font-mono-num text-[#8C8F94] leading-tight">
              支持 op_type：RUSH_ORDER_INSERT · DUE_DATE_OR_PRIORITY_UPDATE · MATERIAL_SUPPLY_UPDATE ·
              KITTING_PRIORITY_ALLOCATION · MACHINE_UNAVAILABLE · MACHINE_ASSIGNMENT_RULE ·
              OBJECTIVE_OR_EPSILON_UPDATE
            </div>

            <div className="flex items-center justify-between gap-2 pt-1 border-t border-[#ECE9E2]">
              <label className="flex items-center gap-1.5 text-[11px] text-[#5F6268] cursor-pointer select-none">
                <input
                  type="checkbox"
                  checked={jsonResetFirst}
                  onChange={(e) => setJsonResetFirst(e.target.checked)}
                  className="accent-[#18191B] cursor-pointer"
                />
                <span>以初始基线重放</span>
                <span className="text-[10px] text-[#8C8F94]">（不勾选则在当前车间叠加，可能重复插单）</span>
              </label>

              <button
                type="button"
                disabled={loading}
                onClick={() => void handleSubmitDraftJson()}
                className="px-2.5 py-1 bg-[#1D5CE5] hover:bg-[#174BBF] text-white rounded-[3px] text-[11px] font-medium flex items-center gap-1 shrink-0 cursor-pointer disabled:opacity-50"
              >
                <Play className="w-3 h-3 fill-current" />
                <span>校验并重排</span>
              </button>
            </div>

            {jsonParseError && (
              <div className="px-2 py-1 bg-[#D94F1E]/10 rounded-[3px] text-[11px] font-mono-num text-[#D94F1E]">
                {jsonParseError}
              </div>
            )}
          </div>
        )}

        {/* TAB 2: Bi-Objective & Epsilon-Constraint Pareto Tradeoff */}
        {tab === 'epsilon' && (
          <div className="space-y-2.5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-1.5">
                <button
                  type="button"
                  onClick={() => setObjMode('WEIGHTED_SUM')}
                  className={`px-2 py-1 text-[10.5px] rounded-[3px] cursor-pointer ${
                    objMode === 'WEIGHTED_SUM'
                      ? 'bg-[#18191B] text-[#F5F3EE]'
                      : 'bg-[#F5F3EE] text-[#5F6268]'
                  }`}
                >
                  加权和 (α·Cmax + β·ΣwᵢTᵢ)
                </button>
                <button
                  type="button"
                  onClick={() => setObjMode('EPSILON_CONSTRAINT')}
                  className={`px-2 py-1 text-[10.5px] rounded-[3px] cursor-pointer ${
                    objMode === 'EPSILON_CONSTRAINT'
                      ? 'bg-[#18191B] text-[#F5F3EE]'
                      : 'bg-[#F5F3EE] text-[#5F6268]'
                  }`}
                >
                  ε-约束 (Cmax ≤ ε)
                </button>
              </div>
            </div>

            {objMode === 'EPSILON_CONSTRAINT' ? (
              <div className="space-y-1">
                <div className="flex items-center justify-between text-[11px]">
                  <span className="text-[#5F6268]">完工时间上限 ε (makespan_ub)</span>
                  <span className="font-mono-num font-semibold text-[#18191B]">Cmax ≤ {epsUb}</span>
                </div>
                <div className="flex items-center gap-2">
                  <span className="font-mono-num text-[10px] text-[#8C8F94]">{sliderMin}</span>
                  <input
                    type="range"
                    min={sliderMin}
                    max={sliderMax}
                    value={epsUb}
                    onChange={(e) => setEpsUb(Number(e.target.value))}
                    className="flex-1 accent-[#1D5CE5] cursor-pointer"
                  />
                  <span className="font-mono-num text-[10px] text-[#8C8F94]">{sliderMax}</span>
                  <button
                    type="button"
                    disabled={loading}
                    onClick={() =>
                      onUpdateObjective({
                        mode: 'EPSILON_CONSTRAINT',
                        alpha,
                        beta,
                        makespan_ub: epsUb,
                      })
                    }
                    className="px-2.5 py-1 bg-[#1D5CE5] text-white rounded-[3px] text-[10.5px] cursor-pointer disabled:opacity-50 shrink-0"
                  >
                    应用 ε={epsUb}
                  </button>
                </div>
              </div>
            ) : (
              <div className="flex items-end gap-2">
                <div>
                  <label className="block text-[10px] text-[#5F6268] mb-0.5">α (Cmax)</label>
                  <input
                    type="number"
                    min={0}
                    max={10}
                    value={alpha}
                    onChange={(e) => setAlpha(Number(e.target.value))}
                    className="w-16 px-2 py-1 text-[11.5px] font-mono-num border border-[#DEDBD4] rounded-[3px]"
                  />
                </div>
                <div>
                  <label className="block text-[10px] text-[#5F6268] mb-0.5">β (拖期)</label>
                  <input
                    type="number"
                    min={0}
                    max={10}
                    value={beta}
                    onChange={(e) => setBeta(Number(e.target.value))}
                    className="w-16 px-2 py-1 text-[11.5px] font-mono-num border border-[#DEDBD4] rounded-[3px]"
                  />
                </div>
                <button
                  type="button"
                  disabled={loading}
                  onClick={() =>
                    onUpdateObjective({
                      mode: 'WEIGHTED_SUM',
                      alpha,
                      beta,
                      makespan_ub: null,
                    })
                  }
                  className="px-3 py-1 bg-[#1D5CE5] text-white rounded-[3px] text-[11px] cursor-pointer disabled:opacity-50"
                >
                  应用权重重排
                </button>
              </div>
            )}

            {/* Full-width Pareto Frontier Chart */}
            <div className="bg-[#F5F3EE]/65 rounded-[3px] p-2 border-t border-[#ECE9E2]">
              <div className="text-[10px] font-medium text-[#5F6268] mb-1 flex justify-between">
                <span>帕累托前沿（点击节点可切换对应 ε-约束解）</span>
                <span className="font-mono-num">{paretoPoints.length} 个非劣点</span>
              </div>
              <ParetoMiniChart
                points={paretoPoints}
                currentCmax={solution.makespan}
                currentWt={solution.weighted_tardiness}
                onPickUb={(ub) => {
                  setObjMode('EPSILON_CONSTRAINT')
                  setEpsUb(ub)
                  onUpdateObjective({ mode: 'EPSILON_CONSTRAINT', alpha, beta, makespan_ub: ub })
                }}
              />
            </div>
          </div>
        )}

        {/* TAB 3: Self-Correction Trace & Job Metrics */}
        {tab === 'jobs' && (
          <div className="space-y-2.5">
            {/* Retry Trace Timeline */}
            <div className="space-y-1">
              <div className="flex items-center justify-between text-[10px] font-semibold uppercase tracking-wider text-[#5F6268]">
                <span>纠错与校验轨迹</span>
                <span className="font-mono-num">{retryTrace.length} 步</span>
              </div>
              {retryTrace.length === 0 ? (
                <div className="text-[11px] text-[#8C8F94] py-1.5 bg-[#F5F3EE]/60 px-2 rounded-[3px]">
                  本次操作非自然语言解析，无纠错轨迹
                </div>
              ) : (
                <div className="space-y-1 bg-[#F5F3EE]/60 rounded-[3px] p-2">
                  {retryTrace.map((item) => (
                    <div
                      key={`${item.round}-${item.source}-${item.status}`}
                      className="text-[10.5px] border-b border-[#ECE9E2] last:border-b-0 pb-1 last:pb-0 space-y-0.5"
                    >
                      <div className="flex items-center justify-between gap-1.5 font-mono-num">
                        <div className="flex items-center gap-1.5 min-w-0">
                          <span className="px-1 py-0.2 bg-[#18191B] text-[#F5F3EE] rounded-[2px] text-[9.5px] font-semibold">
                            R{item.round}
                          </span>
                          <span className="text-[#5F6268] truncate">{item.source}</span>
                        </div>
                        <span className={`px-1.5 py-0.2 rounded-[2px] text-[9.5px] font-semibold shrink-0 ${traceStatusStyle(item.status)}`}>
                          {item.status}
                        </span>
                      </div>
                      {item.errors.length > 0 && (
                        <div className="text-[#D94F1E] font-mono-num text-[10px] pl-1">
                          {item.errors.map((e, idx) => (
                            <div key={idx}>
                              [{e.cid}] {e.code}: {e.message}
                            </div>
                          ))}
                        </div>
                      )}
                      {item.fixed_summary && (
                        <div className="text-[#16794F] text-[10.5px] pl-1">→ {item.fixed_summary}</div>
                      )}
                    </div>
                  ))}
                </div>
              )}
            </div>

            {/* Job Metrics Table */}
            <div className="border-t border-[#ECE9E2] pt-2">
              <table className="w-full text-[10.5px] border-collapse">
                <thead className="bg-[#F5F3EE] text-[#5F6268]">
                  <tr className="border-b border-[#DEDBD4]">
                    <th className="text-left px-1.5 py-1 font-medium">工件</th>
                    <th className="text-right px-1.5 py-1 font-medium">w</th>
                    <th className="text-right px-1.5 py-1 font-medium">交期</th>
                    <th className="text-right px-1.5 py-1 font-medium">完工</th>
                    <th className="text-right px-1.5 py-1 font-medium">w·T</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#ECE9E2] font-mono-num">
                  {solution.job_metrics.map((jm: JobMetric) => (
                    <tr key={jm.job_id}>
                      <td className="px-1.5 py-0.5 font-sans">
                        <span className={`font-mono-num font-semibold ${jm.urgent ? 'text-[#1D5CE5]' : 'text-[#18191B]'}`}>
                          {jm.job_id}
                        </span>{' '}
                        <span className="text-[#5F6268] text-[10px]">{jm.name}</span>
                      </td>
                      <td className="text-right px-1.5 py-0.5">{jm.weight}</td>
                      <td className="text-right px-1.5 py-0.5">{jm.due_date}</td>
                      <td className="text-right px-1.5 py-0.5">{jm.completion}</td>
                      <td className={`text-right px-1.5 py-0.5 ${jm.tardiness > 0 ? 'text-[#D94F1E] font-semibold' : 'text-[#16794F]'}`}>
                        {jm.weight * jm.tardiness}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            {/* Recent 5 History */}
            {history.length > 0 && (
              <div className="border-t border-[#ECE9E2] pt-1.5 space-y-1">
                <div className="text-[10px] font-semibold uppercase tracking-wider text-[#5F6268]">
                  最近 5 次操作
                </div>
                {history.slice(0, 5).map((h) => (
                  <div key={h.id} className="flex items-center justify-between gap-2 text-[10px] font-mono-num">
                    <span className="text-[#5F6268] shrink-0">{h.time}</span>
                    <span className="font-sans text-[#18191B] truncate flex-1">{h.summary}</span>
                    <span className={h.status === 'OPTIMAL' || h.status === 'FEASIBLE' ? 'text-[#16794F]' : 'text-[#D94F1E]'}>
                      {h.status}
                    </span>
                  </div>
                ))}
              </div>
            )}
          </div>
        )}
      </div>
    </section>
  )
}

function ParetoMiniChart({
  points,
  currentCmax,
  currentWt,
  onPickUb,
}: {
  points: ParetoPoint[]
  currentCmax: number | null
  currentWt: number | null
  onPickUb: (ub: number) => void
}) {
  if (!points.length) {
    return (
      <div className="h-[118px] flex items-center justify-center text-[10.5px] text-[#8C8F94]">
        当前无可行帕累托点
      </div>
    )
  }

  const w = 360
  const h = 118
  const padL = 32
  const padR = 24
  const padT = 18
  const padB = 20

  const xs = points.map((p) => p.makespan)
  const ys = points.map((p) => p.weighted_tardiness)
  const xMin = Math.min(...xs) - 0.8
  const xMax = Math.max(...xs) + 0.8
  const yMin = 0
  const yMax = Math.max(5, ...ys) + 4

  const mapX = (v: number) => padL + ((v - xMin) / Math.max(1, xMax - xMin)) * (w - padL - padR)
  const mapY = (v: number) => h - padB - ((v - yMin) / Math.max(1, yMax - yMin)) * (h - padT - padB)

  const pathD = points
    .map((p, idx) => `${idx === 0 ? 'M' : 'L'} ${mapX(p.makespan).toFixed(1)} ${mapY(p.weighted_tardiness).toFixed(1)}`)
    .join(' ')

  return (
    <svg viewBox={`0 0 ${w} ${h}`} className="w-full h-[118px] overflow-visible">
      <line x1={padL} y1={h - padB} x2={w - padR} y2={h - padB} stroke="#DEDBD4" strokeWidth={1} />
      <line x1={padL} y1={padT} x2={padL} y2={h - padB} stroke="#DEDBD4" strokeWidth={1} />
      <path d={pathD} fill="none" stroke="#18191B" strokeWidth={1.3} strokeDasharray="3 2" />
      {points.map((p, i) => {
        const cx = mapX(p.makespan)
        const cy = mapY(p.weighted_tardiness)
        const isCurrent = p.makespan === currentCmax && p.weighted_tardiness === currentWt
        return (
          <g key={i} className="cursor-pointer" onClick={() => onPickUb(p.makespan_ub)}>
            <circle
              cx={cx}
              cy={cy}
              r={isCurrent ? 5 : 3.6}
              fill={isCurrent ? '#1D5CE5' : '#16794F'}
              stroke="#FFFFFF"
              strokeWidth={1.2}
            />
            <text
              x={cx}
              y={cy - 8}
              textAnchor="middle"
              className="font-mono-num"
              fontSize="9"
              fontWeight={isCurrent ? 700 : 500}
              fill={isCurrent ? '#1D5CE5' : '#18191B'}
            >
              ({p.makespan},{p.weighted_tardiness})
            </text>
          </g>
        )
      })}
      <text x={padL - 5} y={padT + 4} textAnchor="end" fontSize="8.5" fill="#8C8F94" className="font-mono-num">
        {yMax}
      </text>
      <text x={padL - 5} y={h - padB} textAnchor="end" fontSize="8.5" fill="#8C8F94" className="font-mono-num">
        0
      </text>
      <text x={w - padR} y={h - 5} textAnchor="end" fontSize="8.5" fill="#5F6268" className="font-mono-num">
        Cmax →
      </text>
    </svg>
  )
}
