import React from 'react'
import type {
  ConservationItem,
  RetryTraceItem,
  ShopState,
  SolutionData,
  ValidationState,
} from '../types'

interface KpiStripProps {
  baseline: SolutionData
  solution: SolutionData
  state: ShopState
  conservation: ConservationItem[]
  validation: ValidationState
  retryTrace: RetryTraceItem[]
}

function formatDelta(curr: number | null, base: number | null): { text: string; tone: string } {
  if (curr === null || base === null) return { text: '未出解', tone: 'text-[#8C8F94]' }
  const d = curr - base
  if (d === 0) return { text: 'Δ 0（持平基线）', tone: 'text-[#5F6268]' }
  if (d > 0) return { text: `Δ +${d}`, tone: 'text-[#D94F1E]' }
  return { text: `Δ ${d}（优于基线）`, tone: 'text-[#16794F]' }
}

function dotColor(status: string): string {
  if (status === 'pass') return 'bg-[#16794F]'
  if (status === 'fail' || status === 'bypassed') return 'bg-[#D94F1E]'
  return 'bg-[#8C8F94]'
}

export const KpiStrip: React.FC<KpiStripProps> = ({
  baseline,
  solution,
  state,
  conservation,
  validation,
  retryTrace,
}) => {
  const dc = formatDelta(solution.makespan, baseline.makespan)
  const dw = formatDelta(solution.weighted_tardiness, baseline.weighted_tardiness)

  const statusTone =
    solution.status === 'OPTIMAL' || solution.status === 'FEASIBLE'
      ? 'text-[#16794F] bg-[#16794F]/10 border-[#16794F]/30'
      : 'text-[#D94F1E] bg-[#D94F1E]/10 border-[#D94F1E]/30'

  const okMaterials = conservation.filter((c) => c.ok).length
  const totalMaterials = conservation.length
  const deficitItems = conservation.filter((c) => !c.ok)
  const delayedKitOps = solution.schedule.filter((s) => s.kit_ready > 0).length
  const auditViolations = solution.audit?.violation_count ?? 0

  const repairRounds = retryTrace.filter(
    (t) =>
      t.round >= 2 &&
      !t.status.startsWith('SOLVED_') &&
      !t.status.startsWith('HANDOFF_')
  ).length

  return (
    <div className="grid grid-cols-2 lg:grid-cols-5 bg-[#FFFFFF] border border-[#DEDBD4] rounded-[4px] divide-y lg:divide-y-0 lg:divide-x divide-[#DEDBD4]">
      {/* KPI 1: Cmax */}
      <div className="px-3 py-2 flex flex-col justify-between">
        <div className="text-[10px] uppercase tracking-wider text-[#5F6268] font-medium">
          最大完工时间 Cmax
        </div>
        <div className="flex items-baseline justify-between mt-1 gap-1.5">
          <span className="font-mono-num text-[22px] font-semibold leading-none text-[#18191B]">
            {solution.makespan !== null ? solution.makespan : '—'}
          </span>
          <span className={`font-mono-num text-[11px] font-medium truncate ${dc.tone}`}>{dc.text}</span>
        </div>
      </div>

      {/* KPI 2: Weighted Tardiness */}
      <div className="px-3 py-2 flex flex-col justify-between">
        <div className="text-[10px] uppercase tracking-wider text-[#5F6268] font-medium">
          加权总拖期 ΣwᵢTᵢ
        </div>
        <div className="flex items-baseline justify-between mt-1 gap-1.5">
          <span className="font-mono-num text-[22px] font-semibold leading-none text-[#18191B]">
            {solution.weighted_tardiness !== null ? solution.weighted_tardiness : '—'}
          </span>
          <span className={`font-mono-num text-[11px] font-medium truncate ${dw.tone}`}>{dw.text}</span>
        </div>
      </div>

      {/* KPI 3: Kitting & Conservation */}
      <div className="px-3 py-2 flex flex-col justify-between">
        <div className="text-[10px] uppercase tracking-wider text-[#5F6268] font-medium">
          齐套与守恒状态
        </div>
        <div className="flex items-baseline justify-between mt-1 gap-1.5">
          <span
            className={`font-mono-num text-[13px] font-semibold leading-tight ${
              deficitItems.length === 0 ? 'text-[#16794F]' : 'text-[#D94F1E]'
            }`}
          >
            {deficitItems.length === 0
              ? `守恒 ${okMaterials}/${totalMaterials} 满足`
              : `缺 ${deficitItems.map((d) => `${d.material_id}(-${d.deficit})`).join(',')}`}
          </span>
          <span className="font-mono-num text-[11px] text-[#5F6268] shrink-0">
            等料工序 {delayedKitOps}
          </span>
        </div>
      </div>

      {/* KPI 4: 3-Layer Validation & Self-Correction Rounds */}
      <div className="px-3 py-2 flex flex-col justify-between">
        <div className="text-[10px] uppercase tracking-wider text-[#5F6268] font-medium">
          三层校验与自纠错
        </div>
        <div className="flex items-center justify-between mt-1 gap-2">
          <div className="flex items-center gap-2 font-mono-num text-[11px] text-[#18191B]">
            <span className="flex items-center gap-1">
              <span className={`w-2 h-2 rounded-full ${dotColor(validation.layer1.status)}`} />
              L1
            </span>
            <span className="flex items-center gap-1">
              <span className={`w-2 h-2 rounded-full ${dotColor(validation.layer2.status)}`} />
              L2
            </span>
            <span className="flex items-center gap-1">
              <span className={`w-2 h-2 rounded-full ${dotColor(validation.layer3.status)}`} />
              L3
            </span>
          </div>
          <span
            className={`font-mono-num text-[11px] font-semibold ${
              repairRounds > 0 ? 'text-[#1D5CE5]' : 'text-[#5F6268]'
            }`}
          >
            自纠错 {Math.max(0, repairRounds)} 轮
          </span>
        </div>
      </div>

      {/* KPI 5: Solver Engine Timing & Audit */}
      <div className="px-3 py-2 flex flex-col justify-between col-span-2 lg:col-span-1">
        <div className="flex items-center justify-between gap-1">
          <span className="text-[10px] uppercase tracking-wider text-[#5F6268] font-medium">
            求解引擎耗时
          </span>
          <span className={`font-mono-num text-[10px] ${auditViolations === 0 ? 'text-[#16794F]' : 'text-[#D94F1E]'}`}>
            审计 {auditViolations} 违约
          </span>
        </div>
        <div className="flex items-center justify-between mt-1 gap-1.5">
          <div className="flex items-center gap-1.5">
            <span className={`font-mono-num text-[10px] font-semibold px-1.5 py-0.5 rounded-[2px] border ${statusTone}`}>
              {solution.status}
            </span>
            <span className="font-mono-num text-[13px] font-semibold text-[#18191B]">
              {solution.solve_time_ms}ms
            </span>
          </div>
          <span className="font-mono-num text-[10px] text-[#5F6268] truncate">
            {state.objective.mode === 'EPSILON_CONSTRAINT'
              ? `ε≤${state.objective.makespan_ub}`
              : `α=${state.objective.alpha},β=${state.objective.beta}`}
          </span>
        </div>
      </div>
    </div>
  )
}
