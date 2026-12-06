import React from 'react'
import { KeyRound, RotateCcw, SlidersHorizontal } from 'lucide-react'
import type { CollabMode } from '../types'

interface HeaderBarProps {
  engineAvailable: string
  parserMode: string
  collabMode: CollabMode
  hasApiKey: boolean
  loading: boolean
  onSwitchMode: (mode: CollabMode) => void
  onOpenApiModal: () => void
  onReset: () => void
}

const PARSER_LABELS: Record<string, string> = {
  baseline: '初始基线',
  llm_api: 'LLM API',
  offline_rule_parser: '离线规则',
  offline_rule_repair: '离线自纠错',
  direct_rule_baseline: '直接映射',
  structured_input: '手工 JSON',
  manual_json: '手工 JSON',
  sandbox_interaction: '沙盘交互',
  human_relaxation: '人工松弛',
  interactive_control: '目标滑块',
}

const MODE_OPTIONS: Array<{ id: CollabMode; label: string; hint: string }> = [
  { id: 'human_in_loop', label: '人机协同', hint: 'LLM/规则 + 三层校验 + 自纠错 + CP-SAT' },
  { id: 'pure_solver', label: '纯求解器', hint: '金标准 CP-SAT（无外部 LLM）' },
  { id: 'pure_llm', label: '纯LLM对照', hint: '绕过校验直接启发式排程对照' },
]

export const HeaderBar: React.FC<HeaderBarProps> = ({
  engineAvailable,
  parserMode,
  collabMode,
  hasApiKey,
  loading,
  onSwitchMode,
  onOpenApiModal,
  onReset,
}) => {
  const isOrtools = engineAvailable === 'ortools_cpsat'

  return (
    <header className="h-[52px] shrink-0 bg-[#FFFFFF] border-b border-[#DEDBD4] px-4 flex items-center justify-between gap-3">
      <div className="flex items-center gap-2.5 min-w-0">
        <span className="font-mono-num text-[11px] font-semibold tracking-wider uppercase px-2 py-0.5 bg-[#18191B] text-[#F5F3EE] rounded-[3px] shrink-0">
          FJSP·KIT
        </span>
        <h1 className="text-[14px] font-semibold tracking-tight text-[#18191B] truncate">
          物料齐套 · LLM 人机协同调度工作台
        </h1>

        <div
          className="hidden sm:flex items-center gap-1.5 px-2 py-0.5 border border-[#DEDBD4] rounded-[3px] bg-[#F5F3EE] text-[11px] font-mono-num shrink-0"
          title={isOrtools ? 'Google OR-Tools CP-SAT 真实求解引擎' : '内置回退引擎'}
        >
          <span
            className={`w-1.5 h-1.5 rounded-full ${
              isOrtools ? 'bg-[#16794F]' : 'bg-[#D94F1E]'
            }`}
          />
          <span className="text-[#18191B] font-medium">
            {isOrtools ? 'OR-Tools CP-SAT' : 'Builtin Fallback'}
          </span>
        </div>

        <div className="hidden lg:flex items-center gap-1 px-2 py-0.5 border border-[#DEDBD4] rounded-[3px] bg-[#FFFFFF] text-[11px] font-mono-num text-[#5F6268] shrink-0">
          <SlidersHorizontal className="w-3 h-3 text-[#5F6268]" />
          <span>{PARSER_LABELS[parserMode] || parserMode}</span>
        </div>
      </div>

      <div className="flex items-center gap-2 shrink-0">
        <div className="flex items-center bg-[#ECE9E2] p-0.5 rounded-[4px] border border-[#DEDBD4]">
          {MODE_OPTIONS.map((opt) => {
            const active = collabMode === opt.id
            return (
              <button
                key={opt.id}
                type="button"
                disabled={loading}
                title={opt.hint}
                onClick={() => onSwitchMode(opt.id)}
                className={`px-2 py-1 text-[11px] font-medium rounded-[3px] transition-colors cursor-pointer whitespace-nowrap ${
                  active
                    ? opt.id === 'pure_llm'
                      ? 'bg-[#D94F1E] text-white'
                      : 'bg-[#FFFFFF] text-[#18191B] shadow-[0_1px_1px_rgba(0,0,0,0.06)]'
                    : 'text-[#5F6268] hover:text-[#18191B]'
                }`}
              >
                {opt.label}
              </button>
            )
          })}
        </div>

        <button
          type="button"
          onClick={onOpenApiModal}
          className="flex items-center gap-1.5 px-2.5 py-1 text-[11px] font-medium border border-[#DEDBD4] rounded-[3px] bg-[#FFFFFF] hover:bg-[#F5F3EE] text-[#18191B] transition-colors cursor-pointer whitespace-nowrap"
        >
          <span
            className={`w-1.5 h-1.5 rounded-full ${
              hasApiKey ? 'bg-[#16794F]' : 'bg-[#8C8F94]'
            }`}
          />
          <KeyRound className="w-3 h-3" />
          <span>API 配置</span>
        </button>

        <button
          type="button"
          disabled={loading}
          onClick={onReset}
          className="flex items-center gap-1 px-2.5 py-1 text-[11px] font-medium border border-[#18191B] rounded-[3px] bg-[#18191B] hover:bg-[#2C2E33] text-[#F5F3EE] transition-colors cursor-pointer disabled:opacity-50 whitespace-nowrap"
        >
          <RotateCcw className="w-3 h-3" />
          <span>重置基线</span>
        </button>
      </div>
    </header>
  )
}
