import React from 'react'
import { AlertTriangle, Play, Sparkles } from 'lucide-react'
import type { ScenarioPreset, SolutionData } from '../types'

interface CommandPanelProps {
  inputText: string
  resetFirst: boolean
  activePresetId: string | null
  presets: ScenarioPreset[]
  explanation: string
  warning: string | null
  solution: SolutionData
  loading: boolean
  onInputChange: (val: string) => void
  onResetFirstChange: (val: boolean) => void
  onSubmit: () => void
  onSelectPreset: (preset: ScenarioPreset) => void
}

export const CommandPanel: React.FC<CommandPanelProps> = ({
  inputText,
  resetFirst,
  activePresetId,
  presets,
  explanation,
  warning,
  solution,
  loading,
  onInputChange,
  onResetFirstChange,
  onSubmit,
  onSelectPreset,
}) => {
  const isConflictOrError =
    solution.status === 'INFEASIBLE' ||
    solution.status === 'BLOCKED_LAYER2' ||
    solution.status === 'UNVERIFIED_HEURISTIC'

  return (
    <section className="h-full flex flex-col min-h-0 bg-[#FFFFFF] border border-[#DEDBD4] rounded-[4px]">
      {/* Card Header */}
      <div className="shrink-0 px-3 py-2 border-b border-[#ECE9E2] flex items-center justify-between gap-2">
        <div className="flex items-center gap-1.5 min-w-0">
          <Sparkles className="w-3.5 h-3.5 text-[#18191B] shrink-0" />
          <span className="text-[12px] font-semibold text-[#18191B] truncate">调度指令与预设场景</span>
        </div>
        <label className="flex items-center gap-1.5 text-[11px] text-[#5F6268] cursor-pointer select-none shrink-0">
          <input
            type="checkbox"
            checked={resetFirst}
            onChange={(e) => onResetFirstChange(e.target.checked)}
            className="accent-[#18191B] cursor-pointer"
          />
          <span>先重置基线</span>
        </label>
      </div>

      {/* Card Body */}
      <div className="flex-1 min-h-0 overflow-y-auto p-2.5 flex flex-col gap-2">
        {/* S1-S6 Preset Chips (2x3 compact grid) */}
        <div className="grid grid-cols-3 gap-1.5 shrink-0">
          {presets.map((preset) => {
            const active = activePresetId === preset.id
            const isS6 = preset.id === 'S6'
            return (
              <button
                key={preset.id}
                type="button"
                disabled={loading}
                title={preset.title}
                onClick={() => onSelectPreset(preset)}
                className={`px-2 py-1 rounded-[3px] border text-[11px] transition-colors cursor-pointer flex items-center gap-1 min-w-0 ${
                  active
                    ? 'bg-[#18191B] text-[#F5F3EE] border-[#18191B]'
                    : isS6
                      ? 'bg-[#1D5CE5]/[0.05] text-[#18191B] border-[#1D5CE5]/50 hover:border-[#1D5CE5]'
                      : 'bg-[#F5F3EE] text-[#18191B] border-[#DEDBD4] hover:border-[#18191B]'
                }`}
              >
                <span
                  className={`font-mono-num font-semibold shrink-0 ${
                    !active && isS6 ? 'text-[#1D5CE5]' : ''
                  }`}
                >
                  {preset.id}
                </span>
                <span
                  className={`truncate ${
                    active ? 'text-[#DEDBD4]' : isS6 ? 'text-[#1D5CE5]' : 'text-[#5F6268]'
                  }`}
                >
                  {preset.tag}
                </span>
              </button>
            )
          })}
        </div>

        {/* Input + Submit */}
        <div className="flex gap-2 items-stretch shrink-0">
          <textarea
            rows={2}
            value={inputText}
            onChange={(e) => onInputChange(e.target.value)}
            onKeyDown={(e) => {
              if ((e.metaKey || e.ctrlKey) && e.key === 'Enter') {
                e.preventDefault()
                onSubmit()
              }
            }}
            placeholder="输入中文调度扰动，如：设备 M3 在 12 到 22 期间检修，急单 J5 工序2 优先锁 R2 批次0..."
            className="flex-1 resize-none px-2 py-1.5 text-[11.5px] leading-snug bg-[#F5F3EE]/60 border border-[#DEDBD4] rounded-[3px] focus:outline-none focus:bg-[#FFFFFF] focus:border-[#1D5CE5]"
          />
          <button
            type="button"
            disabled={loading}
            onClick={onSubmit}
            className="px-3 bg-[#1D5CE5] hover:bg-[#174BBF] text-white rounded-[3px] text-[11.5px] font-medium flex items-center gap-1 shrink-0 transition-colors cursor-pointer disabled:opacity-50"
          >
            <Play className="w-3 h-3 fill-current" />
            <span>{loading ? '求解中' : '解析并重排'}</span>
          </button>
        </div>

        {/* Fallback warning */}
        {warning && (
          <div className="shrink-0 px-2 py-1 bg-[#D94F1E]/10 rounded-[3px] text-[11px] text-[#D94F1E] flex items-center gap-1.5">
            <AlertTriangle className="w-3.5 h-3.5 shrink-0" />
            <span className="truncate">{warning}</span>
          </div>
        )}

        {/* Explanation Summary (subtle tint + top hairline, scrollable inside card) */}
        <div
          className={`flex-1 min-h-0 overflow-y-auto border-t border-[#ECE9E2] pt-2 px-2 pb-1.5 rounded-[3px] text-[11.5px] leading-relaxed whitespace-pre-line ${
            isConflictOrError
              ? 'bg-[#D94F1E]/[0.05] text-[#18191B]'
              : 'bg-[#F5F3EE]/60 text-[#18191B]'
          }`}
        >
          {explanation}

          {solution.status === 'UNVERIFIED_HEURISTIC' &&
            solution.audit &&
            solution.audit.violations.length > 0 && (
              <div className="mt-2 pt-1.5 border-t border-[#D94F1E]/25 space-y-0.5">
                <div className="text-[11px] font-semibold text-[#D94F1E]">
                  数学约束审计明细（共 {solution.audit.violation_count} 项违规）：
                </div>
                <ul className="space-y-0.5 text-[10.5px] font-mono-num text-[#18191B]">
                  {solution.audit.violations.slice(0, 6).map((v, idx) => (
                    <li key={idx}>
                      · [{v.type}] {v.message}
                    </li>
                  ))}
                </ul>
              </div>
            )}
        </div>
      </div>
    </section>
  )
}
