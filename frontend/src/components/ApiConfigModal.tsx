import React, { useState } from 'react'
import { Eye, EyeOff, X } from 'lucide-react'
import type { LlmConfig } from '../types'

interface ApiConfigModalProps {
  open: boolean
  config: LlmConfig
  onSave: (cfg: LlmConfig) => void
  onClose: () => void
}

const PRESET_PROVIDERS = [
  { label: 'DeepSeek', base_url: 'https://api.deepseek.com/v1', model: 'deepseek-chat' },
  { label: 'OpenAI', base_url: 'https://api.openai.com/v1', model: 'gpt-4o-mini' },
  { label: 'Qwen (DashScope)', base_url: 'https://dashscope.aliyuncs.com/compatible-mode/v1', model: 'qwen-plus' },
]

export const ApiConfigModal: React.FC<ApiConfigModalProps> = ({
  open,
  config,
  onSave,
  onClose,
}) => {
  const [draft, setDraft] = useState<LlmConfig>(config)
  const [showKey, setShowKey] = useState(false)

  if (!open) return null

  return (
    <div className="fixed inset-0 z-50 bg-black/30 flex items-center justify-center p-4">
      <div className="bg-[#FFFFFF] border border-[#C5C1B7] rounded-[4px] w-full max-w-[460px] shadow-xl">
        <div className="flex items-center justify-between px-4 py-3 border-b border-[#DEDBD4]">
          <div>
            <h2 className="text-[14px] font-semibold text-[#18191B]">大模型 API 配置（OpenAI 兼容）</h2>
            <p className="text-[11px] text-[#5F6268] mt-0.5">
              未填写 API Key 时自动启用本地离线中文规则解析器，确保零配置稳定演示。
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="p-1 text-[#5F6268] hover:text-[#18191B] cursor-pointer"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="p-4 space-y-3">
          <div className="flex items-center gap-1.5 flex-wrap">
            <span className="text-[11px] text-[#5F6268] mr-1">快捷填充：</span>
            {PRESET_PROVIDERS.map((p) => (
              <button
                key={p.label}
                type="button"
                onClick={() => setDraft((d) => ({ ...d, base_url: p.base_url, model: p.model }))}
                className="px-2 py-0.5 text-[11px] font-mono-num border border-[#DEDBD4] bg-[#F5F3EE] hover:border-[#18191B] rounded-[3px] cursor-pointer"
              >
                {p.label}
              </button>
            ))}
          </div>

          <div>
            <label className="block text-[11px] font-medium text-[#5F6268] mb-1">Base URL</label>
            <input
              type="text"
              value={draft.base_url}
              onChange={(e) => setDraft({ ...draft, base_url: e.target.value })}
              placeholder="https://api.deepseek.com/v1"
              className="w-full px-2.5 py-1.5 text-[12px] font-mono-num border border-[#DEDBD4] rounded-[3px] focus:outline-none focus:border-[#1D5CE5]"
            />
          </div>

          <div>
            <label className="block text-[11px] font-medium text-[#5F6268] mb-1">Model</label>
            <input
              type="text"
              value={draft.model}
              onChange={(e) => setDraft({ ...draft, model: e.target.value })}
              placeholder="deepseek-chat"
              className="w-full px-2.5 py-1.5 text-[12px] font-mono-num border border-[#DEDBD4] rounded-[3px] focus:outline-none focus:border-[#1D5CE5]"
            />
          </div>

          <div>
            <label className="block text-[11px] font-medium text-[#5F6268] mb-1">API Key（仅保存在当前浏览器本地）</label>
            <div className="relative">
              <input
                type={showKey ? 'text' : 'password'}
                value={draft.api_key}
                onChange={(e) => setDraft({ ...draft, api_key: e.target.value })}
                placeholder="sk-...（留空使用离线规则解析器）"
                className="w-full px-2.5 py-1.5 pr-8 text-[12px] font-mono-num border border-[#DEDBD4] rounded-[3px] focus:outline-none focus:border-[#1D5CE5]"
              />
              <button
                type="button"
                onClick={() => setShowKey((s) => !s)}
                className="absolute right-2 top-1/2 -translate-y-1/2 text-[#5F6268] hover:text-[#18191B] cursor-pointer"
              >
                {showKey ? <EyeOff className="w-3.5 h-3.5" /> : <Eye className="w-3.5 h-3.5" />}
              </button>
            </div>
          </div>
        </div>

        <div className="px-4 py-3 border-t border-[#DEDBD4] bg-[#F5F3EE] flex items-center justify-between">
          <button
            type="button"
            onClick={() => {
              const cleared = { base_url: 'https://api.deepseek.com/v1', model: 'deepseek-chat', api_key: '' }
              setDraft(cleared)
              onSave(cleared)
              onClose()
            }}
            className="text-[11px] text-[#5F6268] hover:text-[#D94F1E] cursor-pointer"
          >
            清空 Key（切回离线解析）
          </button>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={onClose}
              className="px-3 py-1 text-[12px] border border-[#DEDBD4] bg-[#FFFFFF] rounded-[3px] cursor-pointer"
            >
              取消
            </button>
            <button
              type="button"
              onClick={() => {
                onSave(draft)
                onClose()
              }}
              className="px-3 py-1 text-[12px] bg-[#18191B] text-[#F5F3EE] rounded-[3px] cursor-pointer"
            >
              保存配置
            </button>
          </div>
        </div>
      </div>
    </div>
  )
}
