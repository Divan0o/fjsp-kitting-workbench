import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  fetchState,
  parseAndSolve,
  perturbShop,
  relaxConstraint,
  resetWorkbench,
  updateEpsilon,
} from './api'
import { ApiConfigModal } from './components/ApiConfigModal'
import { CommandPanel } from './components/CommandPanel'
import { HeaderBar } from './components/HeaderBar'
import { KittingGantt } from './components/KittingGantt'
import { KpiStrip } from './components/KpiStrip'
import { ShopfloorSandbox } from './components/ShopfloorSandbox'
import { TimelineControls } from './components/TimelineControls'
import { TransparencyPanel } from './components/TransparencyPanel'
import type {
  CollabMode,
  LlmConfig,
  RelaxationOption,
  ScenarioPreset,
  ScheduleItem,
  WorkbenchSnapshot,
} from './types'

const LLM_CFG_STORAGE_KEY = 'fjsp_kitting_llm_cfg_v1'

function loadStoredLlmConfig(): LlmConfig {
  try {
    const raw = localStorage.getItem(LLM_CFG_STORAGE_KEY)
    if (raw) {
      const parsed = JSON.parse(raw)
      return {
        base_url: parsed.base_url || 'https://api.deepseek.com/v1',
        model: parsed.model || 'deepseek-chat',
        api_key: parsed.api_key || '',
      }
    }
  } catch {
    // ignore storage read error
  }
  return {
    base_url: 'https://api.deepseek.com/v1',
    model: 'deepseek-chat',
    api_key: '',
  }
}

export default function App() {
  const [snapshot, setSnapshot] = useState<WorkbenchSnapshot | null>(null)
  const [loading, setLoading] = useState<boolean>(false)
  const [errorMsg, setErrorMsg] = useState<string | null>(null)

  const [inputText, setInputText] = useState<string>('')
  const [resetFirst, setResetFirst] = useState<boolean>(false)
  const [activePresetId, setActivePresetId] = useState<string | null>(null)

  const [llmConfig, setLlmConfig] = useState<LlmConfig>(loadStoredLlmConfig)
  const [apiModalOpen, setApiModalOpen] = useState<boolean>(false)

  // Synchronized simulation timeline & cross-pane hover state
  const [currentTime, setCurrentTime] = useState<number>(0)
  const [playing, setPlaying] = useState<boolean>(false)
  const [speed, setSpeed] = useState<number>(2)
  const [hoveredOp, setHoveredOp] = useState<ScheduleItem | null>(null)
  const [hoveredBatchKey, setHoveredBatchKey] = useState<string | null>(null)

  const rafRef = useRef<number | null>(null)
  const lastFrameRef = useRef<number | null>(null)

  useEffect(() => {
    let mounted = true
    setLoading(true)
    fetchState()
      .then((data) => {
        if (mounted) {
          setSnapshot(data)
          setErrorMsg(null)
        }
      })
      .catch((err) => {
        if (mounted) setErrorMsg(err instanceof Error ? err.message : String(err))
      })
      .finally(() => {
        if (mounted) setLoading(false)
      })
    return () => {
      mounted = false
    }
  }, [])

  const axisMax = useMemo(() => {
    if (!snapshot) return 45
    const maxArr = Math.max(
      0,
      ...Object.values(snapshot.state.materials).flatMap((m) => m.batches.map((b) => b.arrival))
    )
    const maxUnavail = Math.max(0, ...snapshot.state.machine_unavailable.map((u) => u.end))
    const cmax = snapshot.solution.makespan ?? snapshot.baseline.makespan ?? 37
    return Math.max(42, cmax + 6, maxArr + 4, maxUnavail + 4)
  }, [snapshot])

  // Animation loop for synchronized simulation playback
  useEffect(() => {
    if (!playing) {
      if (rafRef.current !== null) cancelAnimationFrame(rafRef.current)
      lastFrameRef.current = null
      return
    }
    const tick = (ts: number) => {
      if (lastFrameRef.current === null) {
        lastFrameRef.current = ts
      }
      const dtSec = Math.min(0.1, (ts - lastFrameRef.current) / 1000)
      lastFrameRef.current = ts
      setCurrentTime((prev) => {
        const next = prev + dtSec * speed * 1.5
        if (next >= axisMax) {
          setPlaying(false)
          return axisMax
        }
        return next
      })
      rafRef.current = requestAnimationFrame(tick)
    }
    rafRef.current = requestAnimationFrame(tick)
    return () => {
      if (rafRef.current !== null) cancelAnimationFrame(rafRef.current)
    }
  }, [playing, speed, axisMax])

  const applySnapshot = useCallback((next: WorkbenchSnapshot) => {
    setSnapshot(next)
    setErrorMsg(null)
    setPlaying(false)
    setHoveredOp(null)
    setHoveredBatchKey(null)
  }, [])

  const handleParseAndSolve = useCallback(
    async (text: string, overrideReset?: boolean, overrideMode?: CollabMode) => {
      setLoading(true)
      setErrorMsg(null)
      try {
        const next = await parseAndSolve({
          text,
          llm_config: llmConfig.api_key.trim() ? llmConfig : null,
          reset_first: overrideReset ?? resetFirst,
          mode: overrideMode ?? snapshot?.collab_mode,
          max_retries: 3,
        })
        applySnapshot(next)
      } catch (err) {
        setErrorMsg(err instanceof Error ? err.message : String(err))
      } finally {
        setLoading(false)
      }
    },
    [llmConfig, resetFirst, snapshot?.collab_mode, applySnapshot]
  )

  const handleSubmitJson = useCallback(
    async (payload: Record<string, unknown>, jsonResetFirst: boolean) => {
      setLoading(true)
      setErrorMsg(null)
      try {
        const next = await parseAndSolve({
          text: '',
          structured_payload: payload,
          reset_first: jsonResetFirst,
          mode: snapshot?.collab_mode,
        })
        applySnapshot(next)
      } catch (err) {
        setErrorMsg(err instanceof Error ? err.message : String(err))
      } finally {
        setLoading(false)
      }
    },
    [snapshot?.collab_mode, applySnapshot]
  )

  const handleSelectPreset = useCallback(
    (preset: ScenarioPreset) => {
      setActivePresetId(preset.id)
      setInputText(preset.text)
      setResetFirst(true)
      void handleParseAndSolve(preset.text, true)
    },
    [handleParseAndSolve]
  )

  const handleSwitchMode = useCallback(
    async (mode: CollabMode) => {
      setLoading(true)
      setErrorMsg(null)
      try {
        const next = await parseAndSolve({
          text: '',
          llm_config: llmConfig.api_key.trim() ? llmConfig : null,
          reset_first: false,
          mode,
        })
        applySnapshot(next)
      } catch (err) {
        setErrorMsg(err instanceof Error ? err.message : String(err))
      } finally {
        setLoading(false)
      }
    },
    [llmConfig, applySnapshot]
  )

  const handleRelax = useCallback(
    async (opt: RelaxationOption) => {
      setLoading(true)
      setErrorMsg(null)
      try {
        const next = await relaxConstraint({
          action_id: opt.action_id,
          type: opt.type,
          cid: opt.cid,
          new_ub: opt.new_ub,
        })
        applySnapshot(next)
      } catch (err) {
        setErrorMsg(err instanceof Error ? err.message : String(err))
      } finally {
        setLoading(false)
      }
    },
    [applySnapshot]
  )

  const handleUpdateObjective = useCallback(
    async (params: {
      mode: 'WEIGHTED_SUM' | 'EPSILON_CONSTRAINT'
      alpha: number
      beta: number
      makespan_ub: number | null
    }) => {
      setLoading(true)
      setErrorMsg(null)
      try {
        const next = await updateEpsilon(params)
        applySnapshot(next)
      } catch (err) {
        setErrorMsg(err instanceof Error ? err.message : String(err))
      } finally {
        setLoading(false)
      }
    },
    [applySnapshot]
  )

  const handlePerturb = useCallback(
    async (params: {
      kind: 'MACHINE_UNAVAILABLE_ADD' | 'MACHINE_UNAVAILABLE_REMOVE' | 'MATERIAL_BATCH_UPDATE'
      machine_id?: string
      start?: number
      end?: number
      cid?: string
      material_id?: string
      batch_id?: number
      new_arrival_time?: number | null
      new_quantity?: number | null
    }) => {
      setLoading(true)
      setErrorMsg(null)
      try {
        const next = await perturbShop(params)
        applySnapshot(next)
      } catch (err) {
        setErrorMsg(err instanceof Error ? err.message : String(err))
      } finally {
        setLoading(false)
      }
    },
    [applySnapshot]
  )

  const handleReset = useCallback(async () => {
    setLoading(true)
    setErrorMsg(null)
    try {
      const next = await resetWorkbench()
      setActivePresetId(null)
      setInputText('')
      setCurrentTime(0)
      applySnapshot(next)
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err))
    } finally {
      setLoading(false)
    }
  }, [applySnapshot])

  const handleSaveLlmConfig = useCallback((cfg: LlmConfig) => {
    setLlmConfig(cfg)
    try {
      localStorage.setItem(LLM_CFG_STORAGE_KEY, JSON.stringify(cfg))
    } catch {
      // ignore storage write error
    }
  }, [])

  if (!snapshot) {
    return (
      <div className="min-h-screen bg-[#F5F3EE] flex items-center justify-center p-6">
        <div className="bg-[#FFFFFF] border border-[#DEDBD4] rounded-[4px] px-6 py-4 text-[13px] font-mono-num text-[#18191B]">
          {errorMsg ? `后端连接失败：${errorMsg}` : '正在初始化 OR-Tools CP-SAT 调度工作台...'}
        </div>
      </div>
    )
  }

  return (
    <div className="min-h-screen xl:h-screen flex flex-col bg-[#F5F3EE] text-[#18191B] xl:overflow-hidden">
      {/* Header (52px) */}
      <HeaderBar
        engineAvailable={snapshot.engine_available}
        parserMode={snapshot.parser_mode}
        collabMode={snapshot.collab_mode}
        hasApiKey={Boolean(llmConfig.api_key.trim())}
        loading={loading}
        onSwitchMode={handleSwitchMode}
        onOpenApiModal={() => setApiModalOpen(true)}
        onReset={handleReset}
      />

      {errorMsg && (
        <div className="shrink-0 bg-[#D94F1E] text-white text-[11px] font-mono-num px-4 py-1 flex items-center justify-between">
          <span>请求异常：{errorMsg}</span>
          <button type="button" onClick={() => setErrorMsg(null)} className="underline cursor-pointer">
            关闭
          </button>
        </div>
      )}

      {/* Row 1: Full-width KPI Strip (~68px) */}
      <div className="px-3 pt-3 shrink-0">
        <KpiStrip
          baseline={snapshot.baseline}
          solution={snapshot.solution}
          state={snapshot.state}
          conservation={snapshot.conservation}
          validation={snapshot.validation}
          retryTrace={snapshot.retry_trace || []}
        />
      </div>

      {/* Row 2: 12-Column Swiss Precision Grid Main Workspace */}
      <main className="flex-1 min-h-0 grid grid-cols-1 xl:grid-cols-12 gap-3 p-3 xl:overflow-hidden">
        {/* Left Region (7 cols): Top dual cards (Command + Transparency) & Bottom full-width Gantt */}
        <div className="xl:col-span-7 flex flex-col gap-3 min-h-0">
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-3 shrink-0 xl:h-[318px]">
            <div className="lg:col-span-6 min-h-0 h-full">
              <CommandPanel
                inputText={inputText}
                resetFirst={resetFirst}
                activePresetId={activePresetId}
                presets={snapshot.presets}
                explanation={snapshot.explanation}
                warning={snapshot.warning}
                solution={snapshot.solution}
                loading={loading}
                onInputChange={(val) => {
                  setInputText(val)
                  setActivePresetId(null)
                }}
                onResetFirstChange={setResetFirst}
                onSubmit={() => handleParseAndSolve(inputText)}
                onSelectPreset={handleSelectPreset}
              />
            </div>

            <div className="lg:col-span-6 min-h-0 h-full">
              <TransparencyPanel
                validation={snapshot.validation}
                conservation={snapshot.conservation}
                lastJson={snapshot.last_json}
                retryTrace={snapshot.retry_trace || []}
                state={snapshot.state}
                solution={snapshot.solution}
                paretoPoints={snapshot.pareto_points}
                history={snapshot.history}
                loading={loading}
                onRelax={handleRelax}
                onUpdateObjective={handleUpdateObjective}
                onSubmitJson={handleSubmitJson}
              />
            </div>
          </div>

          <div className="flex-1 min-h-[340px] xl:min-h-0">
            <KittingGantt
              state={snapshot.state}
              solution={snapshot.solution}
              axisMax={axisMax}
              currentTime={currentTime}
              hoveredOp={hoveredOp}
              hoveredBatchKey={hoveredBatchKey}
              onTimeChange={(t) => {
                setPlaying(false)
                setCurrentTime(t)
              }}
              onHoverOp={setHoveredOp}
            />
          </div>
        </div>

        {/* Right Region (5 cols): 2D Shopfloor Sandbox & Timeline Controls */}
        <div className="xl:col-span-5 flex flex-col gap-3 min-h-0">
          <div className="flex-1 min-h-[540px] xl:min-h-0">
            <ShopfloorSandbox
              state={snapshot.state}
              solution={snapshot.solution}
              conservation={snapshot.conservation}
              currentTime={currentTime}
              hoveredOp={hoveredOp}
              hoveredBatchKey={hoveredBatchKey}
              loading={loading}
              onHoverBatch={setHoveredBatchKey}
              onPerturb={handlePerturb}
            />
          </div>

          <TimelineControls
            currentTime={currentTime}
            axisMax={axisMax}
            playing={playing}
            speed={speed}
            onTogglePlay={() => {
              if (!playing && currentTime >= axisMax) setCurrentTime(0)
              setPlaying((p) => !p)
            }}
            onTimeChange={(t) => {
              setPlaying(false)
              setCurrentTime(Math.max(0, Math.min(axisMax, t)))
            }}
            onStep={(delta) => {
              setPlaying(false)
              setCurrentTime((t) => Math.max(0, Math.min(axisMax, Math.round((t + delta) * 10) / 10)))
            }}
            onSpeedChange={setSpeed}
          />
        </div>
      </main>

      <ApiConfigModal
        open={apiModalOpen}
        config={llmConfig}
        onSave={handleSaveLlmConfig}
        onClose={() => setApiModalOpen(false)}
      />
    </div>
  )
}
