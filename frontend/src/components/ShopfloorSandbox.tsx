import React, { useMemo, useState } from 'react'
import { AlertCircle, PackageCheck, Trash2, Wrench, X } from 'lucide-react'
import type { ConservationItem, ScheduleItem, ShopState, SolutionData } from '../types'

interface ShopfloorSandboxProps {
  state: ShopState
  solution: SolutionData
  conservation: ConservationItem[]
  currentTime: number
  hoveredOp: ScheduleItem | null
  hoveredBatchKey: string | null
  loading: boolean
  onHoverBatch: (key: string | null) => void
  onPerturb: (params: {
    kind: 'MACHINE_UNAVAILABLE_ADD' | 'MACHINE_UNAVAILABLE_REMOVE' | 'MATERIAL_BATCH_UPDATE'
    machine_id?: string
    start?: number
    end?: number
    cid?: string
    material_id?: string
    batch_id?: number
    new_arrival_time?: number | null
    new_quantity?: number | null
  }) => void
}

type EditorTarget =
  | { kind: 'batch'; materialId: string; batchId: number; arrival: number; qty: number }
  | { kind: 'machine'; machineId: string }
  | null

export const ShopfloorSandbox: React.FC<ShopfloorSandboxProps> = ({
  state,
  solution,
  conservation,
  currentTime,
  hoveredOp,
  hoveredBatchKey,
  loading,
  onHoverBatch,
  onPerturb,
}) => {
  const [editor, setEditor] = useState<EditorTarget>(null)
  const [batchArr, setBatchArr] = useState<string>('0')
  const [batchQty, setBatchQty] = useState<string>('0')
  const [maintStart, setMaintStart] = useState<string>('10')
  const [maintEnd, setMaintEnd] = useState<string>('20')

  const materialIds = useMemo(() => Object.keys(state.materials), [state.materials])
  const conservationMap = useMemo(
    () => Object.fromEntries(conservation.map((c) => [c.material_id, c])),
    [conservation]
  )

  // Live batch remaining quantity at time t:
  // If t < batch.arrival -> not arrived yet (0 available on floor, full planned qty shown as pending)
  // If t >= batch.arrival -> batch.qty minus allocations consumed by ops whose start <= t
  const batchInventoryAtT = useMemo(() => {
    const map: Record<string, { arrived: boolean; remaining: number; consumed: number; total: number; oversubscribed: boolean }> = {}
    for (const rid of materialIds) {
      for (const b of state.materials[rid].batches) {
        const key = `${rid}-b${b.batch_id}`
        let consumed = 0
        for (const op of solution.schedule) {
          if (op.start <= currentTime) {
            for (const a of op.allocations) {
              if (a.material_id === rid && a.batch_id === b.batch_id) {
                consumed += a.qty
              }
            }
          }
        }
        const arrived = currentTime >= b.arrival
        const remaining = b.qty - consumed
        map[key] = {
          arrived,
          remaining,
          consumed,
          total: b.qty,
          oversubscribed: remaining < 0,
        }
      }
    }
    return map
  }, [materialIds, state.materials, solution.schedule, currentTime])

  // Active operation on each machine at currentTime
  const activeOpByMachine = useMemo(() => {
    const map: Record<string, ScheduleItem | null> = {}
    for (const m of state.machines) map[m] = null
    for (const op of solution.schedule) {
      if (op.start <= currentTime && currentTime < op.end) {
        map[op.machine] = op
      }
    }
    return map
  }, [state.machines, solution.schedule, currentTime])

  // Active maintenance window on each machine at currentTime
  const activeMaintByMachine = useMemo(() => {
    const map: Record<string, typeof state.machine_unavailable[number] | null> = {}
    for (const m of state.machines) map[m] = null
    for (const u of state.machine_unavailable) {
      if (u.start <= currentTime && currentTime < u.end) {
        map[u.machine] = u
      }
    }
    return map
  }, [state.machines, state.machine_unavailable, currentTime])

  // Operations waiting for kit at time t:
  // Predecessor finished by t (or op_id === 1), op has not started yet (t < op.start), and kit_ready > t
  const waitingForKit = useMemo(() => {
    const byJob: Record<string, ScheduleItem[]> = {}
    for (const op of solution.schedule) {
      if (!byJob[op.job_id]) byJob[op.job_id] = []
      byJob[op.job_id].push(op)
    }
    const waiting: Array<{ op: ScheduleItem; pendingAllocs: ScheduleItem['allocations'] }> = []
    for (const op of solution.schedule) {
      if (currentTime < op.start && op.kit_ready > currentTime) {
        const jobOps = (byJob[op.job_id] || []).sort((a, b) => a.op_id - b.op_id)
        const idx = jobOps.findIndex((o) => o.op_id === op.op_id)
        const predDone = idx <= 0 ? 0 : jobOps[idx - 1].end
        if (currentTime >= predDone) {
          const pendingAllocs = op.allocations.filter((a) => a.arrival > currentTime)
          if (pendingAllocs.length > 0) {
            waiting.push({ op, pendingAllocs })
          }
        }
      }
    }
    return waiting
  }, [solution.schedule, currentTime])

  // Coordinates for unified 640x430 SVG
  const matCardX = (idx: number) => 8 + idx * 158
  const matCardW = 150
  const matPinPos = (rid: string, bid: number) => {
    const idx = materialIds.indexOf(rid)
    const batches = state.materials[rid]?.batches || []
    const bIdx = Math.max(0, batches.findIndex((b) => b.batch_id === bid))
    const count = Math.max(1, batches.length)
    const cx = matCardX(Math.max(0, idx)) + matCardW / 2
    const offset = (bIdx - (count - 1) / 2) * 32
    return { x: cx + offset, y: 174 }
  }

  const machCardX = (idx: number) => 9 + idx * 126
  const machCardW = 118
  const machPortPos = (machineId: string) => {
    const idx = state.machines.indexOf(machineId)
    return { x: machCardX(Math.max(0, idx)) + machCardW / 2, y: 328 }
  }

  const openBatchEditor = (rid: string, bid: number, arrival: number, qty: number) => {
    setBatchArr(String(arrival))
    setBatchQty(String(qty))
    setEditor({ kind: 'batch', materialId: rid, batchId: bid, arrival, qty })
  }

  const openMachineEditor = (machineId: string) => {
    setMaintStart('10')
    setMaintEnd('20')
    setEditor({ kind: 'machine', machineId })
  }

  // Dynamic supply Bezier lines
  const flowLines = useMemo(() => {
    const lines: Array<{
      key: string
      from: { x: number; y: number }
      to: { x: number; y: number }
      status: 'active' | 'waiting' | 'hover'
      label: string
    }> = []

    // 1. Currently processing ops at t
    for (const m of state.machines) {
      const op = activeOpByMachine[m]
      if (!op) continue
      for (const a of op.allocations) {
        lines.push({
          key: `act-${op.job_id}-${op.op_id}-${a.material_id}-${a.batch_id}`,
          from: matPinPos(a.material_id, a.batch_id),
          to: machPortPos(m),
          status: 'active',
          label: `${a.material_id}-b${a.batch_id}→${m}`,
        })
      }
    }

    // 2. Waiting for kit ops at t
    for (const { op, pendingAllocs } of waitingForKit) {
      for (const a of pendingAllocs) {
        lines.push({
          key: `wait-${op.job_id}-${op.op_id}-${a.material_id}-${a.batch_id}`,
          from: matPinPos(a.material_id, a.batch_id),
          to: machPortPos(op.machine),
          status: 'waiting',
          label: `等料 ${a.material_id}-b${a.batch_id}`,
        })
      }
    }

    // 3. Hovered Gantt op overlay
    if (hoveredOp) {
      for (const a of hoveredOp.allocations) {
        lines.push({
          key: `hov-${hoveredOp.job_id}-${hoveredOp.op_id}-${a.material_id}-${a.batch_id}`,
          from: matPinPos(a.material_id, a.batch_id),
          to: machPortPos(hoveredOp.machine),
          status: 'hover',
          label: `${hoveredOp.job_id}-O${hoveredOp.op_id}`,
        })
      }
    }

    return lines
  }, [state.machines, activeOpByMachine, waitingForKit, hoveredOp, materialIds, state.materials])

  return (
    <section className="relative h-full min-h-0 bg-[#FFFFFF] border border-[#DEDBD4] rounded-[4px] flex flex-col">
      {/* Header */}
      <div className="shrink-0 px-3 py-2 border-b border-[#ECE9E2] flex items-center justify-between gap-2">
        <div className="flex items-center gap-2 min-w-0">
          <span className="text-[12px] font-semibold text-[#18191B] truncate">
            2D 车间平面沙盘（物料 → 工位）
          </span>
        </div>
        <div className="flex items-center gap-2.5 text-[10px] text-[#5F6268] shrink-0">
          <span className="flex items-center gap-1">
            <span className="w-2.5 h-0.5 bg-[#16794F] inline-block" /> 领料加工
          </span>
          <span className="flex items-center gap-1">
            <span className="w-2.5 h-0.5 bg-[#D94F1E] inline-block border-b border-dashed" /> 等料阻塞
          </span>
          <span className="font-mono-num text-[#18191B] bg-[#F5F3EE] px-1.5 py-0.5 rounded-[2px]">
            点击批次或设备可扰动
          </span>
        </div>
      </div>

      {/* Unified Precision SVG */}
      <div className="flex-1 min-h-0 p-2 flex items-center justify-center">
        <svg viewBox="0 0 640 480" className="w-full h-full max-h-full select-none">
          <defs>
            <pattern
              id="sandbox-maint-hatch"
              width="7"
              height="7"
              patternTransform="rotate(45 0 0)"
              patternUnits="userSpaceOnUse"
            >
              <rect width="7" height="7" fill="#D94F1E" fillOpacity="0.10" />
              <line x1="0" y1="0" x2="0" y2="7" stroke="#D94F1E" strokeWidth="1.6" strokeOpacity="0.6" />
            </pattern>
          </defs>

          {/* Subtle engineering blueprint background grid in conduit zone */}
          <rect x={8} y={180} width={624} height={142} rx={3} fill="#FAF9F6" stroke="#ECE9E2" strokeWidth={1} />
          <line x1={8} y1={251} x2={632} y2={251} stroke="#ECE9E2" strokeWidth={0.8} strokeDasharray="4 4" />
          <text
            x={16}
            y={193}
            fontSize="8.5"
            fill="#8C8F94"
            className="font-mono-num uppercase tracking-wider"
          >
            KITTING FLOW · T={currentTime.toFixed(1)}
          </text>

          {/* TOP ZONE: Material Staging Cards (R1-R4) */}
          {materialIds.map((rid, idx) => {
            const mat = state.materials[rid]
            const cons = conservationMap[rid]
            const x = matCardX(idx)
            const y = 8
            const isDeficit = cons && !cons.ok

            return (
              <g key={rid}>
                <rect
                  x={x}
                  y={y}
                  width={matCardW}
                  height={166}
                  rx={3}
                  fill="#FFFFFF"
                  stroke={isDeficit ? '#D94F1E' : '#DEDBD4'}
                  strokeWidth={isDeficit ? 1.5 : 1}
                />

                {/* Card Header */}
                <text x={x + 8} y={y + 17} fontSize="11.5" fontWeight={700} fill="#18191B" className="font-mono-num">
                  {rid}
                </text>
                {mat.shared && (
                  <g>
                    <rect x={x + 92} y={y + 6} width={50} height={14} rx={2} fill="#1D5CE5" fillOpacity={0.12} />
                    <text x={x + 117} y={y + 16} textAnchor="middle" fontSize="8.5" fontWeight={600} fill="#1D5CE5">
                      共享竞争
                    </text>
                  </g>
                )}
                <text x={x + 8} y={y + 32} fontSize="10" fill="#5F6268">
                  {mat.name}
                </text>
                <text
                  x={x + 8}
                  y={y + 45}
                  fontSize="9.5"
                  fontWeight={isDeficit ? 700 : 500}
                  fill={isDeficit ? '#D94F1E' : '#16794F'}
                  className="font-mono-num"
                >
                  {cons
                    ? isDeficit
                      ? `缺口 -${cons.deficit}${mat.unit} (${cons.total_supply}/${cons.total_demand})`
                      : `守恒 OK (${cons.total_supply}/${cons.total_demand}${mat.unit})`
                    : ''}
                </text>

                <line x1={x + 6} y1={y + 51} x2={x + matCardW - 6} y2={y + 51} stroke="#ECE9E2" strokeWidth={1} />

                {/* Batches */}
                {mat.batches.slice(0, 3).map((b, bIdx) => {
                  const by = y + 56 + bIdx * 35
                  const bKey = `${rid}-b${b.batch_id}`
                  const inv = batchInventoryAtT[bKey] || {
                    arrived: true,
                    remaining: b.qty,
                    consumed: 0,
                    total: b.qty,
                    oversubscribed: false,
                  }
                  const isHovered = hoveredBatchKey === bKey
                  const ratio = b.qty > 0 ? Math.max(0, Math.min(1, inv.remaining / b.qty)) : 0
                  const barFill = inv.oversubscribed
                    ? '#D94F1E'
                    : !inv.arrived
                      ? '#C5C1B7'
                      : inv.remaining > 0
                        ? '#16794F'
                        : '#8C8F94'

                  const pin = matPinPos(rid, b.batch_id)

                  return (
                    <g
                      key={bKey}
                      className="cursor-pointer"
                      onMouseEnter={() => onHoverBatch(bKey)}
                      onMouseLeave={() => onHoverBatch(null)}
                      onClick={() => openBatchEditor(rid, b.batch_id, b.arrival, b.qty)}
                    >
                      <rect
                        x={x + 6}
                        y={by}
                        width={matCardW - 12}
                        height={30}
                        rx={2.5}
                        fill={isHovered ? '#F5F3EE' : inv.arrived ? '#FAF9F6' : '#F2F0EB'}
                        stroke={
                          isHovered
                            ? '#1D5CE5'
                            : inv.oversubscribed || b.updated_cid
                              ? '#D94F1E'
                              : '#DEDBD4'
                        }
                        strokeWidth={isHovered ? 1.4 : 0.9}
                      />
                      <text
                        x={x + 11}
                        y={by + 12}
                        fontSize="9.5"
                        fontWeight={600}
                        fill={inv.arrived ? '#18191B' : '#8C8F94'}
                        className="font-mono-num"
                      >
                        b{b.batch_id} · {inv.arrived ? `a=${b.arrival}` : `待${(b.arrival - currentTime).toFixed(0)}`}
                      </text>
                      <text
                        x={x + matCardW - 11}
                        y={by + 12}
                        textAnchor="end"
                        fontSize="9.5"
                        fontWeight={600}
                        fill={inv.oversubscribed ? '#D94F1E' : inv.arrived ? '#18191B' : '#8C8F94'}
                        className="font-mono-num"
                      >
                        {inv.remaining}/{b.qty}
                      </text>

                      {/* Inventory bar */}
                      <rect x={x + 11} y={by + 19} width={matCardW - 22} height={5} rx={1.5} fill="#E5E2DA" />
                      <rect
                        x={x + 11}
                        y={by + 19}
                        width={Math.max(inv.oversubscribed ? 12 : 0, (matCardW - 22) * ratio)}
                        height={5}
                        rx={1.5}
                        fill={barFill}
                      />

                      {/* Bottom manifold pin */}
                      <circle
                        cx={pin.x}
                        cy={pin.y}
                        r={3.2}
                        fill={inv.arrived ? '#16794F' : '#DEDBD4'}
                        stroke="#FFFFFF"
                        strokeWidth={1}
                      />
                      <text
                        x={pin.x}
                        y={pin.y - 5}
                        textAnchor="middle"
                        fontSize="7.5"
                        fill="#8C8F94"
                        className="font-mono-num"
                      >
                        b{b.batch_id}
                      </text>
                    </g>
                  )
                })}
              </g>
            )
          })}

          {/* MIDDLE ZONE: Bezier Kitting Supply Flow Conduits */}
          {flowLines.map((ln) => {
            const midY = (ln.from.y + ln.to.y) / 2
            const d = `M ${ln.from.x} ${ln.from.y} C ${ln.from.x} ${midY}, ${ln.to.x} ${midY}, ${ln.to.x} ${ln.to.y}`
            const stroke =
              ln.status === 'hover' ? '#1D5CE5' : ln.status === 'waiting' ? '#D94F1E' : '#16794F'
            return (
              <path
                key={ln.key}
                d={d}
                fill="none"
                stroke={stroke}
                strokeWidth={ln.status === 'hover' ? 2.4 : 1.8}
                strokeDasharray={ln.status === 'hover' ? 'none' : '5 3'}
                className={
                  ln.status === 'active'
                    ? 'animate-kit-flow'
                    : ln.status === 'waiting'
                      ? 'animate-kit-wait'
                      : ''
                }
                opacity={0.92}
              />
            )
          })}

          {/* BOTTOM ZONE: Machine Workstations (M1-M5) */}
          {state.machines.map((m, idx) => {
            const x = machCardX(idx)
            const y = 328
            const activeOp = activeOpByMachine[m]
            const activeMaint = activeMaintByMachine[m]
            const allMaintForM = state.machine_unavailable.filter((u) => u.machine === m)
            const port = machPortPos(m)

            const isHoveredTarget = hoveredOp?.machine === m
            const progress =
              activeOp && activeOp.duration > 0
                ? Math.max(0, Math.min(1, (currentTime - activeOp.start) / activeOp.duration))
                : 0

            const statusText = activeMaint ? '检修停机' : activeOp ? '加工中' : '空闲待命'
            const statusColor = activeMaint ? '#D94F1E' : activeOp ? '#16794F' : '#8C8F94'

            return (
              <g
                key={m}
                className="cursor-pointer"
                onClick={() => openMachineEditor(m)}
              >
                <rect
                  x={x}
                  y={y}
                  width={machCardW}
                  height={140}
                  rx={3}
                  fill="#FFFFFF"
                  stroke={
                    isHoveredTarget
                      ? '#1D5CE5'
                      : activeMaint
                        ? '#D94F1E'
                        : activeOp
                          ? '#16794F'
                          : '#DEDBD4'
                  }
                  strokeWidth={isHoveredTarget || activeMaint || activeOp ? 1.5 : 1}
                />

                {/* Top input port */}
                <circle
                  cx={port.x}
                  cy={port.y}
                  r={3.5}
                  fill={activeOp ? '#16794F' : '#DEDBD4'}
                  stroke="#FFFFFF"
                  strokeWidth={1}
                />

                {/* Machine header */}
                <text x={x + 8} y={y + 18} fontSize="12" fontWeight={700} fill="#18191B" className="font-mono-num">
                  {m}
                </text>
                <rect
                  x={x + machCardW - 54}
                  y={y + 7}
                  width={46}
                  height={15}
                  rx={2}
                  fill={statusColor}
                  fillOpacity={0.14}
                />
                <text
                  x={x + machCardW - 31}
                  y={y + 17.5}
                  textAnchor="middle"
                  fontSize="8.5"
                  fontWeight={600}
                  fill={statusColor}
                >
                  {statusText}
                </text>

                <line x1={x + 6} y1={y + 26} x2={x + machCardW - 6} y2={y + 26} stroke="#ECE9E2" strokeWidth={1} />

                {/* Workstation body */}
                {activeMaint ? (
                  <g>
                    <rect
                      x={x + 6}
                      y={y + 32}
                      width={machCardW - 12}
                      height={78}
                      rx={2}
                      fill="url(#sandbox-maint-hatch)"
                      stroke="#D94F1E"
                      strokeWidth={1}
                    />
                    <text
                      x={x + machCardW / 2}
                      y={y + 66}
                      textAnchor="middle"
                      fontSize="11"
                      fontWeight={700}
                      fill="#D94F1E"
                    >
                      故障检修中
                    </text>
                    <text
                      x={x + machCardW / 2}
                      y={y + 82}
                      textAnchor="middle"
                      fontSize="9.5"
                      fill="#18191B"
                      className="font-mono-num"
                    >
                      [{activeMaint.start}, {activeMaint.end}] ({activeMaint.cid})
                    </text>
                  </g>
                ) : activeOp ? (
                  <g>
                    <rect
                      x={x + 8}
                      y={y + 33}
                      width={46}
                      height={16}
                      rx={2}
                      fill={activeOp.urgent ? '#1D5CE5' : '#3F434A'}
                    />
                    <text
                      x={x + 31}
                      y={y + 44}
                      textAnchor="middle"
                      fontSize="9.5"
                      fontWeight={700}
                      fill="#FFFFFF"
                      className="font-mono-num"
                    >
                      {activeOp.job_id}-O{activeOp.op_id}
                    </text>
                    <text
                      x={x + machCardW - 8}
                      y={y + 44}
                      textAnchor="end"
                      fontSize="9.5"
                      fontWeight={600}
                      fill="#18191B"
                      className="font-mono-num"
                    >
                      {Math.round(progress * 100)}%
                    </text>

                    <text x={x + 8} y={y + 63} fontSize="10.5" fontWeight={600} fill="#18191B">
                      {activeOp.op_name}
                    </text>
                    <text x={x + 8} y={y + 77} fontSize="9.5" fill="#5F6268" className="font-mono-num">
                      [{activeOp.start}, {activeOp.end}] · 齐套t={activeOp.kit_ready}
                    </text>

                    {/* Progress bar */}
                    <rect x={x + 8} y={y + 85} width={machCardW - 16} height={6} rx={2} fill="#ECE9E2" />
                    <rect
                      x={x + 8}
                      y={y + 85}
                      width={Math.max(4, (machCardW - 16) * progress)}
                      height={6}
                      rx={2}
                      fill={activeOp.urgent ? '#1D5CE5' : '#16794F'}
                    />

                    <text x={x + 8} y={y + 104} fontSize="8.8" fill="#16794F" className="font-mono-num">
                      {activeOp.allocations.length > 0
                        ? activeOp.allocations.map((a) => `${a.material_id}×${a.qty}`).join(' ')
                        : '无BOM耗料'}
                    </text>
                  </g>
                ) : (
                  <g>
                    <rect
                      x={x + 8}
                      y={y + 34}
                      width={machCardW - 16}
                      height={74}
                      rx={2}
                      fill="#FAF9F6"
                      stroke="#ECE9E2"
                      strokeDasharray="3 2"
                    />
                    <text x={x + machCardW / 2} y={y + 67} textAnchor="middle" fontSize="10" fill="#8C8F94">
                      工位空闲
                    </text>
                    <text x={x + machCardW / 2} y={y + 83} textAnchor="middle" fontSize="8.5" fill="#8C8F94">
                      点击可注入检修窗口
                    </text>
                  </g>
                )}

                {/* Footer maintenance summary */}
                <line x1={x + 6} y1={y + 114} x2={x + machCardW - 6} y2={y + 114} stroke="#ECE9E2" strokeWidth={1} />
                <text
                  x={x + machCardW / 2}
                  y={y + 130}
                  textAnchor="middle"
                  fontSize="8.8"
                  fontWeight={allMaintForM.length > 0 ? 600 : 400}
                  fill={allMaintForM.length > 0 ? '#D94F1E' : '#8C8F94'}
                  className="font-mono-num"
                >
                  {allMaintForM.length > 0
                    ? `检修: ${allMaintForM.map((u) => `[${u.start},${u.end}]`).join(' ')}`
                    : '点击配置检修'}
                </text>
              </g>
            )
          })}
        </svg>
      </div>

      {/* Waiting for Kit Queue Bar */}
      <div className="shrink-0 px-3 py-1.5 bg-[#F5F3EE]/60 border-t border-[#ECE9E2] flex items-start gap-2 min-h-[30px]">
        <div className="flex items-center gap-1.5 shrink-0 pt-0.5">
          {waitingForKit.length > 0 ? (
            <AlertCircle className="w-3.5 h-3.5 text-[#D94F1E]" />
          ) : (
            <PackageCheck className="w-3.5 h-3.5 text-[#16794F]" />
          )}
          <span className="text-[11px] font-semibold text-[#18191B]">等料阻塞监测</span>
        </div>

        <div className="flex-1 flex flex-wrap items-center gap-1.5 text-[10px] font-mono-num">
          {waitingForKit.length > 0 ? (
            waitingForKit.map(({ op, pendingAllocs }) => (
              <span
                key={`${op.job_id}-${op.op_id}`}
                className="px-1.5 py-0.5 bg-[#D94F1E]/10 border border-[#D94F1E]/40 text-[#D94F1E] rounded-[2px] whitespace-nowrap"
              >
                {op.job_id}-O{op.op_id}@{op.machine} 缺{' '}
                {pendingAllocs.map((a) => `${a.material_id}-b${a.batch_id}(t=${a.arrival})`).join(',')}
              </span>
            ))
          ) : (
            <span className="text-[#5F6268] pt-0.5">
              t = {currentTime.toFixed(1)} 时刻无在途等料阻塞工序（可拖动时间轴查看物料到货与领料过程）。
            </span>
          )}
        </div>
      </div>

      {/* Interactive Popover for Batch Update or Machine Maintenance */}
      {editor && (
        <div className="absolute right-4 top-12 z-30 w-[290px] bg-[#FFFFFF] border border-[#18191B] rounded-[4px] shadow-xl p-3 space-y-2.5">
          <div className="flex items-center justify-between border-b border-[#DEDBD4] pb-1.5">
            <div className="flex items-center gap-1.5 text-[12px] font-semibold text-[#18191B]">
              <Wrench className="w-3.5 h-3.5 text-[#1D5CE5]" />
              <span>
                {editor.kind === 'batch'
                  ? `微调物料批次 ${editor.materialId}-b${editor.batchId}`
                  : `设备工位 ${editor.machineId} 检修窗口`}
              </span>
            </div>
            <button
              type="button"
              onClick={() => setEditor(null)}
              className="text-[#5F6268] hover:text-[#18191B] cursor-pointer"
            >
              <X className="w-3.5 h-3.5" />
            </button>
          </div>

          {editor.kind === 'batch' ? (
            <div className="space-y-2">
              <div className="text-[11px] text-[#5F6268]">
                {state.materials[editor.materialId]?.name}（修改后将触发 L1–L3 守恒预检与 CP-SAT 重排）
              </div>
              <div className="grid grid-cols-2 gap-2">
                <div>
                  <label className="block text-[10px] text-[#5F6268] mb-0.5">到货时刻</label>
                  <input
                    type="number"
                    min={0}
                    value={batchArr}
                    onChange={(e) => setBatchArr(e.target.value)}
                    className="w-full px-2 py-1 text-[12px] font-mono-num border border-[#DEDBD4] rounded-[3px]"
                  />
                </div>
                <div>
                  <label className="block text-[10px] text-[#5F6268] mb-0.5">供应数量</label>
                  <input
                    type="number"
                    min={0}
                    value={batchQty}
                    onChange={(e) => setBatchQty(e.target.value)}
                    className="w-full px-2 py-1 text-[12px] font-mono-num border border-[#DEDBD4] rounded-[3px]"
                  />
                </div>
              </div>
              <button
                type="button"
                disabled={loading}
                onClick={() => {
                  onPerturb({
                    kind: 'MATERIAL_BATCH_UPDATE',
                    material_id: editor.materialId,
                    batch_id: editor.batchId,
                    new_arrival_time: Number(batchArr),
                    new_quantity: Number(batchQty),
                  })
                  setEditor(null)
                }}
                className="w-full py-1.5 bg-[#1D5CE5] hover:bg-[#174BBF] text-white text-[11px] font-medium rounded-[3px] cursor-pointer disabled:opacity-50"
              >
                提交物料批次调整并重排
              </button>
            </div>
          ) : (
            <div className="space-y-2">
              {state.machine_unavailable.filter((u) => u.machine === editor.machineId).length > 0 && (
                <div className="space-y-1">
                  <div className="text-[10px] text-[#5F6268]">当前已配置检修窗口：</div>
                  {state.machine_unavailable
                    .filter((u) => u.machine === editor.machineId)
                    .map((u) => (
                      <div
                        key={u.cid}
                        className="flex items-center justify-between px-2 py-1 bg-[#D94F1E]/10 border border-[#D94F1E]/30 rounded-[3px] text-[11px] font-mono-num"
                      >
                        <span className="text-[#D94F1E]">
                          {u.cid} [{u.start}, {u.end}]
                        </span>
                        <button
                          type="button"
                          disabled={loading}
                          onClick={() => {
                            onPerturb({ kind: 'MACHINE_UNAVAILABLE_REMOVE', cid: u.cid })
                            setEditor(null)
                          }}
                          className="flex items-center gap-0.5 text-[#D94F1E] hover:underline cursor-pointer"
                        >
                          <Trash2 className="w-3 h-3" /> 清除
                        </button>
                      </div>
                    ))}
                </div>
              )}

              <div className="grid grid-cols-2 gap-2">
                <div>
                  <label className="block text-[10px] text-[#5F6268] mb-0.5">检修开始时刻</label>
                  <input
                    type="number"
                    min={0}
                    value={maintStart}
                    onChange={(e) => setMaintStart(e.target.value)}
                    className="w-full px-2 py-1 text-[12px] font-mono-num border border-[#DEDBD4] rounded-[3px]"
                  />
                </div>
                <div>
                  <label className="block text-[10px] text-[#5F6268] mb-0.5">检修结束时刻</label>
                  <input
                    type="number"
                    min={1}
                    value={maintEnd}
                    onChange={(e) => setMaintEnd(e.target.value)}
                    className="w-full px-2 py-1 text-[12px] font-mono-num border border-[#DEDBD4] rounded-[3px]"
                  />
                </div>
              </div>
              <button
                type="button"
                disabled={loading}
                onClick={() => {
                  const s = Number(maintStart)
                  const e = Number(maintEnd)
                  if (Number.isFinite(s) && Number.isFinite(e) && e > s) {
                    onPerturb({
                      kind: 'MACHINE_UNAVAILABLE_ADD',
                      machine_id: editor.machineId,
                      start: Math.max(0, Math.round(s)),
                      end: Math.round(e),
                    })
                    setEditor(null)
                  }
                }}
                className="w-full py-1.5 bg-[#D94F1E] hover:bg-[#B83E13] text-white text-[11px] font-medium rounded-[3px] cursor-pointer disabled:opacity-50"
              >
                注入故障检修窗口并重排
              </button>
            </div>
          )}
        </div>
      )}
    </section>
  )
}
