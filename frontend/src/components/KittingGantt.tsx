import React, { useEffect, useMemo, useRef, useState } from 'react'
import type { ScheduleItem, ShopState, SolutionData } from '../types'

interface KittingGanttProps {
  state: ShopState
  solution: SolutionData
  axisMax: number
  currentTime: number
  hoveredOp: ScheduleItem | null
  hoveredBatchKey: string | null
  onTimeChange: (t: number) => void
  onHoverOp: (op: ScheduleItem | null) => void
}

export const KittingGantt: React.FC<KittingGanttProps> = ({
  state,
  solution,
  axisMax,
  currentTime,
  hoveredOp,
  hoveredBatchKey,
  onTimeChange,
  onHoverOp,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null)
  const svgRef = useRef<SVGSVGElement | null>(null)
  const [dragging, setDragging] = useState(false)
  const [boxSize, setBoxSize] = useState<{ width: number; height: number }>({ width: 0, height: 0 })

  useEffect(() => {
    const el = containerRef.current
    if (!el) return
    const update = () => {
      const r = el.getBoundingClientRect()
      setBoxSize({ width: Math.floor(r.width), height: Math.floor(r.height) })
    }
    update()
    const obs = new ResizeObserver(update)
    obs.observe(el)
    return () => obs.disconnect()
  }, [])

  const machines = state.machines
  const W = boxSize.width
  const H = boxSize.height
  const padL = 44
  const padR = 16
  const padT = 24
  const padB = 22
  const rowH =
    H > 0
      ? Math.max(30, Math.min(72, (H - padT - padB) / Math.max(1, machines.length)))
      : 40
  const lanesBottom = padT + machines.length * rowH
  const plotW = Math.max(100, W - padL - padR)

  const tToX = (t: number) => padL + (Math.max(0, Math.min(axisMax, t)) / axisMax) * plotW

  const xToTime = (clientX: number) => {
    const svg = svgRef.current
    if (!svg || W <= 0) return currentTime
    const rect = svg.getBoundingClientRect()
    const relX = ((clientX - rect.left) / rect.width) * W
    const ratio = (relX - padL) / plotW
    return Math.round(Math.max(0, Math.min(axisMax, ratio * axisMax)) * 10) / 10
  }

  const ticks = useMemo(() => {
    const step = axisMax <= 45 ? 5 : 10
    const arr: number[] = []
    for (let t = 0; t <= axisMax; t += step) arr.push(t)
    return arr
  }, [axisMax])

  const hoveredJobChain = useMemo(() => {
    if (!hoveredOp) return []
    return solution.schedule
      .filter((s) => s.job_id === hoveredOp.job_id)
      .sort((a, b) => a.op_id - b.op_id)
  }, [hoveredOp, solution.schedule])

  const machineRowIdx = (m: string) => machines.indexOf(m)

  return (
    <section className="h-full flex flex-col min-h-0 bg-[#FFFFFF] border border-[#DEDBD4] rounded-[4px]">
      {/* Header */}
      <div className="shrink-0 px-3 py-2 border-b border-[#ECE9E2] flex items-center justify-between gap-2 flex-wrap">
        <div className="flex items-center gap-2">
          <span className="text-[12px] font-semibold text-[#18191B]">齐套增强甘特图（M1–M5）</span>
          <span className="font-mono-num text-[10px] text-[#5F6268] bg-[#F5F3EE] px-1.5 py-0.5 rounded-[2px]">
            拖动红线游标同步右侧沙盘 · t = {currentTime.toFixed(1)}
          </span>
        </div>

        <div className="flex items-center gap-3 text-[10px] text-[#5F6268]">
          <span className="flex items-center gap-1">
            <span className="w-2.5 h-2.5 rounded-[2px] bg-[#1D5CE5]" /> 急单 (w≥3)
          </span>
          <span className="flex items-center gap-1">
            <span className="w-2.5 h-2.5 rounded-[2px] bg-[#3F434A]" /> 普通单
          </span>
          <span className="flex items-center gap-1">
            <span className="w-2.5 h-2.5 rounded-full bg-[#16794F]" /> 齐套到达锚点
          </span>
          <span className="flex items-center gap-1">
            <span className="w-2.5 h-2.5 rounded-[2px] border border-[#D94F1E] bg-[#D94F1E]/25" /> 检修窗口
          </span>
        </div>
      </div>

      {/* Responsive SVG Area */}
      <div ref={containerRef} className="flex-1 min-h-0 relative px-2 py-1">
        {W > 0 && H > 0 && (
          <svg
            ref={svgRef}
            width="100%"
            height="100%"
            viewBox={`0 0 ${W} ${H}`}
            className="select-none cursor-crosshair block"
            onPointerDown={(e) => {
              setDragging(true)
              e.currentTarget.setPointerCapture(e.pointerId)
              onTimeChange(xToTime(e.clientX))
            }}
            onPointerMove={(e) => {
              if (dragging) onTimeChange(xToTime(e.clientX))
            }}
            onPointerUp={() => setDragging(false)}
            onPointerCancel={() => setDragging(false)}
          >
            <defs>
              <pattern
                id="gantt-unavail-hatch"
                width="6"
                height="6"
                patternTransform="rotate(45 0 0)"
                patternUnits="userSpaceOnUse"
              >
                <rect width="6" height="6" fill="#D94F1E" fillOpacity="0.10" />
                <line x1="0" y1="0" x2="0" y2="6" stroke="#D94F1E" strokeWidth="1.5" strokeOpacity="0.55" />
              </pattern>
            </defs>

            {/* Machine horizontal lanes */}
            {machines.map((m, idx) => {
              const y = padT + idx * rowH
              return (
                <g key={m}>
                  <rect
                    x={padL}
                    y={y}
                    width={plotW}
                    height={rowH}
                    fill={idx % 2 === 0 ? '#FFFFFF' : '#FAF9F6'}
                    stroke="#DEDBD4"
                    strokeWidth={0.8}
                  />
                  <text
                    x={padL - 8}
                    y={y + rowH / 2 + 4}
                    textAnchor="end"
                    fontSize="11"
                    fontWeight={600}
                    fill="#18191B"
                    className="font-mono-num"
                  >
                    {m}
                  </text>
                </g>
              )
            })}

            {/* Vertical ticks */}
            {ticks.map((t) => {
              const x = tToX(t)
              return (
                <g key={t}>
                  <line x1={x} y1={padT} x2={x} y2={lanesBottom} stroke="#ECE9E2" strokeWidth={1} />
                  <text
                    x={x}
                    y={lanesBottom + 14}
                    textAnchor="middle"
                    fontSize="10"
                    fill="#5F6268"
                    className="font-mono-num"
                  >
                    {t}
                  </text>
                </g>
              )
            })}

            {/* Machine unavailable maintenance windows */}
            {state.machine_unavailable.map((u) => {
              const idx = machineRowIdx(u.machine)
              if (idx < 0) return null
              const y = padT + idx * rowH + 4
              const x1 = tToX(u.start)
              const x2 = tToX(u.end)
              return (
                <g key={`${u.cid}-${u.machine}-${u.start}`}>
                  <rect
                    x={x1}
                    y={y}
                    width={Math.max(4, x2 - x1)}
                    height={rowH - 8}
                    rx={2}
                    fill="url(#gantt-unavail-hatch)"
                    stroke="#D94F1E"
                    strokeWidth={1.1}
                  />
                  <text
                    x={(x1 + x2) / 2}
                    y={y + (rowH - 8) / 2 + 3.5}
                    textAnchor="middle"
                    fontSize="9.5"
                    fontWeight={600}
                    fill="#D94F1E"
                    className="font-mono-num"
                  >
                    {u.cid} 检修
                  </text>
                </g>
              )
            })}

            {/* Scheduled operations + Kitting arrival anchors */}
            {solution.schedule.map((op) => {
              const idx = machineRowIdx(op.machine)
              if (idx < 0) return null
              const padV = Math.max(6, Math.round(rowH * 0.18))
              const y = padT + idx * rowH + padV
              const h = Math.max(16, rowH - padV * 2)
              const x1 = tToX(op.start)
              const x2 = tToX(op.end)
              const barW = Math.max(6, x2 - x1)
              const isSameJob = hoveredOp?.job_id === op.job_id
              const isHovered = hoveredOp?.job_id === op.job_id && hoveredOp?.op_id === op.op_id
              const matchesBatch =
                hoveredBatchKey !== null &&
                op.allocations.some((a) => `${a.material_id}-b${a.batch_id}` === hoveredBatchKey)
              const isActiveAtT = currentTime >= op.start && currentTime < op.end

              const dimmed =
                (hoveredOp !== null && !isSameJob) ||
                (hoveredBatchKey !== null && !matchesBatch)

              const fill = op.urgent ? '#1D5CE5' : '#3F434A'
              const kitX = tToX(op.kit_ready)

              return (
                <g
                  key={`${op.job_id}-${op.op_id}`}
                  opacity={dimmed ? 0.28 : 1}
                  className="cursor-pointer transition-opacity"
                  onMouseEnter={() => onHoverOp(op)}
                  onMouseLeave={() => onHoverOp(null)}
                >
                  {op.allocations.length > 0 && (
                    <g>
                      {op.start >= op.kit_ready && (
                        <line
                          x1={kitX}
                          y1={y + h / 2}
                          x2={x1}
                          y2={y + h / 2}
                          stroke={op.kit_ready > 0 ? '#16794F' : '#8C8F94'}
                          strokeWidth={isSameJob || matchesBatch ? 1.8 : 1.1}
                          strokeDasharray="3 2"
                        />
                      )}
                      <circle
                        cx={kitX}
                        cy={y + h / 2}
                        r={op.kit_ready > 0 ? 3.5 : 2.3}
                        fill={op.kit_ready > 0 ? '#16794F' : '#FFFFFF'}
                        stroke={op.kit_ready > 0 ? '#16794F' : '#8C8F94'}
                        strokeWidth={1.2}
                      />
                    </g>
                  )}

                  <rect
                    x={x1}
                    y={y}
                    width={barW}
                    height={h}
                    rx={2.5}
                    fill={fill}
                    stroke={isHovered || matchesBatch ? '#18191B' : isActiveAtT ? '#16794F' : '#FFFFFF'}
                    strokeWidth={isHovered || matchesBatch ? 1.8 : isActiveAtT ? 1.5 : 0.8}
                  />

                  {isActiveAtT && (
                    <rect
                      x={x1}
                      y={y + h - 3}
                      width={Math.max(2, Math.min(barW, tToX(currentTime) - x1))}
                      height={3}
                      fill="#16794F"
                    />
                  )}

                  {barW >= 26 && (
                    <text
                      x={x1 + barW / 2}
                      y={y + h / 2 + 3.5}
                      textAnchor="middle"
                      fontSize="10"
                      fontWeight={600}
                      fill="#FFFFFF"
                      className="font-mono-num pointer-events-none"
                    >
                      {op.job_id}-{op.op_id}
                    </text>
                  )}
                </g>
              )
            })}

            {/* Hovered job precedence chain */}
            {hoveredJobChain.length > 1 &&
              hoveredJobChain.slice(0, -1).map((curr, i) => {
                const nxt = hoveredJobChain[i + 1]
                const r1 = machineRowIdx(curr.machine)
                const r2 = machineRowIdx(nxt.machine)
                if (r1 < 0 || r2 < 0) return null
                const x1 = tToX(curr.end)
                const y1 = padT + r1 * rowH + rowH / 2
                const x2 = tToX(nxt.start)
                const y2 = padT + r2 * rowH + rowH / 2
                const mx = (x1 + x2) / 2
                return (
                  <path
                    key={`chain-${curr.op_id}-${nxt.op_id}`}
                    d={`M ${x1} ${y1} C ${mx} ${y1}, ${mx} ${y2}, ${x2} ${y2}`}
                    fill="none"
                    stroke="#18191B"
                    strokeWidth={1.5}
                    strokeDasharray="3 2"
                    className="pointer-events-none"
                  />
                )
              })}

            {/* Draggable vertical time cursor t */}
            <g className="pointer-events-none">
              <line
                x1={tToX(currentTime)}
                y1={padT - 8}
                x2={tToX(currentTime)}
                y2={lanesBottom}
                stroke="#D94F1E"
                strokeWidth={1.6}
              />
              <polygon
                points={`${tToX(currentTime) - 5},${padT - 10} ${tToX(currentTime) + 5},${padT - 10} ${tToX(currentTime)},${padT - 3}`}
                fill="#D94F1E"
              />
              <rect
                x={Math.min(W - padR - 46, Math.max(padL, tToX(currentTime) - 22))}
                y={2}
                width={46}
                height={14}
                rx={2}
                fill="#18191B"
              />
              <text
                x={Math.min(W - padR - 23, Math.max(padL + 23, tToX(currentTime)))}
                y={12}
                textAnchor="middle"
                fontSize="8.5"
                fontWeight={600}
                fill="#F5F3EE"
                className="font-mono-num"
              >
                t={currentTime.toFixed(1)}
              </text>
            </g>
          </svg>
        )}

        {/* Empty / Infeasible state overlay */}
        {solution.schedule.length === 0 && W > 0 && H > 0 && (
          <div
            style={{
              top: `${padT}px`,
              bottom: `${Math.max(4, H - lanesBottom)}px`,
              left: `${padL}px`,
              right: `${padR}px`,
            }}
            className="absolute bg-[#F5F3EE]/88 backdrop-blur-[1px] flex flex-col items-center justify-center text-center px-6"
          >
            <div className="text-[13px] font-semibold text-[#D94F1E]">
              {solution.status === 'BLOCKED_LAYER2'
                ? '第 2 层物料守恒拦截 · 未生成排程'
                : '当前约束存在冲突 · CP-SAT 未生成可行排程'}
            </div>
            <div className="text-[11px] text-[#5F6268] mt-1">
              {solution.status === 'BLOCKED_LAYER2'
                ? '请在右侧 2D 沙盘点击标红物料批次直接补料，或调整自然语言指令。'
                : '请点击上方「CP-SAT 最小冲突核心」下的一键松弛按钮恢复可行排程。'}
            </div>
          </div>
        )}
      </div>

      {/* Hovered operation detail bar */}
      <div className="shrink-0 min-h-[28px] px-3 py-1 bg-[#F5F3EE]/60 border-t border-[#ECE9E2] flex items-center justify-between gap-2 text-[11px]">
        {hoveredOp ? (
          <>
            <div className="flex items-center gap-2 min-w-0 truncate">
              <span className={`font-mono-num font-semibold ${hoveredOp.urgent ? 'text-[#1D5CE5]' : 'text-[#18191B]'}`}>
                {hoveredOp.job_id}-O{hoveredOp.op_id}
              </span>
              <span className="text-[#18191B] truncate">{hoveredOp.op_name}</span>
              <span className="font-mono-num text-[#5F6268]">
                {hoveredOp.machine} [{hoveredOp.start}, {hoveredOp.end}]
              </span>
            </div>
            <div className="font-mono-num text-[10.5px] text-[#16794F] shrink-0">
              {hoveredOp.allocations.length > 0
                ? `齐套 t=${hoveredOp.kit_ready} · 领料：` +
                  hoveredOp.allocations.map((a) => `${a.material_id}-b${a.batch_id}(${a.qty})`).join(' + ')
                : '本工序无直接 BOM 耗料'}
            </div>
          </>
        ) : (
          <span className="text-[#5F6268] text-[11px]">
            悬停甘特图工序块可查看物料批次领料明细，并联动高亮同工件工艺链与右侧 2D 沙盘。
          </span>
        )}
      </div>
    </section>
  )
}
