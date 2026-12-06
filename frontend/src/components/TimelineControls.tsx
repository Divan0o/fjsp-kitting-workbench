import React from 'react'
import { Pause, Play, RotateCcw, StepBack, StepForward } from 'lucide-react'

interface TimelineControlsProps {
  currentTime: number
  axisMax: number
  playing: boolean
  speed: number
  onTogglePlay: () => void
  onTimeChange: (t: number) => void
  onStep: (delta: number) => void
  onSpeedChange: (s: number) => void
}

export const TimelineControls: React.FC<TimelineControlsProps> = ({
  currentTime,
  axisMax,
  playing,
  speed,
  onTogglePlay,
  onTimeChange,
  onStep,
  onSpeedChange,
}) => {
  return (
    <section className="shrink-0 bg-[#FFFFFF] border border-[#DEDBD4] rounded-[4px] px-3 py-2 flex items-center gap-3">
      <div className="flex items-center gap-1">
        <button
          type="button"
          title="归零 (t=0)"
          onClick={() => onTimeChange(0)}
          className="p-1.5 border border-[#DEDBD4] rounded-[3px] bg-[#F5F3EE] hover:border-[#18191B] text-[#18191B] cursor-pointer"
        >
          <RotateCcw className="w-3.5 h-3.5" />
        </button>
        <button
          type="button"
          title="单步后退 (-1)"
          onClick={() => onStep(-1)}
          className="p-1.5 border border-[#DEDBD4] rounded-[3px] bg-[#F5F3EE] hover:border-[#18191B] text-[#18191B] cursor-pointer"
        >
          <StepBack className="w-3.5 h-3.5" />
        </button>
        <button
          type="button"
          onClick={onTogglePlay}
          className="px-3 py-1.5 bg-[#18191B] hover:bg-[#2E3136] text-[#F5F3EE] rounded-[3px] text-[11px] font-medium flex items-center gap-1.5 cursor-pointer"
        >
          {playing ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5 fill-current" />}
          <span>{playing ? '暂停' : '播放'}</span>
        </button>
        <button
          type="button"
          title="单步前进 (+1)"
          onClick={() => onStep(1)}
          className="p-1.5 border border-[#DEDBD4] rounded-[3px] bg-[#F5F3EE] hover:border-[#18191B] text-[#18191B] cursor-pointer"
        >
          <StepForward className="w-3.5 h-3.5" />
        </button>
      </div>

      {/* Slider */}
      <div className="flex-1 flex items-center gap-2 min-w-0">
        <input
          type="range"
          min={0}
          max={axisMax}
          step={0.5}
          value={Math.min(axisMax, currentTime)}
          onChange={(e) => onTimeChange(Number(e.target.value))}
          className="flex-1 accent-[#D94F1E] cursor-pointer"
        />
        <span className="font-mono-num text-[11px] font-semibold text-[#18191B] w-[76px] text-right shrink-0">
          t={currentTime.toFixed(1)}/{axisMax}
        </span>
      </div>

      {/* Speed Switch */}
      <div className="flex items-center bg-[#ECE9E2] p-0.5 rounded-[3px] border border-[#DEDBD4] shrink-0">
        {[1, 2, 4].map((sp) => (
          <button
            key={sp}
            type="button"
            onClick={() => onSpeedChange(sp)}
            className={`px-2 py-0.5 text-[10px] font-mono-num rounded-[2px] cursor-pointer ${
              speed === sp ? 'bg-[#FFFFFF] text-[#18191B] font-semibold shadow-xs' : 'text-[#5F6268]'
            }`}
          >
            {sp}x
          </button>
        ))}
      </div>
    </section>
  )
}
