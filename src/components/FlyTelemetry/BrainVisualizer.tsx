import React, { useEffect, useRef } from 'react';
import { Activity, Zap, Cpu, Box } from 'lucide-react';
import { useI18n } from '../../i18n';

interface BrainVisualizerProps {
  activeSpikes: number;
  dopamine: number;
  octopamine?: number;
  generation?: number;
  activeKcIndices?: number[];
  evalCentipawns?: number;
  onOpen3dMap?: () => void;
}

export const BrainVisualizer: React.FC<BrainVisualizerProps> = ({
  activeSpikes,
  dopamine,
  octopamine = 0,
  generation = 1,
  activeKcIndices = [],
  evalCentipawns = 0,
  onOpen3dMap,
}) => {
  const { t } = useI18n();
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const activeIndicesRef = useRef<number[]>(activeKcIndices);

  useEffect(() => {
    activeIndicesRef.current = activeKcIndices;
  }, [activeKcIndices]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    let animId: number;
    const cols = 256;
    const rows = 256;

    const render = () => {
      const width = canvas.width;
      const height = canvas.height;
      const cellW = width / cols;
      const cellH = height / rows;

      ctx.fillStyle = 'rgba(15, 18, 24, 0.25)';
      ctx.fillRect(0, 0, width, height);

      ctx.strokeStyle = 'rgba(146, 156, 176, 0.14)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(0, height / 2);
      ctx.lineTo(width, height / 2);
      ctx.stroke();

      const activeList = activeIndicesRef.current;
      for (let i = 0; i < activeList.length; i++) {
        const idx = activeList[i];
        const col = idx % cols;
        const row = Math.floor(idx / cols);

        const isWhiteHemisphere = idx < 32768;
        ctx.fillStyle = isWhiteHemisphere ? '#3dd69e' : '#38bdf8';
        ctx.fillRect(col * cellW, row * cellH, Math.max(1.5, cellW * 2), Math.max(1.5, cellH * 2));
      }

      animId = requestAnimationFrame(render);
    };

    animId = requestAnimationFrame(render);
    return () => cancelAnimationFrame(animId);
  }, []);

  const open3d = () => {
    onOpen3dMap?.();
  };

  return (
    <div className="surface-panel p-3.5 flex flex-col gap-2.5 w-full" style={{ border: 'none' }}>
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-2 min-w-0">
          <Cpu className="w-4 h-4 text-[#6ee7b7] shrink-0" aria-hidden="true" />
          <span className="text-sm font-semibold text-[#f1f3f8] truncate">
            {t.vizTitle}
          </span>
        </div>

        <div className="flex items-center gap-2 shrink-0">
          <button
            type="button"
            onClick={open3d}
            title={t.viz3dTitle}
            className="ui-control h-8 px-3 rounded-full inline-flex items-center gap-1.5 leading-none bg-[rgba(56,189,248,0.14)] hover:bg-[rgba(56,189,248,0.22)] text-[#7dd3fc] text-xs font-semibold cursor-pointer"
          >
            <Box className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
            <span>{t.viz3dButton}</span>
          </button>

          <span className="h-8 px-3 rounded-full inline-flex items-center leading-none bg-[rgba(52,211,153,0.14)] text-[#6ee7b7] font-mono text-xs font-semibold tnum">
            Gen #{generation}
          </span>
        </div>
      </div>

      {/* Realtime Canvas Spike Raster */}
      <div className="surface-well relative w-full h-[88px] overflow-hidden">
        <canvas
          ref={canvasRef}
          width={380}
          height={88}
          className="w-full h-full block"
        />
        <div className="absolute top-1.5 left-2 flex items-center gap-1.5 px-2 py-0.5 rounded-md bg-[#0c0e13]/85 backdrop-blur-sm text-xs font-mono font-medium text-[#6ee7b7] pointer-events-none">
          <span className="w-2 h-2 rounded-full bg-[#3dd69e]" aria-hidden="true" />
          <span>{t.vizLeftMb}</span>
        </div>
        <div className="absolute bottom-1.5 left-2 flex items-center gap-1.5 px-2 py-0.5 rounded-md bg-[#0c0e13]/85 backdrop-blur-sm text-xs font-mono font-medium text-[#7dd3fc] pointer-events-none">
          <span className="w-2 h-2 rounded-full bg-[#38bdf8]" aria-hidden="true" />
          <span>{t.vizRightMb}</span>
        </div>
      </div>

      {/* Metrics Row */}
      <div className="grid grid-cols-3 gap-2">
        <div className="surface-card px-2.5 py-2 flex flex-col justify-between gap-0.5">
          <div className="flex items-center justify-between gap-1 text-xs text-[#bcc4d4] font-medium">
            <div className="flex items-center gap-1 min-w-0">
              <Zap className="w-3.5 h-3.5 text-[#fcd34d] shrink-0" aria-hidden="true" />
              <span className="truncate">{t.vizSpikes}</span>
            </div>
            {octopamine > 0.3 && (
              <span className="text-xs font-semibold text-[#fda4af] bg-[rgba(251,113,133,0.16)] px-1.5 rounded-md shrink-0">
                7k
              </span>
            )}
          </div>
          <div className="text-sm font-mono font-bold text-[#f1f3f8] tnum">
            {activeSpikes}{' '}
            <span className="text-xs font-normal text-[#929cb0]">
              / {octopamine > 0.3 ? '7168' : '3584'}
            </span>
          </div>
        </div>

        <div className="surface-card p-2.5 flex flex-col justify-between gap-1">
          <div className="flex items-center gap-1 text-xs text-[#bcc4d4] font-medium">
            <Activity className="w-3.5 h-3.5 text-[#c4b5fd] shrink-0" aria-hidden="true" />
            <span className="truncate">{t.vizDopamine}</span>
          </div>
          <div className="text-sm font-mono font-bold text-[#c4b5fd] tnum">
            {dopamine >= 0 ? `+${dopamine.toFixed(2)}` : dopamine.toFixed(2)}
          </div>
        </div>

        <div className="surface-card p-2.5 flex flex-col justify-between gap-1">
          <div className="flex items-center gap-1 text-xs text-[#bcc4d4] font-medium">
            <span className="truncate">{t.vizEval}</span>
          </div>
          <div className="text-sm font-mono font-bold text-[#6ee7b7] tnum">
            {evalCentipawns >= 0
              ? `+${(evalCentipawns / 100).toFixed(2)}`
              : (evalCentipawns / 100).toFixed(2)}
          </div>
        </div>
      </div>
    </div>
  );
};
