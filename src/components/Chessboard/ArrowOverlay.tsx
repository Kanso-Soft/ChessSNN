import React from 'react';
import { CandidateMove } from '../../types/chess';

interface ArrowOverlayProps {
  candidates: CandidateMove[];
  isFlipped: boolean;
}

export const ArrowOverlay: React.FC<ArrowOverlayProps> = ({ candidates, isFlipped }) => {
  if (!candidates || candidates.length === 0) return null;

  const getSquareCoords = (sq: string) => {
    const file = sq.charCodeAt(0) - 'a'.charCodeAt(0);
    const rank = parseInt(sq[1], 10) - 1;

    const x = isFlipped ? 7 - file : file;
    const y = isFlipped ? rank : 7 - rank;

    // Centered percentage coordinates (0..800 scale)
    return {
      cx: x * 100 + 50,
      cy: y * 100 + 50,
    };
  };

  return (
    <svg
      viewBox="0 0 800 800"
      className="absolute inset-0 w-full h-full pointer-events-none z-20"
      style={{ overflow: 'visible' }}
    >
      <defs>
        {/* Arrowhead markers */}
        <marker
          id="arrow-green"
          viewBox="0 0 10 10"
          refX="6"
          refY="5"
          markerWidth="7"
          markerHeight="7"
          orient="auto-start-reverse"
        >
          <path d="M 0 1 L 10 5 L 0 9 z" fill="#00ff88" opacity="0.85" />
        </marker>

        <marker
          id="arrow-blue"
          viewBox="0 0 10 10"
          refX="6"
          refY="5"
          markerWidth="6"
          markerHeight="6"
          orient="auto-start-reverse"
        >
          <path d="M 0 1 L 10 5 L 0 9 z" fill="#00d4ff" opacity="0.75" />
        </marker>

        <marker
          id="arrow-yellow"
          viewBox="0 0 10 10"
          refX="6"
          refY="5"
          markerWidth="6"
          markerHeight="6"
          orient="auto-start-reverse"
        >
          <path d="M 0 1 L 10 5 L 0 9 z" fill="#ffb700" opacity="0.75" />
        </marker>
      </defs>

      {candidates.map((cand, idx) => {
        const from = getSquareCoords(cand.from);
        const to = getSquareCoords(cand.to);

        const colorMap = {
          green: { stroke: '#00ff88', marker: 'url(#arrow-green)', width: 14, opacity: 0.85 },
          blue: { stroke: '#00d4ff', marker: 'url(#arrow-blue)', width: 10, opacity: 0.7 },
          yellow: { stroke: '#ffb700', marker: 'url(#arrow-yellow)', width: 9, opacity: 0.65 },
        };

        const style = colorMap[cand.color_tag] || colorMap.green;

        // Shorten the arrow end slightly so it doesn't overshoot the center of square
        const dx = to.cx - from.cx;
        const dy = to.cy - from.cy;
        const len = Math.sqrt(dx * dx + dy * dy);
        const shorten = 28;
        const endX = to.cx - (dx / len) * shorten;
        const endY = to.cy - (dy / len) * shorten;

        return (
          <g key={`${cand.uci}-${idx}`} className="transition-all duration-300">
            {/* Glow underlay */}
            <line
              x1={from.cx}
              y1={from.cy}
              x2={endX}
              y2={endY}
              stroke={style.stroke}
              strokeWidth={style.width + 6}
              strokeLinecap="round"
              opacity={0.25}
            />
            {/* Main Arrow line */}
            <line
              x1={from.cx}
              y1={from.cy}
              x2={endX}
              y2={endY}
              stroke={style.stroke}
              strokeWidth={style.width}
              strokeLinecap="round"
              markerEnd={style.marker}
              opacity={style.opacity}
            />
          </g>
        );
      })}
    </svg>
  );
};
