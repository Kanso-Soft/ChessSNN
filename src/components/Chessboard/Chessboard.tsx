import React, { useState } from 'react';
import { BoardTheme, CandidateMove } from '../../types/chess';
import { PieceIcon } from './PieceIcon';
import { ArrowOverlay } from './ArrowOverlay';

interface ChessboardProps {
  fen: string;
  theme?: BoardTheme;
  isFlipped?: boolean;
  inCheck?: boolean;
  legalMoves?: string[];
  coachCandidates?: CandidateMove[];
  onMakeMove?: (from: string, to: string) => void;
  lastMove?: { from: string; to: string } | null;
  disabled?: boolean;
}

export const Chessboard: React.FC<ChessboardProps> = ({
  fen,
  theme = 'emerald',
  isFlipped = false,
  inCheck = false,
  legalMoves = [],
  coachCandidates = [],
  onMakeMove,
  lastMove,
  disabled = false,
}) => {
  const [selectedSquare, setSelectedSquare] = useState<string | null>(null);

  const boardMatrix: (string | null)[][] = Array(8)
    .fill(null)
    .map(() => Array(8).fill(null));

  const fenPosition = fen.split(' ')[0] || '';
  const rows = fenPosition.split('/');

  rows.forEach((rowStr, rankIdx) => {
    let fileIdx = 0;
    for (const char of rowStr) {
      if (/\d/.test(char)) {
        fileIdx += parseInt(char, 10);
      } else {
        if (fileIdx < 8 && rankIdx < 8) {
          const rank = 7 - rankIdx;
          boardMatrix[rank][fileIdx] = char;
          fileIdx += 1;
        }
      }
    }
  });

  const targetsForSelected = selectedSquare
    ? legalMoves
        .filter((m) => m.startsWith(selectedSquare))
        .map((m) => m.substring(2, 4))
    : [];

  const handleSquareClick = (sq: string) => {
    if (disabled || !onMakeMove) return;

    if (selectedSquare) {
      if (selectedSquare === sq) {
        setSelectedSquare(null);
        return;
      }

      if (targetsForSelected.includes(sq)) {
        onMakeMove(selectedSquare, sq);
        setSelectedSquare(null);
        return;
      }
    }

    const file = sq.charCodeAt(0) - 'a'.charCodeAt(0);
    const rank = parseInt(sq[1], 10) - 1;
    const piece = boardMatrix[rank][file];

    if (piece) {
      setSelectedSquare(sq);
    } else {
      setSelectedSquare(null);
    }
  };

  const handleDragStart = (e: React.DragEvent, sq: string) => {
    if (disabled) {
      e.preventDefault();
      return;
    }
    e.dataTransfer.setData('text/plain', sq);
    setSelectedSquare(sq);
  };

  const handleDragOver = (e: React.DragEvent) => {
    if (disabled) return;
    e.preventDefault();
  };

  const handleDrop = (e: React.DragEvent, targetSq: string) => {
    e.preventDefault();
    const fromSq = e.dataTransfer.getData('text/plain');
    if (disabled || !fromSq || !onMakeMove) return;

    const validTargets = legalMoves
      .filter((m) => m.startsWith(fromSq))
      .map((m) => m.substring(2, 4));

    if (validTargets.includes(targetSq)) {
      onMakeMove(fromSq, targetSq);
      setSelectedSquare(null);
    }
  };

  const ranks = isFlipped ? [0, 1, 2, 3, 4, 5, 6, 7] : [7, 6, 5, 4, 3, 2, 1, 0];
  const files = isFlipped ? [7, 6, 5, 4, 3, 2, 1, 0] : [0, 1, 2, 3, 4, 5, 6, 7];

  const themeColors = {
    emerald: {
      light: '#e8ebd2',
      dark: '#729456',
      lastMoveLight: '#eef089',
      lastMoveDark: '#b3c44b',
      selectedLight: '#9ed68c',
      selectedDark: '#5b9047',
      frame: '#131815',
    },
    wood: {
      light: '#eed7b5',
      dark: '#b38661',
      lastMoveLight: '#d8d573',
      lastMoveDark: '#aba041',
      selectedLight: '#dfab78',
      selectedDark: '#96613e',
      frame: '#1d1510',
    },
    slate: {
      light: '#dde4ed',
      dark: '#63748a',
      lastMoveLight: '#bae6fd',
      lastMoveDark: '#69b8e3',
      selectedLight: '#93c5fd',
      selectedDark: '#47688c',
      frame: '#131823',
    },
    cyber: {
      light: '#243045',
      dark: '#111827',
      lastMoveLight: '#1b4d63',
      lastMoveDark: '#0e3447',
      selectedLight: '#0e7490',
      selectedDark: '#165b70',
      frame: '#0e131e',
    },
  };

  const currentTheme = themeColors[theme] || themeColors.emerald;

  return (
    <div
      className="relative aspect-square w-[min(calc(100vh-152px),calc(100vw-510px),680px)] xl:w-[min(calc(100vh-152px),720px)] 2xl:w-[min(calc(100vh-152px),760px)] max-w-full rounded-2xl p-2.5 select-none shrink-0 transition-[background-color] duration-200"
      style={{
        backgroundColor: currentTheme.frame,
        border: 'none',
        boxShadow: '0 12px 36px rgba(0, 0, 0, 0.36)',
      }}
    >
      <div
        data-ui-ignore=""
        className="relative grid grid-cols-8 grid-rows-8 w-full h-full rounded-[10px] overflow-hidden"
      >
        {ranks.map((rank) =>
          files.map((file) => {
            const sqName = `${String.fromCharCode('a'.charCodeAt(0) + file)}${rank + 1}`;
            const piece = boardMatrix[rank][file];
            const isLight = (rank + file) % 2 === 1;

            const isSelected = selectedSquare === sqName;
            const isTarget = targetsForSelected.includes(sqName);
            const isLastMove = lastMove && (lastMove.from === sqName || lastMove.to === sqName);

            const isKingInCheck =
              inCheck &&
              piece &&
              ((piece === 'K' && fen.split(' ')[1] === 'w') ||
                (piece === 'k' && fen.split(' ')[1] === 'b'));

            let bgColor = isLight ? currentTheme.light : currentTheme.dark;
            if (isLastMove) {
              bgColor = isLight ? currentTheme.lastMoveLight : currentTheme.lastMoveDark;
            }
            if (isSelected) {
              bgColor = isLight ? currentTheme.selectedLight : currentTheme.selectedDark;
            }

            const textColor = isLight ? currentTheme.dark : currentTheme.light;

            return (
              <div
                key={sqName}
                onClick={() => handleSquareClick(sqName)}
                onDragOver={handleDragOver}
                onDrop={(e) => handleDrop(e, sqName)}
                style={{ backgroundColor: isKingInCheck ? '#be123c' : bgColor }}
                className="relative flex items-center justify-center cursor-pointer transition-[background-color] duration-150"
              >
                {/* Rank coordinate (>= 12px floor) */}
                {file === (isFlipped ? 7 : 0) && (
                  <span
                    style={{ color: textColor }}
                    className="tnum absolute top-0.5 left-1 text-xs leading-none font-mono font-semibold pointer-events-none select-none"
                  >
                    {rank + 1}
                  </span>
                )}

                {/* File coordinate (>= 12px floor) */}
                {rank === (isFlipped ? 7 : 0) && (
                  <span
                    style={{ color: textColor }}
                    className="absolute bottom-0.5 right-1 text-xs leading-none font-mono font-semibold pointer-events-none select-none"
                  >
                    {String.fromCharCode('a'.charCodeAt(0) + file)}
                  </span>
                )}

                {/* Chess Piece */}
                {piece && (
                  <div
                    draggable
                    onDragStart={(e) => handleDragStart(e, sqName)}
                    className="w-[86%] h-[86%] z-10 cursor-grab active:cursor-grabbing transition-transform duration-100 hover:scale-[1.04]"
                  >
                    <PieceIcon piece={piece} />
                  </div>
                )}

                {/* Matte Legal Target Dot / Capture Ring */}
                {isTarget && (
                  <div className="absolute inset-0 flex items-center justify-center z-20 pointer-events-none">
                    {piece ? (
                      <div className="w-[88%] h-[88%] rounded-full border-[4px] border-emerald-400/80" />
                    ) : (
                      <div className="w-3.5 h-3.5 bg-emerald-400/80 rounded-full" />
                    )}
                  </div>
                )}
              </div>
            );
          })
        )}

        <ArrowOverlay candidates={coachCandidates} isFlipped={isFlipped} />
      </div>
    </div>
  );
};
