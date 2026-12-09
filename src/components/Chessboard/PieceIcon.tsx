import React from 'react';

interface PieceIconProps {
  piece: string; // 'P', 'N', 'B', 'R', 'Q', 'K', 'p', 'n', 'b', 'r', 'q', 'k'
  className?: string;
}

export const PieceIcon: React.FC<PieceIconProps> = ({ piece, className = "w-full h-full" }) => {
  const isWhite = piece === piece.toUpperCase();
  const type = piece.toLowerCase();

  // Color palettes for tournament-grade pieces
  const fill = isWhite ? "#ffffff" : "#1e1e24";
  const stroke = isWhite ? "#262626" : "#e4e4e7";
  const highlight = isWhite ? "#f8fafc" : "#2d3748";

  switch (type) {
    case 'p':
      return (
        <svg viewBox="0 0 45 45" className={`${className} filter drop-shadow-[0_2px_4px_rgba(0,0,0,0.4)]`}>
          <defs>
            <linearGradient id={`p-grad-${isWhite ? 'w' : 'b'}`} x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor={isWhite ? "#ffffff" : "#383842"} />
              <stop offset="100%" stopColor={isWhite ? "#e2e8f0" : "#121217"} />
            </linearGradient>
          </defs>
          <path
            d="m 22.5,9 c -2.21,0 -4,1.79 -4,4 0,0.89 0.29,1.71 0.78,2.38 C 17.33,16.5 16,18.59 16,21 c 0,2.03 0.94,3.84 2.41,5.03 C 15.41,27.09 11,31.58 11,39.5 l 23,0 c 0,-7.92 -4.41,-12.41 -7.41,-13.47 C 28.06,24.84 29,23.03 29,21 29,18.59 27.67,16.5 25.72,15.38 26.21,14.71 26.5,13.89 26.5,13 26.5,10.79 24.71,9 22.5,9 z"
            fill={`url(#p-grad-${isWhite ? 'w' : 'b'})`}
            stroke={stroke}
            strokeWidth="1.6"
            strokeLinecap="round"
          />
        </svg>
      );
    case 'n':
      return (
        <svg viewBox="0 0 45 45" className={`${className} filter drop-shadow-[0_2px_4px_rgba(0,0,0,0.4)]`}>
          <defs>
            <linearGradient id={`n-grad-${isWhite ? 'w' : 'b'}`} x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor={isWhite ? "#ffffff" : "#383842"} />
              <stop offset="100%" stopColor={isWhite ? "#e2e8f0" : "#121217"} />
            </linearGradient>
          </defs>
          <path
            d="m 22,10 c 10.5,1 16.5,8 16,29 L 15,39 C 15,31 16,28 11,20 c 3,0 6,1 9,-2 -2,-4 -7,-4 -7,-4 0,0 2,-4 11,-4 z"
            fill={`url(#n-grad-${isWhite ? 'w' : 'b'})`}
            stroke={stroke}
            strokeWidth="1.6"
            strokeLinecap="round"
          />
          <circle cx="20" cy="14" r="1.5" fill={stroke} />
        </svg>
      );
    case 'b':
      return (
        <svg viewBox="0 0 45 45" className={`${className} filter drop-shadow-[0_2px_4px_rgba(0,0,0,0.4)]`}>
          <defs>
            <linearGradient id={`b-grad-${isWhite ? 'w' : 'b'}`} x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor={isWhite ? "#ffffff" : "#383842"} />
              <stop offset="100%" stopColor={isWhite ? "#e2e8f0" : "#121217"} />
            </linearGradient>
          </defs>
          <path
            d="m 9,36 c 3.39,-0.97 10.11,0.43 13.5,-2 3.39,2.43 10.11,1.03 13.5,2 0,0 1.65,0.54 3,2 -0.68,0.97 -1.65,0.99 -3,1 -3.39,-0.21 -10.11,0.46 -13.5,-1 -3.39,1.46 -10.11,0.79 -13.5,1 -1.35,-0.01 -2.32,-0.03 -3,-1 1.35,-1.46 3,-2 3,-2 z"
            fill={`url(#b-grad-${isWhite ? 'w' : 'b'})`}
            stroke={stroke}
            strokeWidth="1.6"
          />
          <path
            d="m 15,32 c 2.5,2.5 12.5,2.5 15,0 0.5,-1.5 0,-2 0,-2 0,-2.5 -2.5,-4 -2.5,-4 5.5,-1.5 6,-11.5 -5,-15.5 -11,4 -10.5,14 -5,15.5 0,0 -2.5,1.5 -2.5,4 0,0 -0.5,0.5 0,2 z"
            fill={`url(#b-grad-${isWhite ? 'w' : 'b'})`}
            stroke={stroke}
            strokeWidth="1.6"
          />
          <circle cx="22.5" cy="8" r="2" fill={fill} stroke={stroke} strokeWidth="1.6" />
          <path d="M 17.5,26 L 27.5,26" stroke={stroke} strokeWidth="1.6" />
          <path d="M 22.5,21 L 22.5,31" stroke={stroke} strokeWidth="1.6" />
        </svg>
      );
    case 'r':
      return (
        <svg viewBox="0 0 45 45" className={`${className} filter drop-shadow-[0_2px_4px_rgba(0,0,0,0.4)]`}>
          <defs>
            <linearGradient id={`r-grad-${isWhite ? 'w' : 'b'}`} x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor={isWhite ? "#ffffff" : "#383842"} />
              <stop offset="100%" stopColor={isWhite ? "#e2e8f0" : "#121217"} />
            </linearGradient>
          </defs>
          <path
            d="m 9,39 27,0 c 0,-3 -2.5,-3.5 -3,-4 l -21,0 c -0.5,0.5 -3,1 -3,4 z"
            fill={`url(#r-grad-${isWhite ? 'w' : 'b'})`}
            stroke={stroke}
            strokeWidth="1.6"
          />
          <path
            d="m 12,35 21,0 c 0,-2 -1.5,-2.5 -2,-3.5 l -17,0 c -0.5,1 -2,1.5 -2,3.5 z"
            fill={`url(#r-grad-${isWhite ? 'w' : 'b'})`}
            stroke={stroke}
            strokeWidth="1.6"
          />
          <path
            d="m 14,31.5 17,0 c 0,-5 -2,-6.5 -2,-13.5 l -13,0 c 0,7 -2,8.5 -2,13.5 z"
            fill={`url(#r-grad-${isWhite ? 'w' : 'b'})`}
            stroke={stroke}
            strokeWidth="1.6"
          />
          <path
            d="m 11,14 23,0 0,-5 -4,0 0,2 -3.5,0 0,-2 -4,0 0,2 -3.5,0 0,-2 -4,0 z"
            fill={`url(#r-grad-${isWhite ? 'w' : 'b'})`}
            stroke={stroke}
            strokeWidth="1.6"
          />
        </svg>
      );
    case 'q':
      return (
        <svg viewBox="0 0 45 45" className={`${className} filter drop-shadow-[0_2px_4px_rgba(0,0,0,0.4)]`}>
          <defs>
            <linearGradient id={`q-grad-${isWhite ? 'w' : 'b'}`} x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor={isWhite ? "#ffffff" : "#383842"} />
              <stop offset="100%" stopColor={isWhite ? "#e2e8f0" : "#121217"} />
            </linearGradient>
          </defs>
          <path
            d="m 9,26 c 8.5,-1.5 21,-1.5 27,0 l 2,-12 -7,11 -4,-15 -4.5,15 -7,-11 2.5,12 z"
            fill={`url(#q-grad-${isWhite ? 'w' : 'b'})`}
            stroke={stroke}
            strokeWidth="1.6"
          />
          <path
            d="m 9,26 c 0,2 1.5,2 2.5,4 2.5,4 1,6 1,8.5 l 20,0 c 0,-2.5 -1.5,-4.5 1,-8.5 1,-2 2.5,-2 2.5,-4 -8.5,-1.5 -18.5,-1.5 -27,0 z"
            fill={`url(#q-grad-${isWhite ? 'w' : 'b'})`}
            stroke={stroke}
            strokeWidth="1.6"
          />
          <circle cx="6" cy="12" r="2" fill={highlight} stroke={stroke} strokeWidth="1.6" />
          <circle cx="14" cy="9" r="2" fill={highlight} stroke={stroke} strokeWidth="1.6" />
          <circle cx="22.5" cy="8" r="2" fill={highlight} stroke={stroke} strokeWidth="1.6" />
          <circle cx="31" cy="9" r="2" fill={highlight} stroke={stroke} strokeWidth="1.6" />
          <circle cx="39" cy="12" r="2" fill={highlight} stroke={stroke} strokeWidth="1.6" />
        </svg>
      );
    case 'k':
      return (
        <svg viewBox="0 0 45 45" className={`${className} filter drop-shadow-[0_2px_4px_rgba(0,0,0,0.4)]`}>
          <defs>
            <linearGradient id={`k-grad-${isWhite ? 'w' : 'b'}`} x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor={isWhite ? "#ffffff" : "#383842"} />
              <stop offset="100%" stopColor={isWhite ? "#e2e8f0" : "#121217"} />
            </linearGradient>
          </defs>
          <path
            d="m 22.5,11.5 c 0,0 -4.5,-4 -4.5,-7 0,-1.5 1.5,-2.5 3,-2.5 1.5,0 1.5,1.5 1.5,1.5 0,0 0,-1.5 1.5,-1.5 1.5,0 3,1 3,2.5 0,3 -4.5,7 -4.5,7 z"
            fill={`url(#k-grad-${isWhite ? 'w' : 'b'})`}
            stroke={stroke}
            strokeWidth="1.6"
          />
          <path
            d="m 11.5,37 c 5.5,3.5 15.5,3.5 21,0 0,-2 0,-3 -1,-4 -3.5,-3.5 -4.5,-4.5 -4.5,-8.5 0,-4.5 2.5,-7 2.5,-7 -3.5,1.5 -7,0 -7,-3 0,3 -3.5,4.5 -7,3 0,0 2.5,2.5 2.5,7 0,4 -1,5 -4.5,8.5 -1,1 -1,2 -1,4 z"
            fill={`url(#k-grad-${isWhite ? 'w' : 'b'})`}
            stroke={stroke}
            strokeWidth="1.6"
          />
          <path d="M 11.5,30 C 17,27 28,27 33.5,30" stroke={stroke} strokeWidth="1.6" fill="none" />
          <path d="M 12,33.5 C 17,31.5 28,31.5 33,33.5" stroke={stroke} strokeWidth="1.6" fill="none" />
          <path d="M 22.5,4.5 L 22.5,10" stroke={stroke} strokeWidth="1.6" />
          <path d="M 20,7 L 25,7" stroke={stroke} strokeWidth="1.6" />
        </svg>
      );
    default:
      return null;
  }
};
