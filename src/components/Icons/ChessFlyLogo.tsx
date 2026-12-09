import React from 'react';

interface ChessFlyLogoProps {
  className?: string;
}

export const ChessFlyLogo: React.FC<ChessFlyLogoProps> = ({ className = 'w-8 h-8' }) => {
  return (
    <svg
      viewBox="0 0 512 512"
      className={className}
      xmlns="http://www.w3.org/2000/svg"
    >
      <defs>
        <linearGradient id="cfBgGrad" x1="0%" y1="0%" x2="100%" y2="100%">
          <stop offset="0%" stopColor="#0b132b" />
          <stop offset="50%" stopColor="#0a192f" />
          <stop offset="100%" stopColor="#020813" />
        </linearGradient>

        <linearGradient id="cfKnightGrad" x1="0%" y1="0%" x2="100%" y2="100%">
          <stop offset="0%" stopColor="#10b981" />
          <stop offset="40%" stopColor="#06b6d4" />
          <stop offset="100%" stopColor="#3b82f6" />
        </linearGradient>

        <linearGradient id="cfWingLeft" x1="100%" y1="50%" x2="0%" y2="0%">
          <stop offset="0%" stopColor="rgba(16, 185, 129, 0.45)" />
          <stop offset="70%" stopColor="rgba(6, 182, 212, 0.2)" />
          <stop offset="100%" stopColor="rgba(59, 130, 246, 0.05)" />
        </linearGradient>

        <linearGradient id="cfWingRight" x1="0%" y1="50%" x2="100%" y2="0%">
          <stop offset="0%" stopColor="rgba(16, 185, 129, 0.45)" />
          <stop offset="70%" stopColor="rgba(6, 182, 212, 0.2)" />
          <stop offset="100%" stopColor="rgba(59, 130, 246, 0.05)" />
        </linearGradient>

        <radialGradient id="cfEye" cx="40%" cy="40%" r="60%">
          <stop offset="0%" stopColor="#ff4b72" />
          <stop offset="60%" stopColor="#e11d48" />
          <stop offset="100%" stopColor="#881337" />
        </radialGradient>

        <linearGradient id="cfGold" x1="0%" y1="0%" x2="100%" y2="100%">
          <stop offset="0%" stopColor="#fef08a" />
          <stop offset="50%" stopColor="#f59e0b" />
          <stop offset="100%" stopColor="#b45309" />
        </linearGradient>

        <filter id="cfGlow" x="-20%" y="-20%" width="140%" height="140%">
          <feGaussianBlur stdDeviation="8" result="blur" />
          <feComposite in="SourceGraphic" in2="blur" operator="over" />
        </filter>
      </defs>

      {/* Outer Shield */}
      <rect x="16" y="16" width="480" height="480" rx="110" fill="url(#cfBgGrad)" stroke="#10b981" strokeWidth="6" strokeOpacity="0.5" />

      {/* Chess Grid Lines */}
      <g opacity="0.08" stroke="#ffffff" strokeWidth="2">
        <line x1="80" y1="120" x2="432" y2="120" />
        <line x1="80" y1="184" x2="432" y2="184" />
        <line x1="80" y1="248" x2="432" y2="248" />
        <line x1="80" y1="312" x2="432" y2="312" />
        <line x1="80" y1="376" x2="432" y2="376" />
        <line x1="136" y1="80" x2="136" y2="432" />
        <line x1="200" y1="80" x2="200" y2="432" />
        <line x1="264" y1="80" x2="264" y2="432" />
        <line x1="328" y1="80" x2="328" y2="432" />
        <line x1="392" y1="80" x2="392" y2="432" />
      </g>

      {/* Left Wing */}
      <path
        d="M 230 220 C 150 120, 60 140, 50 230 C 40 310, 140 340, 220 280 Z"
        fill="url(#cfWingLeft)"
        stroke="#38bdf8"
        strokeWidth="3.5"
        strokeOpacity="0.8"
      />
      <path
        d="M 220 230 Q 130 180 80 220 M 160 205 Q 110 270 90 280 M 180 240 Q 140 290 120 310"
        fill="none"
        stroke="#06b6d4"
        strokeWidth="2"
        strokeOpacity="0.6"
        strokeDasharray="6,3"
      />

      {/* Right Wing */}
      <path
        d="M 282 220 C 362 120, 452 140, 462 230 C 472 310, 372 340, 292 280 Z"
        fill="url(#cfWingRight)"
        stroke="#38bdf8"
        strokeWidth="3.5"
        strokeOpacity="0.8"
      />
      <path
        d="M 292 230 Q 382 180 432 220 M 352 205 Q 402 270 422 280 M 332 240 Q 372 290 392 310"
        fill="none"
        stroke="#06b6d4"
        strokeWidth="2"
        strokeOpacity="0.6"
        strokeDasharray="6,3"
      />

      {/* Knight Body */}
      <g filter="url(#cfGlow)">
        <path d="M 160 420 L 352 420 C 352 400, 336 390, 320 380 L 192 380 C 176 390, 160 400, 160 420 Z" fill="url(#cfKnightGrad)" />
        <rect x="140" y="420" width="232" height="20" rx="8" fill="#10b981" />

        <path
          d="M 192 380
             C 192 320, 170 270, 190 200
             C 198 170, 220 120, 256 95
             C 270 120, 295 130, 310 145
             C 330 165, 340 195, 310 225
             C 285 245, 275 240, 265 245
             C 255 250, 250 260, 260 275
             C 280 305, 315 330, 320 380
             Z"
          fill="url(#cfKnightGrad)"
        />

        {/* Mane Nodes */}
        <circle cx="205" cy="170" r="7" fill="#fef08a" />
        <circle cx="188" cy="220" r="7" fill="#fef08a" />
        <circle cx="180" cy="275" r="7" fill="#fef08a" />
        <circle cx="185" cy="330" r="7" fill="#fef08a" />
        <path d="M 205 170 L 188 220 L 180 275 L 185 330" stroke="#fef08a" strokeWidth="3" fill="none" strokeOpacity="0.8" />
      </g>

      {/* Ruby Eye */}
      <ellipse cx="295" cy="180" rx="22" ry="26" transform="rotate(-15 295 180)" fill="url(#cfEye)" stroke="#fda4af" strokeWidth="3" />
      <circle cx="290" cy="174" r="5" fill="#ffffff" opacity="0.8" />
      <circle cx="302" cy="188" r="3" fill="#ffffff" opacity="0.5" />

      {/* Crown */}
      <path d="M 240 95 L 256 60 L 272 95 L 290 75 L 285 105 Z" fill="url(#cfGold)" filter="url(#cfGlow)" />
      <circle cx="256" cy="60" r="5" fill="#ffffff" />
    </svg>
  );
};


