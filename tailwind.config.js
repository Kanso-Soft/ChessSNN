/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  theme: {
    extend: {
      colors: {
        dark: {
          950: '#0c0e13', // Level 0 Base Canvas
          900: '#13161e', // Level 1 Primary Surface / Panels
          850: '#1a1e28', // Level 2 Cards / Sub-groups
          800: '#222734', // Level 3 Controls / Segmented Active
          750: '#272d3d', // Level 3.5 Subtle Hover
          700: '#2f3649', // Level 4 Elevated Active / Modal Chrome
          600: '#3f475f',
        },
        well: {
          DEFAULT: '#0f1218',
        },
        fly: {
          neon: '#3dd69e',
          cyan: '#38bdf8',
          amber: '#fbbf24',
          crimson: '#fb7185',
          purple: '#a78bfa',
        }
      },
      fontFamily: {
        sans: ['Segoe UI Variable Text', 'Segoe UI Variable Display', 'Segoe UI', 'Inter', '-apple-system', 'BlinkMacSystemFont', 'sans-serif'],
        mono: ['Cascadia Mono', 'JetBrains Mono', 'Consolas', 'monospace'],
      },
    },
  },
  plugins: [],
}
