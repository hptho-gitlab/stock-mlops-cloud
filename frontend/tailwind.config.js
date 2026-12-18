/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{ts,tsx}'],
  theme: {
    extend: {
      colors: {
        canvas: '#0b0f14',
        surface: '#121720',
        elevated: '#171e2a',
        hairline: '#1c2431',
        ink: '#e6edf3',
        muted: '#8b949e',
        bull: '#16a34a',
        bullBright: '#22c55e',
        bear: '#dc2626',
        bearBright: '#ef4444',
        xgb: '#d97706',
        lstm: '#60a5fa',
      },
      fontFamily: {
        sans: [
          'Inter',
          '-apple-system',
          'BlinkMacSystemFont',
          '"Segoe UI"',
          'Roboto',
          'sans-serif',
        ],
        mono: [
          '"JetBrains Mono"',
          'ui-monospace',
          'SFMono-Regular',
          'Menlo',
          'Consolas',
          'monospace',
        ],
      },
    },
  },
  plugins: [],
};
