/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,ts,jsx,tsx}'],
  theme: {
    extend: {
      fontFamily: {
        sans: ['"Space Grotesk"', 'system-ui', '-apple-system', 'sans-serif'],
        display: ['"Space Grotesk"', 'system-ui', '-apple-system', 'sans-serif'],
        mono: ['"JetBrains Mono"', 'ui-monospace', 'SFMono-Regular', 'monospace'],
      },
      colors: {
        void: '#07080A',
        hud: '#0E1015',
        obsidian: {
          950: '#07080A',
          900: '#0E1015',
          800: '#161922',
          700: '#222735',
          600: '#32394D',
        },
        solar: '#F59E0B',
        laser: '#38BDF8',
        signal: '#10B981',
        alert: '#F43F5E',
        telemetry: '#8A91A0',
      },
    },
  },
  plugins: [],
};
