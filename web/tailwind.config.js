/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{ts,tsx}'],
  theme: {
    extend: {
      colors: {
        bg: '#0B0F14',
        panel: '#111826',
        raised: '#16202F',
        border: '#1F2A3A',
        text: '#E6EDF7',
        muted: '#8A97A8',
        accent: '#2DD4BF',
        danger: '#F87171',
        // Auxiliary semantic colour for abstention / degraded warnings.
        warning: '#FBBF24',
      },
      fontFamily: {
        sans: [
          'Inter',
          'ui-sans-serif',
          'system-ui',
          '-apple-system',
          'Segoe UI',
          'Roboto',
          'Helvetica Neue',
          'Arial',
          'sans-serif',
        ],
      },
    },
  },
  plugins: [],
}
