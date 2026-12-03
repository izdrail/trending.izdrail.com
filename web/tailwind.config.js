/** @type {import('tailwindcss').Config} */
// Laravel Company design tokens (same palette as trafic.izdrail.com).
export default {
  content: ['./index.html', './src/**/*.{vue,ts}'],
  theme: {
    extend: {
      colors: {
        'payflo-purple': '#7c3aed',
        'payflo-blue': '#3b82f6',
        'payflo-pink': '#ec4899',
        'payflo-gray': '#1e293b',
        'payflo-dark': '#0f172a',
        'payflo-darker': '#020617',
      },
      fontFamily: { sans: ['Nunito', 'ui-sans-serif', 'system-ui', 'sans-serif'] },
    },
  },
  plugins: [],
};
