/** Configuração do Tailwind usada para compilar centro_comando.css.
 *  Build (uma vez, sem custo e sem runtime):
 *    npx tailwindcss@3.4.19 -c tailwind.config.js -i centro_comando.tailwind.css -o centro_comando.css --minify
 */
/** @type {import('tailwindcss').Config} */
module.exports = {
  content: ['./centro_comando.html'],
  theme: {
    extend: {
      colors: {
        cream: '#fffdf5',
        sun: {
          50: '#fffbeb',
          100: '#fef3c7',
          200: '#fde68a',
          300: '#fcd34d',
          400: '#fbbf24',
          500: '#f59e0b',
          600: '#d97706',
          700: '#b45309',
          800: '#92400e',
          900: '#78350f',
        },
        ink: {
          50: '#fafaf9',
          100: '#f5f5f4',
          200: '#e7e5e4',
          300: '#d6d3d1',
          400: '#a8a29e',
          500: '#78716c',
          600: '#57534e',
          700: '#44403c',
          800: '#292524',
          900: '#1c1917',
          950: '#0c0a09',
        },
      },
      fontFamily: {
        display: ['"Bahnschrift"', '"Segoe UI Variable Display"', '"Segoe UI"', 'Tahoma', 'sans-serif'],
        sans: ['"Segoe UI Variable"', '"Segoe UI"', 'system-ui', '-apple-system', 'BlinkMacSystemFont', 'Tahoma', 'sans-serif'],
        mono: ['"Cascadia Mono"', '"Cascadia Code"', 'Consolas', '"Courier New"', 'monospace'],
      },
      boxShadow: {
        card: '0 24px 60px -34px rgba(120, 53, 15, 0.35), 0 2px 6px -2px rgba(120, 53, 15, 0.08)',
        'card-hover': '0 30px 70px -32px rgba(180, 83, 9, 0.42), 0 2px 8px -2px rgba(120, 53, 15, 0.12)',
        glow: '0 12px 32px -10px rgba(245, 158, 11, 0.55)',
        'glow-lg': '0 18px 46px -12px rgba(245, 158, 11, 0.65)',
      },
      borderRadius: {
        '4xl': '28px',
      },
    },
  },
  plugins: [],
};
