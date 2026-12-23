/** Configuração do Tailwind usada para compilar centro_comando.css.
 *  Build (uma vez, sem custo e sem runtime):
 *    npx tailwindcss@3.4.19 -c tailwind.config.js -i centro_comando.tailwind.css -o centro_comando.css --minify
 */
/** @type {import('tailwindcss').Config} */
module.exports = {
  // relative: true resolve o HTML a partir da pasta deste config (funciona de qualquer diretório)
  content: { relative: true, files: ['./centro_comando.html'] },
  theme: {
    extend: {
      colors: {
        gold: {
          50: '#fff9e6',
          100: '#fdf0c8',
          200: '#f7df96',
          300: '#efc765',
          400: '#e2ac3f',
          500: '#d0921f',
          600: '#b17613',
          700: '#8c5a0e',
          800: '#68420b',
          900: '#472c07',
          950: '#2a1904',
        },
        night: {
          50: '#f5ecd9',
          100: '#e7dcc5',
          200: '#cbbd9f',
          300: '#b6a582',
          400: '#8f7d5e',
          500: '#6f6047',
          600: '#554834',
          700: '#3d3324',
          800: '#262017',
          900: '#14110b',
          950: '#090806',
        },
        ivory: '#f5ecd9',
        champagne: '#c9b790',
      },
      fontFamily: {
        display: ['"Bahnschrift"', '"Segoe UI Variable Display"', '"Segoe UI"', 'Tahoma', 'sans-serif'],
        sans: ['"Segoe UI Variable"', '"Segoe UI"', 'system-ui', '-apple-system', 'BlinkMacSystemFont', 'Tahoma', 'sans-serif'],
        mono: ['"Cascadia Mono"', '"Cascadia Code"', 'Consolas', '"Courier New"', 'monospace'],
      },
      boxShadow: {
        card: '0 24px 60px -34px rgba(0, 0, 0, 0.85), 0 2px 6px -2px rgba(0, 0, 0, 0.45)',
        'card-hover': '0 30px 70px -32px rgba(0, 0, 0, 0.9), 0 2px 8px -2px rgba(0, 0, 0, 0.5)',
        glow: '0 12px 32px -10px rgba(226, 172, 63, 0.55)',
        'glow-lg': '0 18px 46px -12px rgba(226, 172, 63, 0.65)',
      },
      borderRadius: {
        '4xl': '28px',
      },
    },
  },
  plugins: [],
};
