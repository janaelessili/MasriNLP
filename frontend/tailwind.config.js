/** @type {import('tailwindcss').Config} */
export default {
  darkMode: "class",
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        navy: {
          950: "#0B1219",
          900: "#101923",
          800: "#192632",
          700: "#223344",
        },
        emeraldBrand: {
          DEFAULT: "#16835F",
          light: "#34D399",
          dark: "#0E6246",
        },
        lightSurface: {
          bg: "#F5F7F9",
          card: "#FFFFFF",
          border: "#E2E8F0",
        },
      },
      fontFamily: {
        sans: [
          "system-ui",
          "-apple-system",
          "Segoe UI",
          "Tahoma",
          "Noto Sans Arabic",
          "Arial",
          "sans-serif",
        ],
        mono: [
          "Cascadia Code",
          "Consolas",
          "ui-monospace",
          "SFMono-Regular",
          "monospace",
        ],
      },
    },
  },
  plugins: [],
};
