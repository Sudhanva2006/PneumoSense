/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,ts,jsx,tsx}"],
  theme: {
    extend: {
      fontFamily: {
        display: ['"Syne"', "system-ui", "sans-serif"],
        sans: ['"Plus Jakarta Sans"', "system-ui", "sans-serif"],
        mono: ['"Fira Code"', "ui-monospace", "monospace"],
      },
      colors: {
        obsidian: "#030A07",
        forestSurface: "#07140E",
        bioMint: "#00FF9D",
        emeraldBio: "#10B981",
        coralRisk: "#FF3366",
        amberWarn: "#FFB020",
      },
      boxShadow: {
        emeraldGlow: "0 0 28px rgba(0, 255, 157, 0.22)",
        coralGlow: "0 0 28px rgba(255, 51, 102, 0.24)",
        amberGlow: "0 0 28px rgba(255, 176, 32, 0.22)",
        bioDepth: "0 22px 55px -12px rgba(0, 0, 0, 0.85)",
      },
    },
  },
  plugins: [],
};
