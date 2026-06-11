/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,ts,jsx,tsx}"],
  theme: {
    extend: {
      colors: {
        copilot: {
          bg: "rgba(255, 255, 255, 0.95)",
          border: "#e2e8f0",
          text: "#0f172a",
          success: "#10b981",
          warning: "#f59e0b",
          danger: "#ef4444",
        }
      }
    },
  },
  plugins: [],
};
