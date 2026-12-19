import { resolve } from "node:path";
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

// Standalone WebUI build (`/xcn`, `/xcn_every_prompt/app`).
// Outputs to `../webapp/` (NOT `../web/`) so ComfyUI's recursive JS
// extension scanner never auto-executes the standalone SPA inside the canvas.
export default defineConfig({
  plugins: [react(), tailwindcss()],
  define: {
    "process.env.NODE_ENV": JSON.stringify("production"),
  },
  resolve: {
    alias: {
      "@": resolve(__dirname, "src"),
    },
  },
  build: {
    outDir: "../webapp",
    emptyOutDir: true,
    cssCodeSplit: false,
    assetsInlineLimit: 104857600,
    sourcemap: false,
    rollupOptions: {
      input: resolve(__dirname, "src/webapp.tsx"),
      output: {
        format: "es",
        entryFileNames: "xcn_webapp.js",
        inlineDynamicImports: true,
        assetFileNames: (assetInfo) => {
          if (assetInfo.name && assetInfo.name.endsWith(".css")) {
            return "webapp.css";
          }
          return "assets/[name]-[hash][extname]";
        },
      },
    },
  },
});
