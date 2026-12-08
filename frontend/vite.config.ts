import { resolve } from "node:path";
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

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
    outDir: "../web",
    emptyOutDir: true,
    cssCodeSplit: false,
    assetsInlineLimit: 104857600,
    sourcemap: false,
    rollupOptions: {
      input: resolve(__dirname, "src/main.tsx"),
      external: [/^(\.\.\/)+scripts\/app\.js$/],
      output: {
        format: "es",
        entryFileNames: "xcn_every_prompt.js",
        inlineDynamicImports: true,
        assetFileNames: (assetInfo) => {
          if (assetInfo.name && assetInfo.name.endsWith(".css")) {
            return "css/studio.css";
          }
          return "assets/[name]-[hash][extname]";
        },
      },
    },
  },
});
