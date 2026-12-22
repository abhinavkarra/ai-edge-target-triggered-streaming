const {defineConfig} = require("@playwright/test");
const os = require("node:os");
const path = require("node:path");

module.exports = defineConfig({
  testDir: "./tests/browser",
  use: {
    browserName: process.env.PLAYWRIGHT_BROWSER || "chromium"
  },
  reporter: "line",
  webServer: {
    command: "python -m edge.web_app",
    url: "http://127.0.0.1:8766/api/state",
    reuseExistingServer: !process.env.CI,
    timeout: 180000,
    env: {
      EDGE_RUNTIME_DIR: path.join(os.tmpdir(), "edge-video-console-playwright")
    }
  }
});
