/**
 * Real headless Chromium CDP full-stack browser QA & multi-viewport screenshot capture.
 * Uses natively installed Edge/Chrome + built-in Node 24 WebSocket/fetch (zero npm/C: footprint).
 */
import { spawn } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const FRONTEND_URL = process.env.MASRINLP_FRONTEND_URL || "http://localhost:5173";
const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const ROOT = path.resolve(__dirname, "..");
const PROFILE_DIR = path.join(ROOT, ".tmp", "cdp_browser_qa");
const SHOT_DIR = path.join(ROOT, "reports", "frontend", "screenshots");
const REPORT_PATH = path.join(ROOT, "results", "refinement", "browser_qa_report.json");

const BROWSER_CANDIDATES = [
  "C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe",
  "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe",
];

function findBrowser() {
  for (const p of BROWSER_CANDIDATES) {
    if (fs.existsSync(p)) return p;
  }
  throw new Error("Neither Chrome nor Edge found on system.");
}

async function waitForDevTools(port = 9223) {
  const deadline = Date.now() + 20000;
  while (Date.now() < deadline) {
    try {
      const res = await fetch(`http://127.0.0.1:${port}/json/list`);
      if (res.ok) {
        const pages = await res.json();
        const pg = pages.find((p) => p.type === "page") ?? pages[0];
        if (pg?.webSocketDebuggerUrl) return pg.webSocketDebuggerUrl;
      }
    } catch {
      // retry
    }
    await new Promise((r) => setTimeout(r, 250));
  }
  throw new Error("Timed out waiting for headless browser DevTools endpoint.");
}

class CDPClient {
  constructor(wsUrl) {
    this.ws = new WebSocket(wsUrl);
    this.id = 0;
    this.pending = new Map();
    this.consoleErrors = [];
    this.exceptions = [];
  }

  async connect() {
    await new Promise((resolve, reject) => {
      this.ws.addEventListener("open", resolve, { once: true });
      this.ws.addEventListener("error", reject, { once: true });
    });
    this.ws.addEventListener("message", (evt) => {
      const msg = JSON.parse(String(evt.data));
      if (msg.id && this.pending.has(msg.id)) {
        const { resolve, reject } = this.pending.get(msg.id);
        this.pending.delete(msg.id);
        if (msg.error) reject(new Error(`${msg.error.code}: ${msg.error.message}`));
        else resolve(msg.result);
      } else if (msg.method === "Runtime.consoleAPICalled" && msg.params?.type === "error") {
        this.consoleErrors.push(msg.params.args?.map((a) => a.value ?? a.description).join(" ") || "console.error");
      } else if (msg.method === "Runtime.exceptionThrown") {
        this.exceptions.push(msg.params?.exceptionDetails?.text || "uncaught exception");
      }
    });
  }

  send(method, params = {}, timeoutMs = 25000) {
    const id = ++this.id;
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        if (this.pending.has(id)) {
          this.pending.delete(id);
          reject(new Error(`CDP command timed out after ${timeoutMs}ms: ${method}`));
        }
      }, timeoutMs);
      this.pending.set(id, {
        resolve: (val) => {
          clearTimeout(timer);
          resolve(val);
        },
        reject: (err) => {
          clearTimeout(timer);
          reject(err);
        },
      });
      this.ws.send(JSON.stringify({ id, method, params }));
    });
  }

  async evalJS(expression) {
    const res = await this.send("Runtime.evaluate", {
      expression,
      awaitPromise: true,
      returnByValue: true,
    });
    if (res.exceptionDetails) {
      throw new Error(`Eval error: ${JSON.stringify(res.exceptionDetails)}`);
    }
    return res.result?.value;
  }

  async waitForCondition(jsBoolExpr, timeoutMs = 15000) {
    const deadline = Date.now() + timeoutMs;
    while (Date.now() < deadline) {
      const ok = await this.evalJS(`Boolean(${jsBoolExpr})`);
      if (ok) return true;
      await new Promise((r) => setTimeout(r, 200));
    }
    throw new Error(`Timed out waiting for condition: ${jsBoolExpr}`);
  }

  async navigate(url, waitExpr = "document.readyState === 'complete'") {
    await this.send("Page.navigate", { url });
    await new Promise((r) => setTimeout(r, 500));
    await this.waitForCondition(waitExpr, 15000);
    await new Promise((r) => setTimeout(r, 400));
  }

  async setViewport(width, height) {
    await this.send("Emulation.setDeviceMetricsOverride", {
      width,
      height,
      deviceScaleFactor: 1,
      mobile: width < 768,
    });
    await new Promise((r) => setTimeout(r, 250));
  }

  async screenshot(filename) {
    const res = await this.send("Page.captureScreenshot", { format: "png", fromSurface: true });
    const full = path.join(SHOT_DIR, filename);
    fs.writeFileSync(full, Buffer.from(res.data, "base64"));
    return full;
  }

  close() {
    this.ws.close();
  }
}

async function run() {
  fs.mkdirSync(PROFILE_DIR, { recursive: true });
  fs.mkdirSync(SHOT_DIR, { recursive: true });
  fs.mkdirSync(path.dirname(REPORT_PATH), { recursive: true });

  const browserPath = findBrowser();
  const proc = spawn(
    browserPath,
    [
      "--headless=new",
      "--disable-gpu",
      "--no-first-run",
      "--no-default-browser-check",
      "--remote-debugging-port=9223",
      `--user-data-dir=${PROFILE_DIR}`,
      "about:blank",
    ],
    { stdio: "ignore" }
  );

  let client;
  const report = {
    captured_utc: new Date().toISOString(),
    browser_executable: browserPath,
    frontend_url: FRONTEND_URL,
    viewport_overflow_checks: [],
    functional_checks: {},
    screenshots: [],
    console_errors: [],
    uncaught_exceptions: [],
    passed: false,
  };

  try {
    const wsUrl = await waitForDevTools(9223);
    client = new CDPClient(wsUrl);
    await client.connect();
    await client.send("Page.enable");
    await client.send("Runtime.enable");
    await client.send("DOM.enable");

    const ensureLocale = async (targetLocale) => {
      const current = await client.evalJS("document.documentElement.lang");
      if (current !== targetLocale) {
        const btnText = targetLocale === "ar" ? "العربية" : "English";
        await client.evalJS(
          `Array.from(document.querySelectorAll('header button')).find(b => b.textContent.includes('${btnText}')).click()`
        );
        await client.waitForCondition(`document.documentElement.lang === '${targetLocale}'`, 5000);
        await new Promise((r) => setTimeout(r, 200));
      }
    };

    const ensureTheme = async (targetDark) => {
      const isDark = await client.evalJS("document.documentElement.classList.contains('dark')");
      if (Boolean(isDark) !== Boolean(targetDark)) {
        await client.evalJS(
          `Array.from(document.querySelectorAll('header button')).find(b => {
            const label = (b.getAttribute('aria-label') || '').toLowerCase();
            return label.includes('theme') || label.includes('المظهر');
          }).click()`
        );
        await client.waitForCondition(
          `document.documentElement.classList.contains('dark') === ${Boolean(targetDark)}`,
          5000
        );
        await new Promise((r) => setTimeout(r, 200));
      }
    };

    // Start from deterministic clean storage in English Light
    await client.navigate(`${FRONTEND_URL}/`, "document.body.innerText.trim().length > 40");
    await client.evalJS("localStorage.clear()");
    await client.send("Page.reload", {});
    await client.waitForCondition("document.body.innerText.includes('Backend Online')", 15000);
    await ensureLocale("en");
    await ensureTheme(false);

    // 1. Check all 8 routes across 5 viewports cleanly for zero horizontal overflow & live load
    console.log("[QA] Step 1: Checking 8 routes x 5 viewports...");
    const routes = ["/", "/workspace", "/franco", "/text-processing", "/sentiment", "/intent", "/laboratory", "/settings"];
    const viewports = [
      { name: "desktop_1440", width: 1440, height: 900 },
      { name: "laptop_1280", width: 1280, height: 800 },
      { name: "tablet_768", width: 768, height: 1024 },
      { name: "mobile_390", width: 390, height: 844 },
      { name: "mobile_360", width: 360, height: 800 },
    ];

    for (const route of routes) {
      await client.setViewport(1440, 900);
      await client.navigate(`${FRONTEND_URL}${route}`, "document.body.innerText.trim().length > 40");
      for (const vp of viewports) {
        await client.setViewport(vp.width, vp.height);
        const dims = await client.evalJS(`({
          scrollWidth: document.documentElement.scrollWidth,
          innerWidth: window.innerWidth,
          overflow: document.documentElement.scrollWidth > window.innerWidth + 1
        })`);
        report.viewport_overflow_checks.push({ route, viewport: vp.name, ...dims });
        if (dims.overflow) {
          throw new Error(`Horizontal overflow on ${route} @ ${vp.name}: ${JSON.stringify(dims)}`);
        }
      }
    }

    // 2. Capture Overview EN Light 1440 -> verify friendly model names -> toggle AR RTL Dark 1440
    console.log("[QA] Step 2: Overview EN Light & AR Dark RTL...");
    await client.setViewport(1440, 900);
    await client.navigate(`${FRONTEND_URL}/`, "document.body.innerText.includes('Backend Online')");
    await ensureLocale("en");
    await ensureTheme(false);
    const overviewEnText = await client.evalJS("document.body.innerText");
    report.functional_checks.overview_friendly_names = {
      has_intent_friendly_name: overviewEnText.includes("AraBERT — Intent Recognition"),
      no_raw_intent_key: !overviewEnText.includes("intent_transformer"),
    };
    report.screenshots.push(await client.screenshot("01_overview_en_light_1440.png"));

    await ensureLocale("ar");
    await ensureTheme(true);
    const arDarkState = await client.evalJS(`({
      dir: document.documentElement.dir,
      lang: document.documentElement.lang,
      dark: document.documentElement.classList.contains('dark'),
      textOk: document.body.innerText.includes('بطاقة NVIDIA CUDA') && document.body.innerText.includes('4 فئات للمشاعر') && document.body.innerText.includes('AraBERT — تصنيف النوايا')
    })`);
    report.functional_checks.arabic_rtl_dark_toggle = arDarkState;
    report.screenshots.push(await client.screenshot("02_overview_ar_dark_1440.png"));

    // Toggle back to EN Light cleanly + mobile 360 shot
    await ensureLocale("en");
    await ensureTheme(false);
    await client.setViewport(360, 800);
    await new Promise((r) => setTimeout(r, 300));
    report.screenshots.push(await client.screenshot("12_mobile_overview_360.png"));
    await client.setViewport(1440, 900);

    // 3. Workspace: validation checks + Positive Franco + Mixed Uncertain + OOS AR Dark RTL + Mobile 390
    console.log("[QA] Step 3: Workspace flows & validation checks...");
    await client.navigate(`${FRONTEND_URL}/workspace`, "document.querySelector('#masri-text-input') !== null");

    // Empty validation check
    await client.evalJS(`Array.from(document.querySelectorAll('button')).find(b => b.textContent.includes('Analyze Text')).click()`);
    await client.waitForCondition("document.body.innerText.includes('Please enter text')");
    report.functional_checks.empty_validation_ok = true;

    async function setTextarea(val) {
      await client.evalJS(`(() => {
        const ta = document.querySelector('#masri-text-input');
        const setter = Object.getOwnPropertyDescriptor(window.HTMLTextAreaElement.prototype, 'value').set;
        if (ta._valueTracker) ta._valueTracker.setValue('');
        setter.call(ta, ${JSON.stringify(val)});
        ta.dispatchEvent(new Event('input', { bubbles: true }));
      })()`);
      await new Promise((r) => setTimeout(r, 150));
    }

    async function submitTextarea(val, submitText = "Analyze Text") {
      await setTextarea(val);
      await client.evalJS(`Array.from(document.querySelectorAll('button')).find(b => b.textContent.includes(${JSON.stringify(submitText)})).click()`);
    }

    // Check oversized (>2000 chars) client guard cleanly
    await submitTextarea("a".repeat(2005));
    await client.waitForCondition("document.body.innerText.includes('exceeds the maximum limit')");
    report.functional_checks.oversized_validation_ok = true;

    // Run real Prompt 1: ana far7ana awy bel natiga (EN Light)
    await submitTextarea("ana far7ana awy bel natiga");
    await client.waitForCondition("document.body.innerText.includes('أنا فرحانة أوي بالنتيجة')");
    const p1Text = await client.evalJS("document.body.innerText");
    report.functional_checks.workspace_franco_natiga = {
      has_normalized: p1Text.includes("أنا فرحانة أوي بالنتيجة"),
      no_misleading_retained: !p1Text.includes("Ambiguous/Uncertain tokens retained"),
      no_redundant_sentiment: !p1Text.includes("Positive (POSITIVE)"),
    };
    report.screenshots.push(await client.screenshot("03_workspace_franco_result_en_light_1440.png"));

    // Run real Prompt 2: الموبايل حلو بس البطارية ضعيفة (EN Light)
    await submitTextarea("الموبايل حلو بس البطارية ضعيفة");
    await client.waitForCondition("document.body.innerText.includes('Uncertain Polarity')");
    const p2Text = await client.evalJS("document.body.innerText");
    report.functional_checks.workspace_mixed_sentiment = {
      has_uncertain_banner: p2Text.includes("Uncertain Polarity"),
      no_objective_duplicate: !p2Text.includes("Objective (OBJECTIVE)"),
    };
    report.screenshots.push(await client.screenshot("04_workspace_mixed_uncertain_en_light_1440.png"));

    // Switch to Dark + Arabic RTL and run Prompt 3: OOS Banking
    await ensureLocale("ar");
    await ensureTheme(true);
    await submitTextarea("عايز أحول 2000 جنيه من حسابي البنكي", "تحليل النص");
    await client.waitForCondition("document.body.innerText.includes('احتمال خارج نطاق النوايا')");
    const p3Text = await client.evalJS("document.body.innerText");
    report.functional_checks.workspace_oos_ar_dark = {
      has_oos_headline: p3Text.includes("احتمال خارج نطاق النوايا"),
      has_banking_explanation: p3Text.includes("بنكية"),
      hides_raw_send_email_until_expanded: !p3Text.includes("Top-3 Predicted"),
    };
    report.screenshots.push(await client.screenshot("05_workspace_oos_ar_dark_1440.png"));

    // Mobile 390 screenshot of active workspace result
    await client.setViewport(390, 844);
    await new Promise((r) => setTimeout(r, 300));
    report.screenshots.push(await client.screenshot("13_mobile_workspace_390.png"));
    await client.setViewport(1440, 900);

    // Back to EN Light
    await ensureLocale("en");
    await ensureTheme(false);

    // 4. Franco Converter standalone
    console.log("[QA] Step 4: Franco Converter standalone...");
    await client.navigate(`${FRONTEND_URL}/franco`, "document.querySelector('#masri-text-input') !== null");
    await client.evalJS(`Array.from(document.querySelectorAll('button')).find(b => b.textContent.includes('Convert to Egyptian Arabic')).click()`);
    await client.waitForCondition("document.body.innerText.includes('أنا عندي meeting بكرة')");
    report.screenshots.push(await client.screenshot("06_franco_converter_en_light_1440.png"));

    // 5. Text Processing both independent modes
    console.log("[QA] Step 5: Text Processing independent modes...");
    await client.navigate(`${FRONTEND_URL}/text-processing`, "document.querySelector('#masri-text-input') !== null");
    await client.evalJS(`Array.from(document.querySelectorAll('button')).find(b => b.textContent.includes('Detect Language & Spans')).click()`);
    await client.waitForCondition("document.body.innerText.includes('Token & Script Classification')");
    await client.evalJS(`Array.from(document.querySelectorAll('button')).find(b => b.textContent.includes('2. Conservative Display Normalization')).click()`);
    await new Promise((r) => setTimeout(r, 200));
    await client.evalJS(`Array.from(document.querySelectorAll('button')).find(b => b.textContent.includes('Normalize Display Text')).click()`);
    await client.waitForCondition("document.body.innerText.includes('Conservative Normalization Output')");
    report.screenshots.push(await client.screenshot("07_text_processing_norm_en_light_1440.png"));

    // 6. Sentiment Compare Mode
    console.log("[QA] Step 6: Sentiment Compare mode...");
    await client.navigate(`${FRONTEND_URL}/sentiment`, "document.querySelector('#masri-text-input') !== null");
    await client.evalJS(`Array.from(document.querySelectorAll('button')).find(b => b.textContent.includes('Compare AraBERT')).click()`);
    await new Promise((r) => setTimeout(r, 200));
    await client.evalJS(`Array.from(document.querySelectorAll('button')).find(b => b.textContent.includes('Compare Both Classifiers')).click()`);
    await client.waitForCondition("document.body.innerText.includes('Classical Sentiment Classifier')");
    report.screenshots.push(await client.screenshot("08_sentiment_compare_en_light_1440.png"));

    // 7. Intent Taxonomy Catalog search & domain filter
    console.log("[QA] Step 7: Intent Taxonomy catalog...");
    await client.navigate(`${FRONTEND_URL}/intent`, "document.querySelector('#masri-text-input') !== null");
    await client.evalJS(`Array.from(document.querySelectorAll('button')).find(b => b.textContent.includes('Supported MASSIVE Taxonomy Catalog')).click()`);
    await client.waitForCondition("document.body.innerText.includes('alarm_set')");
    report.functional_checks.intent_catalog_60 = await client.evalJS("document.body.innerText.includes('weather_query')");
    report.screenshots.push(await client.screenshot("09_intent_catalog_en_light_1440.png"));

    // 8. Model Laboratory Dark Mode check
    console.log("[QA] Step 8: Model Laboratory dark mode...");
    await ensureTheme(true);
    await client.navigate(`${FRONTEND_URL}/laboratory`, "document.body.innerText.includes('Phase 09 Final Independent Test Evaluation')");
    await client.waitForCondition("document.body.innerText.includes('ASTD 4-Class Sentiment')");
    report.functional_checks.laboratory_independent_test = await client.evalJS(
      "document.body.innerText.includes('5,771 Frozen Test Samples') && document.body.innerText.includes('ASTD 4-Class Sentiment')"
    );
    await new Promise((r) => setTimeout(r, 500));
    report.screenshots.push(await client.screenshot("10_laboratory_en_dark_1440.png"));

    // 9. Settings persistence across full reload
    console.log("[QA] Step 9: Settings persistence & reset...");
    await ensureTheme(false);
    await client.navigate(`${FRONTEND_URL}/settings`, "document.body.innerText.includes('Functional Inference')");
    await client.evalJS(`(() => {
      const sel = Array.from(document.querySelectorAll('label')).find(l => l.textContent.includes('Device')).querySelector('select');
      sel.value = 'cpu';
      sel.dispatchEvent(new Event('change', { bubbles: true }));
    })()`);
    await client.send("Page.reload", {});
    await client.waitForCondition("document.body.innerText.includes('Functional Inference')");
    const persistedDevice = await client.evalJS("JSON.parse(localStorage.getItem('masrinlp_ui_prefs_v1') || '{}').preferredDevice");
    report.functional_checks.settings_persisted_device = persistedDevice;
    await client.evalJS(`(() => { const b = Array.from(document.querySelectorAll('button')).find(x => x.textContent.includes('Reset Defaults')); if (b) b.click(); })()`);
    report.screenshots.push(await client.screenshot("11_settings_en_light_1440.png"));

    // 10. Simulate Offline Backend via CDP Fetch interception and verify graceful banner + recovery
    console.log("[QA] Step 10: Simulated backend offline banner & recovery...");
    await client.send("Fetch.enable", { patterns: [{ urlPattern: "*127.0.0.1:8000*" }] });
    client.ws.addEventListener("message", (evt) => {
      try {
        const msg = JSON.parse(String(evt.data));
        if (msg.method === "Fetch.requestPaused" && msg.params?.requestId) {
          client.send("Fetch.failRequest", { requestId: msg.params.requestId, errorReason: "ConnectionRefused" }).catch(() => {});
        }
      } catch {
        // ignore parse errors
      }
    });
    await client.evalJS("window.dispatchEvent(new Event('online'))");
    await client.navigate(`${FRONTEND_URL}/`, "document.body.innerText.includes('FastAPI Backend Is Offline')", 15000);
    const offlineVisible = await client.evalJS("document.body.innerText.includes('FastAPI Backend Is Offline')");
    await client.send("Fetch.disable");
    await client.evalJS(`Array.from(document.querySelectorAll('button')).find(b => b.textContent.includes('Retry Connection')).click()`);
    await client.waitForCondition("document.body.innerText.includes('Backend Online')", 15000);
    report.functional_checks.offline_banner_and_recovery = { offline_banner_shown: offlineVisible, recovered_online: true };

    report.console_errors = client.consoleErrors;
    report.uncaught_exceptions = client.exceptions;
    report.passed =
      report.console_errors.length === 0 &&
      report.uncaught_exceptions.length === 0 &&
      persistedDevice === "cpu" &&
      Boolean(report.functional_checks.overview_friendly_names?.has_intent_friendly_name) &&
      Boolean(report.functional_checks.overview_friendly_names?.no_raw_intent_key) &&
      Boolean(report.functional_checks.offline_banner_and_recovery?.offline_banner_shown) &&
      Boolean(report.functional_checks.offline_banner_and_recovery?.recovered_online);
  } finally {
    if (client) client.close();
    proc.kill();
  }

  fs.writeFileSync(REPORT_PATH, JSON.stringify(report, null, 2), "utf-8");
  console.log(
    `BROWSER_QA_DONE passed=${report.passed} viewports_checked=${report.viewport_overflow_checks.length} screenshots=${report.screenshots.length} console_errors=${report.console_errors.length} exceptions=${report.uncaught_exceptions.length}`
  );
  if (!report.passed) {
    process.exitCode = 1;
  }
}

run().catch((err) => {
  console.error("BROWSER_QA_FATAL:", err);
  process.exit(1);
});
