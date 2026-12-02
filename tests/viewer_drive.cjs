// Drives a viewer page in headless Chrome or Edge over the DevTools protocol, with
// node's own WebSocket and fetch (node 22) and no package. tests/test_viewer.py runs it:
//
//   node viewer_drive.cjs BROWSER.exe PAGE.html PROFILE_DIR 'STEPS as JSON'
//
// A step is {"wait": "a regular expression the status line must match", "limit": ms} or
// {"eval": "an expression"} or {"poll": "an expression asked until it gives a value", "limit": ms} or {"before": "an expression run in every later document before its scripts"} or {"width": px, "height": px} (the viewport, for a layout check; 900 px tall unless given) or {"dark": true|false}
// (prefers-color-scheme) or {"shot": "file.png"} (the whole page as a picture); the answers are printed as one JSON object with the
// addresses asked for (anything but file:, data: and blob:) by the page, its frames and
// EVERY worker: each worker is attached before it runs a line (Target.setAutoAttach,
// held at start), and a WebSocket counts as an address asked. What the protocol does not
// report (WebRTC, a connection with no request) is pinned by a static test of the
// page's own scripts instead (tests/test_viewer.py).
const { spawn } = require("child_process"), path = require("path"), fs = require("fs");
const [exe, page, profile, steps] = process.argv.slice(2);
// Not an address asked of anyone: the page's own file and bytes, and the browser's own
// built-in pages (Edge now and then attaches one of its `edge:` pages as a child target).
const LOCAL = /^(file|data|blob|about|edge|chrome|devtools):/;

(async () => {
  // Port 0: the browser takes a free port and writes it to DevToolsActivePort in its
  // profile. A port of our own choosing collided under pytest -n auto: two tests drove
  // one browser and read each other's page (#832).
  const browser = spawn(exe, ["--headless=new", "--disable-gpu", "--no-first-run",
    "--remote-debugging-port=0", "--user-data-dir=" + profile, "about:blank"], { stdio: "ignore" });
  const out = { answers: [], asked: [], console: [], attached: 0 };
  try {
    let target;
    for (let i = 0; i < 150 && !target; i += 1) {
      await new Promise(r => setTimeout(r, 200));
      try {
        const port = fs.readFileSync(path.join(profile, "DevToolsActivePort"), "utf8").split("\n")[0].trim();
        target = (await (await fetch("http://127.0.0.1:" + port + "/json")).json()).find(t => t.type === "page");
      }
      catch (e) { /* the browser is not up yet */ }
    }
    const ws = new WebSocket(target.webSocketDebuggerUrl);
    await new Promise(r => { ws.onopen = r; });
    let id = 0;
    const pending = {};
    ws.onmessage = m => {
      const d = JSON.parse(m.data);
      if (d.id) { pending[d.id](d.result || d.error); }
      else if (d.method === "Network.requestWillBeSent" && !LOCAL.test(d.params.request.url)) { out.asked.push(d.params.request.url); }
      else if (d.method === "Network.webSocketCreated") { out.asked.push(d.params.url); }
      else if (d.method === "Log.entryAdded") { out.console.push(d.params.entry.text.slice(0, 300)); }
      else if (d.method === "Target.attachedToTarget") { watch(d.params.sessionId); }
    };
    const send = (method, params, sessionId) => new Promise(r => {
      id += 1; pending[id] = r;
      ws.send(JSON.stringify(Object.assign({ id, method, params: params || {} }, sessionId ? { sessionId } : {})));
    });
    // A worker (or a frame of another process) is held until its requests are watched,
    // and its own workers are attached the same way.
    const watch = sessionId => {
      out.attached += 1;
      send("Network.enable", {}, sessionId);
      send("Target.setAutoAttach", { autoAttach: true, waitForDebuggerOnStart: true, flatten: true }, sessionId);
      send("Runtime.runIfWaitingForDebugger", {}, sessionId);
    };
    const value = async expression => {
      const got = await send("Runtime.evaluate", { expression, returnByValue: true, awaitPromise: true });
      // A thrown error comes back as a result too (an empty object): name it instead.
      return got.result && !got.exceptionDetails ? got.result.value
        : "EVALUATION FAILED " + JSON.stringify(got.exceptionDetails || got).slice(0, 300);
    };
    await send("Network.enable"); await send("Log.enable");
    await send("Target.setAutoAttach", { autoAttach: true, waitForDebuggerOnStart: true, flatten: true });
    await send("Page.navigate", { url: "file:///" + path.resolve(page).replace(/\\/g, "/") });
    // The first step runs once the page is parsed: its script builds the tabs and wires the
    // buttons at DOMContentLoaded, after the 40 MB of embedded data. Waiting only for the
    // first elements let a step on a slow runner read buttons not yet parsed (#2045).
    for (let i = 0; i < 1200 && (await value("!!document.body && document.readyState !== 'loading'")) !== true; i += 1) {
      await new Promise(r => setTimeout(r, 100));
    }
    for (const step of JSON.parse(steps)) {
      if (step.eval) { out.answers.push(await value(step.eval)); continue; }
      // Asked again every 100 ms until it gives a value (not null, false or a failed evaluation,
      // as one in a document giving way to the next is): a wait on the page's state, not the clock.
      if (step.poll) {
        const until = Date.now() + (step.limit || 60000);
        let got = null;
        for (;;) {
          got = await value(step.poll);
          const ok = got !== null && got !== undefined && got !== false && !String(got).startsWith("EVALUATION FAILED");
          if (ok) { break; }
          if (Date.now() > until) { got = "POLL TIMED OUT " + String(got).slice(0, 200); break; }
          await new Promise(r => setTimeout(r, 100));
        }
        out.answers.push(got);
        continue;
      }
      // Runs in every later document before the page's own scripts (a stub of an API, a clock).
      // The Page domain must be on for the script to be added (only a page with such a step turns it on).
      if (step.before) {
        await send("Page.enable");
        await send("Page.addScriptToEvaluateOnNewDocument", { source: step.before });
        continue;
      }
      if (step.dark !== undefined) {
        await send("Emulation.setEmulatedMedia", { features: [{ name: "prefers-color-scheme", value: step.dark ? "dark" : "light" }] });
        await new Promise(r => setTimeout(r, 300));
        continue;
      }
      if (step.shot) {
        const box = await value("[document.documentElement.scrollWidth, document.documentElement.scrollHeight]");
        const got = await send("Page.captureScreenshot", { format: "png", captureBeyondViewport: true,
          clip: { x: 0, y: 0, width: box[0], height: Math.min(box[1], 16000), scale: 1 } });
        fs.writeFileSync(step.shot, Buffer.from(got.data, "base64"));
        continue;
      }
      if (step.width) {
        await send("Emulation.setDeviceMetricsOverride", { width: step.width, height: step.height || 900, deviceScaleFactor: 1, mobile: false });
        await new Promise(r => setTimeout(r, 300));
        continue;
      }
      const until = Date.now() + (step.limit || 90000), wanted = new RegExp(step.wait);
      let text = "";
      while (Date.now() < until && !wanted.test(text)) {
        await new Promise(r => setTimeout(r, 200));
        text = String(await value("(document.getElementById('status') || {}).textContent || ''"));
      }
      out.answers.push(text);
      if (!wanted.test(text)) { out.failed = "waited for /" + step.wait + "/, the status is: " + text; break; }
    }
    ws.close();
  } catch (error) { out.failed = String(error && error.stack || error).slice(0, 600); }
  browser.kill();
  // Exit only once the write is out: to a pipe it is asynchronous on Linux, and an
  // exit right after it cut the JSON short on CI (#982).
  process.stdout.write(JSON.stringify(out), () => process.exit(0));
})();
