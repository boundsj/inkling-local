/** Real installed-Pi tool checks; no model requests or provider changes. */
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { existsSync, mkdtempSync, readFileSync, realpathSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { defaultSeconds, installCommandTimeout, timeoutFlag } from "./pi-command-timeout.mjs";

const args = process.argv.slice(2);
const option = (name) => args.includes(name) ? args[args.indexOf(name) + 1] : undefined;
let packagePath = option("--pi-package");
if (!packagePath) {
  let cursor = dirname(realpathSync(execFileSync("which", ["pi"], { encoding: "utf8" }).trim()));
  while (cursor !== dirname(cursor)) {
    const manifest = join(cursor, "package.json");
    if (existsSync(manifest) && JSON.parse(readFileSync(manifest, "utf8")).name === "@earendil-works/pi-coding-agent") {
      packagePath = cursor; break;
    }
    cursor = dirname(cursor);
  }
}
if (!packagePath) throw new Error("An installed Pi coding-agent package is required");
const sdk = pathToFileURL(join(resolve(packagePath), "dist/index.js")).href;
const { createBashTool } = await import(sdk);
const root = realpathSync(mkdtempSync(join(tmpdir(), "inkling-command-timeout-")));
const repo = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const checks = [];
const stopped = [];
let serial = 0;

function harness(value = "0.12") {
  const handlers = new Map();
  const flags = new Map();
  const pi = {
    registerFlag(name, definition) { flags.set(name, definition.default); },
    getFlag(name) { return flags.get(name); },
    on(name, handler) { const list = handlers.get(name) ?? []; list.push(handler); handlers.set(name, list); },
  };
  installCommandTimeout(pi);
  if (value !== undefined) flags.set(timeoutFlag, value);
  const ctx = { cwd: root, sessionManager: { getSessionId: () => "command-timeout-verifier", getSessionFile: () => undefined },
    model: { provider: "synthetic", id: "no-model" }, thinkingLevel: "low" };
  const tool = createBashTool(root);
  function call(toolName, input) {
    for (const handler of handlers.get("tool_call") ?? []) {
      const result = handler({ type: "tool_call", toolName, input }, ctx);
      if (result?.block) throw new Error(result.reason);
    }
  }
  async function execute(input, signal) {
    call("bash", input);
    return tool.execute("verification", input, signal, undefined, ctx);
  }
  return { pi, flags, handlers, ctx, call, execute };
}

async function sleeping(h, timeout, signal) {
  const path = join(root, `sleep-${++serial}.pid`);
  const input = { command: `printf '%s\\n' $$ > '${path}'; exec /bin/sleep 30` };
  if (timeout !== undefined) input.timeout = timeout;
  let error;
  const started = performance.now();
  try { await h.execute(input, signal); } catch (caught) { error = caught; }
  assert(error, "Sleeping process unexpectedly completed");
  const pid = Number(readFileSync(path, "utf8").trim());
  assert(pid > 1);
  assert.throws(() => process.kill(pid, 0), (caught) => caught.code === "ESRCH", "Owned sleeper survived");
  stopped.push(pid);
  assert(performance.now() - started < 3000);
  return error;
}

try {
  const { loadExtensions } = await import(pathToFileURL(join(resolve(packagePath), "dist/core/extensions/loader.js")).href);
  const loaded = await loadExtensions([join(repo, "scripts/pi-command-timeout.ts")], repo);
  assert.deepEqual(loaded.errors, []);
  assert.equal(loaded.extensions.length, 1);
  assert(!loaded.extensions[0].tools.has("bash"), "The extension must keep Pi's own Bash tool");
  checks.push("Installed SDK loads the extension without replacing Pi's Bash tool");
  const h = harness();
  h.flags.set(timeoutFlag, String(defaultSeconds));
  const input = { command: "printf unused" }; h.call("bash", input); assert.equal(input.timeout, 60);
  const read = { path: "a" }; h.call("read", read); assert.deepEqual(read, { path: "a" });
  assert.deepEqual([...h.handlers.keys()].sort(), ["before_agent_start", "tool_call"]);
  const prompt = h.handlers.get("before_agent_start")[0]({ systemPrompt: "Original instructions" });
  assert(prompt.systemPrompt.startsWith("Original instructions\n\n")); assert.match(prompt.systemPrompt, /60-second/);
  checks.push("Default60s applies to Bash only; prompt retained; no provider or whole-task hooks");
  for (const timeout of [0.04, 0.4, 600]) {
    const input = { command: "printf unused", timeout }; h.call("bash", input); assert.equal(input.timeout, timeout);
  }
  for (const timeout of [0, -1, Infinity, NaN, true, "60", null, 2147484]) {
    assert.throws(() => h.call("bash", { command: "touch forbidden", timeout }), /timeout/);
  }
  for (const value of ["", " ", "0", "-1", "Infinity", "oops", true, "2147484"]) {
    h.flags.set(timeoutFlag, value);
    assert.throws(() => h.handlers.get("before_agent_start")[0]({ systemPrompt: "original" }), /inkling-command-timeout/);
    await assert.rejects(h.execute({ command: "touch forbidden" }), /inkling-command-timeout/);
  }
  assert(!existsSync(join(root, "forbidden")));
  checks.push("Explicit shorter/longer limits survive; invalid settings/arguments block execution");
  h.flags.set(timeoutFlag, "0.12");
  assert.match((await sleeping(h)).message, /Command timed out after/);
  assert.match((await sleeping(h, 0.04)).message, /Command timed out after/);
  const recovery = await h.execute({ command: "printf recovered" }); assert.equal(recovery.structuredContent.output, "recovered");
  checks.push("Missing and shorter explicit timeouts stop real sleepers; next command recovers");
  const longer = await h.execute({ command: "/bin/sleep 0.2; printf longer", timeout: 0.5 });
  assert.equal(longer.structuredContent.output, "longer");
  for (let n = 0; n < 2; n++) await h.execute({ command: "/bin/sleep 0.08" });
  const context = await h.execute({ command: "printf '%s\\n' \"$PWD\" \"$PI_SESSION_ID\"" });
  assert.equal(context.structuredContent.output, root + "\ncommand-timeout-verifier\n");
  checks.push("Longer command override works; each command has its own timer; cwd/session preserved");
  const caller = new AbortController(); const timer = setTimeout(() => caller.abort(), 70);
  try { assert.match((await sleeping(h, 5, caller.signal)).message, /Command aborted/); }
  finally { clearTimeout(timer); }
  checks.push("Caller cancellation still stops the owned process");
  const report = { passed: true, model_requests: 0, owned_sleep_children_stopped: stopped.length,
    pi_version: JSON.parse(readFileSync(join(packagePath, "package.json"), "utf8")).version, checks };
  const output = option("--output"); if (output) writeFileSync(output, JSON.stringify(report, null, 2) + "\n");
  console.log(JSON.stringify(report, null, 2));
} finally { rmSync(root, { recursive: true, force: true }); }
