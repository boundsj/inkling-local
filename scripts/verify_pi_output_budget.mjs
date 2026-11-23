/** Verify Pi's real request builder without credentials, network, or inference. */
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { existsSync, readFileSync, realpathSync } from "node:fs";
import { createRequire } from "node:module";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const args = process.argv.slice(2);
const value = (name) => args.includes(name) ? args[args.indexOf(name) + 1] : undefined;
const root = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const profile = JSON.parse(readFileSync(value("--profile") ?? join(root, "config/pi/models.json"), "utf8"));
const expected = Number(value("--expected-max-tokens") ?? 65536);
assert(Number.isSafeInteger(expected) && expected > 0, "Expected output budget must be a positive integer");
const provider = profile.providers.inkling;
const models = provider.models.filter((model) => model.id === "inkling-2-mini");
assert.equal(models.length, 1, "Profile must contain exactly one Inkling model");
const raw = models[0];
assert.equal(raw.maxTokens, expected, "Configured output limit differs from the expected calibration budget");
assert(raw.maxTokens < raw.contextWindow, "Output budget must leave room for the prompt");

let packagePath = value("--pi-package");
if (!packagePath) {
  let cursor = dirname(realpathSync(execFileSync("which", ["pi"], { encoding: "utf8" }).trim()));
  while (cursor !== dirname(cursor)) {
    const manifest = join(cursor, "package.json");
    if (existsSync(manifest) && JSON.parse(readFileSync(manifest, "utf8")).name === "@earendil-works/pi-coding-agent") {
      packagePath = cursor;
      break;
    }
    cursor = dirname(cursor);
  }
}
assert(packagePath, "An installed Pi coding-agent package is required");
const require = createRequire(join(resolve(packagePath), "package.json"));
const aiPackage = require.resolve.paths("@earendil-works/pi-ai")
  .map((directory) => join(directory, "@earendil-works/pi-ai"))
  .find((directory) => existsSync(join(directory, "package.json")));
assert(aiPackage, "The installed Pi AI package is required");
const aiDist = join(realpathSync(aiPackage), "dist");
const { streamSimple } = await import(pathToFileURL(join(aiDist, "api/openai-completions.js")).href);
const { normalizeContext } = await import(pathToFileURL(join(aiDist, "utils/transcript.js")).href);
const model = { ...raw, provider: "inkling", api: provider.api, baseUrl: "http://127.0.0.1:9/v1",
  compat: { ...provider.compat, ...raw.compat } };
let networkRequests = 0;
const forbidNetwork = async () => { networkRequests++; throw new Error("NETWORK_FORBIDDEN"); };
const previousFetch = globalThis.fetch;
globalThis.fetch = forbidNetwork;
const checks = [];
try {
  for (const level of ["medium", "high"]) {
    let captured;
    const result = await streamSimple(model,
      normalizeContext({ messages: [{ role: "user", content: "Reply OK.", timestamp: 0 }] }),
      { apiKey: "synthetic-do-not-send", reasoning: level, fetch: forbidNetwork,
        onPayload(payload) {
          captured = { max_tokens: payload.max_tokens, reasoning_effort: payload.reasoning_effort };
          throw new Error("PAYLOAD_CAPTURED");
        } }).result();
    assert.equal(result.stopReason, "error");
    assert.match(result.errorMessage, /PAYLOAD_CAPTURED/);
    assert.deepEqual(captured, { max_tokens: expected, reasoning_effort: level });
    checks.push({ level, ...captured });
  }
  assert.equal(networkRequests, 0, "Verification must not send a request");
} finally {
  globalThis.fetch = previousFetch;
}
console.log(JSON.stringify({ passed: true, model_requests: 0, network_requests: networkRequests,
  pi_version: JSON.parse(readFileSync(join(packagePath, "package.json"), "utf8")).version,
  profile_max_tokens: raw.maxTokens, context_tokens: raw.contextWindow, checks }, null, 2));
