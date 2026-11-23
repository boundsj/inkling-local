/** Add a default to model-facing Bash calls without replacing Pi's tool. */
export const timeoutFlag = "inkling-command-timeout";
export const defaultSeconds = 60;
const maximumSeconds = 2_147_483_647 / 1000;

function validSeconds(value) {
  return typeof value === "number" && Number.isFinite(value)
    && value > 0 && value <= maximumSeconds;
}

function configuredSeconds(pi) {
  const raw = pi.getFlag(timeoutFlag) ?? String(defaultSeconds);
  const value = typeof raw === "string" && raw.trim() ? Number(raw) : NaN;
  if (!validSeconds(value)) {
    throw new Error(`--${timeoutFlag} must be positive, finite seconds, at most ${maximumSeconds}`);
  }
  return value;
}

export function installCommandTimeout(pi) {
  pi.registerFlag(timeoutFlag, {
    type: "string", default: String(defaultSeconds),
    description: "Default Bash timeout in seconds; an explicit tool timeout overrides it.",
  });
  pi.on("before_agent_start", (event) => {
    const seconds = configuredSeconds(pi);
    return { systemPrompt: event.systemPrompt + `\n\nBash commands default to a ${seconds}-second timeout. `
      + "For a longer command, set its timeout explicitly in seconds. "
      + "This is a per-command default. Other extensions can impose stricter limits." };
  });
  pi.on("tool_call", (event) => {
    if (event.toolName !== "bash") return;
    try {
      const fallback = configuredSeconds(pi);
      if (event.input.timeout === undefined) event.input.timeout = fallback;
      else if (!validSeconds(event.input.timeout)) {
        throw new Error(`Bash timeout must be positive, finite seconds, at most ${maximumSeconds}`);
      }
    } catch (error) {
      return { block: true, reason: error.message };
    }
  });
}
