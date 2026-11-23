/** Normal-use Pi extension: a default timeout for model-issued Bash calls. */
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { installCommandTimeout } from "./pi-command-timeout.mjs";

export default function (pi: ExtensionAPI) {
  installCommandTimeout(pi);
}
