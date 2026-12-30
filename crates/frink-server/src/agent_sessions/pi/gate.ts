// Loaded by pi for one session of Frink Studio. pi has no questions of its
// own, so this stops every tool call until the server has answered it. The
// model is registered here too, last: if any of this fails to load, pi has
// no model and ends.
import { lstatSync, realpathSync } from "node:fs";
import { homedir } from "node:os";
import { basename, dirname, isAbsolute, join, resolve } from "node:path";

const { nonce, provider } = __FRINK__;

// The file a path of pi's own tools leads to, links resolved. A new file is
// placed in its nearest folder that exists. null: not certain.
function lead(path, cwd) {
  // pi reads these in ways of its own.
  const odd = /[^\x20-\x7e\p{L}\p{N}\p{M}\p{P}\p{S}]/u;
  if (odd.test(path) || path.startsWith("file:")) return null;
  let plain = path.startsWith("@") ? path.slice(1) : path;
  if (plain === "~" || plain.startsWith("~/")) plain = join(homedir(), plain.slice(2));
  let at = isAbsolute(plain) ? resolve(plain) : resolve(cwd, plain);
  const rest = [];
  for (;;) {
    let there = true;
    try {
      lstatSync(at);
    } catch (e) {
      if (e.code !== "ENOENT") return null;
      there = false;
    }
    if (there) {
      try {
        const real = join(realpathSync(at), ...rest);
        return odd.test(real) ? null : real;
      } catch {
        return null; // a link to nothing
      }
    }
    if (dirname(at) === at) return null;
    rest.unshift(basename(at));
    at = dirname(at);
  }
}

function missing(path) {
  try {
    lstatSync(path);
    return false;
  } catch (e) {
    return e.code === "ENOENT";
  }
}

export default function (pi) {
  pi.on("session_start", (_event, ctx) => {
    const tools = pi.getActiveTools();
    ctx.ui.setStatus("frink-hello", JSON.stringify({ nonce, tools, cwd: ctx.cwd }));
  });

  pi.on("tool_call", async (event, ctx) => {
    const { toolCallId: call, toolName: tool, input } = event;
    let real = null;
    if (typeof input.path === "string") {
      real = lead(input.path, ctx.cwd);
      // The tool opens what was resolved, not what the path leads to later.
      if (real !== null) input.path = real;
    }
    // pi would look for files with a like name, which may be links.
    if (tool === "read" && real?.startsWith(join(ctx.cwd, "/")) && missing(real)) {
      return { block: true, reason: `There is no file ${real}` };
    }
    const asked = JSON.stringify(input);
    const yes = await ctx.ui.confirm("frink-ask", JSON.stringify({ nonce, call, tool, real, input }), {
      signal: ctx.signal,
    });
    if (yes !== true) return { block: true, reason: "This was not allowed. Do not try it again in another way." };
    if (JSON.stringify(input) !== asked || (real !== null && lead(real, ctx.cwd) !== real)) {
      return { block: true, reason: "This changed after it was allowed, so it was not run." };
    }
  });

  pi.registerProvider("frink", provider);
}
