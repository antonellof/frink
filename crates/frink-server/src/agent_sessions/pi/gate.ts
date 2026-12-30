// Loaded by pi for one session of Frink Studio. pi has no questions of its
// own, so this stops every tool call until the server has answered it. The
// model is registered here too, last: if any of this fails to load, pi has
// no model and ends.
import { subscribe } from "node:diagnostics_channel";
import { lstatSync, readFileSync, realpathSync } from "node:fs";
import { homedir } from "node:os";
import { basename, dirname, isAbsolute, join, resolve } from "node:path";
import { VERSION } from "@earendil-works/pi-coding-agent";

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

// Why an edit would not change exactly what its question shows. When pi does
// not find the old text it takes one that is like it: other dashes, quotes
// and spaces. pi reads a file and the old text this way too.
function inexact(real, edits) {
  const lines = (text) => text.replace(/\r\n/g, "\n").replace(/\r/g, "\n");
  if (real === null) return "This path leads through a broken link or has unusual characters, so it cannot be edited.";
  if (!Array.isArray(edits)) return "The edits are not a list.";
  let held;
  try {
    if (!lstatSync(real).isFile()) return `${real} is not a file.`;
    held = lines(readFileSync(real, "utf-8").replace(/^\ufeff/, ""));
  } catch (e) {
    return `${real} cannot be read: ${e.code}`;
  }
  for (const [i, edit] of edits.entries()) {
    if (typeof edit?.oldText !== "string" || !held.includes(lines(edit.oldText))) {
      return (
        `edits[${i}].oldText is not in ${real} exactly as written, so nothing was changed. ` +
        "Read the file again and copy the text as it is there, with its own dashes, quotes and spaces."
      );
    }
  }
  return null;
}

export default function (pi) {
  let ui = null;
  // Each command gets a process group of its own. The server is told which,
  // to end it with the session. The number is there once `spawn` has gone on.
  subscribe("child_process", ({ process: child }) =>
    queueMicrotask(() => {
      if (ui && child.pid) ui.setStatus("frink-child", JSON.stringify({ nonce, pid: child.pid }));
    }),
  );

  pi.on("session_start", (_event, ctx) => {
    ui = ctx.ui;
    const tools = pi.getActiveTools();
    ui.setStatus("frink-hello", JSON.stringify({ nonce, version: VERSION, tools, cwd: ctx.cwd }));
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
    if (tool === "edit") {
      // Of a file elsewhere nothing is told before the user has said yes.
      const why = real === null || real.startsWith(join(ctx.cwd, "/")) ? inexact(real, input.edits) : null;
      if (why !== null) return { block: true, reason: why };
    }
    const asked = JSON.stringify(input);
    const yes = await ctx.ui.confirm("frink-ask", JSON.stringify({ nonce, call, tool, real, input }), {
      signal: ctx.signal,
    });
    if (yes !== true) return { block: true, reason: "This was not allowed. Do not try it again in another way." };
    if (JSON.stringify(input) !== asked || (real !== null && lead(real, ctx.cwd) !== real)) {
      return { block: true, reason: "This changed after it was allowed, so it was not run." };
    }
    if (tool === "edit") {
      const why = inexact(real, input.edits);
      if (why !== null) return { block: true, reason: why };
    }
  });

  pi.registerProvider("frink", provider);
}
