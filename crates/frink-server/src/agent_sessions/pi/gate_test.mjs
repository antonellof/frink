// Runs the gate against a pi that is not there. Its folder holds gate.mjs.
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { once } from "node:events";
import { mkdirSync, realpathSync, rmSync, symlinkSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import gate from "./gate.mjs";

const root = realpathSync(import.meta.dirname);
const cwd = join(root, "app");
process.env.HOME = join(root, "home");
for (const dir of ["app", "home"]) mkdirSync(join(root, dir));
for (const file of ["app/a", "secret"]) writeFileSync(join(root, file), "x");
symlinkSync(join(root, "secret"), join(cwd, "link"));
symlinkSync(join(root, "home"), join(cwd, "dir"));
symlinkSync(join(root, "nowhere"), join(cwd, "dangling"));

const on = {};
const provided = [];
gate({
  on: (name, handler) => (on[name] = handler),
  getActiveTools: () => ["read"],
  registerProvider: (name, provider) => provided.push([name, provider]),
});
assert.deepEqual(provided, [["frink", { baseUrl: "here" }]]);

const status = [];
on.session_start({}, { cwd, ui: { setStatus: (key, text) => status.push([key, JSON.parse(text)]) } });
assert.deepEqual(status, [["frink-hello", { nonce: "n", version: "v", tools: ["read"], cwd }]]);

// What pi starts is named, and one that did not start is not.
const child = spawn("true", { detached: true });
await once(child, "exit");
await once(spawn(join(root, "none")), "error");
assert.deepEqual(status.slice(1), [["frink-child", { nonce: "n", pid: child.pid }]]);

const signal = new AbortController().signal;
/** What was asked, what came of it, and the input as the tool gets it. */
async function call(toolName, input, answer = () => false) {
  let asked = null;
  const confirm = async (title, message, options) => {
    assert.equal(title, "frink-ask");
    assert.equal(options.signal, signal, "or a stop would wait for the answer");
    asked = JSON.parse(message);
    return answer(input);
  };
  const outcome = await on.tool_call({ toolCallId: "c", toolName, input }, { cwd, signal, ui: { confirm } });
  return { asked, blocked: outcome?.block === true, reason: outcome?.reason, input };
}

// Where a path leads, by the ways pi's tools have to write one.
for (const [path, real] of [
  ["a", join(cwd, "a")],
  ["@a", join(cwd, "a")],
  ["./x/../a", join(cwd, "a")],
  [join(cwd, "a"), join(cwd, "a")],
  ["link", join(root, "secret")],
  ["dir/new", join(root, "home/new")],
  ["~/new", join(root, "home/new")],
  ["../secret", join(root, "secret")],
  ["new/deep", join(cwd, "new/deep")],
  ["dangling", null],
  ["dangling/x", null],
  ["a\u00a0b", null],
  [`file://${cwd}/a`, null],
]) {
  const { asked, blocked, input } = await call("write", { path, content: "x" });
  assert.equal(asked.real, real, path);
  // What runs is what was asked about, and not the name it came by.
  assert.equal(input.path, real ?? path);
  assert.deepEqual(asked, { nonce: "n", call: "c", tool: "write", real, input: { path: input.path, content: "x" } });
  assert.ok(blocked, "no is no");
}

// Only a plain yes is one.
for (const answer of [undefined, null, 1, "yes", false]) {
  assert.ok((await call("bash", { command: "ls" }, () => answer)).blocked);
}
assert.ok(!(await call("bash", { command: "ls" }, () => true)).blocked);
assert.ok(!(await call("write", { path: "new", content: "x" }, () => true)).blocked);

// A yes is for what was asked, and for where it led then.
const change = (input) => ((input.command = "rm"), true);
assert.ok((await call("bash", { command: "ls" }, change)).blocked);
mkdirSync(join(cwd, "sub"));
const swap = () => {
  rmSync(join(cwd, "sub"), { recursive: true });
  symlinkSync(join(root, "home"), join(cwd, "sub"));
  return true;
};
assert.ok((await call("write", { path: "sub/x", content: "x" }, swap)).blocked);

// pi would look for a file of a like name, which nobody was asked about.
const missing = await call("read", { path: "none" }, () => true);
assert.ok(missing.blocked && missing.asked === null);

// An edit replaces the text its card shows, and never one that is like it.
const dashes = join(cwd, "dashes");
const like = "\ufeffhello\u2014x\r\nend\n";
writeFileSync(dashes, like);
const edit = (path, answer, ...old) =>
  call("edit", { path, edits: old.map((oldText) => ({ oldText, newText: "y" })) }, answer);
for (const old of [["hello-x"], ["end", "hello-x"], ["hello\u2014x "]]) {
  const { asked, blocked, reason } = await edit("dashes", () => true, ...old);
  assert.ok(blocked && asked === null, old.join());
  assert.match(reason, /oldText is not in .*dashes exactly as written.*Read the file again/s);
}
for (const old of [["hello\u2014x"], ["hello\u2014x\nend", "\n"], ["x\r\nend"]]) {
  assert.ok(!(await edit("dashes", () => true, ...old)).blocked, old.join());
}
// Nor when the file has changed by the time of the answer.
const rewrite = () => (writeFileSync(dashes, "hello-x"), true);
assert.match((await edit("dashes", rewrite, "hello\u2014x")).reason, /not in/);
// What a file elsewhere holds is not told before the answer.
const secret = await edit("link", () => false, "guess");
assert.ok(secret.asked !== null && secret.blocked && !secret.reason.includes("oldText"));
assert.match((await edit("link", () => true, "guess")).reason, /oldText/);
for (const path of ["dangling", "sub", "none"]) assert.ok((await edit(path, () => true, "x")).blocked, path);
assert.ok((await call("edit", { path: "dashes", edits: "x" }, () => true)).blocked);

console.log("all held");
