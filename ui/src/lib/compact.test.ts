import assert from "node:assert/strict";
import { test } from "node:test";
import { COMPACTED_KEY, cutForSummary, liveTurns, summaryKeeps } from "./compact.ts";
import { historyToWire, type HistoryTurn } from "./history-wire.ts";

const user = (text: string): HistoryTurn => ({ role: "user", text, failed: false });
const answer = (text: string): HistoryTurn => ({ role: "assistant", text, failed: false });
const summary = (text: string, summaryKeeps: number, failed = false): HistoryTurn => ({
  ...answer(text),
  summaryKeeps,
  failed,
});
const chat = (n: number) =>
  Array.from({ length: n }, (_, i) => [user(`q${i + 1}`), answer(`a${i + 1}`)]).flat();
const texts = (turns: readonly HistoryTurn[]) => turns.map((turn) => turn.text).join(" ");

test("a summary replaces what is above it, but for the turns it keeps", () => {
  const turns = [...chat(3), summary("S", 2), user("q4")];
  assert.deepEqual([liveTurns(turns).summary, texts(liveTurns(turns).live)], ["S", "q3 a3 q4"]);
  assert.deepEqual(
    historyToWire(turns).map((m) => [m.role, m.content]),
    [
      ["user", "[Summary of our conversation so far]\nS\n[End of the summary]\n\nq3"],
      ["assistant", "a3"],
      ["user", "q4"],
    ],
  );
});

test("the summary goes in front of an image's words, and never alone as an answer", () => {
  const picture = { ...user("what is it"), files: [{ kind: "image" as const, name: "x", data: "data:," }] };
  const [first] = historyToWire([...chat(1), summary("S", 0), picture]);
  assert.match(JSON.stringify(first.content), /image_url.*End of the summary\]\\n\\nwhat is it/);
  // Nothing was asked after it yet.
  assert.deepEqual(
    historyToWire([...chat(1), summary("S", 0)]).map((m) => m.role),
    ["user"],
  );
});

test("an unfinished or empty summary changes nothing and is not sent", () => {
  for (const bad of [summary("half", 0, true), summary("  ", 0)])
    assert.equal(historyToWire([...chat(1), bad, user("q2")]).map((m) => m.content).join(" "), "q1 a1 q2");
});

test("only the last summary counts", () => {
  const turns = [...chat(1), summary("old", 0), ...chat(1), summary("new", 3), user("q")];
  assert.deepEqual([liveTurns(turns).summary, texts(liveTurns(turns).live)], ["new", "q1 a1 q"]);
});

test("the last two exchanges are kept when there are more", () => {
  const cut = cutForSummary(chat(4))!;
  assert.deepEqual([texts(cut.older), cut.keeps], ["q1 a1 q2 a2", 4]);
  const short = cutForSummary(chat(2))!;
  assert.deepEqual([texts(short.older), short.keeps], ["q1 a1 q2 a2", 0]);
  assert.equal(cutForSummary([]), null);
  assert.equal(cutForSummary([user("q")]), null);
  assert.equal(cutForSummary([...chat(1), summary("S", 0)]), null);
});

test("a second summary is written from the first and what came after", () => {
  const turns = [...chat(3), summary("S", 2), user("q4"), answer("a4"), user("q5"), answer("a5")];
  const cut = cutForSummary(turns)!;
  assert.deepEqual([texts(cut.older), cut.keeps], ["S q3 a3", 4]);
  assert.match(String(historyToWire(cut.older)[0].content), /\nS\n[^]*q3$/);
  assert.equal(texts(liveTurns([...turns, summary("S2", cut.keeps)]).live), "q4 a4 q5 a5");
  // What is kept can reach above the summary that stands now.
  const above = [...chat(4), summary("S", 4), user("q5"), answer("a5")];
  const next = cutForSummary(above)!;
  assert.deepEqual([texts(next.older), next.keeps], ["S q3 a3", 5]);
  assert.equal(texts(liveTurns([...above, summary("S2", next.keeps)]).live), "q4 a4 q5 a5");
});

test("the mark is a count", () => {
  assert.equal(summaryKeeps({ [COMPACTED_KEY]: 2 }), 2);
  assert.equal(summaryKeeps({ [COMPACTED_KEY]: 0 }), 0);
  for (const bad of [undefined, {}, { [COMPACTED_KEY]: "2" }, { [COMPACTED_KEY]: -1 }])
    assert.equal(summaryKeeps(bad), undefined);
});
