import assert from "node:assert/strict";
import { test } from "node:test";
import { lineBreaks } from "./line-breaks.ts";

test("a newline in text is a break, and in code it is not", () => {
  const code = { type: "code", value: "a\nb" };
  const tree = {
    type: "root",
    children: [
      {
        type: "paragraph",
        children: [
          { type: "text", value: "one  \ntwo\r\n" },
          { type: "strong", children: [{ type: "text", value: "x\ny" }] },
        ],
      },
      code,
    ],
  };
  lineBreaks()(tree);
  const text = (value: string) => ({ type: "text", value });
  const br = { type: "break" };
  assert.deepEqual(tree.children, [
    {
      type: "paragraph",
      children: [
        text("one"),
        br,
        text("two"),
        br,
        { type: "strong", children: [text("x"), br, text("y")] },
      ],
    },
    code,
  ]);
});
