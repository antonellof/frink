// A single newline in an answer is a line break. Markdown makes it a space,
// which runs the lines of a poem or an address together.

type Node = { type: string; value?: string; children?: Node[] };

function broken(node: Node): Node[] {
  if (node.type !== "text" || !node.value?.includes("\n")) {
    if (node.children) node.children = node.children.flatMap(broken);
    return [node];
  }
  return node.value.split(/[ \t]*\r?\n/).flatMap((line, i): Node[] => {
    const text = line ? [{ type: "text", value: line }] : [];
    return i ? [{ type: "break" }, ...text] : text;
  });
}

/** A remark plugin. Code and math are not text nodes, so they are left. */
export function lineBreaks() {
  return (tree: Node) => {
    broken(tree);
  };
}
