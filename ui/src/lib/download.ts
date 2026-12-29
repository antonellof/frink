/** Hand the browser a file to save. */
export function saveFile(name: string, href: string) {
  const link = document.createElement("a");
  link.href = href;
  link.download = name;
  link.click();
}

export function saveText(name: string, text: string, type = "text/markdown") {
  const href = URL.createObjectURL(new Blob([text], { type: `${type};charset=utf-8` }));
  saveFile(name, href);
  setTimeout(() => URL.revokeObjectURL(href), 10_000);
}
