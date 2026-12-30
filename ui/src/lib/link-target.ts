// Where a link in an agent's text goes, when its text says another address.

/** `http://a.b/c`, `a.b/c`: anything that reads as an address. */
const ADDRESS = /:\/\/|[\p{L}\p{N}]\.\p{L}{2}/u;
const bare = (address: string) => address.trim().replace(/^https?:\/\//i, "").replace(/\/$/, "").toLowerCase();

/** The target to show beside the text. `null`: the text says it, or says no
 * address at all. */
export function otherTarget(text: string, href: string): string | null {
  if (!ADDRESS.test(text) || !URL.canParse(href)) return null;
  const real = new URL(href).href;
  return bare(text) === bare(real.replace(/^mailto:/, "")) ? null : real;
}
