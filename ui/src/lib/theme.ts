// Light, dark, or whatever the system says.
//
// `<html data-theme>` is the only thing the stylesheet reads. The inline
// script in `index.html` sets it before the first paint; from then on
// this module owns it.

export type Theme = "system" | "light" | "dark";

/** Also spelled in `index.html`, held to this by `theme.test.ts`. */
export const THEME_KEY = "frink.studio.theme";

const dark = () => window.matchMedia("(prefers-color-scheme: dark)");
const listeners = new Set<() => void>();

export function theme(): Theme {
  try {
    const saved = localStorage.getItem(THEME_KEY);
    if (saved === "light" || saved === "dark") return saved;
  } catch {
    /* private browsing: follow the system */
  }
  return "system";
}

/** The one on the screen, whoever chose it. */
export function shownTheme(): "light" | "dark" {
  const chosen = theme();
  return chosen === "system" ? (dark().matches ? "dark" : "light") : chosen;
}

function apply() {
  const root = document.documentElement;
  root.dataset.theme = shownTheme();
  // A phone's browser draws its own bar in the page's colour.
  const page = getComputedStyle(root).getPropertyValue("--bg").trim();
  for (const meta of document.querySelectorAll<HTMLMetaElement>('meta[name="theme-color"]')) {
    if (page) meta.content = page;
  }
  for (const listener of listeners) listener();
}

export function setTheme(next: Theme) {
  try {
    if (next === "system") localStorage.removeItem(THEME_KEY);
    else localStorage.setItem(THEME_KEY, next);
  } catch {
    /* private browsing: nothing to remember it in */
  }
  apply();
}

export function onThemeChange(listener: () => void): () => void {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

/** Keep following the system, and other tabs of this app. */
export function watchTheme() {
  apply();
  dark().addEventListener("change", apply);
  window.addEventListener("storage", (event) => {
    if (event.key !== THEME_KEY && event.key !== null) return;
    apply();
  });
}
