# The documentation site

[VitePress](https://vitepress.dev) builds `docs/` into the site on GitHub Pages.
The pages stay in `docs/`, so the site and the repository show the same text.

```bash
npm ci --ignore-scripts
npm run dev        # http://localhost:5173/frink/
npm run build      # -> dist/
npm run check      # after a build: every link and heading it names exists
npm run licenses   # no copyleft dependency
```

- A new page goes in `docs/guide/`, and in `sidebar` in `.vitepress/config.mts`.
- A file of `docs/` that is not for readers of the site goes in `srcExclude` and
  `published` there. Links to it then lead to GitHub.
- Links between pages are relative paths to the Markdown files, as on GitHub.
- `.github/workflows/docs.yml` builds every pull request that touches the docs and
  publishes `main`.
