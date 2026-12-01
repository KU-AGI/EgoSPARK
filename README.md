# EgoSPARK project page

A static page: `index.html` and `assets/` (paper figures as WebP, favicon). No build step.

- Preview: `python -m http.server 8000` in this folder, then open http://localhost:8000.
- Deploy: push the folder to a repository with GitHub Pages enabled (branch root or `docs/`).
- Leaderboard: the rows are the `LB` array in the script of `index.html`
  (`{name, group, fps, v: [Acc, mTIoU, F1@.3, Loc-F1, Role-F1, Int-F1, Macro-F1, Edge F1, Dep-Acc, GCR_T, GCR_ST, GCR_STD]}`,
  `null` for a part the system does not predict). Add a row there to add a system.
- Sparky (the mascot): inline SVG in `index.html` (the main drawing, the small face in the header and the pose drawings of the sections); `assets/sparky.svg` is the main drawing.
- Hero: real frames of the paper's example clip (`assets/img/clip_*.webp`) with their released boxes, laid out in 3D with CSS transforms.
- Fonts: Google Fonts (Archivo, IBM Plex Mono). Light and dark themes follow the system setting,
  and the button in the header switches them.
