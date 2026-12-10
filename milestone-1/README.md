# Harness Lab — Milestone 1 Technical Showcase (`milestone-1/`)

Static HTML/CSS/JavaScript engineering case study documenting the first completed milestone of Harness Lab (**P0–P4**, 25% complete), preserving the whiteboard/Excalidraw visual language established in the design reference while keeping the existing root `index.html` (`Median One`) untouched.

## Files Added

- `milestone-1/index.html` — Main technical case study covering Sections A–G: original problem statement, 8-layer conceptual model (with explicit target-vs-implemented distinction), P0–P4 5-part engineering log, interactive architecture diagram, measured validation & interactive context-budget explorer, 20-checkpoint roadmap, and closing principle.
- `milestone-1/styles.css` — Local whiteboard-notebook stylesheet (`Architects Daughter`, `Kalam`, `DM Mono`, `#fffef9` dotted paper, responsive breakpoints, diagram viewport, floating TOC nav).
- `milestone-1/app.js` — Modular ES script integrating Mermaid v11 (`securityLevel: 'strict'`) with Zoom/Pan/Reset viewport controls, clickable diagram node inspector, 8-layer status filters, interactive P4 context-budget simulator + SVG breakdown chart, and clipboard copy helpers.
- `milestone-1/README.md` — Local preview and GitHub Pages publication notes.

## Local Preview Instructions

ES modules (`<script type="module" src="app.js">`) and Mermaid v11 require HTTP serving rather than opening `index.html` directly via `file://`:

```powershell
cd c:\Projects\harness-lab
python -m http.server 8080
```

Then open:

- Case study: `http://localhost:8080/milestone-1/`
- Existing root index: `http://localhost:8080/`

## GitHub Pages Deployment Instructions

1. Review the untracked files before committing:
   ```powershell
   git status --short
   ```
2. Commit and push to `main` (only after explicit approval):
   ```powershell
   git add milestone-1/
   git commit -m "docs(pages): add Milestone 1 (P0-P4) technical showcase"
   git push origin main
   ```
3. In GitHub repository settings (`AbhayankarBellur/harness` → **Settings → Pages**), ensure Pages is configured to serve from `main` (`/ (root)`) or via the GitHub Actions static workflow.
4. Once deployed, verify both URLs:
   - `https://abhayankarbellur.github.io/harness/milestone-1/`
   - `https://abhayankarbellur.github.io/harness/` (root)
