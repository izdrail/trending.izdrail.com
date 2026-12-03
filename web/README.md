# web/ - Trends Intelligence SPA (lane D)

Vue 3 + Vite + TypeScript + Pinia + Tailwind + ECharts. Owns tickets #4-#7.

## Modes
- `npm run build` - LIVE build. Calls `/api/v2/*` only. Empty endpoints render empty
  states (no invented data in the UI).
- `npm run build:fixtures` / `VITE_DATA_MODE=fixtures npm run dev` - fixture build for
  development and screenshots. Shows a permanent amber "FIXTURE MODE" banner.
  Never deploy a fixtures build.

## Deploy notes for lane A (Dockerfile + factory.py are lane A files)
1. Multi-stage Dockerfile: `node:22` stage runs `npm ci && npm run build` in `web/`,
   then copy `web/dist` into the runtime image at `/app/web/dist`.
2. Serve the SPA: mount `web/dist` assets and return `web/dist/index.html` for `/`
   and any non-`/api`, non-`/legacy`, non-`/static`, non-`/docs` path (history mode).
3. Move the current `static/index.html` dashboard to `/legacy/` (old UI stays until
   parity, per Stefan's decision). The SPA links to `/legacy/` and `/docs`.

## Contract
All shapes come from `docs/api-contract.md` (frozen). `src/api/types.ts` mirrors it;
`src/api/fixtures.ts` is the dev-only sample data.
