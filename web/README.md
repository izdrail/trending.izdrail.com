# web/ - Trends Intelligence SPA (lane D)

Vue 3 + Vite + TypeScript + Pinia + Tailwind + ECharts. Owns tickets #4-#7.

## Modes
- `npm run build` - LIVE build. Calls `/api/v2/*` only. Empty endpoints render empty
  states (no invented data in the UI).
- `npm run build:fixtures` / `VITE_DATA_MODE=fixtures npm run dev` - fixture build for
  development and screenshots. Shows a permanent amber "FIXTURE MODE" banner.
  Never deploy a fixtures build.

## Serving
The API image copies `web/dist` to `/app/web/dist`; FastAPI (`app/spa.py`) serves it at `/` with history-mode
fallback. The old static dashboard has been removed; the SPA is the only UI.

## Contract
All shapes come from `docs/api-contract.md` (frozen). `src/api/types.ts` mirrors it;
`src/api/fixtures.ts` is the dev-only sample data.
