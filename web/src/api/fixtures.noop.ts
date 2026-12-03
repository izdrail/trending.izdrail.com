// Live-build stand-in for ./fixtures (aliased in vite.config.ts).
// Never executed: every use sits behind a DATA_MODE === 'fixtures' check
// that is folded away in live builds. Exists so the real fixture data
// (and its sample strings) is never bundled into production.
export const FIX_SOURCES = null as never;
export const FIX_TRENDING = null as never;
export const FIX_RISING = null as never;
export const FIX_DECLINING = null as never;
export const FIX_NEWS = null as never;
export const FIX_QUESTIONS = null as never;
export const FIX_SOCIAL = null as never;
export const FIX_AI_DISCOVERY = null as never;
export const FIX_KEYWORD = null as never;
export const FIX_NEWS_VOLUME = null as never;
export const historyFixture = null as never;
export const compareFixture = null as never;
