// Live-build stand-in for ./instagram-fixtures (aliased in vite.config.ts).
// Never executed: every use sits behind a DATA_MODE === 'fixtures' check
// that is folded away in live builds. Exists so the real fixture data
// (and its sample strings) is never bundled into production.
export const FIX_IG_STATUS = null as never;
export const FIX_IG_OVERVIEW = null as never;
export const FIX_IG_AUDIO = null as never;
export const FIX_IG_HASHTAGS = null as never;
export const FIX_IG_REELS = null as never;
export const FIX_IG_TOPICS = null as never;
export const igAudioDetailFixture = null as never;
export const igHashtagDetailFixture = null as never;
export const igSnapshotDatesFixture = null as never;
export const igSnapshotFixture = null as never;
export const igExplanationFixture = null as never;
