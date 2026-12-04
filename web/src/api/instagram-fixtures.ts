// Dev-only Instagram fixtures matching docs/instagram-api-contract.md shapes.
// NEVER bundled into the live UI: only used when built/served with
// VITE_DATA_MODE=fixtures (vite.config.ts aliases this module away in live
// builds). Fixture coverage mirrors the real provider state: kabo audio is
// live, Ignix hashtags are partial (growth needs two weekly snapshots), and
// Meta-backed sections (reels, topics) are needs_credentials.
import type {
  IgAudioDetail, IgAudioItem, IgCoverage, IgEnvelope, IgGrowth, IgHashtagDetail, IgHashtagItem,
  IgListParams, IgMetric, IgOverviewSection, IgProviderStatus, IgReelAgg, IgStatus, IgTopicItem,
} from './instagram';

const now = Date.now();
const iso = (msAgo: number) => new Date(now - msAgo).toISOString();
const H = 3600_000;
const DAY = 24 * H;
const WEEK = 7 * DAY;

const unavail = (reason: string): IgMetric => ({ value: null, type: 'unavailable', reason });
const m = (value: number, source: string, n: number | null = null): IgMetric =>
  ({ value, type: 'measured', source, n });
const est = (value: number, source: string, n: number | null = null): IgMetric =>
  ({ value, type: 'estimate', source, n });
const der = (value: number, source: string, n: number | null = null): IgMetric =>
  ({ value, type: 'derived', source, n });

const COV_AUDIO: IgCoverage = {
  state: 'live', sources: ['kabo'], last_observed_at: iso(35 * 60_000),
  note: 'Trending audio from the kabo chart provider. Full metric rows for the top 5 only.',
};
const COV_HASHTAGS: IgCoverage = {
  state: 'partial', sources: ['ignix'], last_observed_at: iso(3 * H),
  note: 'Totals are Ignix estimates (rounded). Weekly growth needs two weekly snapshots, so it is unavailable for tags seen for one week only.',
};
const COV_REELS: IgCoverage = {
  state: 'needs_credentials', sources: ['meta'], last_observed_at: null,
  note: 'Reel engagement needs a connected Meta app. No credentials are configured, so no samples have been collected yet.',
};
const COV_TOPICS: IgCoverage = {
  state: 'needs_credentials', sources: ['meta'], last_observed_at: null,
  note: 'Emerging topics are derived from caption-term data, which needs a connected Meta app. Nothing has been collected yet.',
};

function env<T>(data: T, coverage?: IgCoverage): IgEnvelope<T> {
  return { data, meta: { range: '7d', generated_at: iso(0), coverage } };
}

// ---------------------------------------------------------------------------
// Audio (kabo): top 5 carry full rows, the remaining 20 carry rank only.
// ---------------------------------------------------------------------------

const AUDIO_TOP: [string, string, string, string][] = [
  ['a1', 'Espresso (sped up)', 'Sabrina C.', 'song'],
  ['a2', 'Million Dollar Baby', 'Tommy R.', 'song'],
  ['a3', 'original sound - gymtok', 'Gym Daily', 'original'],
  ['a4', 'BIRDS OF A FEATHER', 'Billie E.', 'song'],
  ['a5', 'Alibi (feat. Pabllo Vittar)', 'Sevdaliza', 'song'],
];

const AUDIO_REST: [string, string, string, string][] = [
  ['a6', 'Please Please Please', 'Sabrina C.', 'song'],
  ['a7', 'Houdini', 'Eminem', 'song'],
  ['a8', 'original sound - cookingasmr', 'Kitchen ASMR', 'original'],
  ['a9', 'Not Like Us', 'Kendrick L.', 'song'],
  ['a10', 'Good Luck, Babe!', 'Chappell R.', 'song'],
  ['a11', 'A Bar Song (Tipsy)', 'Shaboozey', 'song'],
  ['a12', 'original sound - studywithme', 'Study Corner', 'original'],
  ['a13', 'Lose Control', 'Teddy S.', 'song'],
  ['a14', 'Beautiful Things', 'Benson B.', 'song'],
  ['a15', 'original sound - booktokrecs', 'Book Nook', 'original'],
  ['a16', 'Stick Season', 'Noah K.', 'song'],
  ['a17', 'Too Sweet', 'Hozier', 'song'],
  ['a18', 'original sound - plantdad', 'Plant Dad', 'original'],
  ['a19', 'we can\'t be friends', 'Ariana G.', 'song'],
  ['a20', 'Saturn', 'SZA', 'song'],
  ['a21', 'original sound - vanlifeuk', 'Van Life UK', 'original'],
  ['a22', 'Fortnight', 'Taylor S.', 'song'],
];

const MOVEMENT = [4, 1, -2, 0, 7, -1, 2, 12, -3, 1, 0, 5, -1, 2, 9, -4, 0, 3, -2, 1, 6, -1];
const NEW_24H = [0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0];

const REELS_USING = [412_000, 388_500, 355_000, 301_200, 268_400];
const MEDIAN_VIEWS = [96_000, 88_000, 74_500, 71_000, 63_800];
const LIKE_RATE = [6.4, 5.8, 7.1, 5.2, 4.9];

function audioItem(row: [string, string, string, string], i: number): IgAudioItem {
  const rank = i + 1;
  const droppedOff = rank >= 20; // dropped off the newest kabo list
  const base = {
    id: row[0],
    title: row[1],
    artist: row[2],
    audio_type: row[3],
    rank: m(rank, 'kabo'),
    rank_movement: droppedOff ? unavail('no longer on the newest kabo list') : der(MOVEMENT[i], 'kabo'),
    in_latest_list: !droppedOff,
    explanation_id: null,
  };
  if (i < AUDIO_TOP.length) {
    return {
      ...base,
      reels_using: est(REELS_USING[i], 'kabo'),
      new_24h: est(NEW_24H[i], 'kabo'),
      top_reel_median_views: est(MEDIAN_VIEWS[i], 'kabo'),
      like_rate: est(LIKE_RATE[i], 'kabo'),
    };
  }
  const why = 'kabo supplies full metric rows for the top 5 only';
  return {
    ...base,
    reels_using: unavail(why),
    new_24h: est(NEW_24H[i], 'kabo'),
    top_reel_median_views: unavail(why),
    like_rate: unavail(why),
  };
}

const AUDIO_ITEMS: IgAudioItem[] = [...AUDIO_TOP, ...AUDIO_REST].map(audioItem);

// ---------------------------------------------------------------------------
// Hashtags (Ignix): totals are rounded estimates; growth only where two
// weekly snapshots exist (fixtures: three tags have growth, the rest are
// honestly unavailable).
// ---------------------------------------------------------------------------

const growth = (pct: number, delta: number, weeks: number, roundingError: number): IgGrowth =>
  ({ type: 'derived', source: 'ignix', value: pct, delta, reliable: roundingError < 0.5, rounding_error: roundingError, n: weeks });
const noGrowth: IgGrowth = { type: 'unavailable', value: null, reason: 'Needs two weekly snapshots.' } as IgGrowth;

const HASHTAG_ROWS: [string, string, number, string, number, IgGrowth][] = [
  ['#photography', 'entertainment', 577_900_000, 'huge', 1, growth(2.4, 13_600_000, 2, 0.12)],
  ['#gym', 'sports', 305_400_000, 'huge', 1, growth(5.1, 14_900_000, 2, 0.08)],
  ['#booktok', 'entertainment', 209_800_000, 'huge', 2, growth(11.8, 22_100_000, 2, 0.31)],
  ['#aiart', 'ai', 12_300_000, 'large', 1, noGrowth],
  ['#vanlife', 'travel', 8_900_000, 'large', 1, noGrowth],
  ['#heatpump', 'environment', 412_000, 'medium', 1, noGrowth],
  ['#laravel', 'software-development', 388_000, 'medium', 1, noGrowth],
  ['#ukfood', 'entertainment', 96_400, 'medium', 2, noGrowth],
  ['#indiehackers', 'business', 51_200, 'small', 1, noGrowth],
  ['#retrocomputing', 'technology', 12_800, 'small', 2, noGrowth],
  ['#seedstarting', 'environment', 6_400, 'small', 3, noGrowth],
  ['#sourdough', 'entertainment', 1_230_000_000 / 1000, 'medium', 4, noGrowth],
];

const HASHTAG_ITEMS: IgHashtagItem[] = HASHTAG_ROWS.map(([hashtag, category, total, bucket, crank, g], i) => ({
  hashtag,
  category,
  total: { ...est(total, 'ignix'), rounded: true, as_of: iso(3 * H) },
  weekly_growth: g,
  category_rank: m(crank, 'ignix'),
  size_bucket: bucket,
  sampled_posts_per_hour: i < 2 ? est(840 - i * 310, 'ignix') : unavail('media sampling needs Meta credentials'),
}));

// ---------------------------------------------------------------------------
// Reels + topics: needs_credentials, honest empty lists.
// ---------------------------------------------------------------------------

const REEL_ITEMS: IgReelAgg[] = [];
const TOPIC_ITEMS: IgTopicItem[] = [];

// ---------------------------------------------------------------------------
// Status + overview.
// ---------------------------------------------------------------------------

const STATUS_PROVIDERS: IgProviderStatus[] = [
  { provider: 'kabo', status: 'on', interval_minutes: 60, last_run_status: 'ok', last_run_at: iso(30 * 60_000), last_ok_at: iso(30 * 60_000), freshness: 'fresh', blocked_by: null },
  { provider: 'ignix', status: 'on', interval_minutes: 360, last_run_status: 'ok', last_run_at: iso(2 * H), last_ok_at: iso(3 * H), freshness: 'stale', blocked_by: null },
  {
    provider: 'meta', status: 'off', interval_minutes: null, last_run_status: null, last_run_at: null, last_ok_at: null,
    freshness: 'never',
    blocked_by: 'INSTAGRAM_ENABLED is off: no Meta app credentials configured',
  },
];

export const FIX_IG_STATUS: IgEnvelope<IgStatus> = env({
  providers: STATUS_PROVIDERS,
  unavailable: {
    reels: 'reel engagement sampling needs Meta credentials',
    topics: 'caption-term topics need Meta credentials',
  },
});

const overviewSection = (coverage: IgCoverage, headline: string): IgOverviewSection => ({ coverage, top: [], headline });

export const FIX_IG_OVERVIEW: IgEnvelope<{ sections: Record<string, IgOverviewSection> }> = env({
  sections: {
    audio: overviewSection(COV_AUDIO, 'Trending audio tracked daily from the kabo chart provider.'),
    hashtags: overviewSection(COV_HASHTAGS, 'Hashtag totals from Ignix, with weekly growth once two snapshots exist.'),
    reels: overviewSection(COV_REELS, 'Reel engagement is paused until Meta credentials are connected.'),
    topics: overviewSection(COV_TOPICS, 'Emerging topics are paused until Meta credentials are connected.'),
  },
});

// ---------------------------------------------------------------------------
// Endpoint fixtures.
// ---------------------------------------------------------------------------

export function FIX_IG_AUDIO(p: IgListParams): IgEnvelope<unknown> {
  let items = AUDIO_ITEMS;
  const q = (p.q ?? '').trim().toLowerCase();
  if (q) items = items.filter((a) => a.title.toLowerCase().includes(q) || (a.artist ?? '').toLowerCase().includes(q));
  if (p.sort === 'new') items = [...items].sort((a, b) => (b.new_24h.value ?? 0) - (a.new_24h.value ?? 0));
  items = items.slice(0, p.limit ?? 25);
  return env({ items }, COV_AUDIO);
}

export function FIX_IG_HASHTAGS(p: IgListParams): IgEnvelope<unknown> {
  let items = HASHTAG_ITEMS;
  const q = (p.q ?? '').trim().toLowerCase();
  if (q) items = items.filter((h) => h.hashtag.includes(q.replace(/^#/, '')));
  if (p.category && p.category !== 'all') items = items.filter((h) => h.category === p.category);
  if (p.sort === 'growth') {
    items = [...items].sort((a, b) => (b.weekly_growth.value ?? -Infinity) - (a.weekly_growth.value ?? -Infinity));
  }
  items = items.slice(0, p.limit ?? 25);
  return env({ items }, COV_HASHTAGS);
}

export const FIX_IG_REELS: IgEnvelope<unknown> = env({ items: REEL_ITEMS }, COV_REELS);
export const FIX_IG_TOPICS: IgEnvelope<unknown> = env({ items: TOPIC_ITEMS }, COV_TOPICS);

export function igAudioDetailFixture(id: string): IgEnvelope<unknown> {
  const item = AUDIO_ITEMS.find((a) => a.id === id) ?? AUDIO_ITEMS[0];
  const rankIdx = (item.rank.value ?? 10) - 1;
  const rankSeries: { t: string; value: number | null }[] = [];
  const reelsSeries: { t: string; value: number | null }[] = [];
  for (let d = 29; d >= 0; d--) {
    const wobble = Math.round(3 * Math.sin(d / 3 + rankIdx));
    const gap = (d + rankIdx) % 9 === 4; // honest gaps stay null, never interpolated
    rankSeries.push({ t: iso(d * DAY), value: gap ? null : Math.max(1, Math.min(50, rankIdx + 6 + wobble - Math.max(0, 6 - d))) });
    if (rankIdx < 5) {
      const base = REELS_USING[rankIdx] * (0.82 + (29 - d) * 0.006);
      reelsSeries.push({ t: iso(d * DAY), value: gap ? null : Math.round(base) });
    }
  }
  const snapshots = [];
  for (let d = 6; d >= 0; d--) {
    const p = rankSeries[rankSeries.length - 1 - d];
    snapshots.push({ date: p.t.slice(0, 10), rank: p.value, source: 'kabo' });
  }
  return env({ item, series: { rank: rankSeries.filter((x) => x.value !== null).map((x) => ({ ...x, source: 'kabo' })), reels_using: reelsSeries.filter((x) => x.value !== null) }, snapshots }, COV_AUDIO);
}

export function igHashtagDetailFixture(name: string): IgEnvelope<unknown> {
  const bare = name.replace(/^#+/, '');
  const item = HASHTAG_ITEMS.find((h) => h.hashtag === `#${bare}`) ?? HASHTAG_ITEMS[0];
  const total = item.total.value ?? 100_000;
  const totalSeries: { t: string; value: number | null }[] = [];
  const rankSeries: { t: string; value: number | null }[] = [];
  for (let w = 11; w >= 0; w--) {
    const f = 1 - w * 0.011;
    totalSeries.push({ t: iso(w * WEEK), value: w === 5 ? null : Math.round(total * f) });
    rankSeries.push({ t: iso(w * WEEK), value: Math.max(1, (item.category_rank.value ?? 1) + (w > 4 ? 2 : 0) - (w < 2 ? 1 : 0)) });
  }
  return env({
    item,
    series: {
      total: totalSeries.filter((x) => x.value !== null),
      rank: rankSeries.map((x) => ({ ...x, category: item.category })),
    },
    sample: unavail('Needs the Meta hashtag sample (credentials not configured).'),
  }, COV_HASHTAGS);
}

export function igSnapshotDatesFixture(section: string): string[] {
  const out: string[] = [];
  const step = section === 'hashtags' ? WEEK : DAY;
  const count = section === 'hashtags' ? 4 : 7;
  for (let i = 0; i < count; i++) out.push(iso(i * step).slice(0, 10));
  return out;
}

export function igSnapshotFixture(section: string, date: string): IgEnvelope<unknown> {
  const ageDays = Math.max(0, Math.round((now - new Date(`${date}T00:00:00Z`).getTime()) / DAY));
  if (section === 'audio') {
    const items = AUDIO_ITEMS.map((a) => {
      const r = a.rank.value ?? 1;
      const pastRank = Math.max(1, Math.min(50, r + Math.round(2.5 * Math.sin((r + ageDays) / 2)) + Math.round(ageDays / 5)));
      return { ...a, rank: { ...a.rank, value: pastRank }, rank_movement: { ...a.rank_movement, value: r - pastRank } };
    }).sort((a, b) => (a.rank.value ?? 0) - (b.rank.value ?? 0));
    return env({ items, coverage: { ...COV_AUDIO, note: `Historical snapshot of the ranked audio list as stored for ${date}.` } });
  }
  if (section === 'hashtags') {
    const f = 1 - (ageDays / 7) * 0.02;
    const items = HASHTAG_ITEMS.map((h) => ({
      ...h,
      total: { ...h.total, value: Math.round((h.total.value ?? 0) * f) },
      weekly_growth: { type: 'unavailable', reason: 'growth is computed from live pairs of weekly snapshots' } as IgGrowth,
    }));
    return env({ items, coverage: { ...COV_HASHTAGS, note: `Historical snapshot of the hashtag list as stored for ${date}.` } });
  }
  return env({ items: [], coverage: { state: 'empty', sources: [], last_observed_at: null, note: `No snapshots stored for section "${section}".` } });
}

// U8: explanations are generated on demand with the item key; items carry
// explanation_id = null. a1 returns a cached AI answer, a2 shows the
// deterministic fallback (model down), everything else is insufficient_data.
export function igExplanationFixture(section: string, key: string) {
  if (section === 'audio' && key === 'a1') {
    return {
      section, key, state: 'ok' as const, id: 'exp-a1',
      text: 'Espresso (sped up) holds rank 1 and climbed 4 places this week while the estimated number of reels using it grew to about 412k. The like rate estimate (6.4%) is the strongest in the top five.',
      ai_generated: true,
      grounded_on: [
        { metric: 'rank', value: 1, type: 'measured', source: 'kabo' },
        { metric: 'rank_movement', value: 4, type: 'derived', source: 'kabo' },
        { metric: 'reels_using', value: 412_000, type: 'estimate', source: 'kabo' },
        { metric: 'like_rate', value: 6.4, type: 'estimate', source: 'kabo' },
      ],
      llm_status: 'ok',
      model: 'ollama/llama3.1:8b',
      generated_at: iso(50 * 60_000),
      cached: true,
    };
  }
  if (section === 'audio' && key === 'a2') {
    return {
      section, key, state: 'ok' as const,
      text: 'Million Dollar Baby is at rank 2 (up 1 place). Reels using it: about 389k. Like rate: 5.8%.',
      ai_generated: false,
      grounded_on: [
        { metric: 'rank', value: 2, type: 'measured', source: 'kabo' },
        { metric: 'rank_movement', value: 1, type: 'derived', source: 'kabo' },
      ],
      llm_status: 'model_unreachable',
      generated_at: iso(2 * 60_000),
      cached: false,
    };
  }
  if (section === 'hashtags' && key === 'gym') {
    return {
      section, key, state: 'ok' as const,
      text: '#gym stands at about 305M total posts, up an estimated 5.1% week over week across the last 2 weekly snapshots.',
      ai_generated: true,
      grounded_on: [
        { metric: 'total', value: 305_400_000, type: 'estimate', source: 'ignix' },
        { metric: 'weekly_growth_pct', value: 5.1, type: 'derived', source: 'ignix' },
      ],
      llm_status: 'ok',
      model: 'ollama/llama3.1:8b',
      generated_at: iso(70 * 60_000),
      cached: false,
    };
  }
  return {
    section, key, state: 'insufficient_data' as const,
    reason: section === 'hashtags'
      ? 'needs two weekly snapshots before an explanation can be grounded'
      : 'needs 2 rank observations from one source',
  };
}
