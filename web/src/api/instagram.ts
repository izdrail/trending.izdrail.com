// Instagram analytics data layer (U9), built against docs/instagram-api-contract.md
// (branch feature/instagram-u7-contract). Live mode calls the real /api/v2/instagram
// endpoints. Fixtures mode (VITE_DATA_MODE=fixtures, dev/screenshots only) returns
// local fixture data shaped exactly like the contract. Live mode NEVER invents data:
// unavailable metrics and needs_credentials sections render as honest empty states.
import { api, qs } from './client';
import {
  FIX_IG_STATUS, FIX_IG_OVERVIEW, FIX_IG_AUDIO, FIX_IG_HASHTAGS, FIX_IG_REELS, FIX_IG_TOPICS,
  igAudioDetailFixture, igHashtagDetailFixture, igSnapshotDatesFixture, igSnapshotFixture,
  igExplanationFixture,
} from './instagram-fixtures';

// Baked in at build time via vite define (see vite.config.ts) so the fixtures
// module is tree-shaken out of live builds entirely.
declare const __DATA_MODE__: 'live' | 'fixtures';
export const IG_DATA_MODE: 'live' | 'fixtures' = __DATA_MODE__;

// ---------------------------------------------------------------------------
// Contract shapes (docs/instagram-api-contract.md). Do not invent fields.
// ---------------------------------------------------------------------------

export type IgRange = '24h' | '7d' | '30d' | '90d';
export type IgCoverageState = 'live' | 'partial' | 'empty' | 'needs_credentials';

export interface IgCoverage {
  state: IgCoverageState;
  sources: string[];
  last_observed_at: string | null;
  note: string;
}

/** Every number the API sends: measured, estimated, derived, or honestly unavailable. */
export interface IgMetric {
  value: number | null;
  type: 'measured' | 'estimate' | 'derived' | 'unavailable';
  source?: string | null;
  n?: number | null;
  reason?: string;
}

/** Hashtag weekly growth object: derived with detail fields, or unavailable. */
export interface IgGrowth {
  type: 'derived' | 'unavailable';
  source?: string | null;
  /** Weekly growth in percent (API field `value`). */
  value?: number | null;
  delta?: number | null;
  reliable?: boolean;
  rounding_error?: number | null;
  /** Weeks of snapshots behind the figure (U7: n = weeks). */
  n?: number | null;
  reason?: string;
}

export interface IgPoint { t: string; value: number | null }

export interface IgAudioItem {
  id: string;
  title: string;
  artist: string | null;
  audio_type: string;
  rank: IgMetric;
  rank_movement: IgMetric;
  reels_using: IgMetric;
  new_24h: IgMetric;
  top_reel_median_views: IgMetric;
  like_rate: IgMetric;
  /** False when the sound dropped off the newest kabo list (sorted after listed ones). */
  in_latest_list?: boolean;
  explanation_id: string | null;
}

export interface IgAudioDetail extends IgAudioItem {
  series: { rank: IgPoint[]; reels_using: IgPoint[] };
  snapshots: { date: string; rank: number | null; source?: string }[];
}

export interface IgHashtagItem {
  hashtag: string;
  category: string | null;
  total: IgMetric & { rounded?: boolean; as_of?: string | null };
  weekly_growth: IgGrowth;
  category_rank: IgMetric;
  size_bucket: string;
  sampled_posts_per_hour: IgMetric;
}

export interface IgHashtagDetail extends IgHashtagItem {
  series: { total: IgPoint[]; rank: IgPoint[] };
  /** Meta sample block when present; the API sends an unavailable metric until Meta is configured. */
  sample?: {
    posts_per_hour?: IgMetric;
    engagement_mean?: IgMetric;
    video_share?: IgMetric;
  } | null;
  /** Why the sample block is absent (from the API's unavailable `sample` metric). */
  sample_reason?: string | null;
}

export interface IgReelAgg {
  hashtag: string;
  polled_at?: string | null;
  sample_size: IgMetric;
  reel_count: IgMetric;
  reel_share: IgMetric;
  likes_mean: IgMetric;
  comments_mean: IgMetric;
  engagement_mean: IgMetric;
  like_velocity: IgMetric;
  /** Always unavailable for public media (see the API's `unavailable` block). */
  views?: IgMetric;
  engagement_rate?: IgMetric;
}

export interface IgTopicItem {
  term: string;
  kind: 'keyword' | 'hashtag';
  score: IgMetric;
  recent_count: IgMetric;
  baseline_mean: IgMetric;
  series: IgPoint[];
  related_hashtags: string[];
  explanation_id: string | null;
}

export interface IgProviderStatus {
  provider: string;
  status: string;
  interval_minutes?: number | null;
  last_run_status?: string | null;
  last_run_at: string | null;
  last_ok_at: string | null;
  freshness?: 'fresh' | 'stale' | 'very_stale' | 'never';
  blocked_by: string | null;
}

export interface IgStatus {
  providers: IgProviderStatus[];
  unavailable?: Record<string, string>;
}

export interface IgExplanation {
  section?: string;
  key?: string;
  state: 'ok' | 'insufficient_data';
  text?: string;
  /** false = deterministic fallback summary (model down or unverifiable answer). */
  ai_generated?: boolean;
  grounded_on?: { metric: string; value: number | null; type: string; source: string }[];
  llm_status?: string;
  model?: string;
  generated_at?: string;
  cached?: boolean;
  id?: string;
  /** Present on state=insufficient_data. */
  reason?: string;
}

export interface IgOverviewSection {
  coverage: IgCoverage;
  top: unknown[];
  headline: string;
}

export interface IgMeta {
  range?: string;
  generated_at?: string;
  sources?: { provider: string; last_ok_at: string | null }[];
  coverage?: IgCoverage;
}

export interface IgEnvelope<T> { data: T; meta: IgMeta }

export interface IgListResult<T> {
  items: T[];
  coverage: IgCoverage | null;
  meta: IgMeta;
}

// The contract fixes the {data, meta} envelope and per-section coverage, but
// list payloads are described loosely ("-> items {...}"), so accept either a
// bare array or { items, coverage } and read coverage from meta or data.
function normalizeList<T>(env: IgEnvelope<unknown>): IgListResult<T> {
  const d = env?.data as { items?: T[]; coverage?: IgCoverage } | T[] | null | undefined;
  const items = (Array.isArray(d) ? d : d?.items ?? []) as T[];
  const coverage = (Array.isArray(d) ? null : d?.coverage) ?? env?.meta?.coverage ?? null;
  return { items, coverage, meta: env?.meta ?? {} };
}

const asArr = <T>(v: unknown): T[] => (Array.isArray(v) ? (v as T[]) : []);
const stripHash = (s: string) => s.replace(/^#+/, '');

/** Detail endpoints return { item, series, snapshots }. Flatten to one object; every nested read is guarded. */
function flattenDetail(env: IgEnvelope<unknown>, what: string): Record<string, unknown> {
  const d = (env?.data ?? {}) as { item?: Record<string, unknown> | null; series?: Record<string, unknown>; snapshots?: unknown; sample?: IgMetric };
  if (!d.item) {
    throw new Error(env?.meta?.coverage?.note ?? `No observations for this ${what} in the selected range.`);
  }
  return { ...d.item, series: d.series ?? {}, snapshots: asArr(d.snapshots), sample: d.sample };
}

function normalizeAudioDetail(env: IgEnvelope<unknown>): IgAudioDetail {
  const f = flattenDetail(env, 'sound');
  const s = (f.series ?? {}) as Record<string, unknown>;
  return { ...(f as unknown as IgAudioDetail), series: { rank: asArr(s.rank), reels_using: asArr(s.reels_using) }, snapshots: asArr(f.snapshots) };
}

function normalizeHashtagDetail(env: IgEnvelope<unknown>): IgHashtagDetail {
  const f = flattenDetail(env, 'hashtag');
  const s = (f.series ?? {}) as Record<string, unknown>;
  const sample = f.sample as (IgMetric & Record<string, unknown>) | null | undefined;
  const sampleBlock = sample && sample.type !== 'unavailable' && !('reason' in sample && sample.value === null) ? (sample as IgHashtagDetail['sample']) : null;
  return {
    ...(f as unknown as IgHashtagDetail),
    series: { total: asArr(s.total), rank: asArr(s.rank) },
    sample: sampleBlock,
    sample_reason: sampleBlock ? null : (sample?.reason ?? null),
  };
}

export interface IgListParams {
  range?: IgRange;
  category?: string;
  limit?: number;
  q?: string;
  sort?: string;
}

const BASE = '/api/v2/instagram';

export const ig = {
  async status(): Promise<IgEnvelope<IgStatus>> {
    if (IG_DATA_MODE === 'fixtures') return Promise.resolve(FIX_IG_STATUS);
    const env = await api.get<IgEnvelope<unknown>>(`${BASE}/status`);
    const d = env?.data as IgStatus | IgProviderStatus[] | null;
    const providers = Array.isArray(d) ? d : d?.providers ?? [];
    const unavailable = Array.isArray(d) ? undefined : d?.unavailable;
    return { data: { providers, unavailable }, meta: env?.meta ?? {} };
  },

  overview(): Promise<IgEnvelope<{ sections: Record<string, IgOverviewSection> }>> {
    if (IG_DATA_MODE === 'fixtures') return Promise.resolve(FIX_IG_OVERVIEW);
    return api.get(`${BASE}/overview`);
  },

  async audio(p: IgListParams): Promise<IgListResult<IgAudioItem>> {
    if (IG_DATA_MODE === 'fixtures') return Promise.resolve(normalizeList(FIX_IG_AUDIO(p)));
    return normalizeList(await api.get(`${BASE}/audio${qs({ ...p })}`));
  },

  async audioDetail(id: string, p: IgListParams): Promise<IgAudioDetail> {
    if (IG_DATA_MODE === 'fixtures') return Promise.resolve(normalizeAudioDetail(igAudioDetailFixture(id)));
    return normalizeAudioDetail(await api.get(`${BASE}/audio/${encodeURIComponent(id)}${qs({ range: p.range })}`));
  },

  async hashtags(p: IgListParams): Promise<IgListResult<IgHashtagItem>> {
    if (IG_DATA_MODE === 'fixtures') return Promise.resolve(normalizeList(FIX_IG_HASHTAGS(p)));
    return normalizeList(await api.get(`${BASE}/hashtags${qs({ ...p })}`));
  },

  async hashtagDetail(name: string, p: IgListParams): Promise<IgHashtagDetail> {
    if (IG_DATA_MODE === 'fixtures') return Promise.resolve(normalizeHashtagDetail(igHashtagDetailFixture(name)));
    return normalizeHashtagDetail(await api.get(`${BASE}/hashtags/${encodeURIComponent(stripHash(name))}${qs({ range: p.range })}`));
  },

  async reels(p: IgListParams): Promise<IgListResult<IgReelAgg>> {
    if (IG_DATA_MODE === 'fixtures') return Promise.resolve(normalizeList(FIX_IG_REELS));
    return normalizeList(await api.get(`${BASE}/reels${qs({ ...p })}`));
  },

  async topics(p: IgListParams): Promise<IgListResult<IgTopicItem>> {
    if (IG_DATA_MODE === 'fixtures') return Promise.resolve(normalizeList(FIX_IG_TOPICS));
    return normalizeList(await api.get(`${BASE}/topics${qs({ ...p })}`));
  },

  async snapshotDates(section: string): Promise<string[]> {
    if (IG_DATA_MODE === 'fixtures') return Promise.resolve(igSnapshotDatesFixture(section));
    const env = await api.get<IgEnvelope<unknown>>(`${BASE}/snapshots/dates${qs({ section })}`);
    const d = env?.data as { dates?: string[] } | string[] | null;
    return Array.isArray(d) ? d : d?.dates ?? [];
  },

  async snapshot(section: string, date: string): Promise<IgListResult<unknown>> {
    if (IG_DATA_MODE === 'fixtures') return Promise.resolve(normalizeList(igSnapshotFixture(section, date)));
    return normalizeList(await api.get(`${BASE}/snapshots${qs({ section, date })}`));
  },

  /** Ask for an explanation for a section key (audio id / hashtag name). */
  async explain(section: string, key: string): Promise<IgExplanation> {
    if (IG_DATA_MODE === 'fixtures') return Promise.resolve(igExplanationFixture(section, section === 'hashtags' ? stripHash(key) : key));
    const env = await api.post<IgEnvelope<IgExplanation>>(`${BASE}/explanations`, { section, key: section === 'hashtags' ? stripHash(key) : key });
    return env?.data ?? { state: 'insufficient_data', reason: 'empty response' };
  },
};

// ---------------------------------------------------------------------------
// Formatting helpers (display only; never fabricate values).
// ---------------------------------------------------------------------------

export function fmtCompact(v: number | null | undefined): string {
  if (v === null || v === undefined || Number.isNaN(v)) return '';
  const abs = Math.abs(v);
  if (abs >= 1e9) return `${Math.round(v / 1e8) / 10}B`;
  if (abs >= 1e6) return `${Math.round(v / 1e5) / 10}M`;
  if (abs >= 1e4) return `${Math.round(v / 1e2) / 10}k`;
  if (abs >= 1000) return v.toLocaleString(undefined, { maximumFractionDigits: 0 });
  return String(Math.round(v * 100) / 100);
}

/** Hashtag label: API may or may not include the leading '#'; show exactly one. */
export function igTag(h: string | null | undefined): string {
  const t = (h ?? '').trim();
  return t.startsWith('#') ? t : `#${t}`;
}

/** Round a display number to at most 1 decimal (never changes the underlying value). */
export function fmtRound(v: number | null | undefined): string {
  if (v === null || v === undefined || Number.isNaN(v)) return 'n/a';
  return String(Math.round(v * 10) / 10);
}

export function fmtPct(v: number | null | undefined): string {
  if (v === null || v === undefined || Number.isNaN(v)) return '';
  const r = Math.round(v * 10) / 10;
  return `${r > 0 ? '+' : ''}${r}%`;
}

/** A metric we can show a number for. Unavailable/null metrics render as a dash with the reason. */
export function metricAvailable(m: IgMetric | null | undefined): m is IgMetric {
  return !!m && m.type !== 'unavailable' && m.value !== null && m.value !== undefined && !Number.isNaN(m.value);
}

export function growthAvailable(g: IgGrowth | null | undefined): boolean {
  return !!g && g.type !== 'unavailable' && g.value !== null && g.value !== undefined && !Number.isNaN(g.value);
}
