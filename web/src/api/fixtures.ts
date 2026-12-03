// Dev-only fixtures matching docs/api-contract.md shapes. NEVER bundled into the live UI:
// only used when built/served with VITE_DATA_MODE=fixtures. Live mode shows empty states.
import type {
  Envelope, TrendingItem, Article, Question, SocialItem, KeywordDetail,
  Series, CompareSeries, AiDiscoveryItem, SourceMeta,
} from './types';

const now = Date.now();
const iso = (msAgo: number) => new Date(now - msAgo).toISOString();
const H = 3600_000;

export const FIX_SOURCES: SourceMeta[] = [
  { provider: 'google_trends', metric_type: 'index', last_ok_at: iso(20 * 60_000), freshness: 'fresh' },
  { provider: 'wikipedia', metric_type: 'measured', last_ok_at: iso(2 * H), freshness: 'fresh' },
  { provider: 'hackernews', metric_type: 'measured', last_ok_at: iso(6 * H), freshness: 'stale' },
];

function env<T>(data: T, sources: SourceMeta[] = FIX_SOURCES): Envelope<T> {
  return {
    data,
    meta: { geo: 'WW', range: '7d', category: null, generated_at: iso(0), sources },
  };
}

export const FIX_TRENDING: Envelope<TrendingItem[]> = env([
  { topic: 'Laravel 12', slug: 'laravel-12', score: 94, growth_pct: 182, rank: 1, providers: ['google_trends', 'hackernews'], category: 'software-development', geo: null },
  { topic: 'OpenAI o3', slug: 'openai-o3', score: 91, growth_pct: 240, rank: 2, providers: ['google_trends', 'wikipedia'], category: 'ai', geo: null },
  { topic: 'Vue 3.6', slug: 'vue-36', score: 77, growth_pct: 64, rank: 3, providers: ['google_trends'], category: 'software-development', geo: null },
  { topic: 'EU AI Act', slug: 'eu-ai-act', score: 73, growth_pct: 41, rank: 4, providers: ['gdelt', 'wikipedia'], category: 'politics', geo: 'EU' },
  { topic: 'Rust Linux kernel', slug: 'rust-linux-kernel', score: 68, growth_pct: 22, rank: 5, providers: ['hackernews'], category: 'software-development', geo: null },
  { topic: 'Quantum error correction', slug: 'quantum-error-correction', score: 61, growth_pct: 35, rank: 6, providers: ['wikipedia'], category: 'science', geo: null },
  { topic: 'GTA VI trailer 2', slug: 'gta-vi-trailer-2', score: 58, growth_pct: 310, rank: 7, providers: ['google_trends'], category: 'gaming', geo: null },
  { topic: 'Heat pump rebates', slug: 'heat-pump-rebates', score: 44, growth_pct: 18, rank: 8, providers: ['google_trends'], category: 'environment', geo: 'GB' },
]);

export const FIX_RISING: Envelope<TrendingItem[]> = env(
  FIX_TRENDING.data.slice(0, 5).map((t) => ({ ...t, momentum: (t.growth_pct ?? 0) / 10, anomaly: (t.growth_pct ?? 0) > 200 })),
);

export const FIX_DECLINING: Envelope<TrendingItem[]> = env([
  { topic: 'NFT marketplace', slug: 'nft-marketplace', score: 12, growth_pct: -38, rank: 1, providers: ['google_trends'], category: 'finance', geo: null, momentum: -3.8 },
  { topic: 'Clubhouse app', slug: 'clubhouse-app', score: 6, growth_pct: -52, rank: 2, providers: ['google_trends'], category: 'entertainment', geo: null, momentum: -5.2 },
  { topic: 'Google Stadia', slug: 'google-stadia', score: 4, growth_pct: -61, rank: 3, providers: ['wikipedia'], category: 'gaming', geo: null, momentum: -6.1 },
]);

export const FIX_NEWS: Envelope<Article[]> = env([
  { id: 1, title: 'Laravel 12 ships with streamlined application structure', url: 'https://example.com/1', source: 'Laravel News', published_at: iso(3 * H), keyword: 'Laravel 12', cluster_key: 'laravel-12' },
  { id: 2, title: 'OpenAI o3 reasoning model: what developers need to know', url: 'https://example.com/2', source: 'TechCrunch', published_at: iso(5 * H), keyword: 'OpenAI o3', cluster_key: 'openai-o3' },
  { id: 3, title: 'EU AI Act enforcement timeline confirmed', url: 'https://example.com/3', source: 'Reuters', published_at: iso(9 * H), keyword: 'EU AI Act', cluster_key: 'eu-ai-act' },
  { id: 4, title: 'Rust in the Linux kernel reaches milestone', url: 'https://example.com/4', source: 'LWN', published_at: iso(14 * H), keyword: 'Rust Linux kernel', cluster_key: 'rust-linux' },
  { id: 5, title: 'Vue 3.6 beta: Vapor mode explained', url: 'https://example.com/5', source: 'Vue Mastery', published_at: iso(26 * H), keyword: 'Vue 3.6', cluster_key: 'vue-36' },
]);

export const FIX_QUESTIONS: Envelope<Question[]> = env([
  { text: 'what is laravel 12 release date', keyword: 'Laravel 12', provider: 'autocomplete' },
  { text: 'how to migrate from vue 2 to vue 3', keyword: 'Vue 3.6', provider: 'autocomplete' },
  { text: 'is openai o3 available via api', keyword: 'OpenAI o3', provider: 'autocomplete' },
  { text: 'when does the eu ai act apply', keyword: 'EU AI Act', provider: 'autocomplete' },
  { text: 'why is rust used in the linux kernel', keyword: 'Rust Linux kernel', provider: 'autocomplete' },
]);

export const FIX_SOCIAL: Envelope<SocialItem[]> = env([
  { platform: 'hackernews', title: 'Show HN: Trends intelligence platform', url: 'https://example.com/hn1', score: 412 },
  { platform: 'reddit', title: 'Laravel 12 megathread', url: 'https://example.com/r1', score: 1890 },
  { platform: 'mastodon', title: '#aiact trending on fosstodon', url: 'https://example.com/m1', score: 96 },
  { platform: 'producthunt', title: 'TrendLens - spot trends before they peak', url: 'https://example.com/ph1', score: 233 },
  { platform: 'lobsters', title: 'Rust for Linux policy update', url: 'https://example.com/l1', score: 88 },
]);

export const FIX_AI_DISCOVERY: Envelope<AiDiscoveryItem[]> = env([
  { keyword: 'small language models', reason: 'Steady 3-month growth across search and Wikipedia with rising developer questions; no mainstream news peak yet.' },
  { keyword: 'heat pump rebates', reason: 'Seasonal policy-driven spike forming in GB search interest; low social saturation suggests early stage.' },
  { keyword: 'agentic coding tools', reason: 'Converging signals from HN and questions providers; growth accelerating week over week.' },
]);

export function historyFixture(keyword: string): Envelope<{ series: Series[] }> {
  const pts: [string, number][] = [];
  for (let i = 30; i >= 0; i--) {
    const base = 40 + 30 * Math.sin(i / 4) + (30 - i);
    pts.push([iso(i * 24 * H), Math.max(1, Math.round(base))]);
  }
  const pts2: [string, number][] = [];
  for (let i = 30; i >= 0; i--) {
    const v = 28_000 + 40_000 * Math.abs(Math.sin(i / 5 + 2)) + (i < 5 ? 25_000 : 0);
    pts2.push([iso(i * 24 * H), Math.round(v)]);
  }
  return env({ series: [
    { provider: 'google_trends', metric_name: 'interest', metric_type: 'index', points: pts },
    { provider: 'wikipedia', metric_name: 'pageviews', metric_type: 'measured', points: pts2 },
  ] });
}

export const FIX_KEYWORD: Envelope<KeywordDetail> = env({
  topic: 'Laravel 12',
  summary_stats: { score: 94, growth_pct: 182, rank: 1, first_seen: iso(40 * 24 * H) },
  related: [
    { topic: 'Livewire 4', slug: 'livewire-4', score: 61 },
    { topic: 'Inertia 3', slug: 'inertia-3', score: 54 },
    { topic: 'PHP 8.5', slug: 'php-85', score: 49 },
    { topic: 'Filament admin', slug: 'filament-admin', score: 44 },
  ],
  rising_queries: [
    { query: 'laravel 12 upgrade guide', growth_pct: 320 },
    { query: 'laravel 12 new features', growth_pct: 210 },
    { query: 'laravel 12 vs laravel 11', growth_pct: 150 },
    { query: 'laravel 12 release notes', growth_pct: 95 },
  ],
  geo_breakdown: [
    { geo: 'RO', value: 100 }, { geo: 'GB', value: 82 }, { geo: 'US', value: 76 },
    { geo: 'DE', value: 64 }, { geo: 'IN', value: 58 }, { geo: 'NL', value: 41 },
  ],
  providers: ['google_trends', 'wikipedia', 'hackernews'],
});

export function compareFixture(keywords: string[]): Envelope<{ series: CompareSeries[] }> {
  const series = keywords.map((keyword, k) => {
    const points: [string, number][] = [];
    for (let i = 30; i >= 0; i--) {
      const v = 50 + 35 * Math.sin(i / (3 + k) + k) - i * (k ? 0.5 : -0.8);
      points.push([iso(i * 24 * H), Math.max(0, Math.min(100, Math.round(v)))]);
    }
    return { keyword, points };
  });
  return env({ series });
}

export const FIX_NEWS_VOLUME: Envelope<{ points: [string, number][] }> = env({
  points: Array.from({ length: 14 }, (_, i) => {
    const d = 13 - i;
    return [iso(d * 24 * H), Math.max(0, Math.round(12 + 9 * Math.sin(d / 2) + (d < 3 ? 18 : 0)))] as [string, number];
  }),
});
