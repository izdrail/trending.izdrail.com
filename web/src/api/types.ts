// Contract shapes from docs/api-contract.md (frozen by lane A). Do not invent fields.

export type MetricType = 'measured' | 'index' | 'estimate' | 'derived';
export type Freshness = 'fresh' | 'stale' | 'very_stale' | 'never';
export type RangeId = '24h' | '7d' | '30d' | '90d' | '12m';

export interface SourceMeta {
  provider: string;
  metric_type: MetricType;
  last_ok_at: string | null;
  freshness: Freshness;
}

export interface Envelope<T> {
  data: T;
  meta: {
    geo: string;
    range: string;
    category: string | null;
    generated_at: string;
    sources: SourceMeta[];
  };
}

export interface TrendingItem {
  topic: string;
  slug: string;
  score: number;
  growth_pct: number | null;
  rank: number;
  providers: string[];
  category: string | null;
  geo: string | null;
  momentum?: number | null;
  anomaly?: boolean | number | null;
}

export interface Article {
  id: string | number;
  title: string;
  url: string;
  source: string | null;
  published_at: string | null;
  keyword: string | null;
  cluster_key: string | null;
  summary?: string | null;
  provider?: string;
}

export interface Question {
  text: string;
  keyword?: string | null;
  source_url?: string | null;
  provider?: string;
}

export interface SocialItem {
  platform: string;
  title: string;
  url: string | null;
  score?: number | null;
  metric?: string;
  metric_type?: string;
  value?: number | null;
  keyword?: string | null;
  geo?: string | null;
}

export interface Series {
  provider: string;
  metric_name: string;
  metric_type: MetricType;
  points: [string, number][];
}

export interface KeywordDetail {
  topic: string;
  summary_stats: Record<string, number | string | null>;
  related: { topic: string; slug: string; score?: number }[];
  rising_queries: { query: string; growth_pct: number | null }[];
  geo_breakdown: { geo: string; value: number }[];
  providers: string[];
  news?: Article[];
}

export interface CompareSeries {
  keyword: string;
  points: [string, number][];
}

export interface AiDiscoveryItem {
  keyword: string;
  reason: string;
  sources?: { type: string; id?: string | number; url?: string }[];
}

export interface AskItem {
  tag: string; type: 'topic' | 'news' | 'social' | 'question'; title: string; url?: string | null;
  metric_type?: string; score?: number; growth_pct?: number | null; providers?: string[];
  source?: string | null; platform?: string; metric?: string; value?: number | null;
}
export interface AskResult {
  answer: string; has_data: boolean; items: AskItem[]; llm_status: string;
  interpreted: { category: string | null; range: string; kind: string };
  basis?: string;
}

export interface WatchlistItem { keyword: string; slug: string; created_at: string }

export interface AlertItem {
  id: number; kind: string; keyword: string; slug: string; message: string;
  zscore: number | null; growth_pct: number | null; read: boolean; detected_at: string;
}
export interface AlertsData { items: AlertItem[]; unread: number }

export interface BriefingTopic { topic: string; slug: string; score?: number; growth_pct: number | null; anomaly?: boolean }
export interface Briefing {
  date: string; text: string; llm_status: string; generated_at?: string;
  topics?: BriefingTopic[]; rising?: BriefingTopic[];
}
