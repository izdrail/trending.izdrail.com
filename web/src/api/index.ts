// Data layer. Live mode calls the real /api/v2 endpoints (contract shapes).
// Fixtures mode (VITE_DATA_MODE=fixtures, dev/screenshots only) returns local fixture data.
// Live mode NEVER invents data: failed/empty endpoints surface as empty states in the UI.
import { api, qs } from './client';
import type {
  Envelope, TrendingItem, Article, Question, SocialItem, KeywordDetail,
  Series, CompareSeries, AiDiscoveryItem, AskResult, WatchlistItem, AlertsData, Briefing,
} from './types';
import {
  FIX_TRENDING, FIX_RISING, FIX_DECLINING, FIX_NEWS, FIX_QUESTIONS, FIX_SOCIAL,
  FIX_AI_DISCOVERY, FIX_KEYWORD, FIX_NEWS_VOLUME, historyFixture, compareFixture,
} from './fixtures';

// Baked in at build time via vite define (see vite.config.ts) so the fixtures
// module is tree-shaken out of live builds entirely.
declare const __DATA_MODE__: 'live' | 'fixtures';
export const DATA_MODE: 'live' | 'fixtures' = __DATA_MODE__;

export interface ListParams { geo?: string; category?: string; range?: string; limit?: number; q?: string }

interface DiscoveryRow { topic: string; growth_pct: number | null; provider: string; metric_type: string; anomaly?: boolean; sources?: AiDiscoveryItem['sources'] }

export const data = {
  trending(p: ListParams): Promise<Envelope<TrendingItem[]>> {
    if (DATA_MODE === 'fixtures') return Promise.resolve(FIX_TRENDING);
    return api.get(`/api/v2/trending${qs(p)}`);
  },
  rising(p: ListParams): Promise<Envelope<TrendingItem[]>> {
    if (DATA_MODE === 'fixtures') return Promise.resolve(FIX_RISING);
    return api.get(`/api/v2/rising${qs(p)}`);
  },
  declining(p: ListParams): Promise<Envelope<TrendingItem[]>> {
    if (DATA_MODE === 'fixtures') return Promise.resolve(FIX_DECLINING);
    return api.get(`/api/v2/declining${qs(p)}`);
  },
  news(p: ListParams & { sort?: string }): Promise<Envelope<Article[]>> {
    if (DATA_MODE === 'fixtures') return Promise.resolve(FIX_NEWS);
    return api.get(`/api/v2/news${qs({ ...p, sort: p.sort ?? 'trending' })}`);
  },
  newsVolume(p: ListParams): Promise<Envelope<{ points: [string, number][] }>> {
    if (DATA_MODE === 'fixtures') return Promise.resolve(FIX_NEWS_VOLUME);
    return api.get(`/api/v2/news/volume${qs(p)}`);
  },
  questions(p: ListParams): Promise<Envelope<Question[]>> {
    if (DATA_MODE === 'fixtures') return Promise.resolve(FIX_QUESTIONS);
    return api.get(`/api/v2/questions${qs(p)}`);
  },
  social(p: ListParams & { platform?: string }): Promise<Envelope<SocialItem[]>> {
    if (DATA_MODE === 'fixtures') return Promise.resolve(FIX_SOCIAL);
    return api.get(`/api/v2/social${qs(p)}`);
  },
  aiDiscovery(): Promise<Envelope<AiDiscoveryItem[]>> {
    if (DATA_MODE === 'fixtures') return Promise.resolve(FIX_AI_DISCOVERY);
    return api.get<Envelope<{ items?: DiscoveryRow[] }>>('/api/v2/ai/discovery').then((e) => ({
      ...e,
      data: (e.data?.items ?? []).map((i) => ({
        keyword: i.topic,
        reason: `${i.growth_pct != null ? `${i.growth_pct > 0 ? '+' : ''}${i.growth_pct}% vs the previous period` : 'New in the data'}` +
          ` (${i.provider}, ${i.metric_type})${i.anomaly ? ', unusual spike' : ''}`,
        sources: i.sources,
      })),
    }));
  },
  ask(message: string): Promise<Envelope<AskResult>> {
    if (DATA_MODE === 'fixtures') {
      return Promise.resolve({ ...FIX_QUESTIONS, data: { answer: 'Fixture mode: no AI.', has_data: false, items: [], llm_status: 'fixtures',
        interpreted: { category: null, range: '7d', kind: 'trending' } } } as unknown as Envelope<AskResult>);
    }
    return api.post('/api/v2/ai/ask', { message });
  },
  keyword(kw: string, p: ListParams): Promise<Envelope<KeywordDetail>> {
    if (DATA_MODE === 'fixtures') return Promise.resolve({ ...FIX_KEYWORD, data: { ...FIX_KEYWORD.data, topic: kw } });
    return api.get(`/api/v2/keyword/${encodeURIComponent(kw)}${qs(p)}`);
  },
  keywordHistory(kw: string, p: ListParams): Promise<Envelope<{ series: Series[] }>> {
    if (DATA_MODE === 'fixtures') return Promise.resolve(historyFixture(kw));
    return api.get(`/api/v2/keyword/${encodeURIComponent(kw)}/history${qs(p)}`);
  },
  compare(keywords: string[], p: ListParams): Promise<Envelope<{ series: CompareSeries[] }>> {
    if (DATA_MODE === 'fixtures') return Promise.resolve(compareFixture(keywords));
    return api.get(`/api/v2/compare${qs({ ...p, keywords: keywords.join(',') })}`);
  },
  briefing(): Promise<Envelope<Briefing | null>> {
    if (DATA_MODE === 'fixtures') return Promise.resolve({ data: null, meta: { generated_at: '', sources: [] } } as unknown as Envelope<Briefing | null>);
    return api.get('/api/v2/ai/briefing');
  },
  watchlist(): Promise<Envelope<WatchlistItem[]>> {
    if (DATA_MODE === 'fixtures') return Promise.resolve({ data: [], meta: { generated_at: '', sources: [] } } as unknown as Envelope<WatchlistItem[]>);
    return api.get('/api/v2/watchlist');
  },
  addWatch(keyword: string): Promise<Envelope<WatchlistItem>> {
    return api.post('/api/v2/watchlist', { keyword });
  },
  removeWatch(keyword: string): Promise<Envelope<{ removed: string }>> {
    return api.del(`/api/v2/watchlist/${encodeURIComponent(keyword)}`);
  },
  alerts(): Promise<Envelope<AlertsData>> {
    if (DATA_MODE === 'fixtures') return Promise.resolve({ data: { items: [], unread: 0 }, meta: { generated_at: '', sources: [] } } as unknown as Envelope<AlertsData>);
    return api.get('/api/v2/alerts');
  },
  markAlertsRead(ids?: number[]): Promise<Envelope<{ marked: number }>> {
    return api.post('/api/v2/alerts/read', ids && ids.length ? { ids } : {});
  },
};
