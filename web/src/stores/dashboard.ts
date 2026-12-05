import { defineStore } from 'pinia';
import { data } from '../api';
import type { Envelope, TrendingItem, Article, Question, SocialItem, AiDiscoveryItem, Briefing } from '../api/types';
import { useFiltersStore } from './filters';

interface Section<T> { env: Envelope<T> | null; loading: boolean; error: string | null }
const blank = <T>(): Section<T> => ({ env: null, loading: false, error: null });

export const useDashboardStore = defineStore('dashboard', {
  state: () => ({
    trending: blank<TrendingItem[]>(),
    rising: blank<TrendingItem[]>(),
    declining: blank<TrendingItem[]>(),
    news: blank<Article[]>(),
    questions: blank<Question[]>(),
    social: blank<SocialItem[]>(),
    discovery: blank<AiDiscoveryItem[]>(),
    newsVolume: blank<{ points: [string, number][] }>(),
    briefing: blank<Briefing | null>(),
  }),
  actions: {
    async loadAll() {
      const f = useFiltersStore();
      const p = { ...f.params, limit: 20 };
      const jobs: [Section<unknown>, () => Promise<Envelope<unknown>>][] = [
        [this.trending, () => data.trending(p)],
        [this.rising, () => data.rising(p)],
        [this.declining, () => data.declining(p)],
        [this.news, () => data.news(p)],
        [this.questions, () => data.questions(p)],
        [this.social, () => data.social(p)],
        [this.discovery, () => data.aiDiscovery()],
        [this.newsVolume, () => data.newsVolume({ ...p, q: f.q || undefined })],
        [this.briefing, () => data.briefing()],
      ];
      await Promise.all(jobs.map(async ([section, fn]) => {
        section.loading = true;
        section.error = null;
        try { section.env = await fn(); }
        catch (e) { section.error = e instanceof Error ? e.message : 'failed to load'; section.env = null; }
        finally { section.loading = false; }
      }));
    },
  },
});
