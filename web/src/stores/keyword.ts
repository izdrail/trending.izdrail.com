import { defineStore } from 'pinia';
import { data } from '../api';
import type { Envelope, KeywordDetail, Series, CompareSeries, Article, Question } from '../api/types';
import { useFiltersStore } from './filters';

export const useKeywordStore = defineStore('keyword', {
  state: () => ({
    current: '' as string,
    detail: null as Envelope<KeywordDetail> | null,
    history: null as Envelope<{ series: Series[] }> | null,
    compare: null as Envelope<{ series: CompareSeries[] }> | null,
    news: null as Envelope<Article[]> | null,
    questions: null as Envelope<Question[]> | null,
    loading: false,
    error: null as string | null,
  }),
  actions: {
    async load(kw: string) {
      const f = useFiltersStore();
      this.current = kw;
      this.loading = true;
      this.error = null;
      const p = { ...f.params, q: kw };
      try {
        const [detail, history, news, questions] = await Promise.all([
          data.keyword(kw, f.params),
          data.keywordHistory(kw, f.params),
          data.news(p),
          data.questions(p),
        ]);
        this.detail = detail;
        this.history = history;
        // /news needs the whole keyword inside a headline; the keyword endpoint also matches on its distinctive words
        this.news = !news.data?.length && detail.data.news?.length ? { ...news, data: detail.data.news } : news;
        this.questions = questions;
        const related = (detail.data.related ?? []).slice(0, 2).map((r) => r.topic);
        this.compare = await data.compare([kw, ...related], f.params).catch(() => null);
      } catch (e) {
        this.error = e instanceof Error ? e.message : 'failed to load';
        this.detail = null;
      } finally {
        this.loading = false;
      }
    },
  },
});
