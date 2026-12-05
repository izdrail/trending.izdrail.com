import { defineStore } from 'pinia';
import { data } from '../api';
import type { Envelope, WatchlistItem, AlertsData } from '../api/types';

export const useWatchlistStore = defineStore('watchlist', {
  state: () => ({
    items: null as Envelope<WatchlistItem[]> | null,
    alerts: null as Envelope<AlertsData> | null,
    loading: false,
    error: null as string | null,
    newKeyword: '',
  }),
  actions: {
    async load() {
      this.loading = true;
      this.error = null;
      try {
        [this.items, this.alerts] = await Promise.all([data.watchlist(), data.alerts()]);
      } catch (e) {
        this.error = e instanceof Error ? e.message : 'failed to load';
      } finally {
        this.loading = false;
      }
    },
    async add() {
      const kw = this.newKeyword.trim();
      if (!kw) return;
      this.error = null;
      try {
        await data.addWatch(kw);
        this.newKeyword = '';
        await this.load();
      } catch (e) {
        this.error = e instanceof Error ? e.message : 'failed to add';
      }
    },
    async remove(keyword: string) {
      this.error = null;
      try {
        await data.removeWatch(keyword);
        await this.load();
      } catch (e) {
        this.error = e instanceof Error ? e.message : 'failed to remove';
      }
    },
    async markAllRead() {
      try {
        await data.markAlertsRead();
        await this.load();
      } catch (e) {
        this.error = e instanceof Error ? e.message : 'failed to update';
      }
    },
  },
});
