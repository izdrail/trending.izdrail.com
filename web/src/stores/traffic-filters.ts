import { defineStore } from 'pinia';
import { api, qs } from '../api/client';

export interface Website {
  id: number; domain: string; display_name: string; active: number; is_demo: number;
  last_synced_at: string | null; mappings: string | null;
}

export const PRESETS = [
  { id: 'yesterday', label: 'Yesterday' },
  { id: 'last-7', label: 'Last 7 days' },
  { id: 'last-28', label: 'Last 28 days' },
  { id: 'last-30', label: 'Last 30 days' },
  { id: 'last-90', label: 'Last 90 days' },
  { id: 'last-12m', label: 'Last 12 months' },
];

export const useFiltersStore = defineStore('traffic-filters', {
  state: () => ({
    websites: [] as Website[],
    selected: 'all' as string, // 'all' or comma-separated ids
    preset: 'last-28',
    compare: 'previous' as 'previous' | 'year',
    loaded: false,
    error: null as string | null,
  }),
  getters: {
    params(): Record<string, string> {
      return {
        websites: this.selected === 'all' ? '' : this.selected,
        preset: this.preset,
        compare: this.compare,
      };
    },
    queryString(): string { return qs(this.params); },
    selectedLabel(): string {
      if (this.selected === 'all') return 'All websites';
      const ids = this.selected.split(',').map(Number);
      const names = this.websites.filter((w) => ids.includes(w.id)).map((w) => w.display_name);
      return names.join(', ') || 'All websites';
    },
  },
  actions: {
    async load() {
      this.error = null;
      try {
        const data = await api.get<Website[] | { websites: Website[] }>('/api/v2/traffic/websites');
        // The endpoint returns a bare array; tolerate the wrapped shape too.
        this.websites = Array.isArray(data) ? data : data.websites;
        this.loaded = true;
      } catch (e) {
        this.error = e instanceof Error ? e.message : 'failed to load websites';
        this.loaded = true;
      }
    },
  },
});
