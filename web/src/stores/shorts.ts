import { defineStore } from 'pinia';
import { shortsApi } from '../api/shorts';
import type { ShortsProject } from '../api/shorts';

export const useShortsStore = defineStore('shorts', {
  state: () => ({
    projects: null as ShortsProject[] | null,
    configured: true,
    loading: false,
    error: null as string | null,
  }),
  actions: {
    async load() {
      this.loading = true;
      this.error = null;
      try {
        const res = await shortsApi.list();
        this.projects = res.projects;
        this.configured = res.configured;
      } catch (e) {
        this.error = e instanceof Error ? e.message : 'failed to load';
      } finally {
        this.loading = false;
      }
    },
  },
});
