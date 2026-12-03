import { defineStore } from 'pinia';
import { api } from '../api/client';

interface Me { auth_required: boolean; authenticated: boolean; username?: string | null }

export const useAuthStore = defineStore('auth', {
  state: () => ({ loaded: false, required: false, authenticated: false, username: '' as string }),
  actions: {
    async load() {
      try {
        const me = await api.get<Me>('/api/auth/me');
        this.required = me.auth_required;
        this.authenticated = me.authenticated;
        this.username = me.username ?? '';
      } catch {
        // backend unreachable: keep the app out rather than guess
        this.required = true;
        this.authenticated = false;
      } finally {
        this.loaded = true;
      }
    },
    async login(username: string, password: string) {
      const me = await api.post<Me>('/api/auth/login', { username, password });
      this.required = me.auth_required;
      this.authenticated = me.authenticated;
      this.username = me.username ?? username;
    },
    async logout() {
      await api.post('/api/auth/logout').catch(() => undefined);
      this.authenticated = false;
      this.username = '';
    },
  },
});
