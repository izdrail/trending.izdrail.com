import { createRouter, createWebHistory } from 'vue-router';

import { useAuthStore } from './stores/auth';

const router = createRouter({
  history: createWebHistory(),
  routes: [
    { path: '/login', name: 'login', component: () => import('./views/LoginView.vue'), meta: { public: true } },
    { path: '/', name: 'dashboard', component: () => import('./views/DashboardView.vue') },
    { path: '/keyword/:kw', name: 'keyword', component: () => import('./views/KeywordView.vue') },
    { path: '/ask', name: 'ask', component: () => import('./views/AskView.vue') },
    { path: '/compare', name: 'compare', component: () => import('./views/CompareView.vue') },
    { path: '/news', name: 'news', component: () => import('./views/NewsView.vue') },
    { path: '/titles', name: 'titles', component: () => import('./views/TitlesView.vue') },
    { path: '/instagram', name: 'instagram', component: () => import('./views/InstagramView.vue') },
    { path: '/trading', name: 'trading', component: () => import('./views/TradingView.vue') },
    { path: '/:pathMatch(.*)*', redirect: '/' },
  ],
});

router.beforeEach(async (to) => {
  const auth = useAuthStore();
  if (!auth.loaded) await auth.load();
  const needs = auth.required && !auth.authenticated;
  if (needs && !to.meta.public) return { name: 'login', query: to.fullPath !== '/' ? { next: to.fullPath } : {} };
  if (to.name === 'login' && !needs) return { name: 'dashboard' };
  return true;
});

export default router;
