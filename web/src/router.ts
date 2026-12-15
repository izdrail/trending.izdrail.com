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
    { path: '/news/articles/:id', name: 'news-article', component: () => import('./views/NewsArticleView.vue') },
    { path: '/titles', name: 'titles', component: () => import('./views/TitlesView.vue') },
    { path: '/instagram', name: 'instagram', component: () => import('./views/InstagramView.vue') },
    { path: '/trading', name: 'trading', component: () => import('./views/TradingView.vue') },
    {
      path: '/shorts',
      component: () => import('./views/shorts/ShortsLayout.vue'),
      children: [
        { path: '', redirect: { name: 'shorts-projects' } },
        { path: 'projects', name: 'shorts-projects', component: () => import('./views/shorts/ProjectsView.vue') },
        { path: 'create', name: 'shorts-create', component: () => import('./views/shorts/CreateView.vue') },
        { path: 'projects/:id', name: 'shorts-detail', component: () => import('./views/shorts/ProjectDetailView.vue') },
      ],
    },
    {
      path: '/traffic',
      component: () => import('./views/traffic/TrafficLayout.vue'),
      children: [
        { path: '', redirect: { name: 'traffic-overview' } },
        { path: 'overview', name: 'traffic-overview', component: () => import('./views/traffic/OverviewView.vue') },
        { path: 'websites', name: 'traffic-websites', component: () => import('./views/traffic/WebsitesView.vue') },
        { path: 'performance', name: 'traffic-performance', component: () => import('./views/traffic/PerformanceView.vue') },
        { path: 'keywords', name: 'traffic-keywords', component: () => import('./views/traffic/KeywordsView.vue') },
        { path: 'insights', name: 'traffic-insights', component: () => import('./views/traffic/InsightsView.vue') },
        { path: 'reports', name: 'traffic-reports', component: () => import('./views/traffic/ReportsView.vue') },
        { path: 'indexnow', name: 'traffic-indexnow', component: () => import('./views/traffic/IndexNowView.vue') },
        { path: 'alerts', name: 'traffic-alerts', component: () => import('./views/traffic/AlertsView.vue') },
        { path: 'integrations', name: 'traffic-integrations', component: () => import('./views/traffic/IntegrationsView.vue') },
        { path: 'settings', name: 'traffic-settings', component: () => import('./views/traffic/SettingsView.vue') },
      ],
    },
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
