<script setup lang="ts">
import { useRoute, useRouter } from 'vue-router';
import { useAuthStore } from './stores/auth';
import FilterBar from './components/FilterBar.vue';
import { DATA_MODE } from './api';

const route = useRoute();
const router = useRouter();
const auth = useAuthStore();
async function signOut() { await auth.logout(); await router.push({ name: 'login' }); }

function navActive(name: string) {
  return route.name === name || (name === 'news' && route.name === 'news-article');
}

const SHORTS_NAV_ITEM = { name: 'shorts-projects', label: 'Shorts Studio', icon: 'M9 4h6v16H9zM4 8v8M20 8v8M15 10l4 2-4 2v-4z' };
const NAV = [
  { name: 'dashboard', label: 'Dashboard', icon: 'M3 12l9-9 9 9M5 10v10h14V10' },
  { name: 'ask', label: 'Ask AI', icon: 'M8 10h8M8 14h5M21 12a9 9 0 11-4.2-7.6L21 3v6' },
  { name: 'compare', label: 'Compare', icon: 'M3 17l6-6 4 4 8-8M15 7h6v6' },
  { name: 'instagram', label: 'Instagram', icon: 'M4 8h3l2-3h6l2 3h3v11H4V8zM12 15.5a3.5 3.5 0 100-7 3.5 3.5 0 000 7zM17.5 10.5h.01' },
  { name: 'news', label: 'News', icon: 'M5 4h11a2 2 0 012 2v13H7a2 2 0 01-2-2V4zM18 8h2v9a2 2 0 01-2 2M8 8h6M8 12h6M8 16h4' },
  { name: 'trading', label: 'Trading', icon: 'M3 17l6-6 4 4 8-8M3 21h18' },
  SHORTS_NAV_ITEM,
  { name: 'traffic-overview', label: 'Traffic', icon: 'M3 17l6-6 4 4 8-8M15 7h6v6' },
  { name: 'titles', label: 'Titles', icon: 'M4 6h16M4 12h16M4 18h10' },
];
const MOBILE_NAV = [SHORTS_NAV_ITEM, ...NAV.filter(item => item !== SHORTS_NAV_ITEM)];
</script>

<template>
  <router-view v-if="route.name === 'login'" />
  <div v-else class="flex min-h-screen">
    <aside class="w-64 shrink-0 border-r border-white/10 bg-payflo-darker/60 backdrop-blur-xl p-4 hidden lg:flex lg:flex-col" aria-label="Main navigation">
      <div class="px-2 py-4">
        <div class="text-xl font-black"><span class="gradient-text">Trending</span></div>
        <div class="text-xs text-white/40 mt-1">Trends Intelligence · by izdrail</div>
      </div>
      <nav class="mt-4 space-y-1 flex-1">
        <router-link v-for="item in NAV" :key="item.name" :to="{ name: item.name }" class="nav-link"
          :class="{ active: navActive(item.name) }">
          <svg class="w-5 h-5 shrink-0" fill="none" stroke="currentColor" stroke-width="1.8" viewBox="0 0 24 24" aria-hidden="true">
            <path stroke-linecap="round" stroke-linejoin="round" :d="item.icon" />
          </svg>
          {{ item.label }}
        </router-link>
      </nav>
      <div class="border-t border-white/10 pt-3 px-2 space-y-1">
        <button v-if="auth.required && auth.authenticated" class="nav-link w-full text-left" @click="signOut">
          <svg class="w-5 h-5" fill="none" stroke="currentColor" stroke-width="1.8" viewBox="0 0 24 24" aria-hidden="true">
            <path stroke-linecap="round" stroke-linejoin="round" d="M15 12H3m0 0l4-4m-4 4l4 4M10 5V4a1 1 0 011-1h8a1 1 0 011 1v16a1 1 0 01-1 1h-8a1 1 0 01-1-1v-1" />
          </svg>
          Sign out
        </button>
        <a href="/docs" class="nav-link">
          <svg class="w-5 h-5" fill="none" stroke="currentColor" stroke-width="1.8" viewBox="0 0 24 24" aria-hidden="true">
            <path stroke-linecap="round" stroke-linejoin="round" d="M9 17v-6m4 6V7m4 10v-3M5 21h14a2 2 0 002-2V5a2 2 0 00-2-2H5a2 2 0 00-2 2v14a2 2 0 002 2z" />
          </svg>
          API docs
        </a>
      </div>
    </aside>

    <div class="flex-1 min-w-0">
      <div v-if="DATA_MODE === 'fixtures'" role="status"
        class="bg-amber-500/15 border-b border-amber-500/30 text-amber-300 text-center text-xs font-bold py-1.5 px-4">
        FIXTURE MODE — local sample data for development only, not live trends.
      </div>
      <header class="lg:hidden flex items-center justify-between gap-2 p-4 border-b border-white/10">
        <router-link :to="{ name: 'dashboard' }" class="text-lg font-black shrink-0"><span class="gradient-text">Trending</span></router-link>
        <nav class="flex gap-1 overflow-x-auto" aria-label="Mobile navigation">
          <router-link v-for="item in MOBILE_NAV" :key="item.name" :to="{ name: item.name }"
            class="px-2 py-1 text-xs font-bold rounded-lg whitespace-nowrap"
            :class="navActive(item.name) ? 'bg-payflo-purple/30 text-white' : 'text-white/50'">
            {{ item.label }}
          </router-link>
        </nav>
      </header>
      <FilterBar v-if="!['news-article', 'shorts-detail', 'shorts-create'].includes(String(route.name))" />
      <main class="p-4 md:p-6 max-w-[1400px] mx-auto">
        <router-view />
      </main>
    </div>
  </div>
</template>
