<script setup lang="ts">
// Instagram intelligence dashboard (U9): four provider-backed sections with
// honest coverage states. Filters are local to this page - the Instagram API
// supports range (24h..90d), category and q only, no geo.
import { onMounted, watch } from 'vue';
import { IG_RANGES, useInstagramStore } from '../stores/instagram';
import { CATEGORIES } from '../stores/filters';
import type { IgProviderStatus } from '../api/instagram';
import IgAudioSection from '../components/instagram/IgAudioSection.vue';
import IgHashtagSection from '../components/instagram/IgHashtagSection.vue';
import IgReelsSection from '../components/instagram/IgReelsSection.vue';
import IgTopicsSection from '../components/instagram/IgTopicsSection.vue';

const store = useInstagramStore();

onMounted(() => {
  store.loadStatus();
  store.loadOverview();
  store.loadAll();
});

watch(() => [store.range, store.category], () => store.loadAll());

let qTimer: ReturnType<typeof setTimeout> | undefined;
watch(() => store.q, () => {
  clearTimeout(qTimer);
  qTimer = setTimeout(() => {
    store.loadSection('audio');
    store.loadSection('hashtags');
  }, 350);
});

const FRESHNESS_COLORS: Record<string, string> = {
  fresh: 'bg-emerald-500/20 text-emerald-300 border border-emerald-500/30',
  stale: 'bg-amber-500/20 text-amber-300 border border-amber-500/30',
  very_stale: 'bg-orange-500/20 text-orange-300 border border-orange-500/30',
  never: 'bg-white/10 text-white/40 border border-white/10',
};

function providerClass(p: IgProviderStatus): string {
  if (p.blocked_by) return FRESHNESS_COLORS.never;
  return FRESHNESS_COLORS[p.freshness ?? 'never'] ?? FRESHNESS_COLORS.never;
}

function providerHint(p: IgProviderStatus): string {
  if (p.blocked_by) return `${p.provider} is off: ${p.blocked_by}`;
  const bits = [`${p.provider} is ${p.status}`];
  if (p.interval_minutes) bits.push(`runs every ${p.interval_minutes}m`);
  if (p.last_ok_at) bits.push(`last ok ${new Date(p.last_ok_at).toLocaleString()}`);
  return bits.join(' · ');
}
</script>

<template>
  <div class="space-y-5">
    <div class="flex flex-wrap items-end justify-between gap-3">
      <div>
        <h1 class="text-2xl font-black gradient-text">Instagram intelligence</h1>
        <p class="text-xs text-white/40 mt-1">
          Trending audio, reel engagement, hashtag growth and emerging topics. Every figure carries its source and type.
        </p>
      </div>
      <div class="flex flex-wrap gap-1.5" aria-label="Provider status">
        <span v-if="store.statusLoading" class="text-xs text-white/35">Checking providers…</span>
        <span v-for="p in store.providers" :key="p.provider" class="badge gap-1"
          :class="providerClass(p)" :title="providerHint(p)">
          <span class="font-black">{{ p.provider }}</span>
          <span class="opacity-70">{{ p.blocked_by ? 'off' : p.freshness ?? 'unknown' }}</span>
        </span>
      </div>
    </div>

    <div class="flex flex-wrap items-center gap-3">
      <div class="flex items-center gap-1 bg-white/5 rounded-xl p-1" role="group" aria-label="Date range">
        <button v-for="r in IG_RANGES" :key="r.id"
          class="px-3 py-1.5 text-xs font-bold rounded-lg transition-colors"
          :class="store.range === r.id ? 'bg-payflo-purple text-white' : 'text-white/50 hover:text-white'"
          @click="store.range = r.id">
          {{ r.label }}
        </button>
      </div>

      <label class="sr-only" for="ig-category">Category</label>
      <select id="ig-category" v-model="store.category" class="input !w-auto !py-1.5 text-sm">
        <option v-for="c in CATEGORIES" :key="c.id" :value="c.id">{{ c.label }}</option>
      </select>

      <div class="relative flex-1 min-w-[160px] max-w-sm">
        <label class="sr-only" for="ig-search">Filter audio and hashtags</label>
        <input id="ig-search" v-model="store.q" type="search" class="input !py-1.5 !pl-9 text-sm w-full"
          placeholder="Filter audio & hashtags…" autocomplete="off" />
        <svg class="w-4 h-4 absolute left-3 top-1/2 -translate-y-1/2 text-white/40" fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24" aria-hidden="true">
          <path stroke-linecap="round" stroke-linejoin="round" d="M21 21l-4.35-4.35M17 10a7 7 0 11-14 0 7 7 0 0114 0z" />
        </svg>
      </div>
    </div>

    <IgAudioSection />
    <IgHashtagSection />
    <div class="grid gap-5 lg:grid-cols-2">
      <IgReelsSection />
      <IgTopicsSection />
    </div>
  </div>
</template>
