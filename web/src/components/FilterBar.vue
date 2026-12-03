<script setup lang="ts">
import { useFiltersStore, GEOS, CATEGORIES, RANGES } from '../stores/filters';
import { useRouter } from 'vue-router';

const filters = useFiltersStore();
const router = useRouter();

function submitSearch() {
  const q = filters.q.trim();
  if (q) router.push({ name: 'keyword', params: { kw: q } });
}
</script>

<template>
  <div class="sticky top-0 z-20 bg-payflo-darker/80 backdrop-blur-xl border-b border-white/10 px-4 md:px-6 py-3">
    <div class="flex flex-wrap items-center gap-3 max-w-[1400px] mx-auto">
      <form class="relative flex-1 min-w-[180px] max-w-md" role="search" @submit.prevent="submitSearch">
        <label class="sr-only" for="global-search">Search any topic</label>
        <input id="global-search" v-model="filters.q" type="search" class="input !py-1.5 !pl-9 text-sm"
          placeholder="Explore any topic or keyword…" autocomplete="off" />
        <svg class="w-4 h-4 absolute left-3 top-1/2 -translate-y-1/2 text-white/40" fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24" aria-hidden="true">
          <path stroke-linecap="round" stroke-linejoin="round" d="M21 21l-4.35-4.35M17 10a7 7 0 11-14 0 7 7 0 0114 0z" />
        </svg>
      </form>

      <label class="sr-only" for="category-select">Category</label>
      <select id="category-select" v-model="filters.category" class="input !w-auto !py-1.5 text-sm">
        <option v-for="c in CATEGORIES" :key="c.id" :value="c.id">{{ c.label }}</option>
      </select>

      <label class="sr-only" for="geo-select">Country</label>
      <select id="geo-select" v-model="filters.geo" class="input !w-auto !py-1.5 text-sm">
        <option v-for="g in GEOS" :key="g.id" :value="g.id">{{ g.label }}</option>
      </select>

      <div class="flex items-center gap-1 bg-white/5 rounded-xl p-1" role="group" aria-label="Date range">
        <button v-for="r in RANGES" :key="r.id"
          class="px-3 py-1.5 text-xs font-bold rounded-lg transition-colors"
          :class="filters.range === r.id ? 'bg-payflo-purple text-white' : 'text-white/50 hover:text-white'"
          @click="filters.range = r.id">
          {{ r.label }}
        </button>
      </div>
    </div>
  </div>
</template>
