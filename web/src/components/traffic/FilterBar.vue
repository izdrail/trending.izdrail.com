<script setup lang="ts">
import { useFiltersStore, PRESETS } from '../../stores/traffic-filters';
const filters = useFiltersStore();
</script>

<template>
  <div class="sticky top-0 z-20 bg-payflo-darker/80 backdrop-blur-xl border-b border-white/10 px-4 md:px-6 py-3">
    <div class="flex flex-wrap items-center gap-3 max-w-[1400px] mx-auto">
      <label class="sr-only" for="site-select">Website</label>
      <select id="site-select" v-model="filters.selected" class="input !w-auto !py-1.5 text-sm" data-testid="site-select">
        <option value="all">All websites</option>
        <option v-for="w in filters.websites" :key="w.id" :value="String(w.id)">{{ w.display_name }}</option>
      </select>

      <div class="flex items-center gap-1 bg-white/5 rounded-xl p-1" role="group" aria-label="Date range">
        <button v-for="p in PRESETS" :key="p.id"
          class="px-3 py-1.5 text-xs font-bold rounded-lg transition-colors"
          :class="filters.preset === p.id ? 'bg-payflo-purple text-white' : 'text-white/50 hover:text-white'"
          @click="filters.preset = p.id">
          {{ p.label }}
        </button>
      </div>

      <label class="sr-only" for="compare-select">Comparison</label>
      <select id="compare-select" v-model="filters.compare" class="input !w-auto !py-1.5 text-sm">
        <option value="previous">vs previous period</option>
        <option value="year">vs previous year</option>
      </select>
    </div>
    <div v-if="filters.error" class="max-w-[1400px] mx-auto mt-2 text-sm text-red-300" role="alert">
      Website list failed to load: {{ filters.error }}. Traffic data below may be incomplete.
    </div>
  </div>
</template>
