<script setup lang="ts">
import { useFiltersStore, RANGES } from '../stores/filters';
const filters = useFiltersStore();
</script>

<template>
  <div class="flex items-center gap-1 bg-white/5 rounded-xl p-1" role="group" aria-label="Period">
    <button v-for="r in RANGES" :key="r.id"
      class="px-3 py-1.5 text-xs font-bold rounded-lg transition-colors"
      :class="filters.range === r.id ? 'bg-payflo-purple text-white' : 'text-white/50 hover:text-white'"
      @click="filters.range = r.id">
      {{ r.label }}
    </button>
  </div>
</template>
