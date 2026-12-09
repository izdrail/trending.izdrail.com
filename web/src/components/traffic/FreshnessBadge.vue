<script setup lang="ts">
import { computed } from 'vue';

const props = defineProps<{ freshness: Record<string, string | null> }>();

const state = computed(() => {
  const dates = Object.values(props.freshness).filter(Boolean) as string[];
  if (!dates.length) return { label: 'No data available', cls: 'bg-white/10 text-white/50' };
  const newest = dates.sort().reverse()[0];
  const ageHours = (Date.now() - Date.parse(newest)) / 3600000;
  if (ageHours < 48) return { label: `Data current to ${newest}`, cls: 'bg-emerald-500/15 text-emerald-300' };
  return { label: `Stale data (latest ${newest})`, cls: 'bg-amber-500/15 text-amber-300' };
});
</script>

<template>
  <span class="badge" :class="state.cls" role="status">{{ state.label }}</span>
</template>
