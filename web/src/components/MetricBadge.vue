<script setup lang="ts">
import type { MetricType } from '../api/types';

defineProps<{ type: MetricType }>();

const STYLES: Record<MetricType, string> = {
  measured: 'bg-sky-500/20 text-sky-300 border border-sky-500/30',
  index: 'bg-violet-500/20 text-violet-300 border border-violet-500/30',
  estimate: 'bg-amber-500/20 text-amber-300 border border-amber-500/30',
  derived: 'bg-pink-500/20 text-pink-300 border border-pink-500/30',
};
const HINTS: Record<MetricType, string> = {
  measured: 'Real platform metric',
  index: 'Relative index from the source (0-100)',
  estimate: 'Approximate / bucketed figure',
  derived: 'Computed by this platform',
};
</script>

<template>
  <span class="badge" :class="STYLES[type]" :title="HINTS[type]">{{ type }}</span>
</template>
