<script setup lang="ts">
import { computed } from 'vue';

const props = defineProps<{
  label: string;
  current: number | null;
  previous: number | null;
  pctChange: number | null;
  source: string;
  lastUpdated: string | null;
  format?: 'number' | 'percent' | 'position';
  invertTrend?: boolean; // lower is better (e.g. average position)
  estimate?: boolean;
  sparsePrevious?: boolean; // near-empty baseline: label the delta instead of a misleading % (reviewer note)
}>();

const fmt = (v: number | null): string => {
  if (v == null) return 'n/a';
  if (props.format === 'percent') return `${(v * 100).toFixed(2)}%`;
  if (props.format === 'position') return v.toFixed(1);
  return v.toLocaleString('en-GB', { maximumFractionDigits: 1 });
};

const good = computed(() => {
  if (props.pctChange == null) return null;
  const positive = props.pctChange > 0;
  return props.invertTrend ? !positive : positive;
});
</script>

<template>
  <div class="glass-card !p-4" :data-testid="`kpi-${label}`">
    <div class="flex items-start justify-between gap-2">
      <div class="text-xs font-bold uppercase tracking-wider text-white/50">{{ label }}</div>
      <span class="badge bg-white/10 text-white/50" :title="`Source: ${source}`">{{ estimate ? source + ' (est.)' : source }}</span>
    </div>
    <div class="mt-2 text-2xl font-black text-white">{{ fmt(current) }}</div>
    <div class="mt-1 flex items-center gap-2 text-xs">
      <span v-if="pctChange == null" class="text-white/40">no comparison data</span>
      <span v-else-if="sparsePrevious" class="text-white/40" title="Previous period has little history, so a percent change would mislead">
        vs {{ fmt(previous) }} · little history
      </span>
      <template v-else>
        <span :class="good ? 'text-emerald-400' : 'text-rose-400'" class="font-bold">
          {{ pctChange > 0 ? '▲' : pctChange < 0 ? '▼' : '•' }} {{ Math.abs(pctChange).toFixed(1) }}%
        </span>
        <span class="text-white/40">vs {{ fmt(previous) }}</span>
      </template>
    </div>
    <div class="mt-1 text-[10px] text-white/30">updated {{ lastUpdated ?? 'never' }}</div>
  </div>
</template>
