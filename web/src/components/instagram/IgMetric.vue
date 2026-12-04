<script setup lang="ts">
// Renders one contract metric {value, type, source, n}: a number with its
// type badge, or an honest dash when the API marks it unavailable (never 0).
import { computed } from 'vue';
import MetricBadge from '../MetricBadge.vue';
import { fmtCompact, metricAvailable } from '../../api/instagram';
import type { IgMetric } from '../../api/instagram';
import type { MetricType } from '../../api/types';

const props = withDefaults(defineProps<{
  metric: IgMetric | null | undefined;
  format?: 'compact' | 'int' | 'pct' | 'share';
  compact?: boolean;
  showSource?: boolean;
}>(), { format: 'compact', compact: false, showSource: true });

const ok = computed(() => metricAvailable(props.metric));
const text = computed(() => {
  if (!ok.value) return '';
  const v = props.metric!.value as number;
  if (props.format === 'share') return `${Math.round(v * 1000) / 10}%`;
  if (props.format === 'pct') return `${Math.round(v * 10) / 10}%`;
  if (props.format === 'int') return Math.round(v).toLocaleString();
  return fmtCompact(v);
});
const badgeType = computed(() => (props.metric?.type ?? 'derived') as MetricType);
const hint = computed(() => {
  if (!ok.value) return props.metric?.reason ?? 'Not available';
  const m = props.metric!;
  return `${m.type}${m.source ? ` · ${m.source}` : ''}${m.n != null ? ` · n=${m.n}` : ''}`;
});
</script>

<template>
  <span v-if="ok" class="inline-flex items-center gap-1.5" :title="hint">
    <span class="font-black">{{ text }}</span>
    <MetricBadge :type="badgeType" />
    <template v-if="!compact">
      <span v-if="showSource && metric!.source" class="text-[10px] text-white/35">{{ metric!.source }}</span>
      <span v-if="metric!.n != null" class="text-[10px] text-white/35">n={{ metric!.n }}</span>
    </template>
  </span>
  <span v-else class="inline-flex items-center gap-1" :title="hint">
    <span class="text-white/25 font-bold" aria-label="unavailable">&mdash;</span>
    <span v-if="!compact" class="badge bg-white/5 text-white/30 border border-white/10">unavailable</span>
  </span>
</template>
