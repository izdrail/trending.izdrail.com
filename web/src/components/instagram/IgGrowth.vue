<script setup lang="ts">
// Accelerating/declining marker. Two modes:
//  - growth: a hashtag weekly_growth object (derived pct, or unavailable with reason)
//  - movement: an audio rank_movement metric (positive = climbed that many places)
import { computed } from 'vue';
import MetricBadge from '../MetricBadge.vue';
import type { MetricType } from '../../api/types';
import { fmtPct, growthAvailable, metricAvailable } from '../../api/instagram';
import type { IgGrowth, IgMetric } from '../../api/instagram';

const props = defineProps<{
  growth?: IgGrowth | null;
  movement?: IgMetric | null;
  suffix?: string;
  badge?: boolean;
}>();

const mode = computed(() => {
  if (props.movement !== undefined && props.movement !== null) return 'movement';
  return 'growth';
});

const gOk = computed(() => growthAvailable(props.growth));
const mOk = computed(() => metricAvailable(props.movement));

const dir = computed<'up' | 'down' | 'flat'>(() => {
  const v = mode.value === 'movement' ? (props.movement?.value ?? 0) : (props.growth?.pct ?? 0);
  if (v > 0.05) return 'up';
  if (v < -0.05) return 'down';
  return 'flat';
});

const text = computed(() => {
  if (mode.value === 'movement') {
    const v = Math.abs(Math.round(props.movement?.value ?? 0));
    return dir.value === 'flat' ? '0' : String(v);
  }
  return fmtPct(props.growth?.pct);
});

const unreliable = computed(() =>
  mode.value === 'growth' && gOk.value && props.growth?.reliable === false);

const hint = computed(() => {
  if (mode.value === 'movement') {
    if (!mOk.value) return props.movement?.reason ?? 'Not available';
    return `Rank movement ${dir.value === 'down' ? 'down' : 'up'} ${text.value} place(s) (${props.movement?.type}, ${props.movement?.source ?? 'unknown'})`;
  }
  if (!gOk.value) return props.growth?.reason ?? 'Not available';
  const g = props.growth!;
  const bits = [`weekly growth ${text.value} (${g.type}${g.source ? `, ${g.source}` : ''})`];
  if (g.weeks != null) bits.push(`${g.weeks} weeks of snapshots`);
  if (unreliable.value) bits.push(`rounding error ${g.rounding_error}: treat as approximate`);
  return bits.join(' · ');
});
</script>

<template>
  <span v-if="mode === 'movement' ? mOk : gOk" class="inline-flex items-center gap-1 font-black text-xs"
    :class="dir === 'up' ? 'text-emerald-400' : dir === 'down' ? 'text-red-400' : 'text-white/35'"
    :title="hint">
    <svg class="w-3.5 h-3.5" fill="none" stroke="currentColor" stroke-width="2.5" viewBox="0 0 24 24" aria-hidden="true">
      <path v-if="dir === 'up'" stroke-linecap="round" stroke-linejoin="round" d="M5 15l7-7 7 7" />
      <path v-else-if="dir === 'down'" stroke-linecap="round" stroke-linejoin="round" d="M19 9l-7 7-7-7" />
      <path v-else stroke-linecap="round" stroke-linejoin="round" d="M5 12h14" />
    </svg>
    {{ text }}{{ suffix ?? '' }}
    <MetricBadge v-if="badge" :type="(mode === 'movement' ? (movement?.type ?? 'derived') : (growth?.type ?? 'derived')) as MetricType" />
    <span v-if="unreliable" class="w-1.5 h-1.5 rounded-full bg-amber-400" title="Approximate: rounding error is large"></span>
  </span>
  <span v-else class="inline-flex items-center gap-1" :title="hint">
    <span class="text-white/25 font-bold">&mdash;</span>
  </span>
</template>
