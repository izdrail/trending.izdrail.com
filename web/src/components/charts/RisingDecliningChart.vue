<script setup lang="ts">
// Rising vs declining: diverging horizontal bars of growth_pct.
import { computed, ref } from 'vue';
import type { EChartsCoreOption } from 'echarts/core';
import type { TrendingItem } from '../../api/types';
import Chart from '../Chart.vue';

const props = defineProps<{ rising: TrendingItem[]; declining: TrendingItem[]; loading?: boolean; height?: string }>();

const rows = computed(() => [
  ...(props.rising ?? []).slice(0, 5).map((t) => ({ topic: t.topic, v: Math.abs(t.growth_pct ?? 0), dir: 'up' as const })),
  ...(props.declining ?? []).slice(0, 5).map((t) => ({ topic: t.topic, v: -Math.abs(t.growth_pct ?? 0), dir: 'down' as const })),
].sort((a, b) => b.v - a.v));

const fmt = (v: number) => `${v > 0 ? '+' : ''}${(Math.round(v * 10) / 10).toString()}%`;

const copied = ref(false);
async function copyTable() {
  const text = ['Rank\tTopic\tChange %', ...rows.value.map((r, i) => `${i + 1}\t${r.topic}\t${fmt(r.v)}`)].join('\n');
  try {
    await navigator.clipboard.writeText(text);
    copied.value = true;
    setTimeout(() => (copied.value = false), 1500);
  } catch {
    /* clipboard blocked: the table text is still selectable */
  }
}

const option = computed<EChartsCoreOption>(() => {
  const rows = rowsList.value;
  return {
    tooltip: { trigger: 'axis', axisPointer: { type: 'shadow' }, valueFormatter: (v) => `${Number(v) > 0 ? '+' : ''}${v}%` },
    grid: { left: 8, right: 40, top: 8, bottom: 8, containLabel: true },
    xAxis: {
      type: 'value', splitNumber: 4,
      axisLabel: {
        color: 'rgba(255,255,255,0.45)', formatter: '{value}',
        hideOverlap: true, fontSize: 10,
      },
      splitLine: { lineStyle: { color: 'rgba(255,255,255,0.06)' } },
    },
    yAxis: {
      type: 'category',
      data: rows.map((r) => r.topic),
      axisLabel: { color: 'rgba(255,255,255,0.7)', width: 110, overflow: 'truncate' },
      axisLine: { show: false }, axisTick: { show: false },
    },
    series: [{
      type: 'bar',
      data: rows.map((r) => ({
        value: Math.round(r.v),
        itemStyle: { color: r.dir === 'up' ? '#10b981' : '#ef4444', borderRadius: r.dir === 'up' ? [0, 6, 6, 0] : [6, 0, 0, 6] },
      })),
      label: { show: true, position: 'right', color: 'rgba(255,255,255,0.6)', formatter: ({ value }) => `${Number(value) > 0 ? '+' : ''}${value}%` },
    }],
  };
});

const rowsList = rows;
const empty = computed(() => !props.rising?.length && !props.declining?.length);
</script>

<template>
  <div>
    <Chart :option="option" :loading="loading" :empty="empty" :height="height ?? '340px'" aria-label="Rising versus declining topics" />
    <div v-if="!empty && !loading" class="mt-3">
      <div class="flex items-center justify-between mb-1">
        <span class="text-xs text-white/50">Change vs the previous period (derived)</span>
        <button type="button" class="text-xs font-bold text-white/70 hover:text-white px-2 py-1 rounded-lg bg-white/5" @click="copyTable">
          {{ copied ? 'Copied' : 'Copy table' }}
        </button>
      </div>
      <table class="w-full text-sm select-text" data-testid="rising-declining-table">
        <thead>
          <tr class="text-left text-xs text-white/40">
            <th class="py-1 pr-2 w-10 font-medium">#</th>
            <th class="py-1 pr-2 font-medium">Topic</th>
            <th class="py-1 text-right font-medium">Change</th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="(r, i) in rows" :key="r.topic" class="border-t border-white/5">
            <td class="py-1 pr-2 text-white/40">{{ i + 1 }}</td>
            <td class="py-1 pr-2 text-white/90 select-text">{{ r.topic }}</td>
            <td class="py-1 text-right font-semibold tabular-nums" :class="r.dir === 'up' ? 'text-emerald-400' : 'text-red-400'">{{ fmt(r.v) }}</td>
          </tr>
        </tbody>
      </table>
    </div>
  </div>
</template>
