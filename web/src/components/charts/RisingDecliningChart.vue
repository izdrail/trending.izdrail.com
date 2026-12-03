<script setup lang="ts">
// Rising vs declining: diverging horizontal bars of growth_pct.
import { computed } from 'vue';
import type { EChartsCoreOption } from 'echarts/core';
import type { TrendingItem } from '../../api/types';
import Chart from '../Chart.vue';

const props = defineProps<{ rising: TrendingItem[]; declining: TrendingItem[]; loading?: boolean; height?: string }>();

const option = computed<EChartsCoreOption>(() => {
  const rows = [
    ...props.rising.slice(0, 5).map((t) => ({ topic: t.topic, v: Math.abs(t.growth_pct ?? 0), dir: 'up' as const })),
    ...props.declining.slice(0, 5).map((t) => ({ topic: t.topic, v: -Math.abs(t.growth_pct ?? 0), dir: 'down' as const })),
  ].sort((a, b) => b.v - a.v);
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

const empty = computed(() => !props.rising.length && !props.declining.length);
</script>

<template>
  <Chart :option="option" :loading="loading" :empty="empty" :height="height ?? '340px'" aria-label="Rising versus declining topics" />
</template>
