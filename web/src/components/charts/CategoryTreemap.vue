<script setup lang="ts">
// Category treemap: total score per category from the current trending list.
import { computed } from 'vue';
import type { EChartsCoreOption } from 'echarts/core';
import type { TrendingItem } from '../../api/types';
import Chart from '../Chart.vue';

const props = defineProps<{ items: TrendingItem[]; loading?: boolean; height?: string }>();

const option = computed<EChartsCoreOption>(() => {
  const byCat = new Map<string, { score: number; topics: TrendingItem[] }>();
  for (const t of props.items) {
    const c = t.category ?? 'other';
    const e = byCat.get(c) ?? { score: 0, topics: [] };
    e.score += t.score;
    e.topics.push(t);
    byCat.set(c, e);
  }
  return {
    tooltip: {
      formatter: (info) => {
        const d = info.data as { name: string; value: number; topics?: string[] };
        const tops = (d.topics ?? []).slice(0, 5).join('<br>');
        return `<b>${d.name}</b> · score ${Math.round(d.value)}<br>${tops}`;
      },
    },
    series: [{
      type: 'treemap',
      roam: false,
      nodeClick: false,
      breadcrumb: { show: false },
      width: '100%', height: '100%', top: 0, left: 0, right: 0, bottom: 0,
      label: { color: '#fff', fontWeight: 800, formatter: '{b}' },
      itemStyle: { borderColor: '#0f172a', borderWidth: 2, gapWidth: 2 },
      data: [...byCat.entries()].map(([name, e], i) => ({
        name, value: Math.round(e.score), topics: e.topics.map((t) => t.topic),
        itemStyle: { color: ['#7c3aed', '#3b82f6', '#ec4899', '#10b981', '#f59e0b', '#06b6d4', '#8b5cf6', '#f97316'][i % 8] },
      })),
    }],
  };
});

const empty = computed(() => !props.items.length);
</script>

<template>
  <Chart :option="option" :loading="loading" :empty="empty" :height="height ?? '300px'" aria-label="Category breakdown" />
</template>
