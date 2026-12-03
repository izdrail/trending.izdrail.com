<script setup lang="ts">
// News volume timeline: article counts per time bucket.
import { computed } from 'vue';
import type { EChartsCoreOption } from 'echarts/core';
import Chart from '../Chart.vue';

const props = defineProps<{ points: [string, number][]; loading?: boolean; height?: string }>();

const option = computed<EChartsCoreOption>(() => ({
  tooltip: { trigger: 'axis' },
  grid: { left: 40, right: 16, top: 16, bottom: 28 },
  xAxis: {
    type: 'time',
    axisLabel: { color: 'rgba(255,255,255,0.45)' },
    axisLine: { lineStyle: { color: 'rgba(255,255,255,0.15)' } },
  },
  yAxis: {
    type: 'value', name: 'articles', minInterval: 1,
    nameTextStyle: { color: 'rgba(255,255,255,0.4)' },
    axisLabel: { color: 'rgba(255,255,255,0.45)' },
    splitLine: { lineStyle: { color: 'rgba(255,255,255,0.06)' } },
  },
  series: [{
    type: 'bar',
    data: props.points,
    itemStyle: { color: '#3b82f6', borderRadius: [4, 4, 0, 0], opacity: 0.85 },
    barMaxWidth: 26,
  }],
}));

const empty = computed(() => !props.points.length);
</script>

<template>
  <Chart :option="option" :loading="loading" :empty="empty" :height="height ?? '260px'" aria-label="News volume over time" />
</template>
