<script setup lang="ts">
// Cross-keyword comparison, normalised 0-100 per the /api/v2/compare contract.
import { computed } from 'vue';
import type { EChartsCoreOption } from 'echarts/core';
import type { CompareSeries } from '../../api/types';
import Chart from '../Chart.vue';

const props = defineProps<{ series: CompareSeries[]; loading?: boolean; height?: string }>();

const PALETTE = ['#7c3aed', '#3b82f6', '#ec4899', '#10b981', '#f59e0b', '#06b6d4'];

const option = computed<EChartsCoreOption>(() => ({
  color: PALETTE,
  tooltip: { trigger: 'axis' },
  legend: { textStyle: { color: 'rgba(255,255,255,0.6)' }, top: 0 },
  grid: { left: 40, right: 16, top: 36, bottom: 28 },
  xAxis: {
    type: 'time',
    axisLabel: { color: 'rgba(255,255,255,0.45)', hideOverlap: true },
    axisLine: { lineStyle: { color: 'rgba(255,255,255,0.15)' } },
  },
  yAxis: {
    type: 'value', min: 0, max: 100, name: 'index (0-100)',
    nameTextStyle: { color: 'rgba(255,255,255,0.4)' },
    axisLabel: { color: 'rgba(255,255,255,0.45)' },
    splitLine: { lineStyle: { color: 'rgba(255,255,255,0.06)' } },
  },
  series: props.series.map((s) => ({
    name: s.keyword, type: 'line', smooth: true, showSymbol: false,
    lineStyle: { width: 2.5 }, emphasis: { focus: 'series' }, data: s.points,
  })),
}));

const empty = computed(() => !props.series.length || props.series.every((s) => !s.points.length));
</script>

<template>
  <Chart :option="option" :loading="loading" :empty="empty" :height="height ?? '320px'" aria-label="Keyword comparison" />
</template>
