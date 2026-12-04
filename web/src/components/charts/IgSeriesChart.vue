<script setup lang="ts">
// Time-series chart for contract points [{t, value|null}]. Gaps stay gaps
// (connectNulls: false); nothing is interpolated.
import { computed } from 'vue';
import type { EChartsCoreOption } from 'echarts/core';
import type { IgPoint } from '../../api/instagram';
import Chart from '../Chart.vue';

const props = withDefaults(defineProps<{
  series: { name: string; points: IgPoint[] }[];
  loading?: boolean;
  height?: string;
  invertY?: boolean;
  yLabel?: string;
  ariaLabel?: string;
}>(), { height: '240px', invertY: false });

const PALETTE = ['#7c3aed', '#3b82f6', '#ec4899', '#10b981', '#f59e0b', '#06b6d4'];

const fmtAxis = (v: number) => {
  const abs = Math.abs(v);
  if (abs >= 1e9) return `${Math.round(v / 1e8) / 10}B`;
  if (abs >= 1e6) return `${Math.round(v / 1e5) / 10}M`;
  if (abs >= 1e4) return `${Math.round(v / 1e2) / 10}k`;
  if (abs >= 1000) return v.toLocaleString();
  return String(v);
};

const option = computed<EChartsCoreOption>(() => ({
  color: PALETTE,
  tooltip: { trigger: 'axis' },
  legend: props.series.length > 1 ? { textStyle: { color: 'rgba(255,255,255,0.6)' }, top: 0 } : undefined,
  grid: { left: 56, right: 16, top: props.series.length > 1 ? 32 : 16, bottom: 26 },
  xAxis: {
    type: 'time',
    axisLabel: { color: 'rgba(255,255,255,0.45)', hideOverlap: true },
    axisLine: { lineStyle: { color: 'rgba(255,255,255,0.15)' } },
  },
  yAxis: {
    type: 'value',
    name: props.yLabel ?? '',
    inverse: props.invertY,
    nameTextStyle: { color: 'rgba(255,255,255,0.4)' },
    axisLabel: { color: 'rgba(255,255,255,0.45)', formatter: fmtAxis },
    splitLine: { lineStyle: { color: 'rgba(255,255,255,0.06)' } },
  },
  series: props.series.map((s) => ({
    name: s.name,
    type: 'line',
    smooth: false,
    showSymbol: true,
    symbolSize: 4,
    connectNulls: false,
    lineStyle: { width: 2.5 },
    areaStyle: { opacity: 0.1 },
    data: s.points.map((p) => [p.t, p.value]),
  })),
}));

const empty = computed(() =>
  !props.series.length || props.series.every((s) => !s.points.some((p) => p.value !== null)));
</script>

<template>
  <Chart :option="option" :loading="loading" :empty="empty" :height="height"
    :aria-label="ariaLabel ?? 'time series'" />
</template>
