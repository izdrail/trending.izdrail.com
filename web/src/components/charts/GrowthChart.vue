<script setup lang="ts">
// Search interest / growth history: line+area per provider series, anomaly markers.
import { computed } from 'vue';
import type { EChartsCoreOption } from 'echarts/core';
import type { Series } from '../../api/types';
import Chart from '../Chart.vue';
import MetricBadge from '../MetricBadge.vue';

const props = defineProps<{
  series: Series[];
  loading?: boolean;
  anomalies?: { ts: string; label?: string }[];
  height?: string;
}>();

const PALETTE = ['#7c3aed', '#3b82f6', '#ec4899', '#10b981', '#f59e0b', '#06b6d4'];

const fmtAxis = (v: number) => (Math.abs(v) >= 1000 ? `${Math.round(v / 100) / 10}k` : String(v));
const AXIS_STYLE = {
  nameTextStyle: { color: 'rgba(255,255,255,0.4)' },
  axisLabel: { color: 'rgba(255,255,255,0.45)', formatter: fmtAxis },
  splitLine: { lineStyle: { color: 'rgba(255,255,255,0.06)' } },
};

// When series live on very different scales (e.g. a 0-100 index next to raw
// pageviews), give the second scale its own right-hand axis so both are visible.
const needsDualAxis = computed(() => {
  if (props.series.length < 2) return false;
  const maxes = props.series.map((s) => Math.max(1, ...s.points.map((p) => Math.abs(p[1]))));
  const ratio = Math.max(...maxes) / Math.min(...maxes);
  return ratio > 20;
});

const option = computed<EChartsCoreOption>(() => ({
  color: PALETTE,
  tooltip: { trigger: 'axis' },
  legend: { textStyle: { color: 'rgba(255,255,255,0.6)' }, top: 0 },
  grid: { left: 48, right: needsDualAxis.value ? 64 : 16, top: 36, bottom: 28 },
  xAxis: {
    type: 'time',
    axisLabel: { color: 'rgba(255,255,255,0.45)', hideOverlap: true },
    axisLine: { lineStyle: { color: 'rgba(255,255,255,0.15)' } },
  },
  yAxis: needsDualAxis.value
    ? [
        { type: 'value', name: props.series[0].provider, ...AXIS_STYLE },
        { type: 'value', name: props.series[1].provider, ...AXIS_STYLE, splitLine: { show: false } },
      ]
    : { type: 'value', name: 'value', ...AXIS_STYLE },
  series: props.series.map((s, i) => ({
    name: `${s.provider} · ${s.metric_name}`,
    type: 'line',
    smooth: true,
    showSymbol: false,
    lineStyle: { width: 2.5 },
    areaStyle: { opacity: 0.12 },
    emphasis: { focus: 'series' },
    yAxisIndex: needsDualAxis.value ? Math.min(i, 1) : 0,
    data: s.points,
    markPoint: props.anomalies?.length
      ? {
          symbol: 'pin', symbolSize: 42,
          itemStyle: { color: '#ec4899' },
          label: { color: '#fff', fontWeight: 900, formatter: '!' },
          data: props.anomalies.map((a) => ({ coord: [a.ts, valueAt(s, a.ts)], name: a.label ?? 'anomaly' })),
        }
      : undefined,
  })),
}));

function valueAt(s: Series, ts: string): number {
  const t = new Date(ts).getTime();
  let best = s.points[0]?.[1] ?? 0;
  let bestD = Infinity;
  for (const [pts, v] of s.points) {
    const d = Math.abs(new Date(pts).getTime() - t);
    if (d < bestD) { bestD = d; best = v; }
  }
  return best;
}

const empty = computed(() => !props.series.length || props.series.every((s) => !s.points.length));
const metricTypes = computed(() => [...new Set(props.series.map((s) => s.metric_type))]);
</script>

<template>
  <div>
    <div v-if="metricTypes.length" class="flex gap-1.5 mb-2 justify-end">
      <MetricBadge v-for="t in metricTypes" :key="t" :type="t" />
    </div>
    <Chart :option="option" :loading="loading" :empty="empty" :height="height ?? '320px'" aria-label="Interest over time" />
  </div>
</template>
