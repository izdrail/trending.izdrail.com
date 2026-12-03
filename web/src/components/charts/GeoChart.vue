<script setup lang="ts">
// Geo breakdown choropleth (world map, ISO alpha-2 values -> alpha-3 map ids).
import { computed, ref, onMounted } from 'vue';
import echarts from '../../echarts';
import type { EChartsCoreOption } from 'echarts/core';
import Chart from '../Chart.vue';
import { A2_TO_A3 } from '../../assets/iso';

// World GeoJSON (257KB) is served as a static asset and fetched lazily,
// so it only loads when a geo chart is actually rendered.
let registered = false;
async function ensureMap() {
  if (registered) return;
  const geo = await (await fetch('/geo/world.geo.json')).json();
  // ECharts matches data by feature properties.name; the source file carries
  // the ISO alpha-3 code as the top-level feature id, so copy it across.
  for (const f of geo.features) f.properties.name = f.id;
  echarts.registerMap('world', geo as never);
  registered = true;
}

const props = defineProps<{ breakdown: { geo: string; value: number }[]; loading?: boolean; height?: string }>();

const mapReady = ref(false);
onMounted(async () => { await ensureMap(); mapReady.value = true; });

const option = computed<EChartsCoreOption>(() => {
  if (!mapReady.value) return {};
  const data = props.breakdown
    .filter((g) => A2_TO_A3[g.geo])
    .map((g) => ({ name: A2_TO_A3[g.geo], value: g.value }));
  const max = Math.max(1, ...data.map((d) => d.value));
  return {
    tooltip: { formatter: (p) => `${p.name}: ${p.value ?? 'no data'}` },
    visualMap: {
      min: 0, max,
      left: 0, bottom: 0,
      text: ['high', 'low'],
      textStyle: { color: 'rgba(255,255,255,0.5)' },
      inRange: { color: ['#1e293b', '#7c3aed', '#ec4899'] },
    },
    series: [{
      type: 'map', map: 'world',
      emphasis: { label: { show: false }, itemStyle: { areaColor: '#a855f7' } },
      itemStyle: { areaColor: '#1e293b', borderColor: 'rgba(255,255,255,0.15)', borderWidth: 0.5 },
      data,
    }],
  };
});

const empty = computed(() => !props.breakdown.length);
</script>

<template>
  <Chart :option="option" :loading="loading" :empty="empty" :height="height ?? '340px'" aria-label="Geographic breakdown" />
</template>
