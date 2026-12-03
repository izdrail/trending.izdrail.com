<script setup lang="ts">
import { onMounted, onBeforeUnmount, ref, watch } from 'vue';
import echarts from '../echarts';
import type { EChartsCoreOption } from 'echarts/core';

const props = defineProps<{
  option: EChartsCoreOption;
  height?: string;
  loading?: boolean;
  empty?: boolean;
  ariaLabel?: string;
}>();

const el = ref<HTMLElement>();
let chart: echarts.ECharts | null = null;
let resizeObserver: ResizeObserver | null = null;

const BASE = {
  backgroundColor: 'transparent',
  textStyle: { color: 'rgba(255,255,255,0.75)', fontFamily: 'Nunito, sans-serif' },
  tooltip: {
    backgroundColor: '#1e293b', borderColor: 'rgba(255,255,255,0.15)',
    textStyle: { color: '#fff' },
  },
};

function render() {
  if (!el.value || props.empty) return;
  if (!chart) chart = echarts.init(el.value);
  chart.setOption({ ...BASE, ...props.option }, true);
}

onMounted(() => {
  render();
  resizeObserver = new ResizeObserver(() => chart?.resize());
  if (el.value) resizeObserver.observe(el.value);
});
onBeforeUnmount(() => { resizeObserver?.disconnect(); chart?.dispose(); chart = null; });
watch(() => props.option, render, { deep: true });
</script>

<template>
  <div class="relative" :style="{ height: empty ? '110px' : (height ?? '300px') }">
    <div v-if="loading" class="absolute inset-0 flex items-center justify-center text-white/40 text-sm">Loading chart…</div>
    <div v-else-if="empty" class="absolute inset-0 flex items-center justify-center text-white/40 text-sm" role="status">No data for this selection.</div>
    <div ref="el" class="w-full h-full" role="img" :aria-label="ariaLabel ?? 'chart'" />
  </div>
</template>
