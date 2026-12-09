<script setup lang="ts">
import { ref, watch, onMounted, computed } from 'vue';
import { useFiltersStore } from '../../stores/traffic-filters';
import { api, qs } from '../../api/client';
import KpiCard from '../../components/traffic/KpiCard.vue';
import Chart from '../../components/traffic/Chart.vue';
import FreshnessBadge from '../../components/traffic/FreshnessBadge.vue';
import DataTable from '../../components/traffic/DataTable.vue';

const filters = useFiltersStore();
const overview = ref<any>(null);
const series = ref<any>(null);
const sites = ref<any[]>([]);
const metric = ref('clicks');
const loading = ref(true);

const METRICS = [
  { id: 'clicks', label: 'Clicks' }, { id: 'impressions', label: 'Impressions' },
  { id: 'sessions', label: 'Sessions' }, { id: 'users', label: 'Active users' },
  { id: 'organic_sessions', label: 'Organic sessions' },
  { id: 'bing_clicks', label: 'Bing clicks' }, { id: 'bing_impressions', label: 'Bing impressions' },
  { id: 'yandex_clicks', label: 'Yandex clicks' }, { id: 'yandex_impressions', label: 'Yandex impressions' },
  { id: 'cloudflare_visits', label: 'CF edge visits' }, { id: 'cloudflare_requests', label: 'CF requests' },
  { id: 'cloudflare_page_views', label: 'CF page views' },
];

async function load() {
  loading.value = true;
  const q = filters.queryString;
  const [ov, ts, st] = await Promise.all([
    api.get<any>(`/api/v2/traffic/metrics/overview${q}`),
    api.get<any>(`/api/v2/traffic/metrics/timeseries${qs({ ...filters.params, metric: metric.value })}`),
    api.get<any>(`/api/v2/traffic/metrics/sites${q}`),
  ]);
  overview.value = ov;
  series.value = ts;
  sites.value = st.rows;
  loading.value = false;
}

onMounted(async () => { if (!filters.loaded) await filters.load(); await load(); });
watch(() => [filters.selected, filters.preset, filters.compare], load);
watch(metric, async () => {
  series.value = await api.get(`/api/v2/traffic/metrics/timeseries${qs({ ...filters.params, metric: metric.value })}`);
});

const chartOption = computed(() => {
  if (!series.value) return {};
  const cur = series.value.points;
  const prev = series.value.comparison.points;
  const label = METRICS.find((m) => m.id === metric.value)?.label ?? metric.value;
  return {
    grid: { left: 50, right: 20, top: 40, bottom: 30 },
    legend: { data: [label, 'Comparison'], textStyle: { color: 'rgba(255,255,255,0.6)' }, top: 0 },
    xAxis: { type: 'category', data: cur.map((p: any) => p.date), axisLine: { lineStyle: { color: 'rgba(255,255,255,0.2)' } } },
    yAxis: { type: 'value', splitLine: { lineStyle: { color: 'rgba(255,255,255,0.06)' } } },
    tooltip: { trigger: 'axis' },
    series: [
      { name: label, type: 'line', smooth: true, showSymbol: false, data: cur.map((p: any) => p.value),
        lineStyle: { width: 3, color: '#7c3aed' }, itemStyle: { color: '#7c3aed' },
        areaStyle: { color: { type: 'linear', x: 0, y: 0, x2: 0, y2: 1, colorStops: [
          { offset: 0, color: 'rgba(124,58,237,0.35)' }, { offset: 1, color: 'rgba(124,58,237,0)' }] } } },
      { name: 'Comparison', type: 'line', smooth: true, showSymbol: false,
        data: prev.map((p: any) => p.value), lineStyle: { width: 2, type: 'dashed', color: 'rgba(255,255,255,0.35)' }, itemStyle: { color: 'rgba(255,255,255,0.35)' } },
    ],
  } as any;
});

const k = computed(() => overview.value?.kpis ?? {});
</script>

<template>
  <div class="space-y-6">
    <div class="flex items-center justify-between flex-wrap gap-3">
      <h1 class="text-2xl font-black">Overview <span class="text-white/40 text-base font-semibold">· {{ filters.selectedLabel }}</span></h1>
      <FreshnessBadge v-if="overview" :freshness="overview.freshness" />
    </div>

    <div v-if="overview" class="grid grid-cols-2 md:grid-cols-3 xl:grid-cols-4 gap-4">
      <KpiCard label="GSC clicks" v-bind="k.gsc_clicks" />
      <KpiCard label="GSC impressions" v-bind="k.gsc_impressions" />
      <KpiCard label="Search CTR" format="percent" v-bind="k.search_ctr" />
      <KpiCard label="Avg. position" format="position" invert-trend v-bind="k.avg_position" />
      <KpiCard label="GA4 sessions" v-bind="k.ga4_sessions" />
      <KpiCard label="Active users" v-bind="k.active_users" />
      <KpiCard label="Organic sessions" v-bind="k.organic_sessions" />
      <KpiCard label="Engagement rate" format="percent" v-bind="k.engagement_rate" />
      <KpiCard label="Bing clicks" v-bind="k.bing_clicks" />
      <KpiCard label="Bing impressions" v-bind="k.bing_impressions" />
      <KpiCard label="Bing CTR" format="percent" v-bind="k.bing_ctr" />
      <KpiCard label="Bing avg. position" format="position" invert-trend v-bind="k.bing_position" />
      <KpiCard label="Yandex clicks" v-bind="k.yandex_clicks" />
      <KpiCard label="Yandex impressions" v-bind="k.yandex_impressions" />
      <KpiCard label="Yandex CTR" format="percent" v-bind="k.yandex_ctr" />
      <KpiCard label="Yandex avg. position" format="position" invert-trend v-bind="k.yandex_position" />
      <KpiCard label="Cloudflare edge visits" v-bind="k.cloudflare_visits" />
      <KpiCard label="Cloudflare requests" v-bind="k.cloudflare_requests" />
      <KpiCard label="Cloudflare page views" v-bind="k.cloudflare_page_views" />
    </div>
    <p class="text-xs text-white/40 -mt-2">Cloudflare metrics are counted at the CDN edge, include bots, and are not comparable to GA4 sessions.</p>

    <div class="glass-card">
      <div class="flex items-center justify-between flex-wrap gap-2 mb-4">
        <h2 class="font-bold text-lg">Trend</h2>
        <div class="flex gap-1 flex-wrap" role="group" aria-label="Metric">
          <button v-for="m in METRICS" :key="m.id" class="px-3 py-1.5 text-xs font-bold rounded-lg"
            :class="metric === m.id ? 'bg-payflo-purple text-white' : 'bg-white/5 text-white/50 hover:text-white'"
            @click="metric = m.id">{{ m.label }}</button>
        </div>
      </div>
      <Chart :option="chartOption" :loading="loading" height="320px" aria-label="Trend chart" />
    </div>

    <div>
      <h2 class="font-bold text-lg mb-3">Websites</h2>
      <DataTable :rows="sites" :loading="loading" empty-label="No websites discovered yet."
        :columns="[
          { key: 'display_name', label: 'Website' },
          { key: 'clicks', label: 'Clicks', align: 'right' },
          { key: 'impressions', label: 'Impressions', align: 'right' },
          { key: 'ctr', label: 'CTR', align: 'right' },
          { key: 'position', label: 'Avg. pos', align: 'right' },
          { key: 'sessions', label: 'Sessions', align: 'right' },
          { key: 'bingClicks', label: 'Bing clicks', align: 'right' },
          { key: 'bingImpressions', label: 'Bing impr.', align: 'right' },
          { key: 'yandexClicks', label: 'Yandex clicks', align: 'right' },
          { key: 'yandexImpressions', label: 'Yandex impr.', align: 'right' },
          { key: 'cloudflareVisits', label: 'CF visits', align: 'right' },
          { key: 'cloudflareRequests', label: 'CF req.', align: 'right' },
        ]">
        <template #display_name="{ row }">
          <div class="font-bold text-white">{{ row.display_name }}</div>
          <div class="text-xs text-white/40">{{ row.domain }}</div>
        </template>
        <template #ctr="{ row }">{{ row.ctr != null ? (row.ctr * 100).toFixed(2) + '%' : '—' }}</template>
        <template #position="{ row }">{{ row.position != null ? row.position.toFixed(1) : '—' }}</template>
      </DataTable>
    </div>
  </div>
</template>
