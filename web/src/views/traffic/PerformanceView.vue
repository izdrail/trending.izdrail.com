<script setup lang="ts">
import { ref, watch, onMounted, computed } from 'vue';
import { useFiltersStore } from '../../stores/traffic-filters';
import { api } from '../../api/client';
import Chart from '../../components/traffic/Chart.vue';
import DataTable from '../../components/traffic/DataTable.vue';

const filters = useFiltersStore();
const tab = ref<'queries' | 'pages' | 'country' | 'device' | 'channel' | 'cloudflare'>('queries');
const rows = ref<any[]>([]);
const total = ref(0);
const page = ref(1);
const search = ref('');
const sort = ref<string | null>(null);
const dir = ref<'asc' | 'desc'>('desc');
const loading = ref(true);
let debounce: ReturnType<typeof setTimeout> | null = null;

async function load() {
  loading.value = true;
  const base = filters.queryString;
  if (tab.value === 'cloudflare') {
    const data = await api.get<any>(`/api/v2/traffic/performance/cloudflare${base}`);
    rows.value = data.rows; total.value = data.rows.length;
  } else if (tab.value === 'queries' || tab.value === 'pages') {
    const data = await api.get<any>(`/api/v2/traffic/performance/${tab.value}${base}${base ? '&' : '?'}page=${page.value}&q=${encodeURIComponent(search.value)}${sort.value ? `&sort=${sort.value}&dir=${dir.value}` : ''}`);
    rows.value = data.rows; total.value = data.total;
  } else {
    const data = await api.get<any>(`/api/v2/traffic/performance/dimension/${tab.value}${base}`);
    rows.value = data.rows; total.value = data.rows.length;
  }
  loading.value = false;
}

onMounted(async () => { if (!filters.loaded) await filters.load(); await load(); });
watch(() => [filters.selected, filters.preset, tab.value], () => { page.value = 1; sort.value = null; load(); });
watch(() => [sort.value, dir.value], () => { page.value = 1; load(); });
function onSort(col: string, d: 'asc' | 'desc') { sort.value = col; dir.value = d; }
watch(search, () => { if (debounce) clearTimeout(debounce); debounce = setTimeout(() => { page.value = 1; load(); }, 350); });
watch(page, load);

const columns = computed(() => {
  if (tab.value === 'queries') return [
    { key: 'query', label: 'Query' }, { key: 'clicks', label: 'Clicks', align: 'right' as const },
    { key: 'impressions', label: 'Impressions', align: 'right' as const }, { key: 'ctr', label: 'CTR', align: 'right' as const },
    { key: 'position', label: 'Avg. position', align: 'right' as const }];
  if (tab.value === 'pages') return [
    { key: 'page', label: 'Page' }, { key: 'clicks', label: 'Clicks', align: 'right' as const },
    { key: 'impressions', label: 'Impressions', align: 'right' as const }, { key: 'ctr', label: 'CTR', align: 'right' as const },
    { key: 'position', label: 'Avg. position', align: 'right' as const }];
  if (tab.value === 'cloudflare') return [
    { key: 'date', label: 'Date' },
    { key: 'visits', label: 'Edge visits', align: 'right' as const },
    { key: 'requests', label: 'Requests', align: 'right' as const },
    { key: 'pageViews', label: 'Page views', align: 'right' as const },
    { key: 'threats', label: 'Threats', align: 'right' as const }];
  if (tab.value === 'channel') return [
    { key: 'dim', label: 'Channel' }, { key: 'sessions', label: 'Sessions', align: 'right' as const },
    { key: 'users', label: 'Users', align: 'right' as const }, { key: 'engaged_sessions', label: 'Engaged', align: 'right' as const }];
  return [
    { key: 'dim', label: tab.value === 'country' ? 'Country' : 'Device' },
    { key: 'clicks', label: 'Clicks', align: 'right' as const }, { key: 'impressions', label: 'Impressions', align: 'right' as const }];
});

const cfOption = computed(() => ({
  grid: { left: 60, right: 20, top: 40, bottom: 30 },
  legend: { data: ['Edge visits', 'Requests', 'Page views'], textStyle: { color: 'rgba(255,255,255,0.6)' }, top: 0 },
  xAxis: { type: 'category', data: rows.value.map((r) => r.date), axisLine: { lineStyle: { color: 'rgba(255,255,255,0.2)' } } },
  yAxis: { type: 'value', splitLine: { lineStyle: { color: 'rgba(255,255,255,0.06)' } } },
  tooltip: { trigger: 'axis' },
  series: [
    { name: 'Edge visits', type: 'line', smooth: true, showSymbol: false, data: rows.value.map((r) => r.visits),
      lineStyle: { width: 3, color: '#f97316' }, itemStyle: { color: '#f97316' } },
    { name: 'Requests', type: 'line', smooth: true, showSymbol: false, data: rows.value.map((r) => r.requests),
      lineStyle: { width: 2, color: 'rgba(255,255,255,0.4)' }, itemStyle: { color: 'rgba(255,255,255,0.4)' } },
    { name: 'Page views', type: 'line', smooth: true, showSymbol: false, data: rows.value.map((r) => r.pageViews),
      lineStyle: { width: 2, color: '#38bdf8' }, itemStyle: { color: '#38bdf8' } },
  ],
} as any));

const pieOption = computed(() => {
  const items = tab.value === 'channel'
    ? rows.value.map((r) => ({ name: r.dim, value: r.sessions }))
    : rows.value.map((r) => ({ name: r.dim, value: r.clicks }));
  return {
    tooltip: { trigger: 'item' },
    legend: { bottom: 0, textStyle: { color: 'rgba(255,255,255,0.6)' } },
    series: [{ type: 'pie', radius: ['45%', '70%'], center: ['50%', '45%'],
      data: items.slice(0, 8), label: { color: 'rgba(255,255,255,0.7)' } }],
  } as any;
});

const TABS = [
  { id: 'queries', label: 'Queries' }, { id: 'pages', label: 'Pages' },
  { id: 'country', label: 'Countries' }, { id: 'device', label: 'Devices' }, { id: 'channel', label: 'Channels (GA4)' },
  { id: 'cloudflare', label: 'Edge (Cloudflare)' },
] as const;
</script>

<template>
  <div class="space-y-6">
    <h1 class="text-2xl font-black">Search Performance</h1>
    <div class="flex flex-wrap items-center gap-2">
      <div class="flex gap-1 bg-white/5 rounded-xl p-1" role="tablist">
        <button v-for="t in TABS" :key="t.id" role="tab" :aria-selected="tab === t.id"
          class="px-4 py-2 text-sm font-bold rounded-lg"
          :class="tab === t.id ? 'bg-payflo-purple text-white' : 'text-white/50 hover:text-white'"
          @click="tab = t.id">{{ t.label }}</button>
      </div>
      <input v-if="tab === 'queries'" v-model="search" class="input !w-64" placeholder="Filter queries…" aria-label="Filter queries" />
    </div>

    <div class="grid xl:grid-cols-3 gap-6">
      <div class="xl:col-span-2">
        <DataTable :rows="rows" :loading="loading" :columns="columns" :total="total" :page="page" :page-size="50"
          empty-label="No data for this selection yet — sync may still be running."
          :server-sort="tab === 'queries' || tab === 'pages'" :sort-by="sort" :sort-dir="dir" @sort="onSort"
          @page="page = $event">
          <template #ctr="{ row }">{{ row.ctr != null ? (row.ctr * 100).toFixed(2) + '%' : '—' }}</template>
          <template #position="{ row }">{{ row.position != null ? row.position.toFixed(1) : '—' }}</template>
        </DataTable>
      </div>
      <div v-if="tab !== 'cloudflare'" class="glass-card">
        <h2 class="font-bold mb-2">Distribution</h2>
        <Chart :option="pieOption" :loading="loading" :empty="!rows.length" aria-label="Distribution chart" />
      </div>
      <div v-else class="glass-card">
        <h2 class="font-bold mb-2">Edge traffic trend</h2>
        <Chart :option="cfOption" :loading="loading" :empty="!rows.length" aria-label="Cloudflare edge traffic chart" />
        <p class="text-xs text-white/40 mt-2">Cloudflare counts traffic at the CDN edge and includes bots. Edge visits are not GA4 sessions.</p>
      </div>
    </div>
  </div>
</template>

