<script setup lang="ts">
import { ref, watch, onMounted, computed } from 'vue';
import { useFiltersStore } from '../../stores/traffic-filters';
import { api, qs } from '../../api/client';
import Chart from '../../components/traffic/Chart.vue';
import DataTable from '../../components/traffic/DataTable.vue';

const filters = useFiltersStore();
const tab = ref<'table' | 'movements' | 'opportunities'>('table');
const rows = ref<any[]>([]);
const total = ref(0);
const page = ref(1);
const search = ref('');
const sort = ref('traffic');
const dir = ref<'asc' | 'desc'>('desc');
const movements = ref<any[]>([]);
const opportunities = ref<any[]>([]);
const weights = ref<Record<string, number>>({});
const loading = ref(true);
let debounce: ReturnType<typeof setTimeout> | null = null;

async function load() {
  loading.value = true;
  if (tab.value === 'table') {
    const data = await api.get<any>(`/api/v2/traffic/keywords${qs({ ...filters.params, q: search.value, sort: sort.value, dir: dir.value, page: page.value, pageSize: 50 })}`);
    rows.value = data.rows; total.value = data.total;
  } else if (tab.value === 'movements') {
    const data = await api.get<any>(`/api/v2/traffic/keywords/movements${filters.queryString}`);
    movements.value = data.rows;
  } else {
    const data = await api.get<any>(`/api/v2/traffic/keywords/opportunities${filters.queryString}`);
    opportunities.value = data.rows; weights.value = data.weights;
  }
  loading.value = false;
}

onMounted(async () => { if (!filters.loaded) await filters.load(); await load(); });
watch(() => [filters.selected, filters.preset, tab.value, sort.value, dir.value], () => { if (tab.value === 'table') page.value = 1; load(); });
watch(search, () => { if (debounce) clearTimeout(debounce); debounce = setTimeout(() => { page.value = 1; load(); }, 350); });
watch(page, load);

function onSort(col: string, d: 'asc' | 'desc') { sort.value = col; dir.value = d; }

const scatterOption = computed(() => ({
  grid: { left: 60, right: 20, top: 30, bottom: 45 },
  xAxis: { name: 'Position', type: 'value', inverse: true, splitLine: { lineStyle: { color: 'rgba(255,255,255,0.06)' } } },
  yAxis: { name: 'Impressions (28d)', type: 'value', splitLine: { lineStyle: { color: 'rgba(255,255,255,0.06)' } } },
  tooltip: { trigger: 'item', formatter: (p: any) => `${p.data[2]}<br/>position ${p.data[0]} · ${p.data[1]} impressions` },
  series: [{ type: 'scatter', symbolSize: 9,
    data: opportunities.value.map((o) => [o.gscPosition ?? o.bingPosition ?? o.yandexPosition ?? 0, o.gscImpressions + o.bingImpressions + o.yandexImpressions, o.keyword]),
    itemStyle: { color: '#ec4899', opacity: 0.75 } }],
} as any));

const MOVE_BADGE: Record<string, string> = {
  gainer: 'bg-emerald-500/15 text-emerald-300', loser: 'bg-rose-500/15 text-rose-300',
  new: 'bg-payflo-blue/15 text-sky-300', entered_top3: 'bg-emerald-500/15 text-emerald-300',
  entered_top10: 'bg-emerald-500/15 text-emerald-300', entered_top20: 'bg-emerald-500/15 text-emerald-300',
  left_top10: 'bg-rose-500/15 text-rose-300', low_ctr: 'bg-amber-500/15 text-amber-300',
  declining_impressions: 'bg-amber-500/15 text-amber-300', lost: 'bg-rose-500/15 text-rose-300',
};
</script>

<template>
  <div class="space-y-6">
    <h1 class="text-2xl font-black">Keywords</h1>
    <div class="flex flex-wrap items-center gap-2">
      <div class="flex gap-1 bg-white/5 rounded-xl p-1" role="tablist">
        <button v-for="t in [{id:'table',label:'All keywords'},{id:'movements',label:'Movements'},{id:'opportunities',label:'Opportunities'}]" :key="t.id"
          role="tab" :aria-selected="tab === t.id" class="px-4 py-2 text-sm font-bold rounded-lg"
          :class="tab === t.id ? 'bg-payflo-purple text-white' : 'text-white/50 hover:text-white'"
          @click="tab = (t.id as any)">{{ t.label }}</button>
      </div>
      <input v-if="tab === 'table'" v-model="search" class="input !w-64" placeholder="Search keywords…" aria-label="Search keywords" />
    </div>

    <DataTable v-if="tab === 'table'" :rows="rows" :loading="loading" :total="total" :page="page" :page-size="50"
      empty-label="No keyword data yet." @page="page = $event"
      server-sort :sort-by="sort" :sort-dir="dir" @sort="onSort"
      :columns="[
        { key: 'keyword', label: 'Keyword' }, { key: 'website', label: 'Website' },
        { key: 'position', label: 'Position', align: 'right' }, { key: 'change', label: 'Change', align: 'right' },
        { key: 'clicks', label: 'Clicks (28d)', align: 'right' }, { key: 'impressions', label: 'Impr. (28d)', align: 'right' },
        { key: 'bing', label: 'Bing pos.', align: 'right' },
        { key: 'yandex', label: 'Yandex pos.', align: 'right' },
        { key: 'source', label: 'Source' },
      ]">
      <template #keyword="{ row }">
        <button class="font-semibold text-left hover:text-payflo-pink" @click="search = row.keyword; tab = 'table'">{{ row.keyword }}</button>
      </template>
      <template #position="{ row }">{{ row.gscPosition != null ? row.gscPosition.toFixed(1) : '—' }}</template>
      <template #clicks="{ row }">{{ row.gscClicks + row.bingClicks + row.yandexClicks }}</template>
      <template #impressions="{ row }">{{ row.gscImpressions + row.bingImpressions + row.yandexImpressions }}</template>
      <template #bing="{ row }">{{ row.bingPosition != null ? row.bingPosition.toFixed(1) : '—' }}</template>
      <template #yandex="{ row }">{{ row.yandexPosition != null ? row.yandexPosition.toFixed(1) : '—' }}</template>
      <template #change="{ row }">
        <span v-if="row.positionChange != null" class="font-bold" :class="row.positionChange > 0 ? 'text-emerald-400' : row.positionChange < 0 ? 'text-rose-400' : 'text-white/50'">
          {{ row.positionChange > 0 ? '+' : '' }}{{ row.positionChange.toFixed(1) }}
        </span><span v-else class="text-white/30">—</span>
      </template>
    </DataTable>

    <div v-else-if="tab === 'movements'" class="glass-card !p-0 divide-y divide-white/5">
      <div v-if="loading" class="p-6 text-white/40 text-sm">Loading…</div>
      <div v-else-if="!movements.length" class="p-6 text-white/40 text-sm" role="status">No movements detected in the current period.</div>
      <div v-for="(m, i) in movements" :key="i" class="flex items-center gap-3 px-5 py-3">
        <span class="badge" :class="MOVE_BADGE[m.type] ?? 'bg-white/10 text-white/50'">{{ m.type.replace(/_/g, ' ') }}</span>
        <span class="font-semibold">{{ m.keyword }}</span>
        <span class="text-white/40 text-sm">{{ m.website }}</span>
        <span class="ml-auto text-sm text-white/60">{{ m.detail }}</span>
      </div>
    </div>

    <template v-else>
      <div class="glass-card">
        <h2 class="font-bold mb-1">Opportunity scoring (transparent heuristic, not an objective SEO measurement)</h2>
        <p class="text-xs text-white/50 mb-3">
          Score = position proximity ×{{ weights.position }} + traction ×{{ weights.traction }}
          + CTR gap ×{{ weights.ctrGap }} + cross-engine demand ×{{ weights.crossEngine }}. Measured GSC, Bing and Yandex data only; each row explains its factors.
        </p>
        <Chart :option="scatterOption" :loading="loading" :empty="!opportunities.length" height="260px" aria-label="Keyword position vs impressions scatter" />
      </div>
      <div class="space-y-3">
        <div v-for="o in opportunities" :key="o.website + o.keyword" class="glass-card !p-4 flex flex-wrap items-center gap-4">
          <div class="text-2xl font-black text-payflo-purple w-14 text-center">{{ o.score }}</div>
          <div class="flex-1 min-w-48">
            <div class="font-bold">{{ o.keyword }} <span class="text-white/40 text-sm font-semibold">· {{ o.website }}</span></div>
            <div class="text-sm text-white/60">{{ o.explanation }}</div>
          </div>
          <div class="text-sm text-white/60 text-right">
            <div>pos {{ (o.gscPosition ?? o.bingPosition ?? o.yandexPosition)?.toFixed(0) ?? '—' }} · {{ o.gscImpressions + o.bingImpressions + o.yandexImpressions }} impr. (28d)</div>
            <div class="text-xs text-white/40">source: {{ o.source }}</div>
          </div>
        </div>
      </div>
    </template>
  </div>
</template>

