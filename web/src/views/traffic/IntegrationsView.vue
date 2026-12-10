<script setup lang="ts">
import { ref, onMounted } from 'vue';
import { api } from '../../api/client';
import DataTable from '../../components/traffic/DataTable.vue';

const data = ref<any>(null);
const loading = ref(true);
const checking = ref('');
const checkResult = ref<any>(null);

async function load() {
  loading.value = true;
  data.value = await api.get<any>('/api/v2/traffic/integrations/status');
  loading.value = false;
}

onMounted(load);

async function check(provider: string) {
  checking.value = provider;
  checkResult.value = await api.post(`/api/v2/traffic/integrations/${provider}/check`);
  checking.value = '';
  await load();
}

async function discover() {
  await api.post('/api/v2/traffic/discover');
  await load();
}

const STATUS: Record<string, string> = {
  ok: 'bg-emerald-500/15 text-emerald-300', error: 'bg-rose-500/15 text-rose-300',
  unavailable: 'bg-amber-500/15 text-amber-300', unconfigured: 'bg-white/10 text-white/50', unknown: 'bg-white/10 text-white/50',
};
</script>

<template>
  <div class="space-y-6">
    <div class="flex items-center justify-between flex-wrap gap-3">
      <h1 class="text-2xl font-black">Integrations</h1>
      <button class="btn-secondary" @click="discover">Re-run discovery</button>
    </div>

    <div class="grid md:grid-cols-2 xl:grid-cols-4 gap-4">
      <div v-for="p in ['gsc', 'ga4', 'bing', 'yandex', 'cloudflare']" :key="p" class="glass-card">
        <div class="flex items-center justify-between">
          <h2 class="font-bold uppercase text-sm tracking-wider">{{ p === 'gsc' ? 'Search Console' : p === 'ga4' ? 'Google Analytics 4' : p === 'bing' ? 'Bing Webmaster' : p === 'yandex' ? 'Yandex Webmaster' : 'Cloudflare' }}</h2>
          <span class="badge" :class="STATUS[(data?.connections ?? []).find((c: any) => c.provider === p)?.status ?? (data?.config?.[p === 'gsc' || p === 'ga4' ? 'google' : p] === 'demo' ? 'ok' : 'unconfigured')]">
            {{ (data?.connections ?? []).find((c: any) => c.provider === p)?.status ?? data?.config?.[p === 'gsc' || p === 'ga4' ? 'google' : p] ?? 'unknown' }}
          </span>
        </div>
        <p class="text-xs text-white/50 mt-2">
          {{ (data?.connections ?? []).find((c: any) => c.provider === p)?.detail ?? 'No connection recorded yet.' }}
        </p>
        <p v-if="(data?.connections ?? []).find((c: any) => c.provider === p)?.last_error" class="text-xs text-rose-300 mt-1">
          {{ (data?.connections ?? []).find((c: any) => c.provider === p)?.last_error }}
        </p>
        <p v-if="p === 'yandex' && (data?.mappedCounts?.yandex ?? 0) > 0 && !data?.yandexRows"
           class="text-xs text-amber-300/80 mt-1" role="status">
          {{ data.mappedCounts.yandex }} hosts mapped, no data loaded yet by Yandex
        </p>
        <button class="btn-secondary !text-xs mt-3" :disabled="checking === p" @click="check(p)">
          {{ checking === p ? 'Checking…' : 'Check connection' }}
        </button>
      </div>
    </div>

    <div v-if="checkResult" class="glass-card text-sm" role="status">
      Health check: <span class="font-bold">{{ checkResult.status }}</span> — {{ checkResult.detail ?? 'no detail' }}
    </div>

    <div class="glass-card">
      <h2 class="font-bold mb-3">Discovered provider properties</h2>
      <div class="space-y-1 text-sm max-h-64 overflow-y-auto">
        <div v-for="p in data?.properties ?? []" :key="p.provider + p.external_id" class="flex gap-3">
          <span class="badge bg-white/10 text-white/50 uppercase">{{ p.provider }}</span>
          <span>{{ p.display_name }}</span>
          <span class="text-white/30 text-xs">{{ p.external_id }}</span>
        </div>
        <p v-if="!(data?.properties ?? []).length" class="text-white/40 text-sm" role="status">None discovered yet.</p>
      </div>
    </div>

    <div>
      <h2 class="font-bold text-lg mb-3">Recent sync jobs</h2>
      <DataTable :rows="data?.recentJobs ?? []" :loading="loading" empty-label="No sync jobs yet."
        :columns="[
          { key: 'provider', label: 'Provider' }, { key: 'website_domain', label: 'Website' },
          { key: 'range', label: 'Range' }, { key: 'status', label: 'Status' },
          { key: 'records_written', label: 'Rows', align: 'right' }, { key: 'error', label: 'Error' },
        ]">
        <template #range="{ row }"><span class="text-xs text-white/60">{{ row.date_from }} → {{ row.date_to }}</span></template>
        <template #status="{ row }">
          <span class="badge" :class="STATUS[row.status] ?? 'bg-white/10 text-white/50'">{{ row.status }}</span>
        </template>
        <template #error="{ row }"><span class="text-xs text-rose-300">{{ row.error ?? '' }}</span></template>
      </DataTable>
    </div>
  </div>
</template>
