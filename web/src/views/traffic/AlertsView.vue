<script setup lang="ts">
import { ref, onMounted } from 'vue';
import { api } from '../../api/client';
import { useFiltersStore } from '../../stores/traffic-filters';
import DataTable from '../../components/traffic/DataTable.vue';

const filters = useFiltersStore();
const alerts = ref<any[]>([]);
const alertTotal = ref(0);
const page = ref(1);
const statusFilter = ref('open');
const rules = ref<any[]>([]);
const loading = ref(true);
const showRuleForm = ref(false);
const rule = ref({ name: '', website_id: null as number | null, metric: 'clicks', condition: 'pct_drop', threshold: 20, window_days: 7, severity: 'warning' });

async function load() {
  loading.value = true;
  const [a, r] = await Promise.all([
    api.get<any>(`/api/v2/traffic/alerts?status=${statusFilter.value}&page=${page.value}&pageSize=25`),
    api.get<any>('/api/v2/traffic/alerts/rules'),
  ]);
  alerts.value = a.rows; alertTotal.value = a.total; rules.value = r.rows;
  loading.value = false;
}

onMounted(async () => { if (!filters.loaded) await filters.load(); await load(); });

async function createRule() {
  await api.post('/api/v2/traffic/alerts/rules', rule.value);
  showRuleForm.value = false;
  rule.value = { name: '', website_id: null, metric: 'clicks', condition: 'pct_drop', threshold: 20, window_days: 7, severity: 'warning' };
  await load();
}

async function evaluate() {
  await api.post('/api/v2/traffic/alerts/evaluate');
  await load();
}

async function setStatus(id: number, status: string) {
  await api.post(`/api/v2/traffic/alerts/${id}/status`, { status });
  await load();
}

async function toggleRule(r: any) {
  await api.patch(`/api/v2/traffic/alerts/rules/${r.id}`, { enabled: r.enabled ? 0 : 1 });
  await load();
}

const SEV: Record<string, string> = {
  info: 'bg-sky-500/15 text-sky-300', warning: 'bg-amber-500/15 text-amber-300', critical: 'bg-rose-500/15 text-rose-300',
};
</script>

<template>
  <div class="space-y-6">
    <div class="flex items-center justify-between flex-wrap gap-3">
      <h1 class="text-2xl font-black">Alerts</h1>
      <div class="flex gap-2">
        <button class="btn-secondary" @click="evaluate">Evaluate now</button>
        <button class="btn-primary" @click="showRuleForm = !showRuleForm">New rule</button>
      </div>
    </div>

    <form v-if="showRuleForm" class="glass-card grid md:grid-cols-3 gap-4" @submit.prevent="createRule">
      <div><label class="label">Name</label><input v-model="rule.name" class="input" required /></div>
      <div><label class="label">Website</label>
        <select v-model="rule.website_id" class="input">
          <option :value="null">All websites</option>
          <option v-for="w in filters.websites" :key="w.id" :value="w.id">{{ w.display_name }}</option>
        </select>
      </div>
      <div><label class="label">Metric</label>
        <select v-model="rule.metric" class="input">
          <option value="clicks">GSC clicks</option><option value="impressions">GSC impressions</option>
          <option value="bing_clicks">Bing clicks</option><option value="bing_impressions">Bing impressions</option>
        </select>
      </div>
      <div><label class="label">Condition</label>
        <select v-model="rule.condition" class="input">
          <option value="pct_drop">Drops by more than %</option><option value="pct_rise">Rises by more than %</option>
        </select>
      </div>
      <div><label class="label">Threshold %</label><input v-model.number="rule.threshold" type="number" min="1" class="input" required /></div>
      <div><label class="label">Window (days)</label><input v-model.number="rule.window_days" type="number" min="1" max="90" class="input" required /></div>
      <div><label class="label">Severity</label>
        <select v-model="rule.severity" class="input">
          <option value="info">Info</option><option value="warning">Warning</option><option value="critical">Critical</option>
        </select>
      </div>
      <div class="md:col-span-3"><button class="btn-primary" type="submit">Create rule</button></div>
    </form>

    <div v-if="rules.length" class="glass-card !p-0 divide-y divide-white/5">
      <div v-for="r in rules" :key="r.id" class="flex items-center gap-3 px-5 py-3 text-sm">
        <span class="font-bold">{{ r.name }}</span>
        <span class="text-white/50">{{ r.metric }} · {{ r.condition === 'pct_drop' ? 'drops' : 'rises' }} > {{ r.threshold }}% / {{ r.window_days }}d</span>
        <span class="badge" :class="SEV[r.severity]">{{ r.severity }}</span>
        <button class="ml-auto text-xs font-bold" :class="r.enabled ? 'text-emerald-400' : 'text-white/40'" @click="toggleRule(r)">
          {{ r.enabled ? 'Enabled' : 'Disabled' }}
        </button>
      </div>
    </div>

    <div class="flex gap-1 bg-white/5 rounded-xl p-1 w-fit" role="tablist">
      <button v-for="s in ['open', 'acknowledged', 'resolved']" :key="s" role="tab" :aria-selected="statusFilter === s"
        class="px-4 py-2 text-sm font-bold rounded-lg capitalize"
        :class="statusFilter === s ? 'bg-payflo-purple text-white' : 'text-white/50 hover:text-white'"
        @click="statusFilter = s; page = 1; load()">{{ s }}</button>
    </div>

    <DataTable :rows="alerts" :loading="loading" :total="alertTotal" :page="page" :page-size="25" @page="page = $event; load()"
      empty-label="No alerts with this status."
      :columns="[
        { key: 'severity', label: 'Severity' }, { key: 'title', label: 'Alert' },
        { key: 'created_at', label: 'Raised' }, { key: 'actions', label: '' },
      ]">
      <template #severity="{ row }"><span class="badge" :class="SEV[row.severity]">{{ row.severity }}</span></template>
      <template #title="{ row }">
        <div class="font-semibold">{{ row.title }}</div>
        <div class="text-xs text-white/50">{{ row.detail }}</div>
        <div class="text-xs text-white/30">{{ row.rule_name ?? 'manual' }}<span v-if="row.notified_at"> · notified</span></div>
      </template>
      <template #actions="{ row }">
        <div class="flex gap-2 justify-end">
          <button v-if="row.status === 'open'" class="btn-secondary !px-3 !py-1 !text-xs" @click="setStatus(row.id, 'acknowledged')">Acknowledge</button>
          <button v-if="row.status !== 'resolved'" class="btn-secondary !px-3 !py-1 !text-xs" @click="setStatus(row.id, 'resolved')">Resolve</button>
        </div>
      </template>
    </DataTable>
  </div>
</template>
