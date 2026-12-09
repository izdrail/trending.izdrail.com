<script setup lang="ts">
import { ref, onMounted } from 'vue';
import { api } from '../../api/client';
import { useFiltersStore } from '../../stores/traffic-filters';
import DataTable from '../../components/traffic/DataTable.vue';

const filters = useFiltersStore();
const loading = ref(true);
const newDomain = ref('');
const error = ref('');
const mappingFor = ref<number | null>(null);
const mappingProvider = ref('gsc');
const mappingValue = ref('');

async function reload() { await filters.load(); loading.value = false; }
onMounted(reload);

async function addWebsite() {
  error.value = '';
  try {
    await api.post('/api/v2/traffic/websites', { domain: newDomain.value });
    newDomain.value = '';
    await reload();
  } catch (e: any) { error.value = e.message; }
}

async function toggleActive(w: any) {
  await api.patch(`/api/v2/traffic/websites/${w.id}`, { active: !w.active });
  await reload();
}

async function saveMapping(w: any) {
  await api.put(`/api/v2/traffic/websites/${w.id}/mapping`, { provider: mappingProvider.value, externalId: mappingValue.value });
  mappingFor.value = null;
  mappingValue.value = '';
  await reload();
}
</script>

<template>
  <div class="space-y-6">
    <h1 class="text-2xl font-black">Websites</h1>

    <form class="glass-card flex flex-wrap items-end gap-3" @submit.prevent="addWebsite">
      <div class="flex-1 min-w-52">
        <label class="label" for="new-domain">Add a domain manually</label>
        <input id="new-domain" v-model="newDomain" class="input" placeholder="example.com" required />
      </div>
      <button class="btn-primary" type="submit">Add website</button>
      <p class="w-full text-xs text-white/40">New domains are queued for a historical import. Provider properties are discovered automatically under Integrations.</p>
      <p v-if="error" class="w-full text-rose-400 text-sm" role="alert">{{ error }}</p>
    </form>

    <DataTable :rows="filters.websites" :loading="loading" empty-label="No websites yet."
      :columns="[
        { key: 'display_name', label: 'Website' },
        { key: 'mappings', label: 'Provider mappings' },
        { key: 'last_synced_at', label: 'Last sync' },
        { key: 'status', label: 'Status' },
        { key: 'actions', label: '' },
      ]">
      <template #display_name="{ row }">
        <div class="font-bold text-white">{{ row.display_name }}</div>
        <div class="text-xs text-white/40">{{ row.domain }} <span v-if="row.is_demo" class="badge bg-amber-500/20 text-amber-300 ml-1">demo</span></div>
      </template>
      <template #mappings="{ row }">
        <div class="text-xs text-white/60 whitespace-pre-line">{{ (row.mappings ?? '—').split(' | ').join('\n') }}</div>
      </template>
      <template #last_synced_at="{ row }"><span class="text-white/60 text-xs">{{ row.last_synced_at ?? 'never' }}</span></template>
      <template #status="{ row }">
        <span class="badge" :class="row.active ? 'bg-emerald-500/15 text-emerald-300' : 'bg-white/10 text-white/40'">
          {{ row.active ? 'Active' : 'Inactive' }}
        </span>
      </template>
      <template #actions="{ row }">
        <div class="flex gap-2 justify-end">
          <button class="btn-secondary !px-3 !py-1 !text-xs" @click="mappingFor = mappingFor === row.id ? null : row.id">Map</button>
          <button class="btn-secondary !px-3 !py-1 !text-xs" @click="toggleActive(row)">{{ row.active ? 'Deactivate' : 'Activate' }}</button>
        </div>
        <div v-if="mappingFor === row.id" class="mt-2 flex gap-2 items-center">
          <select v-model="mappingProvider" class="input !w-24 !py-1 !text-xs" aria-label="Provider">
            <option value="gsc">GSC</option><option value="ga4">GA4</option><option value="bing">Bing</option>
          </select>
          <input v-model="mappingValue" class="input !py-1 !text-xs" placeholder="sc-domain:… or properties/…" aria-label="Property id" />
          <button class="btn-primary !px-3 !py-1 !text-xs" @click="saveMapping(row)">Save</button>
        </div>
      </template>
    </DataTable>
  </div>
</template>
