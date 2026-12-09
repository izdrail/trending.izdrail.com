<script setup lang="ts">
import { ref, onMounted } from 'vue';
import { useAuthStore } from '../../stores/auth';
import { useFiltersStore } from '../../stores/traffic-filters';
import { api } from '../../api/client';

const auth = useAuthStore();
const filters = useFiltersStore();
const syncing = ref(false);
const syncMsg = ref('');

async function syncNow() {
  syncing.value = true;
  const res = await api.post<any>('/api/v2/traffic/sync/run', {});
  syncMsg.value = `Queued ${res.jobs.length} sync jobs for the last 3 days. They run in the background; see Integrations for status.`;
  syncing.value = false;
}

onMounted(async () => { if (!filters.loaded) await filters.load(); });
</script>

<template>
  <div class="space-y-6 max-w-2xl">
    <h1 class="text-2xl font-black">Settings</h1>

    <div class="glass-card">
      <h2 class="font-bold">Account</h2>
      <p class="text-sm text-white/60 mt-1">Signed in as <span class="font-bold text-white">{{ auth.username }}</span> (single-user mode). Credentials are managed through environment variables; there is no registration.</p>
    </div>

    <div class="glass-card">
      <h2 class="font-bold">Synchronisation</h2>
      <p class="text-sm text-white/60 mt-1">Daily sync runs automatically in the background. You can also queue an incremental sync now.</p>
      <button class="btn-primary mt-3" :disabled="syncing" @click="syncNow">{{ syncing ? 'Queueing…' : 'Sync now (last 3 days)' }}</button>
      <p v-if="syncMsg" class="text-sm text-emerald-300 mt-2" role="status">{{ syncMsg }}</p>
    </div>

    <div class="glass-card">
      <h2 class="font-bold">Mode</h2>
      <p class="text-sm text-white/60 mt-1">
        Demo mode fills unconfigured integrations with deterministic mock data, clearly labelled. Set <code class="text-xs bg-black/40 px-1 rounded">DEMO_MODE=false</code> and configure Google/Bing credentials to go live. See the Integrations tab for the current configuration state.
      </p>
    </div>
  </div>
</template>
