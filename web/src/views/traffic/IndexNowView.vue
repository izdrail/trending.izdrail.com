<script setup lang="ts">
import { ref, computed, onMounted } from 'vue';
import { api } from '../../api/client';

interface SiteRow {
  websiteId: number; domain: string; key: string | null; verifiedAt: string | null; checkedAt: string | null;
  checkDetail: string | null; keyFileUrl: string | null;
  lastSubmission: { createdAt: string; ok: boolean; urlCount: number; detail: string } | null;
}

const sites = ref<SiteRow[]>([]);
const endpoints = ref<string[]>([]);
const log = ref<any[]>([]);
const loading = ref(true);
const selectedId = ref<number | null>(null);
const urlText = ref('');
const endpoint = ref('');
const force = ref(false);
const busy = ref('');
const message = ref<{ ok: boolean; text: string } | null>(null);

const selected = computed(() => sites.value.find((s) => s.websiteId === selectedId.value) ?? null);
const urlCount = computed(() => urlText.value.split(/\r?\n/).map((s) => s.trim()).filter(Boolean).length);

// Templates cannot reach the URL global (Vue only exposes a whitelist), so format hosts in script.
function hostOf(u: string): string {
  try { return new URL(u).host; } catch { return u; }
}

async function load() {
  loading.value = true;
  const [s, l] = await Promise.all([api.get<any>('/api/v2/traffic/indexnow/sites'), api.get<any>('/api/v2/traffic/indexnow/submissions')]);
  sites.value = s.sites; endpoints.value = s.endpoints; log.value = l.rows;
  if (!endpoint.value && endpoints.value.length) endpoint.value = endpoints.value[0];
  if (selectedId.value == null && sites.value.length) selectedId.value = sites.value[0].websiteId;
  loading.value = false;
}
onMounted(load);

async function run(label: string, fn: () => Promise<void>) {
  busy.value = label; message.value = null;
  try { await fn(); } catch (e: any) { message.value = { ok: false, text: e?.message ?? 'request failed' }; }
  busy.value = '';
}

const createKey = (s: SiteRow) => run('key', async () => { await api.post(`/api/v2/traffic/indexnow/${s.websiteId}/key`, {}); await load(); });
const rotate = (s: SiteRow) => run('key', async () => {
  if (!window.confirm(`Rotate the IndexNow key for ${s.domain}? The key file on the site must be replaced.`)) return;
  await api.post(`/api/v2/traffic/indexnow/${s.websiteId}/key`, { rotate: true }); await load();
});
const verify = (s: SiteRow) => run('verify', async () => {
  const r = await api.post<any>(`/api/v2/traffic/indexnow/${s.websiteId}/verify`);
  message.value = { ok: r.ok, text: `${r.detail} (${r.url})` };
  await load();
});
const submit = (sitemap: boolean) => run('submit', async () => {
  if (!selected.value) return;
  const r = await api.post<any>(`/api/v2/traffic/indexnow/${selected.value.websiteId}/submit`, {
    ...(sitemap ? { sitemap: true } : { urls: urlText.value }), endpoint: endpoint.value, force: force.value,
  });
  const rej = r.rejected?.length ? `, ${r.rejected.length} rejected` : '';
  message.value = { ok: r.ok, text: `${r.submitted} URLs sent to ${hostOf(r.endpoint)}: ${r.detail} (HTTP ${r.status || 'none'})${rej}` };
  if (r.ok && !sitemap) urlText.value = '';
  await load();
});
</script>

<template>
  <div class="space-y-6">
    <div class="flex items-center justify-between flex-wrap gap-3">
      <h1 class="text-2xl font-black">IndexNow</h1>
      <button class="btn-secondary" @click="load">Refresh</button>
    </div>
    <p class="text-sm text-white/60 max-w-3xl">
      Tell Bing, Yandex, Seznam and Naver that pages changed. Each site needs its key file published at
      <span class="font-mono">/&lt;key&gt;.txt</span> on its own domain; once Verify passes, URLs can be submitted.
    </p>

    <div v-if="message" class="glass-card text-sm" :class="message.ok ? 'text-emerald-300' : 'text-rose-300'" role="status">{{ message.text }}</div>

    <div class="grid lg:grid-cols-2 gap-4">
      <div class="glass-card">
        <h2 class="font-bold mb-3">Sites</h2>
        <div v-if="loading" class="text-sm text-white/40">Loading…</div>
        <div v-else class="space-y-1 max-h-96 overflow-y-auto">
          <button v-for="s in sites" :key="s.websiteId" class="w-full text-left px-3 py-2 rounded-lg flex items-center justify-between gap-3 hover:bg-white/5"
            :class="s.websiteId === selectedId ? 'bg-white/10' : ''" @click="selectedId = s.websiteId">
            <span class="font-bold text-sm">{{ s.domain }}</span>
            <span class="badge" :class="s.verifiedAt ? 'bg-emerald-500/15 text-emerald-300' : s.key ? 'bg-amber-500/15 text-amber-300' : 'bg-white/10 text-white/50'">
              {{ s.verifiedAt ? 'verified' : s.key ? 'key not verified' : 'no key' }}
            </span>
          </button>
        </div>
      </div>

      <div class="glass-card space-y-4" v-if="selected">
        <div>
          <h2 class="font-bold">{{ selected.domain }}</h2>
          <p v-if="selected.lastSubmission" class="text-xs text-white/50 mt-1">
            Last submission {{ selected.lastSubmission.createdAt }} UTC: {{ selected.lastSubmission.urlCount }} URLs, {{ selected.lastSubmission.detail }}
          </p>
        </div>

        <div v-if="!selected.key">
          <button class="btn-primary" :disabled="!!busy" @click="createKey(selected)">Generate key</button>
        </div>
        <div v-else class="space-y-2 text-sm">
          <div><span class="label">Key</span><div class="font-mono break-all">{{ selected.key }}</div></div>
          <div><span class="label">Publish the key file at</span><div class="font-mono break-all">{{ selected.keyFileUrl }}</div></div>
          <p v-if="selected.checkDetail" class="text-xs" :class="selected.verifiedAt ? 'text-emerald-300' : 'text-amber-300'">
            {{ selected.checkDetail }} <span class="text-white/40">({{ selected.checkedAt }} UTC)</span>
          </p>
          <div class="flex flex-wrap gap-2">
            <a class="btn-secondary" :href="`/api/v2/traffic/indexnow/${selected.websiteId}/key-file`" download>Download key file</a>
            <button class="btn-secondary" :disabled="!!busy" @click="verify(selected)">{{ busy === 'verify' ? 'Checking…' : 'Verify key file' }}</button>
            <button class="btn-secondary" :disabled="!!busy" @click="rotate(selected)">Rotate key</button>
          </div>
        </div>

        <div v-if="selected.key" class="space-y-3 pt-2 border-t border-white/10">
          <div>
            <label class="label">URLs to submit (one per line, this site only, max 10,000)</label>
            <textarea v-model="urlText" class="input font-mono text-xs" rows="5" :placeholder="`https://${selected.domain}/new-page`"></textarea>
          </div>
          <div class="flex flex-wrap items-center gap-3">
            <select v-model="endpoint" class="input !w-auto" aria-label="IndexNow endpoint">
              <option v-for="e in endpoints" :key="e" :value="e">{{ hostOf(e) }}</option>
            </select>
            <label class="text-xs text-white/60 flex items-center gap-2"><input v-model="force" type="checkbox" /> submit even if the key is not verified</label>
          </div>
          <div class="flex flex-wrap gap-2">
            <button class="btn-primary" :disabled="!!busy || !urlCount || (!selected.verifiedAt && !force)" @click="submit(false)">
              {{ busy === 'submit' ? 'Submitting…' : `Submit ${urlCount || ''} URL${urlCount === 1 ? '' : 's'}` }}
            </button>
            <button class="btn-secondary" :disabled="!!busy || (!selected.verifiedAt && !force)" @click="submit(true)">Submit whole sitemap</button>
          </div>
        </div>
      </div>
    </div>

    <div class="glass-card">
      <h2 class="font-bold mb-3">Submission log</h2>
      <div v-if="!log.length" class="text-sm text-white/40">No submissions yet.</div>
      <table v-else class="w-full text-sm">
        <thead class="text-left text-white/40 text-xs"><tr><th class="py-1">When (UTC)</th><th>Site</th><th>Engine</th><th class="text-right">URLs</th><th>Result</th></tr></thead>
        <tbody>
          <tr v-for="r in log" :key="r.id" class="border-t border-white/5">
            <td class="py-1">{{ r.created_at }}</td><td>{{ r.domain }}</td><td>{{ hostOf(r.endpoint) }}</td>
            <td class="text-right">{{ r.url_count }}</td>
            <td :class="r.ok ? 'text-emerald-300' : 'text-rose-300'">{{ r.detail }}<span v-if="r.status_code"> ({{ r.status_code }})</span></td>
          </tr>
        </tbody>
      </table>
    </div>
  </div>
</template>
