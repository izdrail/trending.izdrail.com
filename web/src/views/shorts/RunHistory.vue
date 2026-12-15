<script setup lang="ts">
import { ref } from 'vue';
import { shortsApi } from '../../api/shorts';
import type { HistoryJob } from '../../api/shorts';
const props = defineProps<{ id: number }>();
const jobs = ref<HistoryJob[] | null>(null);
const selected = ref<string | null>(null);
const error = ref('');
const loading = ref(false);
const labels: Record<string, string> = {prepare: 'Prepare draft', full: 'Prepare and render', render: 'Render video', chat_action: 'Edit draft'};
const statuses: Record<string,string> = {done: 'Completed', queued: 'Queued', running: 'Running', failed: 'Failed', cancelled: 'Cancelled'};
async function load() {
  if (loading.value) return;
  loading.value = true; error.value = '';
  try { jobs.value = (await shortsApi.history(props.id)).history; }
  catch (e) { error.value = e instanceof Error ? e.message : 'Could not load history'; }
  finally { loading.value = false; }
}
function opened(event: Event) {
  if ((event.target as HTMLDetailsElement).open && jobs.value === null) load();
}
function time(value: number) {
  return new Date(value * 1000).toLocaleString(undefined, {dateStyle: 'medium', timeStyle: 'short'});
}
</script>

<template>
  <details class="glass-card scroll-mt-20" @toggle="opened">
    <summary class="font-bold cursor-pointer">Generation history</summary>
    <div class="mt-3 space-y-2">
      <button type="button" class="btn" :disabled="loading" @click="load">{{ loading ? 'Loading…' : 'Refresh history' }}</button>
      <p v-if="error" role="alert" class="text-rose-300 text-sm">{{ error }}</p>
      <p v-else-if="jobs && !jobs.length" class="text-white/55 text-sm">No jobs yet.</p>
      <ul v-else class="space-y-2">
        <li v-for="job in jobs || []" :key="job.id" class="border-t border-white/15 pt-2 space-y-2">
          <div class="flex flex-wrap gap-x-3 items-baseline text-sm">
            <span class="font-semibold">{{ labels[job.kind] || 'Studio job' }}</span>
            <span class="text-white/75">{{ statuses[job.status] || job.status }}</span>
            <span class="text-white/55">{{ time(job.created_at) }}</span>
            <span v-if="job.links.video" class="text-white/55 text-xs">Version {{ job.id }}</span>
            <span v-if="job.attempts > 1" class="text-white/55">{{ job.attempts }} attempts</span>
          </div>
          <div v-if="job.links.video" class="flex flex-wrap gap-2">
            <button type="button" class="btn" @click="selected = selected === job.id ? null : job.id">{{ selected === job.id ? 'Close preview' : 'Preview this version' }}</button>
            <a v-if="job.links.export" :href="job.links.export" download class="btn">Export this version</a>
          </div>
          <video v-if="selected === job.id && job.links.video" :src="job.links.video" controls playsinline preload="metadata" class="w-full max-w-xs rounded-lg" />
        </li>
      </ul>
    </div>
  </details>
</template>
