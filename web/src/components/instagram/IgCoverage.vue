<script setup lang="ts">
// Gates a section on its meta.coverage state. live/null render the content,
// partial renders it behind a warning banner, empty and needs_credentials
// render the honest coverage note (never sample data).
import { computed } from 'vue';
import EmptyState from '../EmptyState.vue';
import type { IgCoverage, IgProviderStatus } from '../../api/instagram';

const props = defineProps<{
  coverage: IgCoverage | null;
  loading?: boolean;
  error?: string | null;
  providers?: IgProviderStatus[];
}>();

const blockedReasons = computed(() =>
  (props.providers ?? [])
    .filter((p) => p.blocked_by)
    .map((p) => `${p.provider}: ${p.blocked_by}`));

const observedAgo = computed(() => {
  const at = props.coverage?.last_observed_at;
  if (!at) return '';
  const mins = Math.max(0, Math.round((Date.now() - new Date(at).getTime()) / 60000));
  if (mins < 60) return `${mins}m ago`;
  const h = Math.round(mins / 60);
  if (h < 24) return `${h}h ago`;
  return `${Math.round(h / 24)}d ago`;
});
</script>

<template>
  <EmptyState v-if="error" :error="error" />
  <EmptyState v-else-if="loading" loading />

  <div v-else-if="coverage?.state === 'needs_credentials'" class="flex flex-col items-center justify-center py-8 text-center" role="status">
    <div class="text-2xl mb-2" aria-hidden="true">🔒</div>
    <div class="text-sm text-white/60 max-w-md">{{ coverage.note }}</div>
    <ul v-if="blockedReasons.length" class="mt-3 space-y-1">
      <li v-for="r in blockedReasons" :key="r" class="text-xs text-white/35">{{ r }}</li>
    </ul>
    <span class="badge mt-3 bg-white/10 text-white/50 border border-white/10">needs credentials</span>
  </div>

  <div v-else-if="coverage?.state === 'empty'" class="flex flex-col items-center justify-center py-8 text-center" role="status">
    <div class="text-2xl mb-2" aria-hidden="true">📭</div>
    <div class="text-sm text-white/40 max-w-md">{{ coverage.note || 'No data collected yet.' }}</div>
  </div>

  <div v-else>
    <div v-if="coverage?.state === 'partial'" role="status"
      class="mb-3 rounded-xl border border-amber-500/30 bg-amber-500/10 px-3 py-2 text-xs text-amber-200/90">
      {{ coverage.note }}
      <span v-if="observedAgo" class="text-amber-200/50">· last observed {{ observedAgo }}</span>
    </div>
    <slot />
  </div>
</template>
