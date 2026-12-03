<script setup lang="ts">
import type { SourceMeta } from '../api/types';

defineProps<{ sources: SourceMeta[]; compact?: boolean }>();

const COLORS: Record<string, string> = {
  fresh: 'bg-emerald-500/20 text-emerald-300 border border-emerald-500/30',
  stale: 'bg-amber-500/20 text-amber-300 border border-amber-500/30',
  very_stale: 'bg-orange-500/20 text-orange-300 border border-orange-500/30',
  never: 'bg-white/10 text-white/40 border border-white/10',
};
const LABELS: Record<string, string> = { fresh: 'fresh', stale: 'stale', very_stale: 'very stale', never: 'no data yet' };
</script>

<template>
  <div class="flex flex-wrap gap-1.5" aria-label="Data sources">
    <span v-for="s in sources" :key="s.provider" class="badge gap-1" :class="COLORS[s.freshness] ?? COLORS.never"
      :title="`${s.provider} (${s.metric_type})${s.last_ok_at ? ' - last ok ' + new Date(s.last_ok_at).toLocaleString() : ''}`">
      <span class="font-black">{{ s.provider }}</span>
      <span v-if="!compact" class="opacity-70">{{ LABELS[s.freshness] ?? s.freshness }}</span>
    </span>
  </div>
</template>
