<script setup lang="ts">
// Explanation block (U8). Three distinct states:
//  - ai_generated=true: local-model answer, labelled "ai generated"
//  - ai_generated=false: deterministic fallback summary of the stored metrics
//    (the model was down or its answer was unverifiable), labelled as such
//  - state=insufficient_data: honest refusal with the reason, no text
import type { IgExplanation } from '../../api/instagram';

defineProps<{
  explanation: { data: IgExplanation | null; loading: boolean; error: string | null };
}>();

function fmtTime(isoDate?: string): string {
  if (!isoDate) return '';
  return new Date(isoDate).toLocaleString(undefined, { month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit' });
}
</script>

<template>
  <div class="rounded-xl border border-white/10 bg-white/[0.03] p-4">
    <div class="flex items-center justify-between gap-2 mb-2">
      <h4 class="text-xs font-black uppercase tracking-wide text-white/50">Explanation</h4>
      <span v-if="explanation.data?.state === 'ok'"
        class="badge"
        :class="explanation.data.ai_generated
          ? 'bg-violet-500/20 text-violet-300 border border-violet-500/30'
          : 'bg-sky-500/15 text-sky-300 border border-sky-500/30'">
        {{ explanation.data.ai_generated ? 'ai generated' : 'deterministic summary' }}
      </span>
    </div>

    <div v-if="explanation.loading" class="text-sm text-white/40">Asking the local AI…</div>
    <div v-else-if="explanation.error" class="text-sm text-red-300">{{ explanation.error }}</div>

    <template v-else-if="explanation.data">
      <div v-if="explanation.data.state === 'insufficient_data'" class="text-sm text-white/40">
        Not enough reliable data for an explanation yet<template v-if="explanation.data.reason">: {{ explanation.data.reason }}</template><template v-else>.</template>
      </div>
      <template v-else-if="explanation.data.text">
        <p class="text-sm text-white/75 leading-relaxed">{{ explanation.data.text }}</p>
        <p v-if="explanation.data.ai_generated === false && explanation.data.llm_status"
          class="text-[11px] text-sky-200/60 mt-1.5">
          Summary built from stored metrics only (local model: {{ explanation.data.llm_status }}).
        </p>
        <div v-if="explanation.data.grounded_on?.length" class="flex flex-wrap gap-1.5 mt-3">
          <span v-for="g in explanation.data.grounded_on" :key="g.metric"
            class="badge bg-white/10 text-white/55 border border-white/10"
            :title="`${g.type} · ${g.source}`">
            {{ g.metric }} = {{ g.value ?? 'n/a' }}
          </span>
        </div>
        <div class="text-[10px] text-white/30 mt-2">
          {{ explanation.data.model ?? 'local metrics' }}
          <span v-if="explanation.data.generated_at"> · {{ fmtTime(explanation.data.generated_at) }}</span>
          <span v-if="explanation.data.cached"> · cached</span>
        </div>
      </template>
    </template>
  </div>
</template>
