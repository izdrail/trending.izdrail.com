<script setup lang="ts">
import { ref } from 'vue';
import { data } from '../api';
import type { AskResult } from '../api/types';
import SectionCard from '../components/SectionCard.vue';

const EXAMPLES = [
  'What is trending in technology today?',
  'Which gaming topics are rising this week?',
  'What is declining in finance this month?',
  'Top news in AI this week',
];
const question = ref('');
const loading = ref(false);
const error = ref('');
const turns = ref<{ q: string; r: AskResult }[]>([]);

async function ask(text?: string) {
  const q = (text ?? question.value).trim();
  if (!q || loading.value) return;
  loading.value = true;
  error.value = '';
  try {
    const env = await data.ask(q);
    turns.value.unshift({ q, r: env.data });
    question.value = '';
  } catch {
    error.value = 'The question could not be answered right now. Try again in a moment.';
  } finally {
    loading.value = false;
  }
}
const aiNote = (s: string) => (s === 'ok' ? 'Worded by the local AI from the rows below' : 'AI unavailable: plain answer built from the stored rows');
</script>

<template>
  <div class="space-y-5">
    <SectionCard title="Ask the data" subtitle="Answers come only from the collected dataset. Scores and growth are derived, not search volumes.">
      <form class="flex gap-2" @submit.prevent="ask()">
        <label class="sr-only" for="ask-input">Ask a question about trends</label>
        <input id="ask-input" v-model="question" maxlength="500" class="input !py-2 text-sm" placeholder="e.g. What is trending in gaming today?" />
        <button type="submit" class="btn-primary !py-2" :disabled="loading">{{ loading ? 'Thinking' : 'Ask' }}</button>
      </form>
      <div class="flex flex-wrap gap-2 mt-3">
        <button v-for="e in EXAMPLES" :key="e" type="button" class="text-xs px-2.5 py-1 rounded-lg bg-white/5 text-white/70 hover:text-white"
          @click="ask(e)">{{ e }}</button>
      </div>
      <p v-if="error" class="text-sm text-red-400 mt-3" role="alert">{{ error }}</p>
    </SectionCard>

    <SectionCard v-for="(t, i) in turns" :key="i" :title="t.q"
      :subtitle="`${t.r.interpreted.category ?? 'all categories'} · ${t.r.interpreted.range} · ${t.r.interpreted.kind}`">
      <p class="text-sm text-white/90 select-text whitespace-pre-line">{{ t.r.answer }}</p>
      <p class="text-xs text-white/40 mt-2">{{ t.r.has_data ? aiNote(t.r.llm_status) : 'No matching data stored' }}</p>
      <ul v-if="t.r.items.length" class="mt-3 divide-y divide-white/5">
        <li v-for="it in t.r.items" :key="it.tag" class="py-1.5 text-sm flex gap-2 items-baseline">
          <span class="text-xs text-white/40 w-14 shrink-0">{{ it.type }}</span>
          <a v-if="it.url" :href="it.url" target="_blank" rel="noopener noreferrer" class="text-white/90 hover:underline select-text">{{ it.title }}</a>
          <span v-else class="text-white/90 select-text">{{ it.title }}</span>
          <span v-if="it.type === 'topic'" class="ml-auto text-xs text-white/50 tabular-nums">
            score {{ it.score }} (derived){{ it.growth_pct != null ? ` · ${it.growth_pct > 0 ? '+' : ''}${it.growth_pct}%` : '' }}
          </span>
          <span v-else-if="it.type === 'social'" class="ml-auto text-xs text-white/50">{{ it.platform }} · {{ it.metric }} {{ it.value }}</span>
          <span v-else-if="it.type === 'news'" class="ml-auto text-xs text-white/50">{{ it.source }}</span>
        </li>
      </ul>
    </SectionCard>
  </div>
</template>
