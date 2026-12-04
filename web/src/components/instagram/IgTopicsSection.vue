<script setup lang="ts">
// Emerging Topics (Meta captions): terms whose recent count is rising over
// their baseline. Only items with a positive emerging score are listed.
// Until Meta credentials exist this renders the needs_credentials note.
import { ref } from 'vue';
import { TOPIC_SORTS, useInstagramStore } from '../../stores/instagram';
import { igTag, fmtRound } from '../../api/instagram';
import SectionCard from '../SectionCard.vue';
import EmptyState from '../EmptyState.vue';
import IgCoverage from './IgCoverage.vue';
import IgMetric from './IgMetric.vue';
import IgSeriesChart from '../charts/IgSeriesChart.vue';

const store = useInstagramStore();
const openTerm = ref<string | null>(null);

function toggle(term: string) {
  openTerm.value = openTerm.value === term ? null : term;
}
</script>

<template>
  <SectionCard title="Emerging topics"
    :subtitle="store.headlines.topics || 'Caption terms rising over their baseline (Meta)'">
    <div class="flex flex-wrap items-center gap-2 mb-3">
      <label class="sr-only" for="ig-topic-sort">Sort topics</label>
      <select id="ig-topic-sort" v-model="store.topicSort" class="input !w-auto !py-1.5 text-xs"
        @change="store.loadSection('topics')">
        <option v-for="s in TOPIC_SORTS" :key="s.id" :value="s.id">{{ s.label }}</option>
      </select>
    </div>

    <IgCoverage :coverage="store.topics.coverage" :loading="store.topics.loading" :error="store.topics.error"
      :providers="store.providers">
      <EmptyState v-if="!store.topics.items.length" message="No emerging topics for this selection." />
      <ol v-else class="divide-y divide-white/5">
        <li v-for="item in store.topics.items" :key="item.term">
          <button class="w-full flex items-center gap-3 py-2.5 text-left group" @click="toggle(item.term)">
            <span class="badge bg-emerald-500/15 text-emerald-300 border border-emerald-500/30 shrink-0"
              title="Positive emerging score: rising over baseline">emerging</span>
            <span class="min-w-0 flex-1">
              <span class="text-sm font-bold line-clamp-1 break-words group-hover:text-payflo-pink transition-colors block">
                {{ item.term }}
              </span>
              <span class="text-xs text-white/40 truncate block">
                {{ item.kind }} · {{ fmtRound(item.recent_count?.value) }} recent vs {{ fmtRound(item.baseline_mean?.value) }} baseline
              </span>
            </span>
            <span class="shrink-0" title="Emerging score (derived)"><IgMetric :metric="item.score" compact /></span>
          </button>
          <div v-if="openTerm === item.term" class="pb-4 px-1">
            <IgSeriesChart :series="[{ name: item.term, points: item.series ?? [] }]" height="180px"
              :aria-label="`Mentions of ${item.term} over time`" />
            <div v-if="item.related_hashtags?.length" class="flex flex-wrap gap-1.5 mt-2">
              <span v-for="h in item.related_hashtags" :key="h"
                class="badge bg-white/10 text-white/55 border border-white/10">{{ igTag(h) }}</span>
            </div>
          </div>
        </li>
      </ol>
    </IgCoverage>
  </SectionCard>
</template>
