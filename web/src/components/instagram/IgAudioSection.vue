<script setup lang="ts">
// Trending Audio (kabo): sortable ranked list, "as of" snapshot picker, and a
// drill-down panel with rank / reels-using history from /audio/{id}.
import { computed, onMounted, watch } from 'vue';
import { AUDIO_SORTS, useInstagramStore } from '../../stores/instagram';
import MetricBadge from '../MetricBadge.vue';
import type { MetricType } from '../../api/types';
import SectionCard from '../SectionCard.vue';
import EmptyState from '../EmptyState.vue';
import IgCoverage from './IgCoverage.vue';
import IgMetric from './IgMetric.vue';
import IgGrowth from './IgGrowth.vue';
import IgSnapshotPicker from './IgSnapshotPicker.vue';
import IgSeriesChart from '../charts/IgSeriesChart.vue';
import IgExplanation from './IgExplanation.vue';

const store = useInstagramStore();

onMounted(() => store.loadSnapshotDates('audio'));

const detail = computed(() => store.audioDetail);
const detailItem = computed(() => detail.value.item);

function toggle(id: string) {
  store.selectAudio(detail.value.key === id ? null : id);
}

// Ask for the explanation with the audio id once the drill-down has loaded.
watch(detailItem, (item) => {
  if (item?.id) store.loadExplanation('audio', item.id);
});
</script>

<template>
  <SectionCard title="Trending audio"
    :subtitle="store.headlines.audio || 'Sounds climbing the Instagram charts (kabo)'">
    <div class="flex flex-wrap items-center gap-2 mb-3">
      <label class="sr-only" for="ig-audio-sort">Sort audio</label>
      <select id="ig-audio-sort" v-model="store.audioSort" class="input !w-auto !py-1.5 text-xs"
        @change="store.loadSection('audio')">
        <option v-for="s in AUDIO_SORTS" :key="s.id" :value="s.id">{{ s.label }}</option>
      </select>
      <IgSnapshotPicker :dates="store.snapshotDates.audio ?? []" :model-value="store.audio.snapshotDate"
        :loading="store.audio.loading" @update:model-value="store.showSnapshot('audio', $event)" />
      <span v-if="store.audio.snapshotDate" class="badge bg-sky-500/15 text-sky-300 border border-sky-500/30">
        historical snapshot
      </span>
    </div>

    <IgCoverage :coverage="store.audio.coverage" :loading="store.audio.loading" :error="store.audio.error"
      :providers="store.providers">
      <EmptyState v-if="!store.audio.items.length" message="No audio tracked for this selection." />
      <ol v-else class="divide-y divide-white/5">
        <li v-for="item in store.audio.items" :key="item.id">
          <button class="w-full flex items-center gap-3 py-2.5 text-left group"
            :class="{ 'opacity-55': item.in_latest_list === false }" @click="toggle(item.id)">
            <span class="w-7 text-center text-sm font-black text-white/40 shrink-0"
              :title="`rank (${item.rank.type}${item.rank.source ? ', ' + item.rank.source : ''})`">
              {{ item.rank.value ?? '-' }}
            </span>
            <span class="shrink-0 w-24 flex flex-col items-start gap-0.5">
              <span class="inline-flex items-center gap-1">
                <span class="text-[9px] uppercase text-white/30">rank</span><MetricBadge :type="(item.rank.type ?? 'measured') as MetricType" />
              </span>
              <IgGrowth :movement="item.rank_movement" badge />
            </span>
            <span class="min-w-0 flex-1">
              <span class="text-sm font-bold line-clamp-1 break-words group-hover:text-payflo-pink transition-colors block">
                {{ item.title }}
              </span>
              <span class="text-xs text-white/40 truncate block">
                {{ item.artist ?? 'unknown artist' }} · {{ item.audio_type }}
                <template v-if="item.in_latest_list === false"> · dropped off the latest list</template>
              </span>
            </span>
            <span v-if="item.new_24h.value" class="badge bg-pink-500/20 text-pink-300 border border-pink-500/30 shrink-0"
              title="New on the chart in the last 24h">new</span>
            <span class="hidden sm:flex items-center gap-3 shrink-0 text-xs text-white/60">
              <span title="Reels using this sound"><IgMetric :metric="item.reels_using" compact /></span>
              <span title="Like rate"><IgMetric :metric="item.like_rate" format="pct" compact /></span>
            </span>
          </button>
        </li>
      </ol>

      <!-- Drill-down -->
      <div v-if="detail.key" class="mt-4 rounded-xl border border-payflo-purple/25 bg-payflo-purple/[0.06] p-4">
        <EmptyState v-if="detail.loading" loading />
        <EmptyState v-else-if="detail.error" :error="detail.error" />
        <template v-else-if="detailItem">
          <div class="flex flex-wrap items-start justify-between gap-2">
            <div class="min-w-0">
              <h3 class="text-base font-black truncate">{{ detailItem.title }}</h3>
              <p class="text-xs text-white/40">{{ detailItem.artist ?? 'unknown artist' }} · {{ detailItem.audio_type }}</p>
            </div>
            <button class="text-white/40 hover:text-white text-xs font-bold" @click="store.selectAudio(null)">Close</button>
          </div>

          <div class="grid gap-3 grid-cols-2 md:grid-cols-3 xl:grid-cols-6 mt-4">
            <div><div class="text-[10px] uppercase tracking-wide text-white/35 mb-1">Rank</div><IgMetric :metric="detailItem.rank" format="int" /></div>
            <div><div class="text-[10px] uppercase tracking-wide text-white/35 mb-1">Movement</div><IgGrowth :movement="detailItem.rank_movement" /></div>
            <div><div class="text-[10px] uppercase tracking-wide text-white/35 mb-1">Reels using</div><IgMetric :metric="detailItem.reels_using" /></div>
            <div><div class="text-[10px] uppercase tracking-wide text-white/35 mb-1">New 24h</div><IgMetric :metric="detailItem.new_24h" format="int" /></div>
            <div><div class="text-[10px] uppercase tracking-wide text-white/35 mb-1">Top reel median views</div><IgMetric :metric="detailItem.top_reel_median_views" /></div>
            <div><div class="text-[10px] uppercase tracking-wide text-white/35 mb-1">Like rate</div><IgMetric :metric="detailItem.like_rate" format="pct" /></div>
          </div>

          <div class="grid gap-4 lg:grid-cols-2 mt-4">
            <div>
              <h4 class="text-xs font-bold text-white/50 mb-1">Rank over time (lower is better)</h4>
              <IgSeriesChart :series="[{ name: 'rank', points: detailItem.series?.rank ?? [] }]"
                invert-y y-label="rank" aria-label="Rank over time" />
            </div>
            <div>
              <h4 class="text-xs font-bold text-white/50 mb-1">Reels using this sound</h4>
              <IgSeriesChart :series="[{ name: 'reels', points: detailItem.series?.reels_using ?? [] }]"
                aria-label="Reels using this sound over time" />
            </div>
          </div>

          <div class="mt-4">
            <IgExplanation :explanation="store.explanationFor('audio', detailItem.id)" />
          </div>

          <div v-if="detailItem.snapshots?.length" class="mt-4">
            <h4 class="text-xs font-bold text-white/50 mb-2">Daily snapshots</h4>
            <div class="flex flex-wrap gap-1.5">
              <span v-for="s in detailItem.snapshots" :key="s.date"
                class="badge bg-white/10 text-white/55 border border-white/10">
                {{ s.date.slice(5) }} · #{{ s.rank ?? 'n/a' }}
              </span>
            </div>
          </div>
        </template>
      </div>
    </IgCoverage>
  </SectionCard>
</template>
