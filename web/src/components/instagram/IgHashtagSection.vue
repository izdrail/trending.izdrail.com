<script setup lang="ts">
// Hashtag Growth (Ignix): sortable list with weekly growth markers, "as of"
// snapshot picker, and a drill-down with total / rank history from /hashtags/{name}.
import { computed, onMounted, watch } from 'vue';
import { HASHTAG_SORTS, useInstagramStore } from '../../stores/instagram';
import { igTag } from '../../api/instagram';
import SectionCard from '../SectionCard.vue';
import EmptyState from '../EmptyState.vue';
import IgCoverage from './IgCoverage.vue';
import IgMetric from './IgMetric.vue';
import IgGrowth from './IgGrowth.vue';
import IgSnapshotPicker from './IgSnapshotPicker.vue';
import IgSeriesChart from '../charts/IgSeriesChart.vue';
import IgExplanation from './IgExplanation.vue';

const store = useInstagramStore();

onMounted(() => store.loadSnapshotDates('hashtags'));

const detail = computed(() => store.hashtagDetail);
const detailItem = computed(() => detail.value.item);

function toggle(name: string) {
  store.selectHashtag(detail.value.key === name ? null : name);
}

// Ask for the explanation with the hashtag name once the drill-down has loaded.
watch(detailItem, (item) => {
  if (item?.hashtag) store.loadExplanation('hashtags', item.hashtag);
});

function asOf(item: { total?: { as_of?: string | null } }): string {
  const at = item.total?.as_of;
  return at ? new Date(at).toLocaleDateString(undefined, { month: 'short', day: 'numeric' }) : '';
}
</script>

<template>
  <SectionCard title="Hashtag growth"
    :subtitle="store.headlines.hashtags || 'Hashtag totals and weekly growth (Ignix)'">
    <p class="text-[11px] text-white/40 mb-2">Weekly data. The date range above does not apply to hashtags.</p>
    <div class="flex flex-wrap items-center gap-2 mb-3">
      <label class="sr-only" for="ig-hashtag-sort">Sort hashtags</label>
      <select id="ig-hashtag-sort" v-model="store.hashtagSort" class="input !w-auto !py-1.5 text-xs"
        @change="store.loadSection('hashtags')">
        <option v-for="s in HASHTAG_SORTS" :key="s.id" :value="s.id">{{ s.label }}</option>
      </select>
      <IgSnapshotPicker :dates="store.snapshotDates.hashtags ?? []" :model-value="store.hashtags.snapshotDate"
        :loading="store.hashtags.loading" @update:model-value="store.showSnapshot('hashtags', $event)" />
      <span v-if="store.hashtags.snapshotDate" class="badge bg-sky-500/15 text-sky-300 border border-sky-500/30">
        historical snapshot
      </span>
    </div>

    <IgCoverage :coverage="store.hashtags.coverage" :loading="store.hashtags.loading" :error="store.hashtags.error"
      :providers="store.providers">
      <EmptyState v-if="!store.hashtags.items.length" message="No hashtags tracked for this selection." />
      <ol v-else class="divide-y divide-white/5">
        <li v-for="item in store.hashtags.items" :key="item.hashtag">
          <button class="w-full flex items-center gap-3 py-2.5 text-left group" @click="toggle(item.hashtag)">
            <span class="min-w-0 flex-1">
              <span class="text-sm font-bold line-clamp-1 break-words group-hover:text-payflo-pink transition-colors block">
                {{ igTag(item.hashtag) }}
              </span>
              <span class="text-xs text-white/40 truncate block">
                {{ item.category ?? 'uncategorised' }} · {{ item.size_bucket }}
              </span>
            </span>
            <span class="shrink-0 text-right" :title="`Total posts (rounded estimate)${asOf(item) ? `, as of ${asOf(item)}` : ''}`">
              <IgMetric :metric="item.total" compact />
            </span>
            <span class="shrink-0 min-w-[8.5rem] flex justify-end"><IgGrowth :growth="item.weekly_growth" suffix="/wk" badge /></span>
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
              <h3 class="text-base font-black truncate">{{ igTag(detailItem.hashtag) }}</h3>
              <p class="text-xs text-white/40">
                {{ detailItem.category ?? 'uncategorised' }} · {{ detailItem.size_bucket }}
              </p>
            </div>
            <button class="text-white/40 hover:text-white text-xs font-bold" @click="store.selectHashtag(null)">Close</button>
          </div>

          <div class="grid gap-3 grid-cols-2 md:grid-cols-3 xl:grid-cols-5 mt-4">
            <div>
              <div class="text-[10px] uppercase tracking-wide text-white/35 mb-1">Total posts</div>
              <IgMetric :metric="detailItem.total" />
              <div v-if="detailItem.total.rounded" class="text-[10px] text-white/30 mt-0.5">rounded estimate</div>
            </div>
            <div><div class="text-[10px] uppercase tracking-wide text-white/35 mb-1">Weekly growth</div><IgGrowth :growth="detailItem.weekly_growth" /></div>
            <div><div class="text-[10px] uppercase tracking-wide text-white/35 mb-1">Category rank</div><IgMetric :metric="detailItem.category_rank" format="int" /></div>
            <div><div class="text-[10px] uppercase tracking-wide text-white/35 mb-1">Sampled posts / hour</div><IgMetric :metric="detailItem.sampled_posts_per_hour" /></div>
            <div><div class="text-[10px] uppercase tracking-wide text-white/35 mb-1">Size bucket</div><span class="font-black">{{ detailItem.size_bucket }}</span></div>
          </div>

          <div class="grid gap-4 lg:grid-cols-2 mt-4">
            <div>
              <h4 class="text-xs font-bold text-white/50 mb-1">Total posts over time (weekly)</h4>
              <IgSeriesChart :series="[{ name: 'total', points: detailItem.series?.total ?? [] }]"
                aria-label="Total posts over time" />
            </div>
            <div>
              <h4 class="text-xs font-bold text-white/50 mb-1">Category rank over time (lower is better)</h4>
              <IgSeriesChart :series="[{ name: 'rank', points: detailItem.series?.rank ?? [] }]"
                invert-y y-label="rank" aria-label="Category rank over time" />
            </div>
          </div>

          <div v-if="detailItem.sample" class="grid gap-3 grid-cols-3 mt-4">
            <div><div class="text-[10px] uppercase tracking-wide text-white/35 mb-1">Posts / hour</div><IgMetric :metric="detailItem.sample.posts_per_hour" /></div>
            <div><div class="text-[10px] uppercase tracking-wide text-white/35 mb-1">Engagement mean</div><IgMetric :metric="detailItem.sample.engagement_mean" /></div>
            <div><div class="text-[10px] uppercase tracking-wide text-white/35 mb-1">Video share</div><IgMetric :metric="detailItem.sample.video_share" format="pct" /></div>
          </div>
          <p v-else class="text-xs text-white/35 mt-4">{{ detailItem.sample_reason ?? 'Media sampling (posts/hour, engagement, video share) is not available.' }}</p>

          <div class="mt-4">
            <IgExplanation :explanation="store.explanationFor('hashtags', detailItem.hashtag)" />
          </div>
        </template>
      </div>
    </IgCoverage>
  </SectionCard>
</template>
