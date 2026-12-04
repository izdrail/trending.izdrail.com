<script setup lang="ts">
// Reel Engagement (Meta): aggregates per hashtag only - no post-level rows,
// no usernames, no views. Until Meta credentials exist this renders the
// needs_credentials coverage note.
import { REEL_SORTS, useInstagramStore } from '../../stores/instagram';
import { igTag } from '../../api/instagram';
import SectionCard from '../SectionCard.vue';
import EmptyState from '../EmptyState.vue';
import IgCoverage from './IgCoverage.vue';
import IgMetric from './IgMetric.vue';

const store = useInstagramStore();
</script>

<template>
  <SectionCard title="Reel engagement"
    :subtitle="store.headlines.reels || 'Aggregate engagement on sampled hashtag reels (Meta)'">
    <div class="flex flex-wrap items-center gap-2 mb-3">
      <label class="sr-only" for="ig-reel-sort">Sort reel aggregates</label>
      <select id="ig-reel-sort" v-model="store.reelSort" class="input !w-auto !py-1.5 text-xs"
        @change="store.loadSection('reels')">
        <option v-for="s in REEL_SORTS" :key="s.id" :value="s.id">{{ s.label }}</option>
      </select>
    </div>

    <IgCoverage :coverage="store.reels.coverage" :loading="store.reels.loading" :error="store.reels.error"
      :providers="store.providers">
      <EmptyState v-if="!store.reels.items.length" message="No reel samples collected for this selection." />
      <div v-else class="overflow-x-auto -mx-1 px-1 pb-1">
        <p class="sm:hidden text-[11px] text-white/40 mb-1">Swipe sideways for more columns &rarr;</p>
        <table class="w-full min-w-[760px] text-sm">
          <thead>
            <tr class="text-left text-[10px] uppercase tracking-wide text-white/35">
              <th class="py-2 pr-3 font-bold">Hashtag</th>
              <th class="py-2 pr-3 font-bold">Sample</th>
              <th class="py-2 pr-3 font-bold">Likes mean</th>
              <th class="py-2 pr-3 font-bold">Comments mean</th>
              <th class="py-2 pr-3 font-bold">Engagement mean</th>
              <th class="py-2 pr-3 font-bold">Reels</th>
              <th class="py-2 pr-3 font-bold">Reel share</th>
              <th class="py-2 pr-3 font-bold">Like velocity</th>
            </tr>
          </thead>
          <tbody class="divide-y divide-white/5">
            <tr v-for="item in store.reels.items" :key="item.hashtag">
              <td class="py-2.5 pr-3 font-bold">{{ igTag(item.hashtag) }}</td>
              <td class="py-2.5 pr-3"><IgMetric :metric="item.sample_size" format="int" compact /></td>
              <td class="py-2.5 pr-3"><IgMetric :metric="item.likes_mean" compact /></td>
              <td class="py-2.5 pr-3"><IgMetric :metric="item.comments_mean" compact /></td>
              <td class="py-2.5 pr-3"><IgMetric :metric="item.engagement_mean" compact /></td>
              <td class="py-2.5 pr-3"><IgMetric :metric="item.reel_count" format="int" compact /></td>
              <td class="py-2.5 pr-3"><IgMetric :metric="item.reel_share" format="share" compact /></td>
              <td class="py-2.5 pr-3"><IgMetric :metric="item.like_velocity" compact /></td>
            </tr>
          </tbody>
        </table>
        <p class="text-[11px] text-white/35 mt-2">Views and engagement rate are not available for public media. Means come from a sample of public Reels.</p>
      </div>
    </IgCoverage>
  </SectionCard>
</template>
