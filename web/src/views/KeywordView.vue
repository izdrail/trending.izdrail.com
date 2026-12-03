<script setup lang="ts">
import { computed, onMounted, watch } from 'vue';
import { useRoute } from 'vue-router';
import { useKeywordStore } from '../stores/keyword';
import { useFiltersStore } from '../stores/filters';
import SectionCard from '../components/SectionCard.vue';
import EmptyState from '../components/EmptyState.vue';
import MetricBadge from '../components/MetricBadge.vue';
import PeriodSelector from '../components/PeriodSelector.vue';
import GrowthChart from '../components/charts/GrowthChart.vue';
import CompareChart from '../components/charts/CompareChart.vue';
import GeoChart from '../components/charts/GeoChart.vue';

const route = useRoute();
const kw = useKeywordStore();
const filters = useFiltersStore();

const keyword = computed(() => String(route.params.kw ?? ''));

onMounted(() => keyword.value && kw.load(keyword.value));
watch(keyword, (k) => k && kw.load(k));
watch(() => [filters.geo, filters.range], () => keyword.value && kw.load(keyword.value));

const anomalies = computed(() => {
  const items = kw.detail?.data.rising_queries ?? [];
  return items.filter((q) => (q.growth_pct ?? 0) > 250).slice(0, 3)
    .map((q) => ({ ts: new Date().toISOString(), label: q.query }));
});

// Source chips only for providers that actually contributed rows to a panel (and none for an empty panel).
type Src = NonNullable<typeof kw.history>['meta']['sources'];
function only(sources: Src | undefined, names: Iterable<string | undefined>): Src {
  const set = new Set([...names].filter((n): n is string => !!n));
  return (sources ?? []).filter((x) => set.has(x.provider));
}
const historyProviders = computed(() => (kw.history?.data.series ?? []).map((x) => x.provider));
const MIN_POINTS = 2;
const historyPoints = computed(() => Math.max(0, ...(kw.history?.data.series ?? []).map((x) => x.points.length)));
const comparable = computed(() => (kw.compare?.data.series ?? []).some((x) => x.points.length >= MIN_POINTS));
const stats = computed(() => kw.detail?.data.summary_stats ?? {});
</script>

<template>
  <div class="space-y-5">
    <div class="flex flex-wrap items-end justify-between gap-3">
      <div>
        <h1 class="text-2xl font-black gradient-text">{{ keyword }}</h1>
        <div v-if="kw.detail" class="flex flex-wrap gap-1.5 mt-2">
          <span v-for="p in kw.detail.data.providers ?? []" :key="p"
            class="badge bg-white/10 text-white/60 border border-white/10">{{ p }}</span>
        </div>
      </div>
      <PeriodSelector />
    </div>

    <EmptyState v-if="kw.loading" loading />
    <EmptyState v-else-if="kw.error" :error="kw.error" />

    <template v-else>
      <div class="grid gap-4 grid-cols-2 lg:grid-cols-4">
        <div class="glass-card !p-4">
          <div class="text-xs font-bold text-white/40 uppercase tracking-wider">Score</div>
          <div class="text-2xl font-black mt-1">{{ stats.score ?? '-' }}</div>
        </div>
        <div class="glass-card !p-4">
          <div class="text-xs font-bold text-white/40 uppercase tracking-wider">Growth</div>
          <div class="text-2xl font-black mt-1"
            :class="Number(stats.growth_pct) >= 0 ? 'text-emerald-400' : 'text-red-400'">
            {{ stats.growth_pct !== undefined && stats.growth_pct !== null ? `${Number(stats.growth_pct) > 0 ? '+' : ''}${stats.growth_pct}%` : '-' }}
          </div>
        </div>
        <div class="glass-card !p-4">
          <div class="text-xs font-bold text-white/40 uppercase tracking-wider">Rank</div>
          <div class="text-2xl font-black mt-1">{{ stats.rank ? `#${stats.rank}` : '-' }}</div>
        </div>
        <div class="glass-card !p-4">
          <div class="text-xs font-bold text-white/40 uppercase tracking-wider">Series</div>
          <div class="flex gap-1 mt-2">
            <MetricBadge v-for="t in [...new Set((kw.history?.data.series ?? []).map(s => s.metric_type))]" :key="t" :type="t" />
          </div>
        </div>
      </div>

      <SectionCard title="Interest over time" subtitle="Per-provider history" :sources="only(kw.history?.meta.sources, historyProviders)">
        <p v-if="historyPoints === 1" class="text-xs text-white/50 mb-2" role="status">
          Only one data point has been collected so far. A trend line needs at least two, so it will fill in as collection continues.
        </p>
        <GrowthChart :series="kw.history?.data.series ?? []" :anomalies="anomalies" />
      </SectionCard>

      <div class="grid gap-5 lg:grid-cols-2">
        <SectionCard title="Compare" subtitle="Normalised 0-100 against related topics" :sources="comparable ? only(kw.history?.meta.sources, historyProviders) : []" collapsible>
          <div v-if="!comparable" class="text-sm text-white/40 text-center py-6" role="status">
            Not enough history yet to compare: each topic needs at least two data points.
          </div>
          <CompareChart v-else :series="kw.compare?.data.series ?? []" />
        </SectionCard>

        <SectionCard title="Geographic interest" subtitle="Where this topic is searched" :sources="kw.detail?.data.geo_breakdown?.length ? only(kw.detail?.meta.sources, ['google_trends', 'google_trends_interest']) : []" collapsible>
          <GeoChart :breakdown="kw.detail?.data.geo_breakdown ?? []" />
        </SectionCard>
      </div>

      <div class="grid gap-5 lg:grid-cols-2">
        <SectionCard title="Related topics">
          <EmptyState v-if="!kw.detail?.data.related?.length" />
          <ul v-else class="space-y-1">
            <li v-for="r in kw.detail.data.related ?? []" :key="r.slug">
              <router-link :to="{ name: 'keyword', params: { kw: r.topic } }"
                class="flex items-center justify-between py-1.5 group">
                <span class="text-sm font-bold group-hover:text-payflo-pink transition-colors">{{ r.topic }}</span>
                <span v-if="r.score !== undefined" class="text-xs text-white/40">{{ Math.round(r.score) }}</span>
              </router-link>
            </li>
          </ul>
        </SectionCard>

        <SectionCard title="Rising queries" :sources="kw.detail?.data.rising_queries?.length ? only(kw.detail?.meta.sources, ['google_trends_interest']) : []">
          <EmptyState v-if="!kw.detail?.data.rising_queries?.length" />
          <ul v-else class="space-y-1">
            <li v-for="q in kw.detail.data.rising_queries ?? []" :key="q.query"
              class="flex items-center justify-between py-1.5">
              <span class="text-sm">{{ q.query }}</span>
              <span class="text-xs font-black text-emerald-400">+{{ Math.round(q.growth_pct ?? 0) }}%</span>
            </li>
          </ul>
        </SectionCard>
      </div>

      <div class="grid gap-5 lg:grid-cols-2">
        <SectionCard title="News" :sources="only(kw.news?.meta.sources, (kw.news?.data ?? []).map((a) => a.provider))" collapsible>
          <EmptyState v-if="!kw.news?.data?.length" />
          <ul v-else class="space-y-3">
            <li v-for="a in (kw.news.data ?? []).slice(0, 6)" :key="a.id">
              <a :href="a.url" target="_blank" rel="noopener"
                class="text-sm font-bold hover:text-payflo-pink transition-colors leading-snug block">{{ a.title }}</a>
              <div class="text-xs text-white/40 mt-0.5">{{ a.source ?? 'unknown source' }}</div>
            </li>
          </ul>
        </SectionCard>

        <SectionCard title="Questions" :sources="only(kw.questions?.meta.sources, (kw.questions?.data ?? []).map((q) => q.provider))" collapsible>
          <EmptyState v-if="!kw.questions?.data?.length" />
          <ul v-else class="space-y-2">
            <li v-for="(q, i) in (kw.questions.data ?? []).slice(0, 8)" :key="i" class="text-sm text-white/80">{{ q.text }}</li>
          </ul>
        </SectionCard>
      </div>
    </template>
  </div>
</template>
