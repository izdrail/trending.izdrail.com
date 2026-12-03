<script setup lang="ts">
import { onMounted, watch } from 'vue';
import { useDashboardStore } from '../stores/dashboard';
import { useFiltersStore } from '../stores/filters';
import SectionCard from '../components/SectionCard.vue';
import EmptyState from '../components/EmptyState.vue';
import TrendingList from '../components/TrendingList.vue';
import FreshnessBadge from '../components/FreshnessBadge.vue';
import RisingDecliningChart from '../components/charts/RisingDecliningChart.vue';
import CategoryTreemap from '../components/charts/CategoryTreemap.vue';
import NewsVolumeChart from '../components/charts/NewsVolumeChart.vue';

const d = useDashboardStore();
const filters = useFiltersStore();

onMounted(() => d.loadAll());
watch(() => [filters.geo, filters.category, filters.range], () => d.loadAll());

function ago(isoDate: string | null): string {
  if (!isoDate) return '';
  const mins = Math.max(0, Math.round((Date.now() - new Date(isoDate).getTime()) / 60000));
  if (mins < 60) return `${mins}m ago`;
  const h = Math.round(mins / 60);
  if (h < 24) return `${h}h ago`;
  return `${Math.round(h / 24)}d ago`;
}
</script>

<template>
  <div class="space-y-5">
    <div class="grid gap-5 lg:grid-cols-2">
      <SectionCard title="Trending now" subtitle="Cross-platform composite score"
        :sources="d.trending.env?.meta.sources">
        <EmptyState v-if="d.trending.loading || d.trending.error || !d.trending.env?.data.length"
          :loading="d.trending.loading" :error="d.trending.error" />
        <TrendingList v-else :items="d.trending.env.data" />
      </SectionCard>

      <SectionCard title="Rising vs declining" subtitle="Fastest movers in the selected period"
        :sources="d.rising.env?.meta.sources">
        <EmptyState v-if="d.rising.error" :error="d.rising.error" />
        <RisingDecliningChart v-else
          :rising="d.rising.env?.data ?? []" :declining="d.declining?.env?.data ?? []"
          :loading="d.rising.loading" />
      </SectionCard>
    </div>

    <div class="grid gap-5 lg:grid-cols-3">
      <SectionCard title="Breaking news" subtitle="Latest clustered coverage" :sources="d.news.env?.meta.sources">
        <EmptyState v-if="d.news.loading || d.news.error || !d.news.env?.data.length"
          :loading="d.news.loading" :error="d.news.error" />
        <ul v-else class="space-y-3">
          <li v-for="a in (d.news.env.data ?? []).slice(0, 6)" :key="a.id">
            <a :href="a.url" target="_blank" rel="noopener" class="text-sm font-bold hover:text-payflo-pink transition-colors leading-snug block">
              {{ a.title }}
            </a>
            <div class="text-xs text-white/40 mt-0.5">{{ a.source ?? 'unknown source' }} · {{ ago(a.published_at) }}</div>
          </li>
        </ul>
      </SectionCard>

      <SectionCard title="Questions people ask" subtitle="Autocomplete-style queries" :sources="d.questions.env?.meta.sources">
        <EmptyState v-if="d.questions.loading || d.questions.error || !d.questions.env?.data.length"
          :loading="d.questions.loading" :error="d.questions.error" />
        <ul v-else class="space-y-2">
          <li v-for="(q, i) in (d.questions.env.data ?? []).slice(0, 6)" :key="i">
            <router-link :to="{ name: 'keyword', params: { kw: q.keyword ?? q.text } }"
              class="text-sm text-white/80 hover:text-payflo-pink transition-colors">
              {{ q.text }}
            </router-link>
          </li>
        </ul>
      </SectionCard>

      <SectionCard title="Social pulse" subtitle="Community platforms" :sources="d.social.env?.meta.sources">
        <EmptyState v-if="d.social.loading || d.social.error || !d.social.env?.data.length"
          :loading="d.social.loading" :error="d.social.error" />
        <ul v-else class="space-y-3">
          <li v-for="(s, i) in (d.social.env.data ?? []).slice(0, 6)" :key="i" class="flex items-start gap-2">
            <span class="badge bg-white/10 text-white/60 border border-white/10 shrink-0 mt-0.5">{{ s.platform }}</span>
            <div class="min-w-0">
              <a v-if="s.url" :href="s.url" target="_blank" rel="noopener"
                class="text-sm font-bold hover:text-payflo-pink transition-colors leading-snug block line-clamp-2 break-words">{{ s.title }}</a>
              <span v-else class="text-sm font-bold block line-clamp-2 break-words">{{ s.title }}</span>
              <span v-if="(s.value ?? s.score) != null" class="text-xs text-white/40">{{ s.metric ?? 'score' }} {{ s.value ?? s.score }}</span>
            </div>
          </li>
        </ul>
      </SectionCard>
    </div>

    <div class="grid gap-5 lg:grid-cols-2">
      <SectionCard title="Categories" subtitle="Where the attention is" :sources="d.trending.env?.meta.sources">
        <EmptyState v-if="d.trending.error" :error="d.trending.error" />
        <CategoryTreemap v-else :items="d.trending.env?.data ?? []" :loading="d.trending.loading" />
      </SectionCard>

      <SectionCard title="News volume" subtitle="Coverage over the selected period" :sources="d.newsVolume.env?.meta.sources">
        <EmptyState v-if="d.newsVolume.error" :error="d.newsVolume.error" />
        <NewsVolumeChart v-else :points="d.newsVolume.env?.data.points ?? []" :loading="d.newsVolume.loading" />
      </SectionCard>
    </div>

    <SectionCard title="AI discovery" subtitle="Under-the-radar topics flagged by the local AI (Ollama)"
      :sources="d.discovery.env?.meta.sources" collapsible>
      <EmptyState v-if="d.discovery.loading || d.discovery.error || !d.discovery.env?.data.length"
        :loading="d.discovery.loading" :error="d.discovery.error"
        message="No discoveries yet. The AI analyst runs on collected data - check back soon." />
      <div v-else class="grid gap-3 md:grid-cols-3">
        <router-link v-for="item in d.discovery.env.data" :key="item.keyword"
          :to="{ name: 'keyword', params: { kw: item.keyword } }"
          class="glass-card !p-4 hover:border-payflo-purple/40 transition-colors block">
          <div class="text-sm font-black gradient-text">{{ item.keyword }}</div>
          <p class="text-xs text-white/60 mt-1.5 leading-relaxed">{{ item.reason }}</p>
        </router-link>
      </div>
    </SectionCard>

    <div class="text-center">
      <FreshnessBadge v-if="d.trending.env?.meta.sources" :sources="d.trending.env.meta.sources" />
    </div>
  </div>
</template>
