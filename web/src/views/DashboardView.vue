<script setup lang="ts">
import { onMounted, watch } from 'vue';
import { useDashboardStore } from '../stores/dashboard';
import { useFiltersStore } from '../stores/filters';
import { useWatchlistStore } from '../stores/watchlist';
import SectionCard from '../components/SectionCard.vue';
import EmptyState from '../components/EmptyState.vue';
import TrendingList from '../components/TrendingList.vue';
import FreshnessBadge from '../components/FreshnessBadge.vue';
import RisingDecliningChart from '../components/charts/RisingDecliningChart.vue';
import CategoryTreemap from '../components/charts/CategoryTreemap.vue';
import NewsVolumeChart from '../components/charts/NewsVolumeChart.vue';

const d = useDashboardStore();
const filters = useFiltersStore();
const w = useWatchlistStore();

onMounted(() => { d.loadAll(); w.load(); });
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

    <div class="grid gap-5 lg:grid-cols-2">
      <SectionCard title="AI daily briefing" subtitle="Generated once a day on the local AI (Ollama)">
        <EmptyState v-if="d.briefing.loading || d.briefing.error || !d.briefing.env?.data"
          :loading="d.briefing.loading" :error="d.briefing.error"
          message="No briefing yet. It is generated once a day after the morning collection run." />
        <div v-else>
          <p class="text-sm text-white/80 leading-relaxed whitespace-pre-line">{{ d.briefing.env.data.text }}</p>
          <div class="text-xs text-white/40 mt-2">
            generated {{ ago(d.briefing.env.data.generated_at ?? null) }}
            <span v-if="d.briefing.env.data.llm_status !== 'ok'"> · fallback summary ({{ d.briefing.env.data.llm_status }})</span>
          </div>
          <div v-if="d.briefing.env.data.rising?.length" class="flex flex-wrap gap-1.5 mt-3">
            <router-link v-for="r in d.briefing.env.data.rising" :key="r.slug"
              :to="{ name: 'keyword', params: { kw: r.topic } }"
              class="badge bg-payflo-purple/20 text-payflo-purple border border-payflo-purple/30 hover:bg-payflo-purple/30 transition-colors">
              {{ r.topic }}<span v-if="r.growth_pct != null">&nbsp;+{{ r.growth_pct }}%</span>
            </router-link>
          </div>
        </div>
      </SectionCard>

      <SectionCard title="Watchlist & alerts" subtitle="Spike notifications for the keywords you watch">
        <form class="flex gap-2 mb-3" @submit.prevent="w.add()">
          <input v-model="w.newKeyword" type="text" maxlength="80" placeholder="Watch a keyword..."
            class="flex-1 min-w-0 bg-white/5 border border-white/10 rounded-lg px-3 py-1.5 text-sm text-white/90 placeholder-white/30 focus:outline-none focus:border-payflo-purple/50" />
          <button type="submit"
            class="px-3 py-1.5 rounded-lg text-sm font-bold bg-payflo-purple/80 hover:bg-payflo-purple transition-colors">Watch</button>
        </form>
        <div v-if="w.error" class="text-xs text-red-400 mb-2">{{ w.error }}</div>
        <div v-if="w.items?.data?.length" class="flex flex-wrap gap-1.5 mb-3">
          <span v-for="k in w.items.data" :key="k.slug"
            class="badge bg-white/10 text-white/70 border border-white/10 inline-flex items-center gap-1.5">
            <router-link :to="{ name: 'keyword', params: { kw: k.keyword } }" class="hover:text-payflo-pink transition-colors">{{ k.keyword }}</router-link>
            <button type="button" class="text-white/40 hover:text-red-400 transition-colors" title="Stop watching"
              @click="w.remove(k.keyword)">&times;</button>
          </span>
        </div>
        <p v-else-if="!w.loading" class="text-xs text-white/40 mb-3">Nothing watched yet. Watched keywords are collected every run and scanned for spikes.</p>
        <div v-if="w.alerts?.data" class="border-t border-white/10 pt-3">
          <div class="flex items-center justify-between mb-2">
            <span class="text-xs font-bold text-white/60">
              Alerts<span v-if="w.alerts.data.unread"> · {{ w.alerts.data.unread }} unread</span>
            </span>
            <div class="flex items-center gap-3">
              <a href="/api/v2/digest?format=markdown" target="_blank" rel="noopener"
                class="text-xs text-white/40 hover:text-payflo-pink transition-colors">Daily digest</a>
              <button v-if="w.alerts.data.unread" type="button"
                class="text-xs text-white/40 hover:text-payflo-pink transition-colors" @click="w.markAllRead()">Mark all read</button>
            </div>
          </div>
          <EmptyState v-if="!w.alerts.data.items.length" message="No alerts. A spike on a watched keyword shows up here." />
          <ul v-else class="space-y-2">
            <li v-for="a in w.alerts.data.items.slice(0, 6)" :key="a.id" class="flex items-start gap-2">
              <span class="badge shrink-0 mt-0.5 border"
                :class="a.read ? 'bg-white/5 text-white/40 border-white/10' : 'bg-payflo-pink/20 text-payflo-pink border-payflo-pink/30'">
                {{ a.kind }}
              </span>
              <div class="min-w-0">
                <router-link :to="{ name: 'keyword', params: { kw: a.keyword } }"
                  class="text-sm hover:text-payflo-pink transition-colors" :class="a.read ? 'text-white/50' : 'text-white/90'">
                  {{ a.message }}
                </router-link>
                <div class="text-xs text-white/30">{{ ago(a.detected_at) }}</div>
              </div>
            </li>
          </ul>
        </div>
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
