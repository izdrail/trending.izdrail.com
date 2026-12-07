<script setup lang="ts">
import { computed, onMounted, ref } from 'vue';
import { useRoute, useRouter } from 'vue-router';
import { api, ApiError } from '../api/client';
import EmptyState from '../components/EmptyState.vue';

interface NewsItem {
  id: number;
  title: string;
  url: string;
  source: string | null;
  published_at: string | null;
  provider: string;
  cluster_size: number;
  publishers: string[];
}
interface LiveReport {
  ran: boolean;
  cached?: boolean;
  new?: number;
  fetched?: number;
  stored?: number;
  sources?: Record<string, string>;
}
interface NewsResponse { data: NewsItem[]; meta: { live?: LiveReport; count: number } }

const RANGES = [
  { value: '24h', label: 'Last 24 hours' },
  { value: '7d', label: 'Last 7 days' },
  { value: '30d', label: 'Last 30 days' },
  { value: '90d', label: 'Last 90 days' },
  { value: '12m', label: 'Last 12 months' },
];

const route = useRoute();
const router = useRouter();
const keyword = ref(typeof route.query.q === 'string' ? route.query.q : '');
const range = ref(typeof route.query.range === 'string' && RANGES.some((r) => r.value === route.query.range) ? route.query.range : '7d');
const sort = ref<'latest' | 'trending'>(route.query.sort === 'trending' ? 'trending' : 'latest');
const items = ref<NewsItem[]>([]);
const live = ref<LiveReport | null>(null);
const searched = ref('');
const loading = ref(false);
const error = ref<string | null>(null);
let generation = 0;

async function search() {
  const q = keyword.value.trim();
  if (!q) return;
  const gen = ++generation;
  loading.value = true;
  error.value = null;
  router.replace({ query: { q, range: range.value, sort: sort.value } });
  try {
    const res = await api.post<NewsResponse>('/api/v2/news/search', { q, range: range.value, sort: sort.value, limit: 50 });
    if (gen !== generation) return;
    items.value = res.data;
    live.value = res.meta.live ?? null;
    searched.value = q;
  } catch (e) {
    if (gen !== generation) return;
    items.value = [];
    live.value = null;
    error.value = e instanceof ApiError && e.status === 429
      ? 'Too many live searches right now. Wait a minute and try again.'
      : e instanceof Error ? e.message : 'search failed';
  } finally {
    if (gen === generation) loading.value = false;
  }
}

const sourceNote = computed(() => {
  const l = live.value;
  if (!l || !l.ran) return '';
  const failed = Object.entries(l.sources ?? {}).filter(([, v]) => v.startsWith('error')).map(([k]) => k.replace('_', ' '));
  const fresh = `Fetched live: ${l.new ?? 0} new link${l.new === 1 ? '' : 's'}.`;
  return failed.length ? `${fresh} ${failed.join(' and ')} did not answer, showing what we have.` : fresh;
});

function ago(iso: string | null): string {
  if (!iso) return '';
  const mins = Math.max(0, Math.round((Date.now() - new Date(iso).getTime()) / 60000));
  if (mins < 60) return `${mins} min ago`;
  if (mins < 60 * 48) return `${Math.round(mins / 60)} h ago`;
  return iso.slice(0, 10);
}

onMounted(() => { if (keyword.value.trim()) search(); });
</script>

<template>
  <div class="space-y-5">
    <h1 class="text-xl font-black gradient-text">News search</h1>

    <form class="flex flex-wrap items-center gap-3" role="search" @submit.prevent="search">
      <input v-model="keyword" type="search" class="input flex-1 min-w-[14rem]" maxlength="120"
             placeholder="Search news by keyword..." aria-label="News keyword" autofocus />
      <select v-model="range" class="input max-w-[11rem]" aria-label="Time range">
        <option v-for="r in RANGES" :key="r.value" :value="r.value">{{ r.label }}</option>
      </select>
      <select v-model="sort" class="input max-w-[10rem]" aria-label="Sort order">
        <option value="latest">Latest</option>
        <option value="trending">Most covered</option>
      </select>
      <button type="submit" class="btn btn-primary" :disabled="loading || !keyword.trim()">
        {{ loading ? 'Searching...' : 'Search' }}
      </button>
    </form>

    <p v-if="sourceNote && !loading" class="text-xs text-white/50" data-testid="news-live-note">{{ sourceNote }}</p>

    <div class="glass-card !p-0">
      <EmptyState v-if="loading" loading />
      <EmptyState v-else-if="error" :error="error" />
      <EmptyState v-else-if="!searched" message="Type a keyword to search the news." />
      <EmptyState v-else-if="!items.length" :message="`No news found for &quot;${searched}&quot; in this range. Try a broader keyword or a longer range.`" />
      <ul v-else class="divide-y divide-white/10" data-testid="news-results">
        <li v-for="item in items" :key="item.id" class="px-4 py-3 hover:bg-white/5">
          <a :href="item.url" target="_blank" rel="noopener"
             class="font-semibold hover:text-payflo-pink transition-colors">{{ item.title }}</a>
          <div class="mt-1 text-xs text-white/50 flex flex-wrap gap-x-3">
            <span>{{ item.source || item.provider }}</span>
            <span v-if="item.published_at" :title="item.published_at">{{ ago(item.published_at) }}</span>
            <span v-if="item.publishers.length > 1">{{ item.publishers.length }} publishers covered this</span>
          </div>
        </li>
      </ul>
    </div>
    <p v-if="searched && items.length && !loading" class="text-xs text-white/40">
      {{ items.length }} stories for "{{ searched }}"
    </p>
  </div>
</template>
