<script setup lang="ts">
import { nextTick, onBeforeUnmount, onMounted, ref, watch } from 'vue';
import { api, qs } from '../api/client';
import { shortsApi } from '../api/shorts';
import EmptyState from '../components/EmptyState.vue';

interface TitleItem {
  id: number;
  title: string;
  url: string;
  source: string | null;
  category: string | null;
  keyword: string | null;
  provider: string;
  published_at: string | null;
}
interface SourceCount { source: string; articles: number; }
interface CategoryCount { category: string; articles: number; }
interface TitlesResponse { data: { total: number; items: TitleItem[] } }
interface SourcesResponse { data: SourceCount[] }
interface CategoriesResponse { data: CategoryCount[] }

const COLUMNS = [
  { key: 'title', label: 'Title' },
  { key: 'source', label: 'Source' },
  { key: 'category', label: 'Category' },
  { key: 'keyword', label: 'Keyword' },
  { key: 'provider', label: 'Provider' },
  { key: 'published', label: 'Published' },
] as const;
type SortKey = (typeof COLUMNS)[number]['key'];

const PAGE = 100;
const items = ref<TitleItem[]>([]);
const total = ref(0);
const sources = ref<SourceCount[]>([]);
const categories = ref<CategoryCount[]>([]);
const source = ref('');
const shortsEnabled = ref(false);
const category = ref('');
const q = ref('');
const sort = ref<SortKey>('published');
const direction = ref<'asc' | 'desc'>('desc');
const loading = ref(true);
const loadingMore = ref(false);
const error = ref<string | null>(null);
const sentinel = ref<HTMLElement | null>(null);
let observer: IntersectionObserver | undefined;
let generation = 0;

function url(offset: number): string {
  return `/api/v2/news/titles${qs({
    q: q.value, source: source.value, category: category.value,
    sort: sort.value, direction: direction.value, limit: PAGE, offset,
  })}`;
}

// Fresh load: reset the list and fetch page one.
async function load() {
  const gen = ++generation;
  loading.value = true;
  error.value = null;
  try {
    const res = await api.get<TitlesResponse>(url(0));
    if (gen !== generation) return;
    items.value = res.data.items;
    total.value = res.data.total;
  } catch (e) {
    if (gen !== generation) return;
    error.value = e instanceof Error ? e.message : 'failed to load titles';
  } finally {
    if (gen === generation) loading.value = false;
  }
  await nextTick();
  fillViewport();
}

// Infinite scroll: append the next page while the sentinel is visible.
async function loadMore() {
  if (loading.value || loadingMore.value || error.value || items.value.length >= total.value) return;
  const gen = generation;
  loadingMore.value = true;
  try {
    const res = await api.get<TitlesResponse>(url(items.value.length));
    if (gen !== generation) return;
    const seen = new Set(items.value.map((i) => i.id));
    items.value = items.value.concat(res.data.items.filter((i) => !seen.has(i.id)));
    total.value = res.data.total;
  } catch (e) {
    if (gen === generation) error.value = e instanceof Error ? e.message : 'failed to load more titles';
  } finally {
    loadingMore.value = false;
  }
  await nextTick();
  fillViewport();
}

// If the sentinel is still on screen after a page lands (tall window), keep loading.
function fillViewport() {
  const el = sentinel.value;
  if (el && el.getBoundingClientRect().top < window.innerHeight + 300) loadMore();
}

function sortBy(key: SortKey) {
  if (sort.value === key) {
    direction.value = direction.value === 'asc' ? 'desc' : 'asc';
  } else {
    sort.value = key;
    direction.value = key === 'published' ? 'desc' : 'asc';
  }
  load();
}

let debounce: ReturnType<typeof setTimeout> | undefined;
watch([q, source, category], () => {
  clearTimeout(debounce);
  debounce = setTimeout(load, 250);
});

onMounted(() => {
  load();
  void shortsApi.capabilities().then(({ configured }) => { shortsEnabled.value = configured; }).catch(() => {});
  api.get<SourcesResponse>('/api/v2/news/titles/sources')
    .then((res) => { sources.value = res.data; })
    .catch(() => { /* filter keeps the "all sources" option only */ });
  api.get<CategoriesResponse>('/api/v2/news/titles/categories')
    .then((res) => { categories.value = res.data; })
    .catch(() => { /* filter keeps the "all categories" option only */ });
  observer = new IntersectionObserver((entries) => {
    if (entries.some((e) => e.isIntersecting)) loadMore();
  }, { rootMargin: '300px' });
  watch(sentinel, (el, prev) => {
    if (prev) observer?.unobserve(prev);
    if (el) observer?.observe(el);
  }, { immediate: true });
});

onBeforeUnmount(() => {
  observer?.disconnect();
  clearTimeout(debounce);
});

function fmt(iso: string | null): string {
  return iso ? iso.slice(0, 16).replace('T', ' ') : '';
}
</script>

<template>
  <div class="space-y-5">
    <div class="flex flex-wrap items-center gap-3">
      <h1 class="text-xl font-black gradient-text mr-auto">All titles</h1>
      <input v-model="q" type="search" class="input max-w-xs" placeholder="Search titles..." />
      <select v-model="category" class="input max-w-xs" aria-label="Category filter">
        <option value="">All categories</option>
        <option v-for="c in categories" :key="c.category" :value="c.category">{{ c.category }} ({{ c.articles }})</option>
      </select>
      <select v-model="source" class="input max-w-xs" aria-label="Source filter">
        <option value="">All sources</option>
        <option v-for="s in sources" :key="s.source" :value="s.source">{{ s.source }} ({{ s.articles }})</option>
      </select>
    </div>

    <div class="glass-card !p-0 overflow-x-auto">
      <table class="w-full">
        <thead>
          <tr>
            <th v-for="col in COLUMNS" :key="col.key" class="th cursor-pointer select-none hover:text-white"
                @click="sortBy(col.key)">
              {{ col.label }}
              <span v-if="sort === col.key && direction === 'asc'">&#9650;</span><span v-else-if="sort === col.key">&#9660;</span>
            </th>
          </tr>
        </thead>
        <tbody v-if="!loading && !error">
          <tr v-for="item in items" :key="item.id" class="hover:bg-white/5">
            <td class="td">
              <a :href="item.url" target="_blank" rel="noopener"
                 class="hover:text-payflo-pink transition-colors">{{ item.title }}</a>
              <router-link v-if="shortsEnabled" class="ml-2 text-xs text-payflo-pink hover:underline whitespace-nowrap"
                :to="{ name: 'news-article', params: { id: item.id }, query: { from: 'titles' }, hash: '#shorts-source' }"
                :aria-label="`Create Short from ${item.title}`">Create Short</router-link>
            </td>
            <td class="td text-white/70">{{ item.source }}</td>
            <td class="td text-white/70">{{ item.category }}</td>
            <td class="td text-white/70">{{ item.keyword }}</td>
            <td class="td text-white/70">{{ item.provider }}</td>
            <td class="td text-white/50 whitespace-nowrap">{{ fmt(item.published_at) }}</td>
          </tr>
        </tbody>
      </table>
      <EmptyState v-if="loading || error || !items.length" :loading="loading" :error="error"
                  message="No titles match this filter." />
      <div ref="sentinel" class="h-8 text-center text-xs text-white/40 py-2" data-testid="titles-sentinel">
        <span v-if="loadingMore">Loading more...</span>
        <span v-else-if="items.length && items.length >= total">End of list</span>
      </div>
    </div>
    <p class="text-xs text-white/40">Showing {{ items.length }} of {{ total }} titles</p>
  </div>
</template>
