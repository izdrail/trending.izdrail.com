<script setup lang="ts">
import { onMounted, ref, watch } from 'vue';
import { api, qs } from '../api/client';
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
interface TitlesResponse { data: { total: number; items: TitleItem[] } }
interface SourcesResponse { data: SourceCount[] }

const COLUMNS = [
  { key: 'title', label: 'Title' },
  { key: 'source', label: 'Source' },
  { key: 'category', label: 'Category' },
  { key: 'keyword', label: 'Keyword' },
  { key: 'provider', label: 'Provider' },
  { key: 'published', label: 'Published' },
] as const;
type SortKey = (typeof COLUMNS)[number]['key'];

const items = ref<TitleItem[]>([]);
const total = ref(0);
const sources = ref<SourceCount[]>([]);
const source = ref('');
const q = ref('');
const sort = ref<SortKey>('published');
const direction = ref<'asc' | 'desc'>('desc');
const loading = ref(true);
const error = ref<string | null>(null);

async function load() {
  loading.value = true;
  error.value = null;
  try {
    const res = await api.get<TitlesResponse>(
      `/api/v2/news/titles${qs({ q: q.value, source: source.value, sort: sort.value, direction: direction.value, limit: 500 })}`,
    );
    items.value = res.data.items;
    total.value = res.data.total;
  } catch (e) {
    error.value = e instanceof Error ? e.message : 'failed to load titles';
  } finally {
    loading.value = false;
  }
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
watch([q, source], () => {
  clearTimeout(debounce);
  debounce = setTimeout(load, 250);
});

onMounted(() => {
  load();
  api.get<SourcesResponse>('/api/v2/news/titles/sources')
    .then((res) => { sources.value = res.data; })
    .catch(() => { /* filter keeps the "all sources" option only */ });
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
      <select v-model="source" class="input max-w-xs">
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
    </div>
    <p class="text-xs text-white/40">Showing {{ items.length }} of {{ total }} titles</p>
  </div>
</template>
