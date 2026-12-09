<script setup lang="ts">
import { ref, onMounted, onBeforeUnmount, watch, nextTick } from 'vue';
import { useFiltersStore } from '../../stores/traffic-filters';
import { api } from '../../api/client';

// Pages of 100 load as you scroll; the server caps a page at 200.
const PAGE_SIZE = 100;

const filters = useFiltersStore();
const rows = ref<any[]>([]);
const total = ref(0);
const ideas = ref<any[]>([]);
const ideasTotal = ref(0);
const loading = ref(true);
const loadingMore = ref(false);
const loadError = ref('');
const generating = ref(false);
const aiEnabled = ref(false);
const tab = ref<'insights' | 'ideas'>('insights');
const sentinel = ref<HTMLElement | null>(null);
let observer: IntersectionObserver | null = null;
let epoch = 0; // bumps on reset so late responses from an older run are dropped

const hasMore = () => tab.value === 'insights' ? rows.value.length < total.value : ideas.value.length < ideasTotal.value;

async function fetchPage(kind: 'insights' | 'ideas', offsetRows: number) {
  const page = Math.floor(offsetRows / PAGE_SIZE) + 1;
  const path = kind === 'insights' ? '/api/v2/traffic/insights' : '/api/v2/traffic/insights/content-ideas';
  return api.get<any>(`${path}?page=${page}&pageSize=${PAGE_SIZE}`);
}

/** First page of both lists (also used after Generate). */
async function load() {
  const run = ++epoch;
  loading.value = true; loadError.value = '';
  try {
    const [data, ci] = await Promise.all([fetchPage('insights', 0), fetchPage('ideas', 0)]);
    if (run !== epoch) return;
    rows.value = data.rows; total.value = data.total;
    ideas.value = ci.rows; ideasTotal.value = ci.total;
  } catch (e: any) {
    if (run === epoch) loadError.value = e?.message ?? 'Could not load insights';
  }
  if (run === epoch) loading.value = false;
  await nextTick();
  maybeLoadMore();
}

async function loadMore() {
  if (loading.value || loadingMore.value || !hasMore()) return;
  const run = epoch, kind = tab.value;
  loadingMore.value = true; loadError.value = '';
  try {
    const list = kind === 'insights' ? rows : ideas;
    const data = await fetchPage(kind, list.value.length);
    if (run !== epoch) return;
    const have = new Set(list.value.map((r: any) => r.id));
    list.value = list.value.concat(data.rows.filter((r: any) => !have.has(r.id)));
    if (kind === 'insights') total.value = data.total; else ideasTotal.value = data.total;
    if (!data.rows.length) { if (kind === 'insights') total.value = list.value.length; else ideasTotal.value = list.value.length; }
  } catch (e: any) {
    loadError.value = e?.message ?? 'Could not load more';
    loadingMore.value = false;
    return;
  }
  loadingMore.value = false;
  await nextTick();
  maybeLoadMore();
}

/** If the sentinel is still on screen after a load (tall viewport), keep going. */
function maybeLoadMore() {
  const el = sentinel.value;
  if (el && !loadError.value && el.getBoundingClientRect().top < window.innerHeight + 200) loadMore();
}

async function generate() {
  generating.value = true;
  const res = await api.post<any>(`/api/v2/traffic/insights/generate?preset=${filters.preset}`);
  aiEnabled.value = res.ai;
  await load();
  generating.value = false;
}

onMounted(async () => {
  observer = new IntersectionObserver((entries) => { if (entries.some((e) => e.isIntersecting)) loadMore(); }, { rootMargin: '400px' });
  if (!filters.loaded) await filters.load();
  await load();
});
onBeforeUnmount(() => observer?.disconnect());
watch(sentinel, (el, old) => { if (old) observer?.unobserve(old); if (el) observer?.observe(el); });
watch(tab, async () => { await nextTick(); maybeLoadMore(); });

const CONF: Record<string, string> = {
  observed: 'bg-emerald-500/15 text-emerald-300',
  likely: 'bg-amber-500/15 text-amber-300',
  'insufficient-data': 'bg-white/10 text-white/50',
};
const SEV: Record<string, string> = {
  high: 'bg-rose-500/20 text-rose-300',
  medium: 'bg-amber-500/20 text-amber-300',
  low: 'bg-white/10 text-white/60',
};
const KIND: Record<string, string> = {
  page2: 'Page 2 push', low_ctr: 'Low CTR', rising: 'Rising query', gap: 'Content gap', bing: 'Bing only',
};
</script>

<template>
  <div class="space-y-6">
    <div class="flex items-center justify-between flex-wrap gap-3">
      <h1 class="text-2xl font-black">AI Insights</h1>
      <button class="btn-primary" :disabled="generating" @click="generate">
        {{ generating ? 'Analysing…' : 'Generate insights' }}
      </button>
    </div>
    <p class="text-xs text-white/50">
      Every insight is grounded in stored Search Console, Bing and GA4 data, sorted by priority, and carries its figures.
      AI wording is optional and is discarded if it adds numbers that are not in the data.
    </p>

    <div class="flex gap-2" role="tablist">
      <button role="tab" class="btn-secondary !px-4" :class="tab === 'insights' ? '!bg-white/15' : ''" @click="tab = 'insights'">Insights ({{ total }})</button>
      <button role="tab" class="btn-secondary !px-4" :class="tab === 'ideas' ? '!bg-white/15' : ''" @click="tab = 'ideas'">Content ideas ({{ ideasTotal }})</button>
    </div>

    <div v-if="loading" class="glass-card text-white/40 text-sm">Loading…</div>

    <template v-else-if="tab === 'insights'">
      <div v-if="!rows.length" class="glass-card text-white/40 text-sm" role="status">
        No insights yet. Generate them for the current period.
      </div>
      <div v-else class="space-y-3">
        <article v-for="i in rows" :key="i.id" class="glass-card !p-5">
          <div class="flex items-center gap-2 flex-wrap">
            <span class="badge uppercase" :class="SEV[i.severity] ?? SEV.low">{{ i.severity }}</span>
            <span class="badge bg-payflo-purple/20 text-payflo-pink">{{ i.kind }}</span>
            <span class="badge" :class="CONF[i.confidence] ?? ''">{{ i.confidence }}</span>
            <span class="badge bg-white/10 text-white/50">{{ i.source === 'ai' ? 'AI-written' : 'rules-based' }}</span>
            <span class="text-xs text-white/30 ml-auto">{{ i.created_at }}</span>
          </div>
          <h2 class="font-bold mt-2">{{ i.title }}</h2>
          <p class="text-sm text-white/70 mt-1">{{ i.body }}</p>
          <details class="mt-2 text-xs text-white/50">
            <summary class="cursor-pointer hover:text-white">Supporting figures · {{ i.comparison }}</summary>
            <pre class="mt-1 bg-black/30 rounded-lg p-3 overflow-x-auto">{{ i.figures }}</pre>
          </details>
          <router-link v-if="i.link" :to="i.link" class="text-sm text-payflo-pink font-bold hover:underline mt-2 inline-block">Open {{ i.website_domain ?? 'related' }} →</router-link>
        </article>
      </div>
      <div v-if="rows.length" ref="sentinel" class="py-4 text-center text-xs text-white/40" role="status">
        <span v-if="loadingMore">Loading more…</span>
        <span v-else-if="loadError"><button class="btn-secondary" @click="loadMore">Retry</button> {{ loadError }}</span>
        <span v-else-if="rows.length < total">Scroll for more</span>
        <span v-else>All {{ total }} insights loaded</span>
      </div>
    </template>

    <template v-else>
      <div v-if="!ideas.length" class="glass-card text-white/40 text-sm" role="status">
        No content ideas yet. Generate insights to build them from your Search Console and Bing queries.
      </div>
      <div v-else class="space-y-3">
        <article v-for="c in ideas" :key="c.id" class="glass-card !p-5">
          <div class="flex items-center gap-2 flex-wrap">
            <span class="badge uppercase" :class="SEV[c.priority] ?? SEV.low">{{ c.priority }}</span>
            <span class="badge bg-payflo-purple/20 text-payflo-pink">{{ KIND[c.kind] ?? c.kind }}</span>
            <span class="badge bg-white/10 text-white/50">{{ c.source === 'ai' ? 'AI-worded' : 'rules-based' }}</span>
            <span class="text-xs text-white/40">{{ c.website_domain }}</span>
          </div>
          <h2 class="font-bold mt-2">{{ c.title }}</h2>
          <p class="text-sm text-white/70 mt-1">Target query: <span class="font-semibold">{{ c.target_query }}</span></p>
          <p class="text-xs text-white/50 mt-1">
            {{ c.impressions.toLocaleString() }} impressions · {{ c.clicks.toLocaleString() }} clicks<span v-if="c.position != null"> · position {{ c.position }}</span>
          </p>
          <p class="text-sm text-white/60 mt-1">{{ c.evidence }}</p>
          <router-link v-if="c.link" :to="c.link" class="text-sm text-payflo-pink font-bold hover:underline mt-2 inline-block">See {{ c.website_domain }} keywords →</router-link>
        </article>
      </div>
      <div v-if="ideas.length" ref="sentinel" class="py-4 text-center text-xs text-white/40" role="status">
        <span v-if="loadingMore">Loading more…</span>
        <span v-else-if="loadError"><button class="btn-secondary" @click="loadMore">Retry</button> {{ loadError }}</span>
        <span v-else-if="ideas.length < ideasTotal">Scroll for more</span>
        <span v-else>All {{ ideasTotal }} ideas loaded</span>
      </div>
    </template>
  </div>
</template>
