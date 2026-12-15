<script setup lang="ts">
import { computed, ref, watch } from 'vue';
import { useRoute, useRouter } from 'vue-router';
import { api, ApiError } from '../api/client';
import { shortsApi, type ShortsProject } from '../api/shorts';
import EmptyState from '../components/EmptyState.vue';

interface Article {
  id: number; title: string; summary: string | null; source: string | null;
  provider: string; category: string | null; url: string; published_at: string | null;
  shorts_source_review?: unknown;
  shorts_source_revision?: unknown;
}

const route = useRoute();
const router = useRouter();
const article = ref<Article | null>(null);
const loading = ref(true);
const canCreate = ref(false);
const busy = ref(false);
const error = ref<string | null>(null);
const creatingError = ref<string | null>(null);
const review = ref(false);
const summary = ref('');
const publisherUrl = ref('');
const publisherConfirmed = ref(false);
const stale = ref(false);
const existing = ref<Pick<ShortsProject, 'id' | 'status'> | null>(null);
let generation = 0;
let recoveryLookup = 0;

async function findExisting(id: number, run: number) {
  const lookup = ++recoveryLookup;
  try {
    const { project } = await shortsApi.existingForNews(id);
    if (run === generation && lookup === recoveryLookup) existing.value = project;
    return project;
  } catch { return null; }
}

const activeProject = computed(() => existing.value &&
  ['creating', 'queued', 'preparing', 'ready', 'rendering'].includes(existing.value.status));

function sourceMeta(item: Article | null) {
  const flags = item?.shorts_source_review;
  const revision = item?.shorts_source_revision;
  if (!flags || typeof flags !== 'object' || !('summary' in flags) || !('publisher_url' in flags)
      || typeof flags.summary !== 'boolean' || typeof flags.publisher_url !== 'boolean'
      || typeof revision !== 'string' || !/^[a-f0-9]{64}$/.test(revision)) return null;
  return { summary: flags.summary, publisherUrl: flags.publisher_url, revision };
}
const articleSource = computed(() => sourceMeta(article.value));

async function loadStory(id: unknown) {
  const run = ++generation;
  article.value = null;
  error.value = null;
  creatingError.value = null;
  review.value = false;
  summary.value = '';
  publisherUrl.value = '';
  publisherConfirmed.value = false;
  stale.value = false;
  existing.value = null;
  busy.value = false;
  canCreate.value = false;
  loading.value = true;
  const validId = Number(id);
  try {
    if (!Number.isSafeInteger(validId) || validId < 1) throw new Error('Article not found');
    const { article: found } = await api.get<{ article: Article }>(`/api/v2/news/articles/${validId}`);
    if (run !== generation) return;
    article.value = found;
    const missing = sourceMeta(found);
    if (!missing) return;  // Old/cached detail responses stay readable; no prepare with an unknown revision.
    summary.value = missing.summary ? '' : found.summary ?? '';
    publisherUrl.value = missing.publisherUrl ? '' : found.url;
    review.value = route.hash === '#shorts-source' && (missing.summary || missing.publisherUrl);
    void shortsApi.capabilities().then(({ configured }) => {
      if (run !== generation) return;
      canCreate.value = configured;
      if (configured) void findExisting(validId, run);
    }).catch(() => {});
  } catch (e) {
    if (run === generation) error.value = e instanceof Error ? e.message : 'Article could not be loaded';
  } finally {
    if (run === generation) loading.value = false;
  }
}

watch(() => route.params.id, loadStory, { immediate: true });

const original = computed(() => {
  try {
    const url = new URL(article.value?.url ?? '');
    return url.protocol === 'https:' && !url.username && !url.password ? url.href : null;
  } catch { return null; }
});

const needsReview = computed(() => Boolean(articleSource.value?.summary || articleSource.value?.publisherUrl));

function start() {
  if (needsReview.value) review.value = true;
  else void begin(false);
}

async function begin(withReview: boolean) {
  if (busy.value || stale.value || activeProject.value || !article.value || !articleSource.value || !canCreate.value
      || (needsReview.value && !withReview)) return;
  const run = generation;
  const id = article.value.id;
  const source_revision = articleSource.value.revision;
  const source_review = withReview ? { summary: summary.value.trim(), publisher_url: publisherUrl.value.trim(),
    publisher_confirmed: publisherConfirmed.value } : undefined;
  if (source_review && (!source_review.summary || !source_review.publisher_url)) {
    creatingError.value = 'Enter a summary and the original publisher URL before preparing the draft.';
    return;
  }
  if (source_review && !source_review.publisher_confirmed) {
    creatingError.value = 'Confirm the link and summary are for the original publisher’s story.';
    return;
  }
  busy.value = true;
  creatingError.value = null;
  try {
    const { project } = await shortsApi.createFromNews(id, { auto_render: false, source_revision, source_review });
    if (run === generation) await router.push({ name: 'shorts-detail', params: { id: project.id } });
  } catch (e) {
    if (run !== generation) return;
    stale.value = e instanceof ApiError && e.status === 412;
    const prior = e instanceof ApiError && e.status !== 409 && e.status < 500 ? null : await findExisting(id, run);
    if (run !== generation) return;
    creatingError.value = prior ? 'Trending found an existing Short for this story. Open it to see its status.'
      : e instanceof Error ? e.message : 'Could not prepare a Short. Check for an existing Short before trying again.';
  } finally { if (run === generation) busy.value = false; }
}
</script>

<template>
  <div class="space-y-4 max-w-4xl">
    <router-link v-if="route.query.from === 'titles'" :to="{ name: 'titles' }" class="btn">Back to titles</router-link>
    <router-link v-else :to="{ name: 'news', query: route.query }" class="btn">Back to news</router-link>
    <EmptyState v-if="loading" loading />
    <EmptyState v-else-if="!article" :error="error" />
    <article v-else class="glass-card space-y-5">
      <header class="space-y-2">
        <p class="text-sm text-white/60">{{ article.source || article.provider }}<template v-if="article.published_at"> · <time :datetime="article.published_at">{{ article.published_at.slice(0, 10) }}</time></template></p>
        <h1 class="text-2xl font-black">{{ article.title }}</h1>
      </header>
      <p v-if="article.summary" class="text-white/85 whitespace-pre-line">{{ article.summary }}</p>
      <p v-else class="text-white/60">No summary is stored for this article.</p>
      <p v-if="creatingError" role="alert" class="text-rose-300 text-sm">{{ creatingError }}</p>
      <div class="flex flex-wrap gap-2">
        <a v-if="original" :href="original" target="_blank" rel="noopener noreferrer" class="btn">{{ articleSource?.publisherUrl === false ? 'Read original article' : 'Open stored news link' }}</a>
        <router-link v-if="existing" :to="{ name: 'shorts-detail', params: { id: existing.id } }" class="btn">
          Open existing Short
        </router-link>
        <button v-if="stale" type="button" class="btn btn-primary" @click="loadStory(article.id)">Reload story</button>
        <button v-if="canCreate && !review && !stale && !activeProject" id="shorts-source" type="button" class="btn btn-primary" :disabled="busy" @click="start">
          {{ busy ? 'Preparing draft...' : 'Create Short' }}
        </button>
      </div>
      <form v-if="canCreate && review && !stale && !activeProject" id="shorts-source" class="space-y-4 border-t border-white/10 pt-4"
            aria-labelledby="shorts-review-title" @submit.prevent="begin(true)">
        <div class="space-y-1">
          <h2 id="shorts-review-title" class="text-lg font-bold">Review source for this Short</h2>
          <p class="text-sm text-white/70">Check the publisher's story and enter its original link and a short factual summary. The headline and date above stay as recorded in Trending. Your edits are saved only to this Short.</p>
        </div>
        <div class="space-y-1">
          <label for="shorts-publisher-link" class="block text-sm font-semibold">Original publisher URL</label>
          <input id="shorts-publisher-link" v-model="publisherUrl" type="url" class="input w-full" placeholder="https://publisher.example/article"
                 maxlength="1000" required :disabled="busy" @input="creatingError = null; publisherConfirmed = false" />
        </div>
        <div class="space-y-1">
          <label for="shorts-source-summary" class="block text-sm font-semibold">Article summary</label>
          <textarea id="shorts-source-summary" v-model="summary" class="input w-full" rows="4"
                    maxlength="1200" required :disabled="busy" @input="creatingError = null; publisherConfirmed = false" placeholder="Summarize the main facts from the source, without links." />
        </div>
        <label class="flex items-start gap-3 text-sm text-white/80">
          <input v-model="publisherConfirmed" type="checkbox" class="mt-1 shrink-0 accent-fuchsia-500" required :disabled="busy" />
          <span>I checked that this link and summary are for the original story<template v-if="article.source"> from {{ article.source }}</template>.</span>
        </label>
        <button type="submit" class="btn btn-primary" :disabled="busy">{{ busy ? 'Preparing draft...' : 'Prepare Short draft' }}</button>
      </form>
      <p v-if="canCreate" class="text-xs text-white/60">Uses AI-generated illustrations, not publisher photos. Review the draft and illustrations before rendering.</p>
    </article>
  </div>
</template>
