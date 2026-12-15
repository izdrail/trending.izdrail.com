<script setup lang="ts">
import { computed, nextTick, onBeforeUnmount, onMounted, onUnmounted, ref, watchEffect } from 'vue';
import { useRoute } from 'vue-router';
import { shortsApi } from '../../api/shorts';
import type { DraftEdit, IllustrationDecision, ProjectDetail, ShortsDraftTool } from '../../api/shorts';
import DraftEditor from './DraftEditor.vue';
import RunHistory from './RunHistory.vue';
import AgentChat from './AgentChat.vue';
import EmptyState from '../../components/EmptyState.vue';

const route = useRoute();
const id = Number(route.params.id);
const detail = ref<ProjectDetail | null>(null);
const loading = ref(true);
const error = ref<string | null>(null);
const busy = ref(false);
const quality = ref<'draft' | 'standard' | 'high'>('standard');
const reloadedRevision = ref<string | null>(null);
const draftTool = ref<ShortsDraftTool>('all');
const draftDirty = ref(false);
const chatJobKey = computed(() => {
  const job = detail.value?.remote.job;
  return job ? `${job.id}:${job.status}:${job.stage}` : '';
});
const reloadForReview = computed(() => detail.value?.project.stage === 'needs_review'
  || error.value === 'Draft changed. Reload and review it before generating.');

const ACTIVE = ['creating', 'queued', 'preparing', 'rendering'];

async function load() {
  try {
    detail.value = await shortsApi.detail(id);
    error.value = null;
  } catch (e) {
    error.value = e instanceof Error ? e.message : 'failed to load';
  } finally {
    loading.value = false;
  }
}

let timer: ReturnType<typeof setInterval> | undefined;
onMounted(() => {
  void load();
  timer = setInterval(() => { if (detail.value && ACTIVE.includes(detail.value.project.status)) load(); }, 4000);
});
onUnmounted(() => { if (timer) clearInterval(timer); });

const project = computed(() => detail.value?.project ?? null);
const projectTitle = computed(() => project.value?.title?.trim() || project.value?.headline?.trim() || `Short #${id}`);
const previousTabTitle = document.title;
const tabTitle = computed(() => `${project.value ? projectTitle.value : error.value ? 'Short unavailable' : 'Shorts Studio'} | Trending`);
watchEffect(() => { document.title = tabTitle.value; });
onBeforeUnmount(() => { if (document.title === tabTitle.value) document.title = previousTabTitle; });
const sourceLink = computed(() => {
  const value = project.value?.source_url;
  if (!value) return null;
  try {
    const url = new URL(value);
    return url.protocol === 'https:' && !url.username && !url.password ? url.href : null;
  } catch {
    return null;
  }
});
const active = computed(() => project.value ? ACTIVE.includes(project.value.status) : false);

async function act(fn: () => Promise<unknown>) {
  if (busy.value) return;
  busy.value = true;
  error.value = null;
  try { await fn(); await load(); }
  catch (e) { error.value = e instanceof Error ? e.message : 'action failed'; }
  finally { busy.value = false; }
}

const render = () => {
  const revision = detail.value?.remote.draft_revision;
  if (revision && canRender.value) return act(() => shortsApi.render(id, revision, quality.value));
};
const saveDraft = (edit: DraftEdit, expected: string) => {
  const revision = detail.value?.remote.draft_revision;
  if (!revision || expected !== revision) { error.value = 'Draft changed. Reload and review it before generating.'; return; }
  if (!canEdit.value) return;
  return act(() => shortsApi.draft(id, revision, edit));
};
const editorialPeerReady = computed(() => {
  const remote = detail.value?.remote;
  return remote?.protocol_version === 3 && typeof remote.editorial_review_required === 'boolean'
    && (!remote.editorial_review_required || (!!remote.illustration_reviews && typeof remote.illustration_reviews === 'object'
      && !Array.isArray(remote.illustration_reviews)));
});
const awaitingIllustrations = computed(() => Object.values(detail.value?.remote.illustration_reviews ?? {})
  .some(review => review.decision !== 'approved'));
const reviewIllustration = (sid: string, asset: string, decision: IllustrationDecision) => {
  const revision = detail.value?.remote.draft_revision;
  if (revision) return act(() => shortsApi.reviewIllustration(id, sid, revision, asset, decision));
};
const retry = () => act(() => shortsApi.retry(id));
const cancel = () => act(() => shortsApi.cancel(id));

const canRender = computed(() => !!project.value && ['ready', 'done'].includes(project.value.status)
  && !!detail.value?.remote.draft_revision && editorialPeerReady.value && !awaitingIllustrations.value && !draftDirty.value
  && (!reloadForReview.value || (!!reloadedRevision.value && reloadedRevision.value === detail.value.remote.draft_revision && !error.value)));
const canRetry = computed(() => !!project.value && project.value.status !== 'removed'
  && (project.value.stage === 'waiting_dispatch' || (project.value.status === 'creating' && !project.value.remote_project_id)
    || (['failed', 'cancelled'].includes(project.value.status) && !!project.value.remote_project_id))
  && (!project.value.remote_project_id || editorialPeerReady.value) && !reloadForReview.value);
const canCancel = computed(() => active.value && !!project.value?.remote_project_id && editorialPeerReady.value);
const canEdit = computed(() => !!project.value && ['ready', 'done'].includes(project.value.status) && editorialPeerReady.value && !busy.value);
const hasTools = computed(() => !!(detail.value?.remote.script && detail.value?.remote.controls && detail.value?.remote.draft_revision));
const canChat = computed(() => !!project.value?.remote_project_id && project.value.status !== 'removed');
const hasDraft = computed(() => !!(detail.value?.remote.script || detail.value?.remote.scenes?.length));
const reviewScene = computed(() => Object.keys(detail.value?.remote.illustration_reviews ?? {}).find(
  key => detail.value?.remote.illustration_reviews?.[key]?.decision !== 'approved'));
const statuses: Record<string,string> = {creating:'Starting', queued:'Queued', preparing:'Preparing draft', rendering:'Rendering',
  ready:'Draft ready', done:'Video ready', failed:'Needs attention', cancelled:'Cancelled', removed:'Removed'};
const statusLabel = computed(() => project.value?.status === 'done' && !detail.value?.links.video ? 'Completed'
  : statuses[project.value?.status ?? ''] ?? 'Project');
const stageLabel = computed(() => (detail.value?.remote.job?.stage ?? project.value?.stage ?? '').replace(/_/g, ' '));
const percentage = computed(() => Math.round((detail.value?.remote.job?.progress ?? project.value?.progress ?? 0) * 100));

type NextStep = { heading: string; description: string; action?: 'review' | 'reload' | 'retry' | 'progress' | 'render' | 'preview' | 'draft'; label?: string };
const nextStep = computed<NextStep>(() => {
  if (project.value?.status === 'removed') return {heading:'This project was removed', description:'Choose another project in My Shorts.'};
  if (canChat.value && !editorialPeerReady.value) return detail.value?.links.video
    ? {heading:'Watch the saved video', description:'You can still watch or download this render. Draft changes are unavailable until Shorts supports editorial review.', action:'preview', label:'Open video preview'}
    : {heading:'Shorts is unavailable for edits', description:'Draft changes and generation are unavailable until the paired Shorts service supports editorial review.'};
  if (reloadForReview.value && (!reloadedRevision.value || reloadedRevision.value !== detail.value?.remote.draft_revision || error.value)) return {heading:'Reload the draft before continuing', description:'The last action needs a fresh draft or review. Reload before trying again.', action:'reload', label:'Reload draft'};
  if (canRetry.value) return {heading:'Continue this project', description:'Retry the existing project. This does not create a second Short.', action:'retry', label:'Retry'};
  if (active.value) return {heading: project.value?.status === 'rendering' ? 'The video is rendering' : 'The draft is in progress',
    description:'You can follow the current stage here. Keep this project to return to the same work.', action:'progress', label:'View progress'};
  if (draftDirty.value) return {heading:'Apply or discard your draft edits', description:'Generate Video uses saved settings only. Apply your changes or discard the preview before you continue.', action:'draft', label:'Review unsaved edits'};
  if (awaitingIllustrations.value && hasDraft.value) return {heading:'Review the news illustrations', description:'Check the exact image against the source and scene before you can generate the video.', action:'review', label:'Review illustrations'};
  if (reloadForReview.value && hasDraft.value) return {heading:'Review the reloaded draft', description:'Check the latest draft and any review notes before trying to generate again.', action:'draft', label:'Open draft'};
  if (detail.value?.links.video) return {heading:'Your video is ready', description:'Watch and download this saved render. Draft edits will not change it.', action:'preview', label:'Open video preview'};
  if (canRender.value) return {heading:'Generate when your draft is ready', description:'Check the narration and scenes, then generate the video. The chat only edits the draft.', action:'render', label:'Generate Video'};
  if (project.value?.status === 'done' && !hasDraft.value) return {heading:'Video preview unavailable', description:'No playable saved version is linked to this project.'};
  if (hasDraft.value) return {heading:'Review the available draft', description:'You can inspect the draft, but video generation is not available yet.', action:'draft', label:'Open draft'};
  return {heading:'No action is available yet', description:'Refresh for the latest project state.'};
});
const progressPanel = ref<HTMLDetailsElement | null>(null);
const previewPanel = ref<HTMLDetailsElement | null>(null);
const draftPanel = ref<HTMLDetailsElement | null>(null);
const previewOpen = ref(false);
async function openPanel(panel: HTMLDetailsElement | null, scene?: string) {
  if (!panel) return;
  panel.open = true;
  await nextTick();
  const sceneDetails = scene ? Array.from(panel.querySelectorAll<HTMLDetailsElement>('details[data-scene]'))
    .find(item => item.dataset.scene === scene) : undefined;
  if (sceneDetails) sceneDetails.open = true;
  const target = sceneDetails ?? panel;
  target.querySelector('summary')?.focus({preventScroll:true});
  target.scrollIntoView({block:'start'});
}
async function reloadDraft() {
  await load();
  if (!error.value) reloadedRevision.value = detail.value?.remote.draft_revision ?? null;
}
function selectTool(tool: ShortsDraftTool) {
  draftTool.value = tool;
  return openPanel(draftPanel.value, tool === 'slides' ? detail.value?.remote.scenes?.[0]?.id : undefined);
}
function doNext() {
  if (busy.value) return;
  switch (nextStep.value.action) {
    case 'review': draftTool.value = 'slides'; return openPanel(draftPanel.value, reviewScene.value);
    case 'draft': return draftDirty.value ? openPanel(draftPanel.value) : selectTool('all');
    case 'progress': return openPanel(progressPanel.value);
    case 'preview': return openPanel(previewPanel.value);
    case 'retry': return canRetry.value ? retry() : undefined;
    case 'reload': return reloadDraft();
    case 'render': return render();
  }
}

const STAGE_CLASS: Record<string, string> = {
  done: 'bg-emerald-400/20 text-emerald-300', running: 'bg-sky-400/20 text-sky-300',
  failed: 'bg-rose-400/20 text-rose-300', pending: 'bg-white/5 text-white/40',
};
</script>

<template>
  <div class="space-y-4">
    <EmptyState v-if="loading" loading />
    <EmptyState v-else-if="error && !detail" :error="error" />
    <template v-else-if="detail && project">
      <header class="flex flex-wrap items-start justify-between gap-3">
        <div class="min-w-0 max-w-full space-y-1">
          <p class="hidden sm:block text-xs uppercase tracking-widest text-purple-200/75">Shorts Studio / Project</p>
          <h1 class="text-xl sm:text-2xl font-black gradient-text break-words">{{ projectTitle }}</h1>
          <p v-if="project.source_name || project.source_url" class="text-xs text-white/60 break-words">
            Source:
            <a v-if="sourceLink" :href="sourceLink" target="_blank" rel="noopener"
              class="underline hover:text-payflo-pink">{{ project.source_name || project.source_url }}</a>
            <span v-else>{{ project.source_name || project.source_url }}</span>
            <span v-if="project.published_at"> · {{ project.published_at }}</span>
          </p>
        </div>
        <p class="rounded-full border border-purple-300/30 px-3 py-1 text-xs text-purple-100" role="status">{{ statusLabel }}</p>
      </header>

      <div class="grid items-start gap-4 lg:grid-cols-[minmax(15rem,21rem)_minmax(0,1fr)]">
        <section class="glass-card p-4 sm:p-6 min-w-0 space-y-2 sm:space-y-3 ring-1 ring-purple-300/30" aria-labelledby="next-step-heading" data-testid="shorts-next-step">
          <p class="text-xs font-semibold uppercase tracking-widest text-purple-200">Next step</p>
          <h2 id="next-step-heading" class="text-lg font-bold leading-tight">{{ nextStep.heading }}</h2>
          <p class="text-sm text-white/75">{{ nextStep.description }}</p>
          <p v-if="active && stageLabel" class="text-xs capitalize text-sky-200" role="status">{{ stageLabel }} · {{ percentage }}%</p>
          <button v-if="nextStep.label" type="button" class="btn btn-primary w-full sm:w-auto" :disabled="busy" @click="doNext">{{ nextStep.label }}</button>
          <button v-if="nextStep.action === 'render' && hasDraft" type="button" class="block text-sm text-purple-200 underline" @click="selectTool('all')">Review draft first</button>
          <router-link v-if="project.status === 'removed'" :to="{name:'shorts-projects'}" class="btn">My Shorts</router-link>
          <p v-if="error || project.error" role="alert" class="text-sm text-rose-300 break-words">{{ error || project.error }}</p>
        </section>
        <AgentChat v-if="canChat" :id="id" :active="active" :job-key="chatJobKey"
          :disabled="busy || !editorialPeerReady || draftDirty" :narration="detail.remote.script?.narration.join('\n\n') ?? ''" :tools="hasTools && editorialPeerReady"
          :tools-disabled="!canEdit || draftDirty" @tool="selectTool" @changed="load" />
        <p v-else-if="project.status !== 'removed'" class="glass-card text-sm text-white/70">{{ active ? 'Project chat will open after Shorts starts this project.' : 'Project chat is not available for this project.' }}</p>
      </div>

      <details v-if="project.status !== 'removed' && (detail.remote.stages?.length || active)" ref="progressPanel" class="glass-card scroll-mt-4" id="shorts-progress">
        <summary class="font-bold cursor-pointer">Generation progress</summary>
        <div class="mt-3 space-y-2">
          <template v-if="detail.remote.job">
            <p class="text-sm capitalize break-words">{{ detail.remote.job.status }} · {{ detail.remote.job.stage }} · {{ Math.round(detail.remote.job.progress * 100) }}%</p>
            <progress class="w-full accent-purple-500" :value="detail.remote.job.progress" max="1" aria-label="Generation progress" />
            <p v-if="detail.remote.job.error" class="text-sm text-rose-300">{{ detail.remote.job.error }}</p>
          </template>
          <div class="flex flex-wrap gap-1.5">
            <span v-for="s in detail.remote.stages ?? []" :key="s.name"
              class="text-xs px-2 py-1 rounded-full" :class="STAGE_CLASS[s.state] ?? STAGE_CLASS.pending">
              {{ s.name }}</span>
          </div>
          <button v-if="canCancel" type="button" class="btn" :disabled="busy" @click="cancel">Cancel</button>
        </div>
      </details>

      <details v-if="detail.links.video" ref="previewPanel" class="glass-card scroll-mt-4" id="shorts-preview" @toggle="previewOpen = ($event.target as HTMLDetailsElement).open">
        <summary class="font-bold cursor-pointer">Video preview and downloads</summary>
        <video v-if="previewOpen" :src="detail.links.video" :poster="detail.links.thumbnail" controls playsinline preload="metadata" class="mt-3 w-full max-w-xs mx-auto rounded-xl" />
        <div class="flex flex-wrap gap-2 mt-2">
          <a :href="detail.links.video" class="btn" download="final.mp4">Download MP4</a>
          <a v-if="detail.links.export" :href="detail.links.export" class="btn" download>Download ZIP</a>
          <a v-if="detail.links.captions" :href="detail.links.captions" class="btn" download>Subtitles (.srt)</a>
          <a v-if="detail.links.metadata" :href="detail.links.metadata" class="btn" download>Metadata</a>
          <a v-if="detail.links.report" :href="detail.links.report" class="btn" download>Generation report</a>
        </div>
      </details>

      <details v-if="hasDraft && project.status !== 'removed'" ref="draftPanel" class="glass-card scroll-mt-4" id="shorts-draft">
        <summary class="font-bold cursor-pointer">Draft editing tools</summary>
        <div class="mt-3 space-y-3 min-w-0">
          <div v-if="hasTools && editorialPeerReady" class="flex flex-wrap gap-2" role="group" aria-label="Draft editing tools">
            <button v-for="tool in (['all','slides','audio','video'] as const)" :key="tool" type="button" class="btn capitalize disabled:opacity-50" :disabled="draftDirty && tool !== draftTool"
              :class="draftTool === tool ? 'btn-primary' : ''" :aria-pressed="draftTool === tool" @click="draftTool = tool">{{ tool === 'all' ? 'All editing tools' : tool }}</button>
          </div>
          <div v-if="['all','video'].includes(draftTool) && detail.remote.draft_revision && editorialPeerReady && ['ready', 'done'].includes(project.status)" class="flex flex-wrap items-end gap-2">
            <label class="text-sm">Render quality<select v-model="quality" class="input mt-1 block" :disabled="busy">
              <option value="draft">Draft</option><option value="standard">Standard</option><option value="high">High</option>
            </select></label>
            <button type="button" class="btn disabled:opacity-50" :disabled="busy || !canRender" @click="render">Generate Video</button>
          </div>
          <DraftEditor v-if="detail.remote.script && detail.remote.controls && detail.remote.draft_revision"
            :id="id" :remote="detail.remote" :disabled="!canEdit" :tool="draftTool" :saved-video="!!detail.links.video"
            @save="saveDraft" @review="reviewIllustration" @dirty="draftDirty = $event" @current-video="openPanel(previewPanel)" />

          <div v-else-if="detail.remote.script" class="glass-card space-y-2">
            <h2 class="font-bold">Script</h2>
            <p class="text-sm text-white/80 whitespace-pre-line">{{ detail.remote.script.narration?.join('\n\n') }}</p>
            <p v-if="detail.remote.script.description" class="text-xs text-white/50 whitespace-pre-line">
              {{ detail.remote.script.description }}</p>
          </div>

          <div v-if="!detail.remote.controls && detail.remote.scenes?.length" class="glass-card space-y-2">
            <h2 class="font-bold">Scenes</h2>
            <ol class="space-y-1 text-sm text-white/70 list-decimal list-inside">
              <li v-for="sc in detail.remote.scenes" :key="sc.id">{{ sc.narration }}</li>
            </ol>
          </div>

        </div>
      </details>
      <RunHistory v-if="canChat" :id="id" />
    </template>
  </div>
</template>
