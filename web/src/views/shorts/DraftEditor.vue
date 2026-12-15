<script setup lang="ts">
import { computed, ref, watch } from 'vue';
import { shortsApi } from '../../api/shorts';
import type { DraftEdit, IllustrationDecision, RemoteState, ShortsDraftTool } from '../../api/shorts';

const props = defineProps<{ id: number; remote: RemoteState; disabled: boolean; tool: ShortsDraftTool; savedVideo: boolean }>();
const emit = defineEmits<{ save: [edit: DraftEdit, revision: string]; review: [sid: string, asset: string, decision: IllustrationDecision]; currentVideo: []; dirty: [dirty: boolean] }>();
const script = ref('');
const scriptTitle = ref('');
const videoStyle = ref('');
const imageStyle = ref('');
const expanded = computed(() => props.remote.project_controls_version === 1);
const sceneEdits = ref<Record<string, { headline: string; transition: string; narration: string }>>({});
const voiceKey = ref('');
const visualPrompts = ref<Record<string, string>>({});
const speed = ref(1);
const music = ref(false);
const volume = ref(0.6);
const captions = ref(false);
const voices = ref<Record<string, string[]> | null>(null);
const loadingVoices = ref(false);
const voiceError = ref('');
const loadedAssets = ref<Record<string, string>>({});
const imageErrors = ref<Record<string, string>>({});
const controls = computed(() => props.remote.controls);
const reviews = computed(() => props.remote.illustration_reviews ?? {});
const defects: Record<string, string> = {subject_mismatch: 'Flagged: subject mismatch', suspect_lettering: 'Flagged: suspect lettering'};
function previewStatus(sid: string) {
  const asset = reviews.value[sid]?.asset_sha256;
  if (!asset) return 'missing';
  if (loadedAssets.value[sid] === asset) return 'loaded';
  return imageErrors.value[sid] === asset ? 'error' : 'loading';
}
function received(sid: string, event: Event, ok: boolean) {
  const img = event.currentTarget as HTMLImageElement;
  const current = reviews.value[sid];
  if (!current?.image_url || !current.asset_sha256 || img.dataset.asset !== current.asset_sha256
      || img.src !== new URL(current.image_url, window.location.href).href) return;
  if (ok && img.naturalWidth > 0 && img.currentSrc === img.src) {
    loadedAssets.value[sid] = current.asset_sha256;
    delete imageErrors.value[sid];
  } else {
    delete loadedAssets.value[sid];
    imageErrors.value[sid] = current.asset_sha256;
  }
}
function mark(sid: string, decision: IllustrationDecision) {
  const asset = reviews.value[sid]?.asset_sha256;
  if (asset && !dirty.value && previewStatus(sid) === 'loaded') emit('review', sid, asset, decision);
}
const savedNarration = computed(() => props.remote.script?.narration?.join('\n\n') ?? '');
function resetDraft() {
  visualPrompts.value = {};
  script.value = savedNarration.value;
  scriptTitle.value = props.remote.script?.title ?? '';
  videoStyle.value = controls.value?.video_style ?? '';
  imageStyle.value = controls.value?.image_style ?? '';
  sceneEdits.value = Object.fromEntries((props.remote.scenes ?? []).map(sc => [sc.id,
    { headline: sc.headline, transition: sc.transition ?? 'auto', narration: sc.narration }]));
  voiceKey.value = controls.value?.voice_key ?? '';
  speed.value = controls.value?.voice_speed ?? 1;
  music.value = controls.value?.music ?? false;
  volume.value = controls.value?.music_volume ?? 0.6;
  captions.value = controls.value?.captions ?? false;
}
watch(() => props.remote.draft_revision, resetDraft, { immediate: true });
const audioChanged = computed(() => voiceKey.value !== (controls.value?.voice_key ?? '') || speed.value !== (controls.value?.voice_speed ?? 1)
  || music.value !== (controls.value?.music ?? false) || volume.value !== (controls.value?.music_volume ?? 0.6));
const dirty = computed(() => script.value.trim() !== savedNarration.value.trim() || scriptTitle.value.trim() !== (props.remote.script?.title ?? '').trim()
  || videoStyle.value !== (controls.value?.video_style ?? '') || imageStyle.value !== (controls.value?.image_style ?? '')
  || audioChanged.value || captions.value !== (controls.value?.captions ?? false)
  || Object.values(visualPrompts.value).some(text => text.trim())
  || (props.remote.scenes ?? []).some(scene => {
    const edit = sceneEdits.value[scene.id];
    return !!edit && (edit.headline !== scene.headline || edit.transition !== (scene.transition ?? 'auto') || edit.narration !== scene.narration);
  }));
watch(dirty, value => emit('dirty', value), { immediate:true, flush:'sync' });

async function loadVoices() {
  if (voices.value || loadingVoices.value) return;
  loadingVoices.value = true;
  voiceError.value = '';
  try { voices.value = (await shortsApi.voices(props.id)).voices; }
  catch (e) { voiceError.value = e instanceof Error ? e.message : 'Could not load voices'; }
  finally { loadingVoices.value = false; }
}
function save(edit: DraftEdit) {
  if (!props.disabled && props.remote.draft_revision) emit('save', edit, props.remote.draft_revision);
}
function saveAudio(revoice = false) {
  save( {kind: 'audio', voice_key: voiceKey.value || undefined, voice_speed: speed.value,
    music: music.value, music_volume: volume.value, captions: props.tool === 'all' ? captions.value : undefined, revoice});
}
</script>

<template>
  <div class="space-y-4" data-testid="shorts-direct-editor">
    <div v-if="dirty" class="rounded-lg border border-amber-300/40 p-3 text-sm text-amber-100" role="status">
      Apply your changes before generating. Saving reloads the draft, so apply one edit at a time.
      <button type="button" class="btn" :disabled="disabled" @click="resetDraft">Discard unsaved edits</button>
    </div>
    <form v-if="tool === 'all' || tool === 'slides'" class="glass-card space-y-3" @submit.prevent="save({kind: 'script', narration: script, title: expanded ? scriptTitle : undefined})">
      <label v-if="expanded" class="block text-sm" for="draft-title">Video title
        <input id="draft-title" v-model="scriptTitle" class="input mt-1 w-full" maxlength="140" required :disabled="disabled" />
      </label>
      <label for="draft-narration" class="font-bold">Narration script</label>
      <textarea id="draft-narration" v-model="script" class="input w-full min-w-0" rows="6" maxlength="20000" :disabled="disabled" />
      <p v-if="remote.script?.description" class="text-xs text-white/55 whitespace-pre-line">{{ remote.script.description }}</p>
      <button class="btn btn-primary" :disabled="disabled || !script.trim() || (expanded && !scriptTitle.trim()) || (script.trim() === savedNarration.trim() && (!expanded || scriptTitle.trim() === remote.script?.title))">Save script draft</button>
    </form>

    <section v-if="(tool === 'all' || tool === 'slides') && remote.scenes?.length" class="glass-card space-y-3">
      <h2 class="font-bold">Slides and scenes</h2>
      <p class="text-xs text-white/55">Edit scene text overlays and transitions, or regenerate one illustration. Video rendering still needs your review.</p>
      <details v-for="sc in remote.scenes" :key="sc.id" :data-scene="sc.id" class="rounded-lg border border-white/15 p-3">
        <summary class="cursor-pointer text-sm font-semibold break-words">Scene {{ sc.index + 1 }}: {{ sc.headline || sc.narration }}</summary>
        <div v-if="reviews[sc.id]" class="mt-3 space-y-2">
          <img v-if="reviews[sc.id].image_url" :key="reviews[sc.id].asset_sha256 ?? undefined" :data-asset="reviews[sc.id].asset_sha256"
            :src="reviews[sc.id].image_url" alt="Generated scene illustration for editorial review"
            class="block max-w-full max-h-96 rounded-lg" loading="lazy" @load="received(sc.id, $event, true)" @error="received(sc.id, $event, false)" />
          <p v-if="previewStatus(sc.id) === 'loading'" class="text-xs text-white/65">Loading the exact image before review…</p>
          <p v-if="previewStatus(sc.id) === 'error'" class="text-xs text-amber-200">The image could not load. Reload this page to inspect it.</p>
          <p v-if="reviews[sc.id].targets.length" class="text-sm">Expected subject: {{ reviews[sc.id].targets.join(', ') }}</p>
          <p v-else class="text-sm text-white/65">Check the image against this scene's narration and source.</p>
          <p class="text-xs text-white/65">
            {{ reviews[sc.id].lettering_hint === 'possible_lettering' ? 'Possible lettering detected. Inspect it in the image.'
              : 'Check the image for lettering, logos or watermark-like marks. An automated hint does not clear the image.' }}
          </p>
          <div class="rounded-lg border border-white/10 p-2 space-y-1" data-testid="prompt-provenance">
            <p v-if="reviews[sc.id].image_prompt?.keywords?.length" class="text-xs text-white/75">
              Keywords saved with this image at generation: {{ reviews[sc.id].image_prompt.keywords.join(', ') }}
            </p>
            <p v-else class="text-xs text-white/55">Prompt keywords are unavailable for this image.</p>
            <p class="text-xs text-white/45">Saved keywords are separate from the expected subject above, which is inferred from the story.</p>
          </div>
          <p class="text-sm" role="status">{{ reviews[sc.id].decision === 'approved' ? 'Reviewed'
            : defects[reviews[sc.id].decision] || 'Needs your review' }}</p>
          <p v-if="!reviews[sc.id].image_url" class="text-sm text-amber-200" role="status">No saved image to review for this scene.</p>
          <div v-if="reviews[sc.id].image_url" class="flex flex-wrap gap-2">
            <button type="button" class="btn disabled:opacity-50" :disabled="disabled || dirty || previewStatus(sc.id) !== 'loaded'" @click="mark(sc.id,'approved')">Mark image reviewed</button>
            <button type="button" class="btn disabled:opacity-50" :disabled="disabled || dirty || previewStatus(sc.id) !== 'loaded'" @click="mark(sc.id,'subject_mismatch')">Flag subject mismatch</button>
            <button type="button" class="btn disabled:opacity-50" :disabled="disabled || dirty || previewStatus(sc.id) !== 'loaded'" @click="mark(sc.id,'suspect_lettering')">Flag suspect lettering</button>
          </div>
          <button v-if="sc.can_regenerate" type="button" class="btn disabled:opacity-50" :disabled="disabled"
            @click="save({kind:'visual', scene_id:sc.id, visual_prompt: expanded ? visualPrompts[sc.id]?.trim() : undefined})">
            {{ disabled ? 'Retrying illustration…' : 'Retry this illustration' }}</button>
          <p v-if="sc.can_regenerate" class="text-xs text-white/55">Retry replaces only this scene's image. The new image still needs your review before generating.</p>
        </div>
        <img v-else-if="sc.image_url" :src="sc.image_url" class="mt-3 max-w-full max-h-96 rounded-lg" loading="lazy" alt="Current scene illustration" />
        <div v-if="tool === 'slides' && sceneEdits[sc.id]" class="mt-3 rounded-xl border border-purple-300/30 bg-purple-300/10 p-3" :data-scene-preview="sc.id">
          <p class="text-xs uppercase tracking-widest text-purple-200">Draft slide preview</p>
          <p class="mt-2 break-words text-lg font-bold">{{ sceneEdits[sc.id].headline || 'No on-screen headline' }}</p>
          <p class="mt-1 break-words text-sm text-white/75">{{ sceneEdits[sc.id].narration }}</p>
          <p class="mt-1 text-xs text-white/60">Transition: {{ sceneEdits[sc.id].transition }}. This is not the rendered layout.</p>
        </div>
        <form v-if="sceneEdits[sc.id]" class="mt-3 space-y-3" @submit.prevent="save({kind:'scene', scene_id:sc.id, headline:sceneEdits[sc.id].headline, transition:sceneEdits[sc.id].transition, narration:expanded ? sceneEdits[sc.id].narration : undefined})">
          <p v-if="sc.layout && sc.start != null && sc.end != null" class="text-xs text-white/65">{{ sc.layout }} · {{ sc.start.toFixed(1) }} s to {{ sc.end.toFixed(1) }} s</p>
          <label v-if="expanded" class="block text-xs" :for="`scene-narration-${sc.id}`">Scene narration
            <textarea :id="`scene-narration-${sc.id}`" v-model="sceneEdits[sc.id].narration" class="input mt-1 w-full" rows="2" maxlength="4000" required :disabled="disabled" />
          </label>
          <p v-else class="text-sm text-white/65">{{ sc.narration }}</p>
          <div class="grid gap-2 sm:grid-cols-2">
            <label class="min-w-0 text-xs">On-screen headline<input v-model="sceneEdits[sc.id].headline" maxlength="140" class="input w-full mt-1" :disabled="disabled" /></label>
            <label class="min-w-0 text-xs">Transition into scene <select v-model="sceneEdits[sc.id].transition" class="input w-full mt-1" :disabled="disabled"><option v-for="t in controls?.transitions || ['auto']" :key="t">{{ t }}</option></select></label>
          </div>
          <label v-if="expanded && sc.can_regenerate" class="block text-xs">Illustration direction (optional)
            <input v-model="visualPrompts[sc.id]" class="input w-full mt-1" maxlength="500" :disabled="disabled" placeholder="Describe what the illustration should show" />
          </label>
          <div class="flex flex-wrap gap-2">
            <button class="btn" :disabled="disabled">{{ tool === 'slides' ? 'Apply slide changes' : 'Save scene draft' }}</button>
            <button v-if="sc.can_regenerate && !reviews[sc.id]" type="button" class="btn" :disabled="disabled" @click="save({kind:'visual', scene_id:sc.id, visual_prompt: expanded ? visualPrompts[sc.id]?.trim() : undefined})">Regenerate illustration</button>
          </div>
        </form>
      </details>
    </section>

    <form v-if="(tool === 'all' || tool === 'video') && expanded && controls" class="glass-card space-y-3" @submit.prevent="save({kind:'style', video_style:videoStyle !== controls.video_style ? videoStyle : undefined, image_style:imageStyle !== controls.image_style ? imageStyle : undefined})">
      <h2 class="font-bold">Video and illustration style</h2>
      <p v-if="tool === 'video'" class="rounded-lg border border-purple-300/30 bg-purple-300/10 p-3 text-sm text-white/80" data-testid="video-settings-preview">
        Next render: {{ controls.video_styles?.[videoStyle] || videoStyle || 'current style' }} · {{ captions ? 'subtitles on' : 'subtitles off' }}. Style and captions do not change previously rendered videos.
      </p>
      <button v-if="tool === 'video' && savedVideo" type="button" class="btn" @click="emit('currentVideo')">Open saved video</button>
      <div class="grid gap-3 sm:grid-cols-2">
        <label class="min-w-0 text-xs">Video style
          <select v-model="videoStyle" class="input mt-1 w-full" :disabled="disabled">
            <option v-if="!controls.video_styles?.[controls.video_style || '']" :value="controls.video_style">Current style</option>
            <option v-for="(label, style) in controls.video_styles" :key="style" :value="style">{{ label }}</option>
          </select>
        </label>
        <label class="min-w-0 text-xs">Illustration style
          <select v-model="imageStyle" class="input mt-1 w-full" :disabled="disabled">
            <option v-if="!controls.image_styles?.[controls.image_style || '']" :value="controls.image_style">Current style (generated illustrations)</option>
            <option v-for="(label, style) in controls.image_styles" :key="style" :value="style">{{ label }}</option>
          </select>
        </label>
      </div>
      <p class="text-xs text-white/65">Video style applies at the next render. Illustration style applies to new illustrations.</p>
      <button class="btn" :disabled="disabled || (videoStyle === controls.video_style && imageStyle === controls.image_style)">{{ tool === 'video' ? 'Apply video style' : 'Save style draft' }}</button>
    </form>

    <form v-if="tool === 'video' && controls" class="glass-card space-y-3" @submit.prevent="save({kind:'audio', captions})">
      <h2 class="font-bold">On-screen subtitles</h2>
      <label class="flex gap-2 text-sm"><input v-model="captions" type="checkbox" :disabled="disabled" /> Burn subtitles into the next video</label>
      <button class="btn" :disabled="disabled || captions === controls.captions">Apply subtitles</button>
    </form>

    <form v-if="(tool === 'all' || tool === 'audio') && controls" class="glass-card space-y-3" @submit.prevent="saveAudio()">
      <h2 class="font-bold">{{ tool === 'audio' ? 'Narration voice and music' : 'Voice, music and captions' }}</h2>
      <div v-if="tool === 'audio'" class="rounded-lg border border-purple-300/30 bg-purple-300/10 p-3 space-y-1 text-sm" data-testid="audio-settings-preview">
        <p><strong>Audio settings preview:</strong> {{ voiceKey.split(':').at(-1) || 'current voice' }} · {{ speed }}× · {{ music ? `music at ${Math.round(volume * 100)}%` : 'music off' }}</p>
        <p class="text-white/65">These are the settings, not a sound sample. The saved video keeps its original audio.</p>
        <button v-if="savedVideo" type="button" class="btn" @click="emit('currentVideo')">Listen to saved video</button>
      </div>
      <div class="grid gap-3 sm:grid-cols-2">
        <div class="min-w-0 space-y-2">
          <label class="block text-xs" for="voice-control">Public voice</label>
          <select v-if="voices" id="voice-control" v-model="voiceKey" class="input w-full" :disabled="disabled">
            <optgroup v-for="(names, engine) in voices" :key="engine" :label="engine"><option v-for="name in names" :key="name" :value="`${engine}:${name}`">{{ name }}</option></optgroup>
          </select>
          <button v-else type="button" id="voice-control" class="btn max-w-full" :disabled="disabled || loadingVoices" @click="loadVoices">{{ loadingVoices ? 'Loading voices…' : 'Choose a public voice' }}</button>
          <p v-if="!voices && voiceKey" class="text-xs text-white/55 break-all">Current: {{ voiceKey.split(':').at(-1) }}</p>
          <p v-if="voiceError" role="alert" class="text-xs text-rose-300">{{ voiceError }}</p>
        </div>
        <label class="text-xs">Narration speed · {{ speed }}×<input v-model.number="speed" type="range" min="0.5" max="2" step="0.05" class="block w-full mt-2" :disabled="disabled" /></label>
        <label class="flex gap-2 text-sm"><input v-model="music" type="checkbox" :disabled="disabled" /> Generated background music</label>
        <label class="text-xs">Music volume · {{ Math.round(volume * 100) }}%<input v-model.number="volume" type="range" min="0" max="1" step="0.01" class="block w-full mt-2" :disabled="disabled || !music" /></label>
        <label v-if="tool === 'all'" class="flex gap-2 text-sm"><input v-model="captions" type="checkbox" :disabled="disabled" /> Burn subtitles into the video</label>
      </div>
      <div class="flex flex-wrap gap-2">
        <button class="btn" :disabled="disabled || (!audioChanged && (tool === 'audio' || captions === controls.captions))">{{ tool === 'audio' ? 'Apply audio changes' : 'Save audio and caption settings' }}</button>
        <button type="button" class="btn" :disabled="disabled" @click="saveAudio(true)">Re-record narration</button>
      </div>
    </form>
  </div>
</template>
