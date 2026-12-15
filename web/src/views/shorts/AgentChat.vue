<script setup lang="ts">
import { computed, onMounted, onUnmounted, ref, watch } from 'vue';
import { shortsApi } from '../../api/shorts';
import type { ProjectChat, ShortsDraftTool } from '../../api/shorts';

const props = defineProps<{ id: number; active: boolean; jobKey: string; disabled: boolean; narration: string; tools: boolean; toolsDisabled: boolean }>();
const emit = defineEmits<{ changed: []; tool: [tool: ShortsDraftTool] }>();
const chat = ref<ProjectChat | null>(null);
const message = ref('');
const input = ref<HTMLTextAreaElement | null>(null);
const loading = ref(false);
const sending = ref(false);
const readError = ref('');
const sendError = ref('');
const legacySent = ref(false);
const legacy = computed(() => chat.value?.legacy === true);
const pending = computed(() => (chat.value?.queued ?? 0) + (chat.value?.running ?? 0));
let stopped = false;
let request = 0;
let timer: ReturnType<typeof setInterval> | undefined;

async function load() {
  const current = ++request;
  loading.value = true;
  try {
    const next = await shortsApi.chat(props.id);
    if (!stopped && current === request) {
      if (next.legacy && chat.value && !chat.value.legacy) {
        // An unexpected change during a native session must not discard saved history or
        // turn a read failure into authority to use another send path.
        readError.value = 'Chat history is unavailable. The messages shown are from the last successful read.';
        return;
      }
      chat.value = next;
      if (!next.legacy) legacySent.value = false;
      readError.value = '';
    }
  } catch (e) {
    if (!stopped && current === request) readError.value = e instanceof Error ? e.message : 'Could not load the project chat.';
  } finally {
    if (!stopped && current === request) loading.value = false;
  }
}
function fill(text: string) { message.value = text; input.value?.focus(); }
function handleEnter(event: KeyboardEvent) {
  if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) { event.preventDefault(); void send(); }
}
async function send() {
  const text = message.value.trim();
  if (props.disabled || sending.value || readError.value || !chat.value || !text) return;
  sending.value = true;
  sendError.value = '';
  legacySent.value = false;
  const sentInLegacyMode = legacy.value;
  try {
    await shortsApi.message(props.id, text);
    if (stopped) return;
    message.value = '';
    emit('changed');
    if (sentInLegacyMode) legacySent.value = true;
    else await load();
  } catch (e) {
    if (!stopped) sendError.value = e instanceof Error ? e.message : 'Could not send the message.';
  } finally { if (!stopped) sending.value = false; }
}
onMounted(() => {
  void load();
  timer = setInterval(() => { if (!legacy.value && !loading.value && (props.active || pending.value > 0)) void load(); }, 4000);
});
watch(() => props.jobKey, () => { if (!legacy.value && !sending.value) void load(); });
onUnmounted(() => { stopped = true; if (timer) clearInterval(timer); });
</script>

<template>
  <section id="shorts-agent-chat" class="glass-card p-4 sm:p-6 min-w-0 space-y-3 scroll-mt-4" aria-labelledby="shorts-agent-title">
    <div class="flex flex-wrap items-center justify-between gap-2">
      <h2 id="shorts-agent-title" class="font-bold">Shorts agent</h2>
      <button class="btn" type="button" :disabled="loading || sending" @click="load">Refresh chat</button>
    </div>
    <p class="text-sm text-white/70">Ask for draft changes here. You choose when to generate the video.</p>
    <div v-if="tools" class="space-y-1" data-testid="chat-tools">
      <p class="text-xs font-semibold uppercase tracking-widest text-purple-200">Editing tools</p>
      <div class="flex flex-wrap gap-2" role="group" aria-label="Tools for this Short">
        <button v-for="tool in (['slides','audio','video'] as const)" :key="tool" type="button"
          class="rounded-lg border border-purple-300/40 px-2.5 py-2 text-xs font-semibold text-purple-100 hover:bg-purple-300/15 disabled:opacity-50"
          :disabled="toolsDisabled" @click="emit('tool', tool)">{{ tool === 'slides' ? 'Edit slides' : tool === 'audio' ? 'Change audio' : 'Edit video' }}</button>
      </div>
    </div>
    <p v-if="readError" role="alert" class="text-sm text-rose-300">{{ readError }}</p>
    <p v-else-if="loading && !chat" role="status" class="text-sm text-white/65">Loading chat…</p>
    <template v-if="chat">
      <p v-if="legacy" class="text-xs text-white/65">This Shorts engine does not show chat history. You can still send draft instructions.</p>
      <p v-if="chat.older_messages" class="text-xs text-white/60">Showing the latest 60 messages.</p>
      <p v-if="!legacy && !chat.messages.length" class="text-sm text-white/60">No messages for this Short yet.</p>
      <ol v-if="chat.messages.length" class="max-h-64 sm:max-h-96 space-y-2 overflow-y-auto" role="log" aria-label="Project chat messages" aria-relevant="additions">
        <li v-for="item in chat.messages" :key="item.id" class="rounded-lg border border-white/15 p-3" :class="item.role === 'user' ? 'bg-white/5' : ''">
          <p class="text-xs font-semibold">{{ item.role === 'user' ? 'You' : 'Shorts agent' }}</p>
          <p class="whitespace-pre-wrap break-words text-sm" :class="item.kind === 'error' ? 'text-rose-200' : 'text-white/85'">{{ item.text }}</p>
        </li>
      </ol>
      <p v-if="pending" role="status" class="text-sm text-sky-200">{{ chat.running }} in progress · {{ chat.queued }} queued</p>
      <form class="space-y-2" @submit.prevent="send">
        <label class="block text-sm" for="shorts-agent-message">Message the agent</label>
        <textarea id="shorts-agent-message" ref="input" v-model="message" class="input w-full min-w-0" rows="2" maxlength="20000"
          placeholder="Make it shorter, change the voice, or rewrite scene 2…" :disabled="sending || disabled" @keydown="handleEnter" />
        <p v-if="sendError" role="alert" class="text-sm text-rose-300">{{ sendError }}</p>
        <p v-if="legacySent" role="status" class="text-sm text-emerald-200">Draft instruction sent.</p>
        <button type="submit" class="btn btn-primary disabled:opacity-50" :disabled="sending || disabled || !!readError || !message.trim()">{{ sending ? 'Sending…' : 'Send' }}</button>
      </form>
      <div class="flex flex-wrap gap-2" aria-label="Chat suggestions">
        <button type="button" class="btn text-xs px-2 py-1" :disabled="sending || disabled" @click="fill('make it shorter')">Make it shorter</button>
        <button type="button" class="btn text-xs px-2 py-1" :disabled="sending || disabled" @click="fill('change the voice to ')">Change voice</button>
        <button type="button" class="btn text-xs px-2 py-1" :disabled="sending || disabled || !narration" @click="fill(narration)">Edit script</button>
        <button type="button" class="btn text-xs px-2 py-1" :disabled="sending || disabled" @click="fill('regenerate everything')">Regenerate illustrations</button>
        <button type="button" class="btn text-xs px-2 py-1" :disabled="sending || disabled" @click="fill('status')">Ask for status</button>
      </div>
    </template>
  </section>
</template>
