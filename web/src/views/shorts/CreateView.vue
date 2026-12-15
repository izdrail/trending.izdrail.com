<script setup lang="ts">
import { ref } from 'vue';
import { useRouter } from 'vue-router';
import { shortsApi } from '../../api/shorts';

const router = useRouter();
const text = ref('');
const mode = ref<'' | 'script' | 'instruction'>('');
const creating = ref(false);
const error = ref<string | null>(null);

async function create() {
  if (!text.value.trim() || creating.value) return;
  creating.value = true;
  error.value = null;
  try {
    const res = await shortsApi.createManual(text.value.trim(), mode.value);
    router.push({ name: 'shorts-detail', params: { id: res.project.id } });
  } catch (e) {
    error.value = e instanceof Error ? e.message : 'failed to create';
  } finally {
    creating.value = false;
  }
}
</script>

<template>
  <div class="space-y-4 max-w-3xl">
    <header class="space-y-1">
      <p class="text-xs uppercase tracking-widest text-purple-200/75">Shorts Studio / Create</p>
      <h1 class="text-2xl font-black gradient-text">Start a Short</h1>
    </header>
    <section class="glass-card p-4 sm:p-6 space-y-4" aria-labelledby="shorts-create-heading">
      <div class="rounded-xl border border-purple-300/20 bg-purple-300/10 p-4 space-y-2">
        <p class="text-xs font-semibold text-purple-200">Shorts Studio</p>
        <h2 id="shorts-create-heading" class="font-bold">What should your Short be about?</h2>
        <p class="text-sm text-white/75">Describe your idea or paste a script. Review the draft narration and generated illustrations, then choose when to generate video.</p>
      </div>
      <form class="space-y-3 min-w-0" @submit.prevent="create">
        <div class="flex flex-wrap gap-2 text-xs" role="group" aria-label="Input kind">
          <button v-for="m in (['', 'script', 'instruction'] as const)" :key="m" type="button"
            class="btn !py-1 !px-3" :class="mode === m ? 'btn-primary' : ''" :aria-pressed="mode === m" @click="mode = m">
            {{ m === '' ? 'Auto-detect' : m === 'script' ? 'Script' : 'Instruction' }}
          </button>
        </div>
        <label for="shorts-first-message" class="block text-sm font-semibold">Your idea or script</label>
        <textarea id="shorts-first-message" v-model="text" rows="5" class="input w-full min-w-0 text-sm" maxlength="20000"
          placeholder="Make a 30-second Short about how rain gardens work, or paste the words you want narrated…" />
        <div class="flex flex-wrap items-center gap-3">
          <button type="submit" class="btn btn-primary" :disabled="creating || !text.trim()">
            {{ creating ? 'Starting draft…' : 'Start draft' }}
          </button>
          <p v-if="error" role="alert" class="text-sm text-rose-300">{{ error }}</p>
        </div>
      </form>
    </section>
    <p class="text-sm text-white/65">Starting from a news story? Go to
      <router-link :to="{name:'news'}" class="underline hover:text-payflo-pink">News</router-link>
      and choose Create Short on the story to review its source first.</p>
  </div>
</template>
