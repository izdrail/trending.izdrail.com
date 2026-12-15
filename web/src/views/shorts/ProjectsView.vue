<script setup lang="ts">
import { onMounted, onUnmounted } from 'vue';
import { useShortsStore } from '../../stores/shorts';
import EmptyState from '../../components/EmptyState.vue';

const store = useShortsStore();

const STATUS_LABEL: Record<string, string> = {
  creating: 'Starting', queued: 'Queued', preparing: 'Preparing', ready: 'Ready to render', rendering: 'Rendering',
  done: 'Done', failed: 'Failed', removed: 'Removed', cancelled: 'Cancelled',
};
const STATUS_CLASS: Record<string, string> = {
  queued: 'text-white/60', preparing: 'text-sky-300', ready: 'text-amber-300', rendering: 'text-sky-300',
  done: 'text-emerald-300', failed: 'text-rose-300', cancelled: 'text-white/40',
};

let timer: ReturnType<typeof setInterval> | undefined;
onMounted(async () => {
  await store.load();
  // active generations keep progressing while the user watches
  timer = setInterval(() => {
    if (store.projects?.some((p) => ['creating', 'queued', 'preparing', 'rendering'].includes(p.status))) store.load();
  }, 5000);
});
onUnmounted(() => { if (timer) clearInterval(timer); });
</script>

<template>
  <div class="space-y-4">
    <h1 class="text-xl font-black gradient-text">Shorts Studio</h1>
    <p v-if="!store.configured" class="glass-card text-amber-300 text-sm">
      Shorts Studio is not connected yet (the Shorts app token is missing). Ask the admin to set SHORTS_API_TOKEN.
    </p>
    <EmptyState v-if="store.loading && !store.projects" loading />
    <EmptyState v-else-if="store.error" :error="store.error" />
    <EmptyState v-else-if="!store.projects?.length"
      message="No shorts yet. Create one from a trending news story (News -> Create Short) or write one manually." />
    <ul v-else class="grid gap-3 sm:grid-cols-2 xl:grid-cols-3" data-testid="shorts-projects">
      <li v-for="p in store.projects" :key="p.id">
        <router-link :to="{ name: 'shorts-detail', params: { id: p.id } }"
          class="glass-card block hover:border-white/25 transition-colors h-full">
          <div class="flex items-start gap-3">
            <div class="min-w-0 flex-1">
              <p class="font-semibold truncate">{{ p.title }}</p>
              <p v-if="p.source_name" class="text-xs text-white/50 truncate">{{ p.source_name }}</p>
              <p class="mt-1 text-xs font-semibold" :class="STATUS_CLASS[p.status] ?? 'text-white/60'">
                {{ STATUS_LABEL[p.status] ?? p.status }}
                <span v-if="p.stage && ['queued','preparing','rendering'].includes(p.status)" class="font-normal text-white/40">
                  - {{ p.stage }}</span>
              </p>
              <div v-if="['queued','preparing','rendering'].includes(p.status)"
                class="mt-2 h-1.5 rounded-full bg-white/10 overflow-hidden">
                <div class="h-full bg-gradient-to-r from-payflo-purple to-payflo-pink transition-all"
                  :style="{ width: `${Math.round((p.progress || 0) * 100)}%` }" />
              </div>
              <p v-if="p.status === 'failed' && p.error" class="mt-1 text-xs text-rose-300/80 truncate">{{ p.error }}</p>
            </div>
          </div>
        </router-link>
      </li>
    </ul>
  </div>
</template>
