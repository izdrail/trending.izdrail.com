<script setup lang="ts">
defineProps<{ message?: string; error?: string | null; loading?: boolean }>();
</script>

<template>
  <div class="flex flex-col items-center justify-center py-8 text-center" role="status">
    <div v-if="loading" class="text-white/40 text-sm">Loading…</div>
    <template v-else>
      <div class="text-2xl mb-2" aria-hidden="true">{{ error ? '⚠️' : '📭' }}</div>
      <div class="text-sm" :class="error ? 'text-red-300' : 'text-white/40'">
        {{ error ?? message ?? 'No data yet. Sources are still collecting - check back soon.' }}
      </div>
    </template>
  </div>
</template>
