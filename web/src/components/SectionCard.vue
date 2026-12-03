<script setup lang="ts">
// Progressive-disclosure wrapper: a titled glass card whose body can collapse,
// and whose list content can be capped with a show-more toggle.
import { ref } from 'vue';
import type { SourceMeta } from '../api/types';
import FreshnessBadge from './FreshnessBadge.vue';

const props = withDefaults(defineProps<{
  title: string;
  subtitle?: string;
  sources?: SourceMeta[];
  collapsible?: boolean;
  startCollapsed?: boolean;
}>(), { collapsible: false, startCollapsed: false });

const collapsed = ref(props.startCollapsed);
</script>

<template>
  <section class="glass-card !p-0 overflow-hidden">
    <header class="flex flex-wrap items-center justify-between gap-x-3 gap-y-2 px-5 py-4"
      :class="collapsible ? 'cursor-pointer select-none' : ''"
      @click="collapsible && (collapsed = !collapsed)">
      <div class="min-w-0">
        <h2 class="text-base font-black truncate">{{ title }}</h2>
        <p v-if="subtitle" class="text-xs text-white/40 mt-0.5 truncate">{{ subtitle }}</p>
      </div>
      <div class="flex items-center gap-2 shrink-0">
        <FreshnessBadge v-if="sources?.length" :sources="sources" compact />
        <button v-if="collapsible" class="text-white/40 hover:text-white transition-colors" :aria-expanded="!collapsed">
          <svg class="w-5 h-5 transition-transform" :class="collapsed ? '' : 'rotate-180'" fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24">
            <path stroke-linecap="round" stroke-linejoin="round" d="M19 9l-7 7-7-7" />
          </svg>
        </button>
      </div>
    </header>
    <div v-show="!collapsed" class="px-5 pb-5">
      <slot />
    </div>
  </section>
</template>
