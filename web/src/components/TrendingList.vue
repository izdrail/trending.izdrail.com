<script setup lang="ts">
import { computed, ref } from 'vue';
import type { TrendingItem } from '../api/types';

const props = withDefaults(defineProps<{ items: TrendingItem[]; pageSize?: number }>(), { pageSize: 5 });
const expanded = ref(false);
const visible = computed(() => expanded.value ? (props.items ?? []) : (props.items ?? []).slice(0, props.pageSize));

function pct(v: number | null | undefined): string {
  if (v === null || v === undefined) return '';
  return `${v > 0 ? '+' : ''}${Math.round(v)}%`;
}
</script>

<template>
  <div>
    <ol class="divide-y divide-white/5">
      <li v-for="item in visible" :key="item.slug">
        <router-link :to="{ name: 'keyword', params: { kw: item.topic } }"
          class="flex items-center gap-3 py-2.5 group">
          <span class="w-7 text-center text-sm font-black text-white/30">{{ item.rank }}</span>
          <div class="min-w-0 flex-1">
            <div class="text-sm font-bold line-clamp-2 break-words group-hover:text-payflo-pink transition-colors">{{ item.topic }}</div>
            <div class="text-xs text-white/40 truncate">
              {{ item.category ?? 'uncategorised' }} · {{ item.providers.join(', ') }}
            </div>
          </div>
          <span v-if="item.anomaly" class="badge bg-pink-500/20 text-pink-300 border border-pink-500/30" title="Anomalous spike detected">spike</span>
          <span v-if="item.growth_pct !== null && item.growth_pct !== undefined"
            class="text-xs font-black shrink-0"
            :class="item.growth_pct >= 0 ? 'text-emerald-400' : 'text-red-400'">
            {{ pct(item.growth_pct) }}
          </span>
          <span class="text-sm font-black text-white/60 w-10 text-right shrink-0">{{ Math.round(item.score) }}</span>
        </router-link>
      </li>
    </ol>
    <button v-if="items.length > pageSize" class="mt-2 text-xs font-bold text-payflo-pink hover:text-white transition-colors"
      @click="expanded = !expanded">
      {{ expanded ? 'Show less' : `Show all ${items.length}` }}
    </button>
  </div>
</template>
