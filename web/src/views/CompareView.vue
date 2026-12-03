<script setup lang="ts">
import { ref, watch, onMounted } from 'vue';
import { useRoute } from 'vue-router';
import { data } from '../api';
import type { Envelope, CompareSeries } from '../api/types';
import { useFiltersStore } from '../stores/filters';
import SectionCard from '../components/SectionCard.vue';
import CompareChart from '../components/charts/CompareChart.vue';

const filters = useFiltersStore();
const route = useRoute();
const input = ref('');
const fromUrl = String(route.query.keywords ?? '').split(',').map((k) => k.trim()).filter(Boolean).slice(0, 5);
const keywords = ref<string[]>(fromUrl.filter((k, i) => fromUrl.findIndex((x) => x.toLowerCase() === k.toLowerCase()) === i));
const result = ref<Envelope<{ series: CompareSeries[]; missing?: string[] }> | null>(null);
const loading = ref(false);

function add() {
  const parts = input.value.split(',').map((s) => s.trim()).filter(Boolean);
  for (const p of parts) if (!keywords.value.some((k) => k.toLowerCase() === p.toLowerCase()) && keywords.value.length < 5) keywords.value.push(p);
  input.value = '';
}

async function run() {
  if (keywords.value.length < 2) { result.value = null; return; }
  loading.value = true;
  try { result.value = await data.compare(keywords.value, filters.params); }
  catch { result.value = null; }
  finally { loading.value = false; }
}

onMounted(run);
watch(() => [keywords.value.length, filters.range, filters.geo], run);
</script>

<template>
  <div class="space-y-5">
    <SectionCard title="Compare topics" subtitle="2-5 keywords, normalised 0-100">
      <form class="flex gap-2 mb-4" @submit.prevent="add">
        <label class="sr-only" for="compare-input">Add keywords, comma separated</label>
        <input id="compare-input" v-model="input" class="input !py-2 text-sm" placeholder="Add keywords (comma separated), e.g. laravel, symfony" />
        <button type="submit" class="btn-primary !py-2">Add</button>
      </form>
      <div v-if="keywords.length" class="flex flex-wrap gap-2 mb-4">
        <span v-for="(k, i) in keywords" :key="k" class="badge bg-payflo-purple/20 text-white border border-payflo-purple/30 gap-1.5 !py-1 !px-2.5">
          {{ k }}
          <button class="text-white/50 hover:text-white" :aria-label="`Remove ${k}`" @click="keywords.splice(i, 1)">×</button>
        </span>
      </div>
      <CompareChart v-if="keywords.length >= 2" :series="result?.data.series ?? []" :loading="loading" />
      <div v-else class="text-sm text-white/40 text-center py-10" role="status">Add at least two keywords to compare.</div>
      <p v-if="result?.data.missing?.length" class="text-xs text-white/50 mt-3" role="status">
        No stored data yet for: {{ result.data.missing.join(', ') }}. Not drawn on the chart.
      </p>
    </SectionCard>
  </div>
</template>
