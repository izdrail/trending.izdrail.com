<script setup lang="ts">
import { computed } from 'vue';
import { useFiltersStore } from '../../stores/traffic-filters';
import { qs } from '../../api/client';

const filters = useFiltersStore();

const pdfUrl = computed(() => `/api/v2/traffic/export/pdf${filters.queryString}`);
const csvSitesUrl = computed(() => `/api/v2/traffic/export/csv${qs({ ...filters.params, section: 'websites' })}`);
const csvQueriesUrl = computed(() => `/api/v2/traffic/export/csv${qs({ ...filters.params, section: 'queries' })}`);
const csvOppsUrl = computed(() => `/api/v2/traffic/export/csv${qs({ ...filters.params, section: 'opportunities' })}`);
</script>

<template>
  <div class="space-y-6">
    <h1 class="text-2xl font-black">Reports &amp; exports</h1>
    <p class="text-sm text-white/50">Exports respect the current website filter, date range and comparison mode shown in the filter bar.</p>

    <div class="grid md:grid-cols-2 gap-6">
      <div class="glass-card">
        <h2 class="font-bold text-lg">PDF report</h2>
        <p class="text-sm text-white/60 mt-1">KPI summary with comparisons, keyword opportunities, insights, data freshness and source attribution. Print-friendly A4.</p>
        <a class="btn-primary mt-4 inline-flex" :href="pdfUrl" download>Download PDF</a>
      </div>
      <div class="glass-card">
        <h2 class="font-bold text-lg">CSV exports</h2>
        <p class="text-sm text-white/60 mt-1">Column names, values and active filters preserved.</p>
        <div class="flex flex-wrap gap-2 mt-4">
          <a class="btn-secondary" :href="csvSitesUrl" download>Websites</a>
          <a class="btn-secondary" :href="csvQueriesUrl" download>Search queries</a>
          <a class="btn-secondary" :href="csvOppsUrl" download>Keyword opportunities</a>
        </div>
      </div>
    </div>
  </div>
</template>
