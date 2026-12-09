<script setup lang="ts">
import { onMounted } from 'vue';
import { useFiltersStore } from '../../stores/traffic-filters';
import FilterBar from '../../components/traffic/FilterBar.vue';

const filters = useFiltersStore();
onMounted(async () => { if (!filters.loaded) await filters.load(); });

const TABS = [
  { name: 'traffic-overview', label: 'Overview' },
  { name: 'traffic-websites', label: 'Websites' },
  { name: 'traffic-performance', label: 'Performance' },
  { name: 'traffic-keywords', label: 'Keywords' },
  { name: 'traffic-insights', label: 'AI Insights' },
  { name: 'traffic-reports', label: 'Reports' },
  { name: 'traffic-indexnow', label: 'IndexNow' },
  { name: 'traffic-alerts', label: 'Alerts' },
  { name: 'traffic-integrations', label: 'Integrations' },
  { name: 'traffic-settings', label: 'Settings' },
];
</script>

<template>
  <div class="space-y-4">
    <nav class="flex gap-1 overflow-x-auto border-b border-white/10 pb-2" aria-label="Traffic section navigation">
      <router-link v-for="t in TABS" :key="t.name" :to="{ name: t.name }"
        class="nav-link whitespace-nowrap" active-class="nav-link-active">{{ t.label }}</router-link>
    </nav>
    <FilterBar />
    <router-view />
  </div>
</template>
