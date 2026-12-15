<script setup lang="ts">
const TABS = [
  { name: 'shorts-projects', label: 'My Shorts' },
  { name: 'shorts-create', label: 'Create New Short' },
];
</script>

<template>
  <div class="space-y-4">
    <nav class="flex gap-1 overflow-x-auto border-b border-white/10 pb-2" aria-label="Shorts Studio navigation">
      <router-link v-for="t in TABS" :key="t.name" :to="{ name: t.name }"
        class="nav-link whitespace-nowrap" active-class="nav-link-active">{{ t.label }}</router-link>
    </nav>
    <router-view v-slot="{ Component, route }">
      <component :is="Component" :key="route.path" />
    </router-view>
  </div>
</template>
