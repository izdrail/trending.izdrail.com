<script setup lang="ts">
// "As of" picker: live list, or a stored historical snapshot for the section.
defineProps<{ dates: string[]; modelValue: string | null; loading?: boolean }>();
const emit = defineEmits<{ (e: 'update:modelValue', v: string | null): void }>();

function onChange(e: Event) {
  const v = (e.target as HTMLSelectElement).value;
  emit('update:modelValue', v === '' ? null : v);
}
</script>

<template>
  <label class="sr-only" for="ig-snapshot-select">As of date</label>
  <select id="ig-snapshot-select" class="input !w-auto !py-1.5 text-xs" :disabled="loading"
    :value="modelValue ?? ''" @change="onChange">
    <option value="">Live</option>
    <option v-for="d in dates" :key="d" :value="d">As of {{ d }}</option>
  </select>
</template>
