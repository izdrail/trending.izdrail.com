<script setup lang="ts" generic="T extends Record<string, unknown>">
import { computed, toRef } from 'vue';
import { useSort } from '../../composables/useSort';

const props = defineProps<{
  columns: Array<{ key: string; label: string; align?: 'left' | 'right'; sortable?: boolean }>;
  rows: T[];
  loading?: boolean;
  emptyLabel?: string;
  total?: number;
  page?: number;
  pageSize?: number;
  /** Server-sorted tables: header clicks emit `sort` and rows are shown as given. */
  serverSort?: boolean;
  sortBy?: string | null;
  sortDir?: 'asc' | 'desc';
}>();
const emit = defineEmits<{ page: [n: number]; sort: [key: string, dir: 'asc' | 'desc'] }>();

const local = useSort(toRef(props, 'rows') as never);
const sortKey = computed(() => (props.serverSort ? props.sortBy ?? null : local.sortKey.value));
const sortDir = computed(() => (props.serverSort ? props.sortDir ?? 'desc' : local.sortDir.value));
const sorted = computed(() => (props.serverSort ? props.rows : local.sorted.value));
function toggle(key: string, align?: string) {
  if (!props.serverSort) return local.toggle(key);
  if (sortKey.value === key) emit('sort', key, sortDir.value === 'asc' ? 'desc' : 'asc');
  else emit('sort', key, align === 'right' ? 'desc' : 'asc');
}
// Every column with a label sorts, unless it opts out with sortable: false.
const canSort = (c: { label: string; sortable?: boolean }) => c.sortable !== false && c.label !== '';
const ariaSort = (key: string) => (sortKey.value === key ? (sortDir.value === 'asc' ? 'ascending' : 'descending') : 'none');
</script>

<template>
  <div class="glass-card !p-0 overflow-hidden">
    <div class="overflow-x-auto">
      <table class="w-full" role="grid">
        <thead>
          <tr class="bg-white/5">
            <th v-for="c in columns" :key="c.key" class="th" :class="[c.align === 'right' ? 'text-right' : '', canSort(c) ? 'cursor-pointer select-none hover:text-white' : '']"
              :aria-sort="canSort(c) ? ariaSort(c.key) : undefined" :data-sort-key="canSort(c) ? c.key : undefined"
              @click="canSort(c) && toggle(c.key, c.align)">
              {{ c.label }}
              <span v-if="canSort(c)" class="sort-ind inline-block w-3 text-xs" :class="sortKey === c.key ? 'text-white' : 'text-white/25'">{{ sortKey === c.key ? (sortDir === 'asc' ? '▲' : '▼') : '↕' }}</span>
            </th>
          </tr>
        </thead>
        <tbody v-if="loading">
          <tr><td :colspan="columns.length" class="td text-center text-white/40 py-10">Loading…</td></tr>
        </tbody>
        <tbody v-else-if="!rows.length">
          <tr><td :colspan="columns.length" class="td text-center text-white/40 py-10" role="status">{{ emptyLabel ?? 'No data.' }}</td></tr>
        </tbody>
        <tbody v-else>
          <tr v-for="(row, i) in sorted" :key="i" class="hover:bg-white/5 transition-colors">
            <td v-for="c in columns" :key="c.key" class="td" :class="c.align === 'right' ? 'text-right tabular-nums' : ''">
              <slot :name="c.key" :row="row">{{ row[c.key] ?? '—' }}</slot>
            </td>
          </tr>
        </tbody>
      </table>
    </div>
    <div v-if="total != null && pageSize && total > pageSize" class="flex items-center justify-between px-4 py-3 border-t border-white/10 text-sm">
      <span class="text-white/50">{{ total.toLocaleString() }} results</span>
      <div class="flex gap-2">
        <button class="btn-secondary !px-3 !py-1" :disabled="(page ?? 1) <= 1" @click="emit('page', (page ?? 1) - 1)">Previous</button>
        <span class="text-white/50 self-center">Page {{ page ?? 1 }} of {{ Math.ceil(total / pageSize) }}</span>
        <button class="btn-secondary !px-3 !py-1" :disabled="(page ?? 1) >= Math.ceil(total / pageSize)" @click="emit('page', (page ?? 1) + 1)">Next</button>
      </div>
    </div>
  </div>
</template>
