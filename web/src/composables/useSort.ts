import { computed, ref, type Ref } from 'vue';

export type SortDir = 'asc' | 'desc';

function norm(v: unknown): { kind: 'null' | 'num' | 'str'; n: number; s: string } {
  if (v === null || v === undefined || v === '') return { kind: 'null', n: 0, s: '' };
  if (typeof v === 'number') return Number.isNaN(v) ? { kind: 'null', n: 0, s: '' } : { kind: 'num', n: v, s: '' };
  if (typeof v === 'boolean') return { kind: 'num', n: v ? 1 : 0, s: '' };
  if (Array.isArray(v)) return { kind: 'num', n: v.length, s: '' };
  if (typeof v === 'object') return { kind: 'str', n: 0, s: JSON.stringify(v).toLowerCase() };
  const s = String(v).trim();
  if (/^-?\d+(\.\d+)?%?$/.test(s)) return { kind: 'num', n: parseFloat(s), s };
  if (/^\d{4}-\d{2}-\d{2}([T ]\d{2}:\d{2}(:\d{2}(\.\d+)?)?(Z|[+-]\d{2}:?\d{2})?)?$/.test(s)) {
    const t = Date.parse(s.replace(' ', 'T'));
    if (!Number.isNaN(t)) return { kind: 'num', n: t, s };
  }
  return { kind: 'str', n: 0, s: s.toLowerCase() };
}

/** Compare two cell values: numbers/dates numerically, text case-insensitively, empty values last. */
export function compareValues(a: unknown, b: unknown): number {
  const x = norm(a);
  const y = norm(b);
  if (x.kind === 'null' || y.kind === 'null') return x.kind === y.kind ? 0 : x.kind === 'null' ? 1 : -1;
  if (x.kind === 'num' && y.kind === 'num') return x.n - y.n;
  return x.s.localeCompare(y.s, undefined, { numeric: true });
}

export function sortRows<T extends Record<string, unknown>>(rows: T[], key: string | null, dir: SortDir): T[] {
  if (!key) return rows;
  const sign = dir === 'asc' ? 1 : -1;
  return rows
    .map((r, i) => ({ r, i }))
    .sort((p, q) => {
      const a = p.r[key], b = q.r[key];
      const an = a === null || a === undefined || a === '', bn = b === null || b === undefined || b === '';
      if (an || bn) return an === bn ? p.i - q.i : an ? 1 : -1; // empties always last
      return sign * compareValues(a, b) || p.i - q.i;
    })
    .map((x) => x.r);
}

export function useSort<T extends Record<string, unknown>>(rows: Ref<T[]>) {
  const sortKey = ref<string | null>(null);
  const sortDir = ref<SortDir>('asc');
  function toggle(key: string) {
    if (sortKey.value !== key) { sortKey.value = key; sortDir.value = 'asc'; }
    else if (sortDir.value === 'asc') sortDir.value = 'desc';
    else { sortKey.value = null; sortDir.value = 'asc'; }
  }
  const sorted = computed(() => sortRows(rows.value, sortKey.value, sortDir.value));
  return { sortKey, sortDir, toggle, sorted };
}
