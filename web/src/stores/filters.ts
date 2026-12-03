import { defineStore } from 'pinia';
import type { RangeId } from '../api/types';

export const RANGES: { id: RangeId; label: string }[] = [
  { id: '24h', label: '24H' },
  { id: '7d', label: '7D' },
  { id: '30d', label: '30D' },
  { id: '90d', label: '90D' },
  { id: '12m', label: '12M' },
];

// ISO alpha-2 codes; WW = worldwide. Kept client-side; /api/v2/geos can replace it later.
export const GEOS: { id: string; label: string }[] = [
  { id: 'WW', label: 'Worldwide' },
  { id: 'GB', label: 'United Kingdom' },
  { id: 'RO', label: 'Romania' },
  { id: 'US', label: 'United States' },
  { id: 'DE', label: 'Germany' },
  { id: 'FR', label: 'France' },
  { id: 'NL', label: 'Netherlands' },
  { id: 'ES', label: 'Spain' },
  { id: 'IT', label: 'Italy' },
  { id: 'IN', label: 'India' },
  { id: 'BR', label: 'Brazil' },
  { id: 'AU', label: 'Australia' },
  { id: 'CA', label: 'Canada' },
];

export const CATEGORIES: { id: string; label: string }[] = [
  { id: 'all', label: 'All categories' },
  { id: 'technology', label: 'Technology' },
  { id: 'ai', label: 'Artificial Intelligence' },
  { id: 'business', label: 'Business' },
  { id: 'finance', label: 'Finance' },
  { id: 'politics', label: 'Politics' },
  { id: 'entertainment', label: 'Entertainment' },
  { id: 'gaming', label: 'Gaming' },
  { id: 'sports', label: 'Sports' },
  { id: 'science', label: 'Science' },
  { id: 'health', label: 'Health' },
  { id: 'environment', label: 'Environment' },
  { id: 'education', label: 'Education' },
  { id: 'marketing', label: 'Marketing' },
  { id: 'software-development', label: 'Software Development' },
  { id: 'travel', label: 'Travel' },
  { id: 'automotive', label: 'Automotive' },
];

export const useFiltersStore = defineStore('filters', {
  state: () => ({
    geo: 'WW' as string,
    category: 'all' as string,
    range: '7d' as RangeId,
    q: '' as string,
  }),
  getters: {
    params(state) {
      return {
        geo: state.geo === 'WW' ? undefined : state.geo,
        category: state.category,
        range: state.range,
      };
    },
  },
});
