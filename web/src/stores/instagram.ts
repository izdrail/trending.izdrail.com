// Instagram dashboard store (U9). Sections load independently so a
// needs_credentials or failing section never blanks the others.
import { defineStore } from 'pinia';
import { ig } from '../api/instagram';
import type {
  IgAudioDetail, IgAudioItem, IgCoverage, IgExplanation, IgHashtagDetail, IgHashtagItem,
  IgListParams, IgProviderStatus, IgRange, IgReelAgg, IgTopicItem,
} from '../api/instagram';

export const IG_RANGES: { id: IgRange; label: string }[] = [
  { id: '24h', label: '24H' },
  { id: '7d', label: '7D' },
  { id: '30d', label: '30D' },
  { id: '90d', label: '90D' },
];

export const AUDIO_SORTS = [
  { id: 'rank', label: 'Rank' },
  { id: 'momentum', label: 'Momentum' },
  { id: 'new', label: 'New' },
];
export const HASHTAG_SORTS = [
  { id: 'total', label: 'Total posts' },
  { id: 'growth', label: 'Weekly growth' },
  { id: 'rank', label: 'Category rank' },
  { id: 'emerging', label: 'Emerging' },
];
export const REEL_SORTS = [
  { id: 'engagement', label: 'Engagement' },
  { id: 'velocity', label: 'Like velocity' },
];
export const TOPIC_SORTS = [
  { id: 'emerging', label: 'Emerging score' },
  { id: 'volume', label: 'Volume' },
];

interface SectionState<T> {
  items: T[];
  coverage: IgCoverage | null;
  loading: boolean;
  error: string | null;
  /** Date of the historical snapshot being shown, or null for the live list. */
  snapshotDate: string | null;
}

interface ExplanationState {
  data: IgExplanation | null;
  loading: boolean;
  error: string | null;
}

interface DetailState<T> {
  key: string | null;
  item: T | null;
  loading: boolean;
  error: string | null;
}

const blankSection = <T>(): SectionState<T> => ({ items: [], coverage: null, loading: false, error: null, snapshotDate: null });
const blankDetail = <T>(): DetailState<T> => ({ key: null, item: null, loading: false, error: null });

export const useInstagramStore = defineStore('instagram', {
  state: () => ({
    range: '7d' as IgRange,
    category: 'all' as string,
    q: '' as string,

    providers: [] as IgProviderStatus[],
    statusLoading: false,
    statusError: null as string | null,
    headlines: {} as Record<string, string>,

    audioSort: 'rank',
    hashtagSort: 'total',
    reelSort: 'engagement',
    topicSort: 'emerging',

    audio: blankSection<IgAudioItem>(),
    hashtags: blankSection<IgHashtagItem>(),
    reels: blankSection<IgReelAgg>(),
    topics: blankSection<IgTopicItem>(),

    snapshotDates: {} as Record<string, string[]>,

    audioDetail: blankDetail<IgAudioDetail>(),
    hashtagDetail: blankDetail<IgHashtagDetail>(),

    explanations: {} as Record<string, ExplanationState>,
  }),

  getters: {
    params(state): IgListParams {
      return {
        range: state.range,
        category: state.category,
        q: state.q.trim() || undefined,
      };
    },
    providerStatus(state) {
      return (name: string): IgProviderStatus | undefined =>
        state.providers.find((p) => p.provider === name);
    },
  },

  actions: {
    async loadStatus() {
      this.statusLoading = true;
      this.statusError = null;
      try {
        const env = await ig.status();
        this.providers = env.data.providers;
      } catch (e) {
        this.statusError = e instanceof Error ? e.message : 'failed to load status';
      } finally {
        this.statusLoading = false;
      }
    },

    async loadOverview() {
      try {
        const env = await ig.overview();
        const sections = env.data?.sections ?? {};
        this.headlines = Object.fromEntries(
          Object.entries(sections).map(([k, s]) => [k, s?.headline ?? '']),
        );
      } catch {
        this.headlines = {}; // headlines are decorative; never block the page on them
      }
    },

    listParams(extra?: IgListParams): IgListParams {
      return { ...this.params, limit: 25, ...extra };
    },

    async loadSection(section: 'audio' | 'hashtags' | 'reels' | 'topics') {
      const target = this[section] as SectionState<never>;
      target.loading = true;
      target.error = null;
      target.snapshotDate = null;
      try {
        let res;
        if (section === 'audio') res = await ig.audio(this.listParams({ sort: this.audioSort }));
        else if (section === 'hashtags') res = await ig.hashtags(this.listParams({ sort: this.hashtagSort }));
        else if (section === 'reels') res = await ig.reels(this.listParams({ sort: this.reelSort }));
        else res = await ig.topics(this.listParams({ sort: this.topicSort }));
        target.items = res.items as never[];
        target.coverage = res.coverage;
      } catch (e) {
        target.error = e instanceof Error ? e.message : 'failed to load';
        target.items = [];
        target.coverage = null;
      } finally {
        target.loading = false;
      }
    },

    async loadAll() {
      await Promise.all([
        this.loadSection('audio'),
        this.loadSection('hashtags'),
        this.loadSection('reels'),
        this.loadSection('topics'),
      ]);
    },

    async loadSnapshotDates(section: 'audio' | 'hashtags') {
      if (this.snapshotDates[section]) return;
      try {
        this.snapshotDates = { ...this.snapshotDates, [section]: await ig.snapshotDates(section) };
      } catch {
        this.snapshotDates = { ...this.snapshotDates, [section]: [] };
      }
    },

    /** Switch a section to a stored historical snapshot, or back to live when date is null. */
    async showSnapshot(section: 'audio' | 'hashtags', date: string | null) {
      if (!date) {
        await this.loadSection(section);
        return;
      }
      const target = this[section] as SectionState<never>;
      target.loading = true;
      target.error = null;
      try {
        const res = await ig.snapshot(section, date);
        target.items = res.items as never[];
        target.coverage = res.coverage;
        target.snapshotDate = date;
      } catch (e) {
        target.error = e instanceof Error ? e.message : 'failed to load snapshot';
      } finally {
        target.loading = false;
      }
    },

    async selectAudio(id: string | null) {
      if (!id) { this.audioDetail = blankDetail<IgAudioDetail>(); return; }
      if (this.audioDetail.key === id && this.audioDetail.item) return;
      this.audioDetail = { ...blankDetail<IgAudioDetail>(), key: id, loading: true };
      try {
        this.audioDetail.item = await ig.audioDetail(id, this.listParams());
      } catch (e) {
        this.audioDetail.error = e instanceof Error ? e.message : 'failed to load audio detail';
      } finally {
        this.audioDetail.loading = false;
      }
    },

    async selectHashtag(name: string | null) {
      if (!name) { this.hashtagDetail = blankDetail<IgHashtagDetail>(); return; }
      if (this.hashtagDetail.key === name && this.hashtagDetail.item) return;
      this.hashtagDetail = { ...blankDetail<IgHashtagDetail>(), key: name, loading: true };
      try {
        this.hashtagDetail.item = await ig.hashtagDetail(name, this.listParams());
      } catch (e) {
        this.hashtagDetail.error = e instanceof Error ? e.message : 'failed to load hashtag detail';
      } finally {
        this.hashtagDetail.loading = false;
      }
    },

    /** Ask the backend to explain a section key (audio id / hashtag name). Cached client-side. */
    async loadExplanation(section: string, key: string) {
      const cacheKey = `${section}:${key}`;
      const existing = this.explanations[cacheKey];
      if (existing?.data || existing?.loading) return;
      this.explanations = { ...this.explanations, [cacheKey]: { data: null, loading: true, error: null } };
      try {
        const data = await ig.explain(section, key);
        this.explanations = { ...this.explanations, [cacheKey]: { data, loading: false, error: null } };
      } catch (e) {
        this.explanations = {
          ...this.explanations,
          [cacheKey]: { data: null, loading: false, error: e instanceof Error ? e.message : 'failed to load explanation' },
        };
      }
    },

    explanationFor(section: string, key: string): ExplanationState {
      return this.explanations[`${section}:${key}`] ?? { data: null, loading: false, error: null };
    },
  },
});
