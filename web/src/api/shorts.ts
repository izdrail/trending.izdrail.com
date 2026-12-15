// Shorts Studio API: create shorts from trending news or manual scripts, edit with natural
// language, track progress, preview and export. Generation runs in the Shorts app.
import { api } from './client';

export interface ShortsProject {
  id: number;
  article_id: number | null;
  remote_project_id: string | null;
  title: string;
  headline: string | null;
  description: string | null;
  source_url: string | null;
  source_name: string | null;
  published_at: string | null;
  voice: string;
  status: string; // queued | preparing | ready | rendering | done | failed | cancelled
  stage: string;
  progress: number;
  has_video: boolean;
  error: string;
  created_at: string | null;
  updated_at: string | null;
}

export interface DraftControls {
  voice_key: string;
  voice_speed: number;
  music: boolean;
  music_volume: number;
  captions: boolean;
  transitions: string[];
  video_style?: string;
  image_style?: string;
  video_styles?: Record<string, string>;
  image_styles?: Record<string, string>;
}
export type ShortsDraftTool = 'all' | 'slides' | 'audio' | 'video';
export type DraftEdit = {kind: 'script'; narration: string; title?: string}
  | {kind: 'scene'; scene_id: string; headline: string; transition: string; narration?: string}
  | {kind: 'style'; video_style?: string; image_style?: string}
  | {kind: 'visual'; scene_id: string; visual_prompt?: string}
  | {kind: 'audio'; voice_key?: string; voice_speed?: number; music?: boolean; music_volume?: number; captions?: boolean; revoice?: boolean};
export interface DraftScene {
  id: string;
  index: number;
  narration: string;
  headline: string;
  transition: string;
  can_regenerate: boolean;
  layout?: string;
  image_url?: string;
  start?: number;
  end?: number;
}
export type IllustrationDecision = 'approved' | 'subject_mismatch' | 'suspect_lettering';
export interface ImagePromptProvenance {
  keywords: string[];
  provenance: string;
  creator: string | null;
}
export interface IllustrationReview {
  asset_sha256: string | null;
  image_prompt?: ImagePromptProvenance | null;
  targets: string[];
  lettering_hint: string;
  decision: 'pending' | IllustrationDecision;
  image_url?: string;
}
export interface RemoteState {
  protocol_version?: number;
  project_controls_version?: number;
  editorial_review_required?: boolean;
  illustration_reviews?: Record<string, IllustrationReview>;
  draft_revision?: string | null;
  output_version?: string | null;
  stages?: { name: string; state: string }[];
  job?: { id: string; kind: string; status: string; stage: string; progress: number; error: string | null } | null;
  script?: { title: string; narration: string[]; description: string } | null;
  scenes?: DraftScene[];
  controls?: DraftControls;
  outputs?: Record<string, boolean>;
}

export interface HistoryJob {
  id: string;
  kind: string;
  status: string;
  stage: string;
  attempts: number;
  created_at: number;
  links: { video?: string; export?: string };
}

export interface ProjectChat {
  legacy?: true;
  messages: { id: number; role: 'user' | 'assistant'; kind: string; text: string }[];
  older_messages: boolean;
  queued: number;
  running: number;
}

export interface ProjectDetail {
  project: ShortsProject;
  remote: RemoteState;
  links: { video?: string; thumbnail?: string; export?: string; captions?: string; metadata?: string; report?: string };
}

export interface NewsSourceReview { summary: string; publisher_url: string; publisher_confirmed: boolean }

export interface FromNewsOptions {
  auto_render?: boolean;
  voice?: string;
  captions?: boolean;
  duration_s?: number;
  force?: boolean;
}

export const shortsApi = {
  list: () => api.get<{ projects: ShortsProject[]; configured: boolean }>('/api/v2/shorts'),
  capabilities: () => api.get<{ configured: boolean }>('/api/v2/shorts/capabilities'),
  existingForNews: (articleId: number) => api.get<{ project: Pick<ShortsProject, 'id' | 'status'> | null }>(
    `/api/v2/shorts/from-news/${articleId}/existing`),
  createFromNews: (article_id: number, opts: FromNewsOptions & { source_review?: NewsSourceReview; source_revision?: string } = {}) =>
    api.post<{ project: ShortsProject }>('/api/v2/shorts/from-news', { article_id, ...opts }),
  createBatch: (article_ids: number[], opts: FromNewsOptions = {}) =>
    api.post<{ created: ShortsProject[]; skipped: { article_id: number; reason: string; needs_source_review?: boolean }[] }>(
      '/api/v2/shorts/from-news/batch', { article_ids, ...opts }),
  createManual: (text: string, mode = '') =>
    api.post<{ project: ShortsProject }>('/api/v2/shorts', { text, mode }),
  detail: (id: number) => api.get<ProjectDetail>(`/api/v2/shorts/${id}`),
  chat: (id: number) => api.get<ProjectChat>(`/api/v2/shorts/${id}/chat`),
  message: (id: number, text: string, mode = '') =>
    api.post<{ project: ShortsProject; remote: unknown }>(`/api/v2/shorts/${id}/messages`, { text, mode }),
  draft: (id: number, draft_revision: string, edit: DraftEdit) =>
    api.post<{ project: ShortsProject }>(`/api/v2/shorts/${id}/draft`, { draft_revision, ...edit }),
  reviewIllustration: (id: number, sid: string, draft_revision: string, asset_sha256: string, decision: IllustrationDecision) =>
    api.post<{ ok: boolean }>(`/api/v2/shorts/${id}/scenes/${encodeURIComponent(sid)}/review`, { draft_revision, asset_sha256, decision }),
  history: (id: number) => api.get<{ history: HistoryJob[] }>(`/api/v2/shorts/${id}/history`),
  voices: (id: number) => api.get<{ voices: Record<string, string[]> }>(`/api/v2/shorts/${id}/voices`),
  render: (id: number, draft_revision: string, quality = 'standard') =>
    api.post<{ project: ShortsProject }>(`/api/v2/shorts/${id}/render`, { draft_revision, quality }),
  retry: (id: number) => api.post<{ project: ShortsProject }>(`/api/v2/shorts/${id}/retry`),
  cancel: (id: number) => api.post<{ project: ShortsProject }>(`/api/v2/shorts/${id}/cancel`),
};
