
## Implementation notes (U7, additive only, no breaking change to the draft)
- Ranges: `24h|7d|30d|90d` (422 otherwise). No `from`/`to` yet.
- `/audio` items add `in_latest_list` (false when a sound dropped off the newest list; sorted after listed ones). `rank_movement` and the kabo estimate fields are `unavailable` with a reason when not backed by data. `/audio?sort=` is `rank|momentum|new`; `q` filters title/artist.
- `/hashtags`: `total` carries `rounded: true` and `as_of`; `weekly_growth` carries `delta`, `reliable`, `rounding_error`, `n` = weeks. `sort=emerging` lists only tags with reliable positive growth. `category_rank` is the position in the Ignix category list.
- `/overview` returns `{sections: {audio, hashtags, reels, topics}}`, each `{coverage, top: [<=3]}`.
- `/reels` and `/topics` return `items: []` plus coverage `needs_credentials` until Meta data exists (U5/U6 fill them).
- `/status` -> `{providers: [{provider, status, interval_minutes, last_run_status, last_run_at, last_ok_at, freshness, blocked_by}], unavailable: {...}}`.
- `/snapshots` supports `audio` and `hashtags` (latest observation of the day); `topics` returns an empty snapshot until U6.
- Not yet built: `/explanations` (U8).
- Explanations (U8, built): `POST /explanations {section: audio|hashtags|topics, key, refresh?}` returns `{section, key, state: ok|insufficient_data, text, ai_generated, grounded_on:[{metric,value,type,source}], llm_status, model, generated_at, cached, id}` (`id` only when the text is a cached AI answer). `GET /explanations/{id}` reads a cached one. `key` = audio id or hashtag name. `insufficient_data` carries `reason` and never calls the model (audio needs 2 rank observations from one source, hashtags need 2 weekly snapshots, topics are always insufficient until U6). If the model is down or its answer contains a number not in the evidence, `text` is a deterministic summary of the stored metrics, `ai_generated` is false and `llm_status` says why. Explanations never state causes: the data holds no captions or creators.
