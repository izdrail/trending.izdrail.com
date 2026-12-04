"""Instagram contract constants shared by collectors, analytics and the API (U1).
Every Instagram number carries one of these labels. Public Instagram media exposes no views, reach or follower counts,
so nothing here is allowed to present those for public posts."""
from __future__ import annotations

PROVIDER_HASHTAG = "instagram_hashtag"
PROVIDER_AUDIO = "instagram_audio"

# Graph API limits (https://developers.facebook.com/docs/instagram-platform/instagram-graph-api/reference/ig-hashtag/recent-media)
MAX_UNIQUE_HASHTAGS_PER_7D = 30        # per IG user; any recent_media/top_media call counts
RECENT_MEDIA_WINDOW_HOURS = 24
MAX_PAGE_SIZE = 50
WATCHLIST_SIZE = 30

TRUE_VALUES = ("1", "true", "yes", "on")


def flag_on(value) -> bool:
    """Env flags are on only for 1/true/yes/on. 'false', '0', '' and unset are off."""
    return str(value or "").strip().lower() in TRUE_VALUES


# metric_name -> (metric_type label, meaning). Anything we compute from sampled rows (means, shares, counts) is derived. Names are the stable contract for signals and snapshots.
METRICS = {
    "posts_per_hour_sampled": ("estimate", "Posts per hour seen in our 24h recent_media sample (a sample, not a total)"),
    "sample_size": ("measured", "Posts returned by the poll that this hashtag row is computed from"),
    "likes_mean_sampled": ("derived", "Mean like_count over sampled posts that show likes"),
    "comments_mean_sampled": ("derived", "Mean comments_count over sampled posts"),
    "engagement_mean_sampled": ("derived", "Mean (likes + comments) over sampled posts"),
    "video_share_sampled": ("derived", "Share of sampled posts that are video, 0..1"),
    "audio_rank": ("measured", "Position in Instagram's trending audio list, 1 is best"),
    "term_count": ("derived", "Mentions of a keyword in sampled captions"),
}

# What cannot be collected for public media, and why. Surfaced by the API as `unavailable`, never as a number.
UNAVAILABLE = {
    "views": "Instagram does not return view counts for public hashtag media (Insights cover owned accounts only).",
    "view_growth": "Needs views, which are not available for public media.",
    "engagement_rate": "Needs followers or reach, which are not returned for public media (usernames are hidden too).",
    "hashtag_total_posts": "The hashtag node exposes only id and name, no post count.",
    "audio_usage_count": "The Audio API documents no usage-count field.",
    "audio_reel_count": "The Audio API documents no per-audio Reel count.",
    "audio_to_media_link": "Only media_audio_type (music or original sound) is returned on media, not the audio id.",
}

# ---- Third-party audio source: kabo.sh (U4b). Not Instagram data we measured: a third party's observed sample. ----
PROVIDER_AUDIO_KABO = "instagram_audio_kabo"
SOURCE_META = "meta"
SOURCE_KABO = "kabo"
METRICS.update({
    "audio_reels_using": ("estimate", "Reels using the sound, as read by kabo.sh from Instagram's public pages (third-party sample)"),
    "audio_new_24h": ("estimate", "kabo.sh's reported 24-hour-equivalent increase in Reels using the sound (normalised, clamped at 0)"),
    "audio_top_reel_median_views": ("estimate", "Median views of the top ~dozen Reels Instagram shows on the sound's page (kabo.sh sample)"),
    "audio_top_reel_like_rate": ("estimate", "Likes divided by views over those same top Reels, in percent (kabo.sh sample)"),
})

# ---- Third-party hashtag source: ignix.social (U3b). Its terms forbid automated access; Stefan overrode that rule
# explicitly on 4 Dec 2026 ("Override and scrape it anyway (your risk call)", WhatsApp 06:09 GMT). ----
PROVIDER_HASHTAG_IGNIX = "instagram_hashtag_ignix"
SOURCE_IGNIX = "ignix"
METRICS.update({
    "hashtag_posts_total": ("estimate", "Public post count of the hashtag as read by ignix.social from Instagram, rounded (e.g. 577.9M); third-party, weekly"),
    "hashtag_posts_weekly_growth": ("derived", "Difference between two successive weekly totals we stored (derived by us; needs 2 weeks of data and is limited by the rounding of the totals)"),
})
HASHTAG_RANK_PREFIX = "hashtag_rank_"   # + ignix category slug, e.g. hashtag_rank_fitness: measured, 1 is best
UNAVAILABLE.pop("hashtag_total_posts", None)
UNAVAILABLE["hashtag_total_posts_official"] = "The official Graph API exposes no post count; totals come only from the third-party ignix.social sample."
