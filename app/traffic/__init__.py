"""Traffic section: port of trafic.izdrail.com into Trending as /api/v2/traffic.

Additive only: every table carries the tr_ prefix and is created by migration
_v8_traffic. Auth is the app's existing session middleware; this package adds
no login of its own. Real data only - there is no demo mode here.
"""
