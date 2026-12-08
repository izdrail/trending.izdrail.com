"""15-minute social snapshot loop. Collects attention data only. It cannot place orders."""
import asyncio

from app.trading import social

INTERVAL_SECONDS = 15 * 60


def start_collector(session_factory, interval: int = INTERVAL_SECONDS) -> "asyncio.Task":
    async def loop():
        await asyncio.sleep(5)
        while True:
            await asyncio.to_thread(social.collect_once, session_factory)
            await asyncio.sleep(interval)
    return asyncio.create_task(loop())
