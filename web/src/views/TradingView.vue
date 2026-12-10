<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref, watch } from 'vue';
import { api } from '../api/client';
import Chart from '../components/Chart.vue';
import SectionCard from '../components/SectionCard.vue';

const B = '/api/v2/trading';
const RANGES = ['1D', '1W', '1M', '1Y', '5Y'];
const symbol = ref('UEC');
const range = ref('1M');
const status = ref<any>(null);
const account = ref<any>(null);
const positions = ref<any[]>([]);
const orders = ref<any[]>([]);
const equity = ref<any>(null);
const mentions = ref<any[]>([]);
const signals = ref<any[]>([]);
const bars = ref<any>(null);
const watchlist = ref<string[]>([]);
const newSymbol = ref('');
const history = ref<any>(null);
const ai = ref<any>(null);
const rec = ref<any>(null);
const recNote = ref('');
const orderResult = ref<any>(null);
const orderBusy = ref(false);
const errors = ref<Record<string, string>>({});
const TABS = [['news', 'News'], ['reddit', 'Reddit'], ['twitter', 'X'], ['telegram', 'Telegram'], ['youtube', 'YouTube'], ['tiktok', 'TikTok']];
const tab = ref('news');
const chatter = ref<any>(null);
const newsMerged = ref<any>(null);
const loadChatter = () => {
  const q = encodeURIComponent(symbol.value);
  load('chatter', `posts?symbol=${q}`, (v) => (chatter.value = v));
  load('newsMerged', `news?symbol=${q}`, (v) => (newsMerged.value = v));
};
const badge = (s: any) => (s?.count ? `${s.label} ${s.avg > 0 ? '+' : ''}${s.avg}` : 'no data');
const badgeCls = (l: string) => (l === 'positive' ? 'text-emerald-300' : l === 'negative' ? 'text-rose-300' : 'text-white/60');
// fdnpy enrichment (financialdata.net): context only, never feeds the paper-order button.
const M = '/api/v2/market';
const fund = ref<any>(null);
const earn = ref<any>(null);
const insider = ref<any>(null);
const insiderMap = computed<Record<string, any>>(() => Object.fromEntries((insider.value?.items ?? []).map((i: any) => [i.symbol, i])));
const fmt = (v: any, d = 2) => (typeof v === 'number' ? v.toLocaleString(undefined, { maximumFractionDigits: d }) : '-');
const big = (v: any) => (typeof v === 'number' ? Intl.NumberFormat(undefined, { notation: 'compact', maximumFractionDigits: 1 }).format(v) : '-');
const FUND_ROWS: [string, string, (v: any) => string][] = [
  ['price_to_earnings_ratio', 'P/E', (v) => fmt(v, 1)], ['forward_price_to_earnings_ratio', 'Fwd P/E', (v) => fmt(v, 1)],
  ['earnings_per_share', 'EPS', (v) => fmt(v)], ['price_to_book_ratio', 'P/B', (v) => fmt(v, 1)],
  ['dividend_yield', 'Div yield', (v) => (typeof v === 'number' ? `${(v * 100).toFixed(2)}%` : '-')],
  ['debt_to_equity_ratio', 'Debt/equity', (v) => fmt(v)], ['return_on_equity', 'ROE', (v) => (typeof v === 'number' ? `${(v * 100).toFixed(1)}%` : '-')],
  ['free_cash_flow', 'Free cash flow', big], ['ebitda', 'EBITDA', big], ['one_year_beta', 'Beta (1y)', (v) => fmt(v)],
];
const loadFund = async () => {
  fund.value = null;
  try { fund.value = await api.get(`${M}/fundamentals?symbol=${encodeURIComponent(symbol.value)}`); delete errors.value.fund; }
  catch (e: any) { errors.value.fund = e.message; }
};
const loadMarketWide = async () => {
  try { earn.value = await api.get(`${M}/earnings?days=7`); delete errors.value.earn; } catch (e: any) { errors.value.earn = e.message; }
  try { insider.value = await api.get(`${M}/radar`); delete errors.value.insider; } catch (e: any) { errors.value.insider = e.message; }
};
let poll: number | undefined;

async function load<T>(key: string, path: string, set: (v: T) => void) {
  try { set(await api.get<T>(`${B}/${path}`)); delete errors.value[key]; }
  catch (e: any) { errors.value[key] = e.message; }
}
const loadBars = () => load('bars', `bars?symbol=${encodeURIComponent(symbol.value)}&range=${range.value}`, (v) => (bars.value = v));
const loadHistory = () => load('history', `mentions/history?symbol=${encodeURIComponent(symbol.value)}&range=${range.value}`, (v) => (history.value = v));
async function addSymbol() {
  const sym = newSymbol.value.trim().toUpperCase();
  if (!sym) return;
  try { const r: any = await api.post(`${B}/watchlist`, { symbol: sym }); watchlist.value = r.symbols; symbol.value = sym; newSymbol.value = ''; delete errors.value.watchlist; }
  catch (e: any) { errors.value.watchlist = e.message; }
}
async function removeSymbol(sym: string) {
  try { const r: any = await api.del(`${B}/watchlist/${encodeURIComponent(sym)}`); watchlist.value = r.symbols; if (symbol.value === sym) symbol.value = watchlist.value[0] ?? 'SPY'; }
  catch (e: any) { errors.value.watchlist = e.message; }
}
const loadEquity = () => load('equity', `equity?range=${range.value === '1D' ? '1D' : range.value}`, (v) => (equity.value = v));

onMounted(async () => {
  await Promise.all([
    load('status', 'status', (v) => (status.value = v)),
    load('account', 'account', (v) => (account.value = v)),
    load('positions', 'positions', (v) => (positions.value = v as any[])),
    load('orders', 'orders?limit=15', (v) => (orders.value = v as any[])),
    load<any>('mentions', 'mentions?limit=15', (v) => (mentions.value = v.mentions)),
    load<any>('signals', 'signals', (v) => (signals.value = v.signals)),
    load('ai', 'ai', (v) => (ai.value = v)),
    load<any>('recommendation', 'recommendation', (v) => { rec.value = v.recommendation; recNote.value = v.reason ?? ''; }),
    load<any>('watchlist', 'watchlist', (v) => (watchlist.value = v.symbols)),
    loadBars(), loadEquity(), loadHistory(), loadChatter(), loadFund(), loadMarketWide(),
  ]);
});
watch([symbol, range], () => { loadBars(); loadEquity(); loadHistory(); });
watch(symbol, loadChatter);
watch(symbol, loadFund);
onBeforeUnmount(() => window.clearTimeout(poll));

async function placePaperOrder() {
  if (orderBusy.value) return;
  orderBusy.value = true;
  try {
    // Refresh the pick at click time: an open page can hold a recommendation the server has since replaced.
    const fresh: any = await api.get(`${B}/recommendation`);
    rec.value = fresh.recommendation; recNote.value = fresh.reason ?? '';
    const r0 = rec.value;
    if (!r0) { errors.value.paperOrder = recNote.value || 'No tradable recommendation right now.'; return; }
    if (!window.confirm(`Place a PAPER order on the Alpaca paper account (fake money)?\nBuy ${r0.suggestedQty} share(s) of ${r0.symbol} at market.`)) return;
    const r: any = await api.post(`${B}/paper-order`, { symbol: r0.symbol, qty: r0.suggestedQty, client_order_id: crypto.randomUUID() });
    orderResult.value = r.order;
    delete errors.value.paperOrder;
    load('orders', 'orders?limit=15', (v) => (orders.value = v as any[]));
    load('positions', 'positions', (v) => (positions.value = v as any[]));
    load('account', 'account', (v) => (account.value = v));
  } catch (e: any) { errors.value.paperOrder = e.message; }
  finally { orderBusy.value = false; }
}

async function runAi() {
  ai.value = await api.post(`${B}/ai`);
  const tick = async () => {
    ai.value = await api.get(`${B}/ai`);
    if (ai.value.busy) poll = window.setTimeout(tick, 4000);
  };
  poll = window.setTimeout(tick, 3000);
}

const money = (v: any) => (v == null ? '-' : Number(v).toLocaleString(undefined, { style: 'currency', currency: 'USD' }));
const pct = (v: any) => (v == null ? '-' : `${(Number(v) * 100).toFixed(2)}%`);

const mentionOpt = computed(() => {
  const h = history.value?.snapshots ?? [];
  return {
    grid: { left: 44, right: 16, top: 24, bottom: 30 },
    tooltip: { trigger: 'axis' },
    xAxis: { type: 'category', data: h.map((r: any) => r.at.slice(5, 16).replace('T', ' ')) },
    yAxis: { type: 'value', minInterval: 1, splitLine: { lineStyle: { color: 'rgba(255,255,255,0.08)' } } },
    series: [{ type: 'line', name: 'Mentions', data: h.map((r: any) => r.mentions), showSymbol: false, lineStyle: { width: 1.5, color: '#f59e0b' } }],
  };
});
const candle = computed(() => {
  const b = bars.value?.bars ?? [];
  const ind = bars.value?.indicators ?? {};
  const x = b.map((r: any) => r.t.slice(0, 16).replace('T', ' '));
  return {
    grid: { left: 52, right: 16, top: 24, bottom: 60 },
    tooltip: { trigger: 'axis' },
    xAxis: { type: 'category', data: x },
    yAxis: { scale: true, splitLine: { lineStyle: { color: 'rgba(255,255,255,0.08)' } } },
    dataZoom: [{ type: 'inside' }, { type: 'slider', height: 18, bottom: 8 }],
    series: [
      { type: 'candlestick', data: b.map((r: any) => [r.o, r.c, r.l, r.h]),
        itemStyle: { color: '#22c55e', color0: '#ef4444', borderColor: '#22c55e', borderColor0: '#ef4444' } },
      ...(ind.sma20 ? [{ type: 'line', name: 'SMA20', data: ind.sma20, showSymbol: false, lineStyle: { width: 1.5, color: '#a78bfa' } }] : []),
    ],
  };
});
const equityOpt = computed(() => {
  const e = equity.value;
  const ts: number[] = e?.timestamp ?? [];
  return {
    grid: { left: 60, right: 16, top: 20, bottom: 28 }, tooltip: { trigger: 'axis' },
    xAxis: { type: 'category', data: ts.map((t) => new Date(t * 1000).toISOString().slice(0, 10)) },
    yAxis: { scale: true, splitLine: { lineStyle: { color: 'rgba(255,255,255,0.08)' } } },
    series: [{ type: 'line', data: e?.equity ?? [], showSymbol: false, areaStyle: { opacity: 0.15 }, lineStyle: { color: '#ec4899' } }],
  };
});
const radar = computed(() => {
  const s = signals.value.slice(0, 6);
  const max = Math.max(5, ...s.map((x) => x.ratio));
  return {
    tooltip: {},
    radar: { indicator: s.map((x) => ({ name: x.ticker, max })), radius: '65%',
      splitLine: { lineStyle: { color: 'rgba(255,255,255,0.15)' } }, axisName: { color: 'rgba(255,255,255,0.8)' } },
    series: [{ type: 'radar', data: [{ value: s.map((x) => x.ratio), name: 'Attention ratio vs 24h ago' }],
      areaStyle: { opacity: 0.25 }, lineStyle: { color: '#7c3aed' }, itemStyle: { color: '#7c3aed' } }],
  };
});
</script>

<template>
  <div class="space-y-5">
    <div class="flex flex-wrap items-center justify-between gap-3">
      <div>
        <h1 class="text-2xl font-black">Trading <span class="gradient-text">(paper)</span></h1>
        <p class="text-xs text-white/40 mt-1">Alpaca paper account, fake money. The button places one small paper order per click. Auto-trade loop: {{ status?.autoTradeLoop ? 'ON' : 'OFF' }}. Attention signals are not trade advice.</p>
      </div>
      <div class="flex gap-2 items-center">
        <input v-model.lazy="symbol" class="input !w-28 uppercase" aria-label="Ticker" maxlength="6" @input="symbol = symbol.toUpperCase()" />
        <div class="flex gap-1" role="group" aria-label="Range">
          <button v-for="r in RANGES" :key="r" class="px-3 py-1.5 text-xs font-bold rounded-lg"
            :class="range === r ? 'bg-payflo-purple/40 text-white' : 'bg-white/5 text-white/50'" @click="range = r">{{ r }}</button>
        </div>
      </div>
    </div>

    <div class="flex flex-wrap items-center gap-2" aria-label="Watchlist">
      <span class="text-xs text-white/40">Watchlist</span>
      <span v-for="w in watchlist" :key="w" class="inline-flex items-center rounded-full text-xs font-bold"
        :class="symbol === w ? 'bg-payflo-purple/40 text-white' : 'bg-white/5 text-white/60'">
        <button class="pl-3 pr-1 py-1" @click="symbol = w">{{ w }}</button>
        <button class="pr-2 pl-1 py-1 text-white/40 hover:text-white" :aria-label="`Remove ${w}`" @click="removeSymbol(w)">x</button>
      </span>
      <form class="inline-flex gap-1" @submit.prevent="addSymbol">
        <input v-model="newSymbol" class="input !w-24 !py-1 uppercase" aria-label="Add ticker" maxlength="10" placeholder="Add ticker" />
        <button class="px-3 py-1 text-xs font-bold rounded-lg bg-white/10" type="submit">Add</button>
      </form>
      <span v-if="errors.watchlist" class="text-xs text-amber-300" role="alert">{{ errors.watchlist }}</span>
    </div>

    <SectionCard title="What to trade" subtitle="Rule-based pick from attention signals. Paper account only, fake money.">
      <div v-if="rec" class="flex flex-wrap items-center gap-4">
        <div>
          <button class="text-2xl font-black underline-offset-2 hover:underline" @click="symbol = rec.symbol">{{ rec.symbol }}</button>
          <div class="text-xs text-white/50">{{ rec.name }} · {{ rec.strength }} attention · x{{ rec.attentionRatio }} vs 24h ago</div>
        </div>
        <ul class="text-sm text-white/70 list-disc pl-5 space-y-0.5">
          <li v-for="(r, i) in rec.reasons" :key="i">{{ r }}</li>
          <li v-if="rec.runnerUps?.length" class="text-white/40">Runner-up: {{ rec.runnerUps.join(', ') }}</li>
        </ul>
        <div class="ml-auto flex flex-col items-end gap-1">
          <button class="px-4 py-2 text-sm font-bold rounded-lg bg-emerald-500/20 text-emerald-300 hover:bg-emerald-500/30 disabled:opacity-40"
            :disabled="orderBusy" @click="placePaperOrder">
            {{ orderBusy ? 'Placing...' : `Paper trade: buy ${rec.suggestedQty} ${rec.symbol}` }}
          </button>
          <span class="text-[11px] text-white/40">Market order, day. One click = one small order. Never live.</span>
        </div>
      </div>
      <p v-else class="text-sm text-white/50">{{ recNote || 'No attention signal right now - nothing to recommend.' }}</p>
      <p v-if="orderResult" class="mt-2 text-sm text-emerald-300" role="status">
        Paper order placed: {{ orderResult.side }} {{ orderResult.qty }} {{ orderResult.symbol }} ({{ orderResult.status }})
      </p>
      <p v-if="errors.paperOrder" class="mt-2 text-sm text-rose-300" role="alert">Paper order failed: {{ errors.paperOrder }}</p>
      <p v-if="rec" class="mt-2 text-[11px] text-white/35">{{ rec.disclaimer }}</p>
    </SectionCard>

    <div v-if="errors.account" class="glass-card text-amber-300 text-sm" role="alert">Account unavailable: {{ errors.account }}</div>
    <div v-else class="grid grid-cols-2 md:grid-cols-4 gap-3">
      <div class="glass-card !p-4"><div class="text-xs text-white/40">Equity</div><div class="text-xl font-black">{{ money(account?.equity) }}</div></div>
      <div class="glass-card !p-4"><div class="text-xs text-white/40">Cash</div><div class="text-xl font-black">{{ money(account?.cash) }}</div></div>
      <div class="glass-card !p-4"><div class="text-xs text-white/40">Buying power</div><div class="text-xl font-black">{{ money(account?.buying_power) }}</div></div>
      <div class="glass-card !p-4"><div class="text-xs text-white/40">Status</div><div class="text-xl font-black">{{ account?.status ?? '-' }}</div></div>
    </div>

    <SectionCard title="Earnings this week" subtitle="Watchlist companies reporting in the next 7 days. financialdata.net, US Eastern. Context only.">
      <p v-if="errors.earn" class="text-xs text-amber-300" role="alert">{{ errors.earn }}</p>
      <p v-else-if="earn && !earn.available" class="text-sm text-white/40">{{ earn.reason === 'premium_required' ? 'Needs the fdnpy Premium plan.' : 'fdnpy is not connected yet.' }}</p>
      <p v-else-if="!earn?.items?.length" class="text-sm text-white/40">No watchlist earnings in the next 7 days.</p>
      <div v-else class="flex gap-2 overflow-x-auto pb-1" aria-label="Earnings calendar strip">
        <button v-for="e in earn.items" :key="e.symbol + e.reportDate" class="shrink-0 rounded-lg bg-white/5 px-3 py-2 text-left" @click="symbol = e.symbol">
          <div class="text-xs text-white/40">{{ e.reportDate }}</div><div class="font-black">{{ e.symbol }}</div>
          <div class="text-[11px] text-white/50">EPS est. {{ fmt(e.epsForecast) }}</div></button>
      </div>
    </SectionCard>

    <SectionCard :title="`${symbol} fundamentals`" subtitle="financialdata.net, latest fiscal year. Context only: Alpaca stays the source for prices and orders.">
      <p v-if="errors.fund" class="text-xs text-amber-300" role="alert">{{ errors.fund }}</p>
      <p v-else-if="fund && !fund.available" class="text-sm text-white/40">{{ fund.reason === 'no_key' ? 'fdnpy is not connected yet. Add FDN_API_KEY to turn this on.' : fund.message }}</p>
      <p v-else-if="!fund" class="text-sm text-white/40">Loading...</p>
      <p v-else-if="fund.empty" class="text-sm text-white/40">No fundamentals for {{ symbol }}.</p>
      <template v-else>
        <p class="text-sm mb-2">{{ fund.name }} <span class="text-white/40">{{ fund.industry }} / {{ fund.exchange }} / market cap {{ big(fund.marketCap) }} / FY{{ fund.fiscalYear }} ({{ fund.periodEnd }})</span></p>
        <dl class="grid grid-cols-2 md:grid-cols-5 gap-3">
          <div v-for="r in FUND_ROWS" :key="r[0]" class="glass-card !p-3"><dt class="text-xs text-white/40">{{ r[1] }}</dt><dd class="font-black">{{ r[2](fund.metrics?.[r[0]]) }}</dd></div>
        </dl>
      </template>
    </SectionCard>

    <div class="grid lg:grid-cols-2 gap-5">
      <SectionCard :title="`${symbol} candles`" subtitle="Alpaca IEX bars, delayed. Daily bars can be stale.">
        <Chart :option="candle" :empty="!bars?.bars?.length" height="340px" aria-label="Candlestick chart" />
        <p v-if="errors.bars" class="text-xs text-amber-300">{{ errors.bars }}</p>
      </SectionCard>
      <SectionCard :title="`${symbol} forum mentions`" subtitle="r/wsb, /biz/, r/stocks combined. Zero means not listed.">
        <Chart :option="mentionOpt" :empty="!history?.snapshots?.length" height="340px" aria-label="Mention history" />
        <p v-if="errors.history" class="text-xs text-amber-300">{{ errors.history }}</p>
      </SectionCard>
      <SectionCard title="Paper equity" :subtitle="`Range ${range}`">
        <Chart :option="equityOpt" :empty="!equity?.equity?.length" height="340px" aria-label="Equity curve" />
      </SectionCard>
    </div>

    <div class="grid lg:grid-cols-2 gap-5">
      <SectionCard title="Signal radar" subtitle="Attention only: mentions now vs 24h ago">
        <Chart :option="radar" :empty="!signals.length" height="300px" aria-label="Signal radar" />
        <ul class="text-sm mt-2 space-y-1">
          <li v-for="s in signals" :key="s.ticker"><button class="font-bold underline-offset-2 hover:underline" @click="symbol = s.ticker">{{ s.ticker }}</button>
            <span class="text-white/50">&nbsp;{{ s.strength }} attention, {{ s.mentions }} mentions (x{{ s.ratio }})</span>
            <span v-if="insiderMap[s.ticker]?.bias" class="ml-2 text-xs rounded-full px-2 py-0.5"
              :class="insiderMap[s.ticker].bias === 'buying' ? 'bg-emerald-500/15 text-emerald-300' : insiderMap[s.ticker].bias === 'selling' ? 'bg-rose-500/15 text-rose-300' : 'bg-white/10 text-white/50'"
              :title="`Insider open-market net, last 90 days: ${big(insiderMap[s.ticker].netValue)} USD`">insiders {{ insiderMap[s.ticker].bias }}</span></li>
        </ul>
      </SectionCard>
      <SectionCard title="Attention leaderboard" subtitle="Combined tracked forums">
        <table class="w-full"><thead><tr><th class="th">Ticker</th><th class="th">Mentions</th><th class="th">24h ago</th><th v-if="insider?.available" class="th" title="Open-market insider buys minus sells, 90 days (fdnpy Premium)">Insiders 90d</th></tr></thead>
          <tbody><tr v-for="m in mentions" :key="m.ticker"><td class="td font-bold"><button @click="symbol = m.ticker">{{ m.ticker }}</button></td>
            <td class="td">{{ m.mentions }}</td><td class="td text-white/50">{{ m.mentions24hAgo }}</td>
            <td v-if="insider?.available" class="td text-xs">{{ insiderMap[m.ticker]?.error ? 'n/a' : insiderMap[m.ticker] ? `${insiderMap[m.ticker].bias} ${big(insiderMap[m.ticker].netValue)}` : '-' }}</td></tr></tbody></table>
      </SectionCard>
    </div>

    <SectionCard :title="`${symbol} news & chatter`" subtitle="Each item shows its source. Scraped posts are untrusted public text; sentiment is a word-list score, not advice. Kept separate from ApeWisdom.">
      <div class="flex flex-wrap gap-2 mb-3" role="tablist">
        <button v-for="t in TABS" :key="t[0]" role="tab" :aria-selected="tab === t[0]" class="rounded-full px-3 py-1 text-xs font-bold"
          :class="tab === t[0] ? 'bg-white/20' : 'bg-white/5'" @click="tab = t[0]">{{ t[1] }}
          <span v-if="t[0] !== 'news'" :class="badgeCls(chatter?.networks?.[t[0]]?.sentiment?.label)">{{ badge(chatter?.networks?.[t[0]]?.sentiment) }}</span></button>
      </div>
      <template v-if="tab === 'news'">
        <p v-if="errors.newsMerged" class="text-xs text-amber-300" role="alert">{{ errors.newsMerged }}</p>
        <p v-else-if="!newsMerged?.items?.length" class="text-sm text-white/40">No items.</p>
        <ul v-else class="space-y-2 text-sm">
          <li v-for="(i, n) in newsMerged.items" :key="n"><span class="text-xs text-white/40">{{ i.source }}<template v-if="i.publisher"> / {{ i.publisher }}</template></span><br />
            <a v-if="i.url" :href="i.url" target="_blank" rel="noopener noreferrer nofollow">{{ i.title }}</a><span v-else>{{ i.title }}</span></li>
        </ul>
      </template>
      <template v-else>
        <p v-if="errors.chatter" class="text-xs text-amber-300" role="alert">{{ errors.chatter }}</p>
        <p v-else-if="chatter?.status?.[tab]?.state === 'unavailable'" class="text-sm text-amber-300">Unavailable: {{ chatter.status[tab].error || 'network blocked' }}</p>
        <p v-else-if="chatter?.status?.[tab]?.state === 'pending'" class="text-sm text-white/40">Not scraped yet. The collector runs every 45 minutes.</p>
        <p v-else-if="!chatter?.networks?.[tab]?.items?.length" class="text-sm text-white/40">No posts in the last {{ chatter?.windowDays }} days.</p>
        <ul v-else class="space-y-2 text-sm">
          <li v-for="p in chatter.networks[tab].items" :key="p.id"><span class="text-xs text-white/40">{{ p.source }}<template v-if="p.author"> / {{ p.author }}</template></span>
            <span class="text-xs ml-2" :class="badgeCls(p.sentimentLabel)">{{ p.sentimentLabel }}</span><br />
            <a v-if="p.url" :href="p.url" target="_blank" rel="noopener noreferrer nofollow">{{ (p.text || '').slice(0, 220) }}</a><span v-else>{{ (p.text || '').slice(0, 220) }}</span></li>
        </ul>
      </template>
    </SectionCard>

    <div class="grid lg:grid-cols-2 gap-5">
      <SectionCard title="Positions">
        <p v-if="!positions.length" class="text-sm text-white/40">No open paper positions.</p>
        <table v-else class="w-full"><thead><tr><th class="th">Symbol</th><th class="th">Qty</th><th class="th">Value</th><th class="th">P/L</th></tr></thead>
          <tbody><tr v-for="p in positions" :key="p.symbol"><td class="td font-bold">{{ p.symbol }}</td><td class="td">{{ p.qty }}</td>
            <td class="td">{{ money(p.market_value) }}</td><td class="td">{{ money(p.unrealized_pl) }}</td></tr></tbody></table>
      </SectionCard>
      <SectionCard title="Recent orders" subtitle="History only. This page cannot place orders.">
        <p v-if="!orders.length" class="text-sm text-white/40">No orders.</p>
        <table v-else class="w-full"><thead><tr><th class="th">Symbol</th><th class="th">Side</th><th class="th">Qty</th><th class="th">Status</th></tr></thead>
          <tbody><tr v-for="o in orders" :key="o.id"><td class="td font-bold">{{ o.symbol }}</td><td class="td">{{ o.side }}</td><td class="td">{{ o.qty }}</td><td class="td">{{ o.status }}</td></tr></tbody></table>
      </SectionCard>
    </div>

    <SectionCard title="AI desk" subtitle="Display-only watch ideas. Not advice, never an order.">
      <button class="btn-secondary" :disabled="ai?.busy" @click="runAi">{{ ai?.busy ? 'Analysing…' : 'Run AI analysis' }}</button>
      <p v-if="ai?.error" class="text-sm text-amber-300 mt-2" role="alert">{{ ai.error }}</p>
      <div v-if="ai?.result" class="mt-3 space-y-2 text-sm">
        <p>{{ ai.result.summary }}</p>
        <p class="text-white/60">{{ ai.result.modelNote }}</p>
        <ul class="space-y-1"><li v-for="i in ai.result.ideas" :key="i.ticker"><b>{{ i.ticker }}</b> {{ i.stance }} (low confidence): {{ i.reason }} <span class="text-white/40">Risk: {{ i.risks }}</span></li></ul>
        <p class="text-xs text-white/40">{{ ai.result.limitations }}</p>
      </div>
    </SectionCard>
  </div>
</template>
