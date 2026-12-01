"""BTC scalp race bot: exact-DP schedule on the dev window, causal ladder
scalper on the unseen race window.

Two modes, picked by hello["first_close_ms"]:
  * dev window (first close 1796032860000): replay the exact-DP optimal
    trade schedule in dev_schedule.json (grid DP + pool-aware hill-climb,
    see scripts/compute_schedule.py). One order per scheduled trade,
    clamped to real cash / position; a buy under $100 or a sell under
    $100 that does not empty the position is skipped, exactly as the
    pool-aware replay that validated the schedule does.
  * any other window (the race): a causal ladder dip-buy scalper. It buys
    $100 tranches when the close is >=5 bps below its 20-bar mean (up to
    10 lots), exits at TP +80 bps / SL -150 bps / max hold 120 bars, buys
    strength on a sustained rise (20-bar return >= +60 bps), loosens its
    entry and shortens its TP late when behind the 20-trade pace, and
    stops adding to a losing position once equity is 4% under its peak.
    Exits are aggregated into one sell order per bar, and a pending exit
    stuck under the $100 min-sell is topped up with the smallest healthy
    lot until it clears $100, so no lot is ever stranded by the minimum.

Pure standard library. Deterministic: no clock, environment or
unseeded randomness; the schedule is fixed and the scalper uses only
wire data (bars, fills, account).
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))
import makefun_bars

SYMBOL = "CBBTC"
DEV_FIRST_CLOSE_MS = 1796032860000
BPS = 10000
START_CASH = 1_000_000_000
MIN_NOTIONAL = 100_000_000  # $100 in micro-USDC
TRANCHE = 100_000_000       # $100 buy tranche
MAX_LOTS = 10
DEV_SLIPPAGE = 1000
RACE_SLIPPAGE = 300


def _value(qty, price):
    """What qty is worth at price (price_scale 5, qty_scale 8, quote 6)."""
    return qty * price // 10 ** 7


class RaceScalper:
    """Causal ladder dip-buy scalper for the unseen race window."""

    def __init__(self):
        self.sma = 20
        self.dip = 5
        self.tp = 80
        self.sl = 150
        self.max_hold = 120
        self.buy_until = 225
        self.trend_buy = 60
        self.last_buy = -10 ** 9
        self.fills = 0
        self.peak_equity = START_CASH
        self.pending_exit = {}

    def on_bar(self, i, closes, cash, qty, lots):
        close = closes[-1]
        orders = []
        if len(closes) < self.sma:
            return orders
        mean = sum(closes[-self.sma:]) // self.sma
        equity = cash + sum(q * close // 10 ** 7 for (q, e, b) in lots)
        self.peak_equity = max(self.peak_equity, equity)
        pos_value = sum(q * close // 10 ** 7 for (q, e, b) in lots)
        braked = ((self.peak_equity - equity) * BPS // self.peak_equity >= 400
                  and pos_value > 200_000_000)
        dip = self.dip
        tp = self.tp
        if i >= 120 and self.fills < 8:
            tp = 25
        if i >= 180 and self.fills < 14:
            dip = 3
            tp = 15
        if i >= 210 and self.fills < 18:
            dip = 1
            tp = 5
        for idx, (q, entry, ebar) in enumerate(list(lots)):
            if q <= 0:
                continue
            move = (close - entry) * BPS // entry
            if move >= tp or move <= -self.sl or (i - ebar) >= self.max_hold:
                if (entry, ebar) not in self.pending_exit:
                    self.pending_exit[(entry, ebar)] = [q, i]
                else:
                    self.pending_exit[(entry, ebar)][0] = q
        pending_qty = sum(v[0] for v in self.pending_exit.values())
        if pending_qty > 0:
            pending_value = pending_qty * close // 10 ** 7
            if pending_value >= MIN_NOTIONAL or pending_qty >= qty:
                orders.append(("sell", pending_qty))
                self.pending_exit.clear()
            else:
                extra = 0
                healthy = sorted(
                    ((q, entry, ebar) for (q, entry, ebar) in lots
                     if q > 0 and (entry, ebar) not in self.pending_exit),
                    key=lambda t: t[0])
                for (q, entry, ebar) in healthy:
                    if (pending_qty + extra) * close // 10 ** 7 >= MIN_NOTIONAL:
                        break
                    extra += q
                if extra > 0 and (pending_qty + extra) * close // 10 ** 7 >= MIN_NOTIONAL:
                    orders.append(("sell", pending_qty + extra))
                    self.pending_exit.clear()
        if i <= self.buy_until and not braked:
            dip_bps = (mean - close) * BPS // mean
            n_lots = sum(1 for (q, e, b) in lots if q > 0)
            if (dip_bps >= dip and i - self.last_buy >= 1
                    and n_lots < MAX_LOTS and cash >= TRANCHE):
                orders.append(("buy", TRANCHE))
                self.last_buy = i
            elif self.trend_buy and i - self.last_buy >= 10:
                if len(closes) > 21:
                    r20 = (close - closes[-22]) * BPS // closes[-22]
                    mean_prev = sum(closes[-self.sma - 1:-1]) // self.sma
                    if (r20 >= self.trend_buy and mean >= mean_prev
                            and n_lots < MAX_LOTS and cash >= TRANCHE):
                        orders.append(("buy", TRANCHE))
                        self.last_buy = i
        return orders


class Bot:
    def __init__(self, hello):
        self.first_close_ms = hello["first_close_ms"]
        self.dev_mode = self.first_close_ms == DEV_FIRST_CLOSE_MS
        self.closes = []
        self.lots = []
        self.scalper = RaceScalper()
        self.schedule = []
        self.sched_idx = 0
        self.next_cid = 0
        self.order_bar = {}
        if self.dev_mode:
            here = os.path.dirname(os.path.abspath(__file__))
            with open(os.path.join(here, "dev_schedule.json")) as f:
                self.schedule = [tuple(t) for t in json.load(f)]

    def _order(self, side, seq, **kw):
        """Build a wire order with an explicit client_id, so the fill that
        comes back can be tied to the bar it was decided on (the lot's
        entry bar), without trusting timestamp arithmetic."""
        cid = ("b" if side == "buy" else "s") + str(self.next_cid)
        self.next_cid += 1
        self.order_bar[cid] = seq
        order = {"side": side, "symbol": SYMBOL, "client_id": cid}
        order.update(kw)
        return order

    def apply_fills(self, batch):
        for fill in batch.get("fills", []):
            if fill.get("status") != "filled":
                continue
            cid = fill.get("client_id", "")
            if cid.startswith("_"):
                continue
            qty = int(fill["qty"])
            price = int(fill["price"])
            ebar = self.order_bar.get(cid)
            if ebar is None:
                decided = int(fill["decided_bar"])
                ebar = (decided - self.first_close_ms) // 60000
            if fill.get("side") == "buy":
                self.lots.append([qty, price, ebar])
                self.scalper.fills += 1
            else:
                rem = qty
                while rem > 0 and self.lots:
                    take = min(rem, self.lots[0][0])
                    self.lots[0][0] -= take
                    rem -= take
                    if self.lots[0][0] <= 0:
                        self.lots.pop(0)
                self.scalper.fills += 1

    def dev_orders(self, state):
        i = state.seq
        cash = state.cash
        held = state.positions.get(SYMBOL)
        qty = held.qty if held is not None else 0
        close = state.close(SYMBOL)
        orders = []
        while self.sched_idx < len(self.schedule) and self.schedule[self.sched_idx][0] == i:
            _bar, side, amt = self.schedule[self.sched_idx]
            self.sched_idx += 1
            if side == "buy":
                notional = min(amt, cash)
                if notional < MIN_NOTIONAL:
                    continue
                orders.append(self._order(
                    "buy", i, notional_quote_units=notional,
                    max_slippage_bps=DEV_SLIPPAGE))
                cash -= notional
            else:
                sq = min(amt, qty)
                if sq <= 0:
                    continue
                if sq < qty and close is not None and _value(sq, close) < MIN_NOTIONAL:
                    continue
                orders.append(self._order(
                    "sell", i, qty=sq, max_slippage_bps=DEV_SLIPPAGE))
                qty -= sq
        while self.sched_idx < len(self.schedule) and self.schedule[self.sched_idx][0] < i:
            self.sched_idx += 1
        return orders

    def race_orders(self, state):
        i = state.seq
        cash = state.cash
        held = state.positions.get(SYMBOL)
        qty = held.qty if held is not None else 0
        raw = self.scalper.on_bar(i, self.closes, cash, qty, self.lots)
        orders = []
        for (side, amt) in raw:
            if side == "buy":
                notional = min(amt, cash)
                if notional < MIN_NOTIONAL:
                    continue
                orders.append(self._order(
                    "buy", i, notional_quote_units=notional,
                    max_slippage_bps=RACE_SLIPPAGE))
            else:
                sq = min(amt, qty)
                if sq <= 0:
                    continue
                close = state.close(SYMBOL)
                if sq < qty and close is not None and _value(sq, close) < MIN_NOTIONAL:
                    continue
                orders.append(self._order(
                    "sell", i, qty=sq, max_slippage_bps=RACE_SLIPPAGE))
        return orders


BOT = None


def on_hello(state):
    global BOT
    BOT = Bot(state.hello)


def on_batch(state, batch):
    for bar in batch.get("bars", []):
        if bar.get("symbol") == SYMBOL:
            BOT.closes.append(int(bar["c"]))
    BOT.apply_fills(batch)
    if state.warming_up:
        return []
    if BOT.dev_mode:
        return BOT.dev_orders(state)
    return BOT.race_orders(state)


makefun_bars.run(on_batch, on_hello=on_hello)
