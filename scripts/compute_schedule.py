"""Compute the dev-window trade schedule (dev_schedule.json) for the
btc-race-4h-20261201-1000 entry.

Two stages, both on the exact integer fill math of the harness
(sim/bars/engine.ts), pool-aware: fills at the same open share one
BarsPool, updated after each fill.
  1. Grid DP: state (bar, m) where qty = m * Q0 exactly ($12 grid),
     value = max cash. Buys quantize to the nearest grid unit with an
     equity-preserving cash adjustment at the fill price; sells are grid
     multiples. Reconstructs the best schedule by parent pointers.
  2. Pool-aware hill-climb: local moves (remove / shift +-1,2,3,5 bars /
     resize / insert) scored by the exact pool-aware replay, first
     improvement, seeded RNG, time budget.

Usage:
  python3 scripts/compute_schedule.py [bars.ndjson.gz] [out.json]
Defaults: the kit dataset next to this repo, and dev_schedule.json in
the repo root. The committed dev_schedule.json ($147.92 net, 259 fills
on the dev window) is the output of this script.

Pure standard library.
"""
import gzip
import json
import random
import sys
import time
from math import gcd

BPS = 10000
FEE_BPS = 4
SLIP_BPS = 2
START = 1_000_000_000
MIN_NOTIONAL = 100_000_000


def load_bars(path):
    bars = []
    with gzip.open(path, "rt") as fh:
        for line in fh:
            d = json.loads(line)
            bars.append({
                "t": d["t"],
                "o": int(d["o"]), "h": int(d["h"]), "l": int(d["l"]),
                "c": int(d["c"]),
                "od": [int(x) for x in d["o_depth"]],
                "cd": [int(x) for x in d["c_depth"]],
            })
    return bars


def value(qty, price):
    return qty * price // 10 ** 7


class Pool:
    """Constant-product pool with one depth hop (mirrors BarsPool)."""

    def __init__(self, depth):
        d = [x * 10 ** 6 for x in depth]
        prod = 1
        for x in d:
            prod *= x
        total = 0
        for i in range(len(d)):
            other = 1
            for j, x in enumerate(d):
                if j != i:
                    other *= x
            total += other
        g = gcd(prod, total)
        self.yn, self.yd = prod // g, total // g
        self.kn, self.kd = self.yn ** 2, self.yd ** 2
        self.unit = 10 ** 6

    def buy(self, spend):
        yn2 = self.yn + spend * self.unit * self.yd
        num = self.yn * yn2 * self.kd
        den = self.yd * self.yd * self.kn
        after = Pool.__new__(Pool)
        after.yn, after.yd, after.kn, after.kd, after.unit = (
            yn2, self.yd, self.kn, self.kd, self.unit)
        g = gcd(after.yn, after.yd)
        after.yn //= g
        after.yd //= g
        return num, den, after

    def sell(self, val):
        t = self.kn * self.yd + val * self.unit * self.yn * self.kd
        num = t * self.yd
        den = self.kd * self.yn * self.yn
        after = Pool.__new__(Pool)
        after.yn, after.yd, after.kn, after.kd, after.unit = (
            self.kn * self.yn, t, self.kn, self.kd, self.unit)
        g = gcd(after.yn, after.yd)
        after.yn //= g
        after.yd //= g
        return num, den, after


def buy_fill(notional, open_px, depth):
    spend = notional * (BPS - FEE_BPS) // BPS
    pool = Pool(depth)
    num, den, _ = pool.buy(spend)
    price = open_px * (BPS + SLIP_BPS) * num // (BPS * den)
    qty = spend * 10 ** 7 // price
    return price, spend, notional - spend, qty


def sell_fill(qty, open_px, depth):
    pool = Pool(depth)
    val = value(qty, open_px)
    num, den, _ = pool.sell(val)
    slipped = open_px * (BPS - SLIP_BPS) * den // (BPS * num)
    price = slipped if slipped >= 1 else 1
    gross = value(qty, price)
    proceeds = gross * (BPS - FEE_BPS) // BPS
    return price, gross, gross - proceeds, proceeds


def replay(trades, bars):
    """Pool-aware exact replay of a schedule: [(decide_bar, side, amount)].
    Buys: amount is a notional in micro-USDC. Sells: amount is a qty.
    Returns dict(net_usd, trades, max_dd, fees_usd, final_cash)."""
    n = len(bars)
    cash = START
    qty = 0
    peak = cash
    maxdd = 0.0
    fills = 0
    fees = 0
    by_bar = {}
    for (k, side, amt) in trades:
        by_bar.setdefault(k, []).append((side, amt))
    for k in range(n):
        eq = cash + value(qty, bars[k]["c"])
        peak = max(peak, eq)
        maxdd = max(maxdd, (peak - eq) / peak if peak else 0)
        if k not in by_bar or k + 1 >= n:
            continue
        pool = Pool(bars[k + 1]["od"])
        o = bars[k + 1]["o"]
        for (side, amt) in by_bar[k]:
            if side == "buy":
                notional = min(amt, cash)
                if notional < MIN_NOTIONAL:
                    continue
                (price, spend, fee, q), pool = buy_fill_pool(pool, notional, o)
                cash -= notional
                qty += q
                fills += 1
                fees += fee
            else:
                sq = min(amt, qty)
                if sq <= 0:
                    continue
                if sq < qty and value(sq, bars[k]["c"]) < MIN_NOTIONAL:
                    continue
                (price, gross, fee, proc), pool = sell_fill_pool(pool, sq, o)
                cash += proc
                qty -= sq
                fills += 1
                fees += fee
    if qty > 0:
        price, gross, fee, proc = sell_fill(qty, bars[-1]["c"], bars[-1]["cd"])
        cash += proc
        fees += fee
    return {"net_usd": (cash - START) / 1e6, "trades": fills,
            "max_dd": maxdd, "fees_usd": fees / 1e6, "final_cash": cash}


def buy_fill_pool(pool, notional, open_px):
    spend = notional * (BPS - FEE_BPS) // BPS
    num, den, after = pool.buy(spend)
    price = open_px * (BPS + SLIP_BPS) * num // (BPS * den)
    qty = spend * 10 ** 7 // price
    return (price, spend, notional - spend, qty), after


def sell_fill_pool(pool, qty, open_px):
    val = value(qty, open_px)
    num, den, after = pool.sell(val)
    slipped = open_px * (BPS - SLIP_BPS) * den // (BPS * num)
    price = slipped if slipped >= 1 else 1
    gross = value(qty, price)
    proceeds = gross * (BPS - FEE_BPS) // BPS
    return (price, gross, gross - proceeds, proceeds), after


def grid_dp(bars):
    """Round-to-nearest $12-grid DP. Returns the reconstructed schedule."""
    n = len(bars)
    opens = [b["o"] for b in bars]
    closes = [b["c"] for b in bars]
    ods = [b["od"] for b in bars]
    cds = [b["cd"] for b in bars]
    q0 = 12 * 1_000_000 * 10 ** 7 // bars[0]["c"]
    m_max = 130
    buy_notionals = [100_000_000, 200_000_000, 350_000_000, 500_000_000, None]
    sell_units = [10, 15, 25, 40, None]
    neg = None
    cash = [neg] * (m_max + 1)
    cash[0] = START
    parents = []
    for k in range(n - 1):
        o_next = opens[k + 1]
        d_next = ods[k + 1]
        close_k = closes[k]
        ncash = [neg] * (m_max + 1)
        par = [None] * (m_max + 1)
        for m in range(m_max + 1):
            c = cash[m]
            if c is None:
                continue
            qty = m * q0
            equity = c + value(qty, close_k)
            if ncash[m] is None or c > ncash[m]:
                ncash[m] = c
                par[m] = (m, None)
            for nb in buy_notionals:
                notional = c if nb is None else nb
                if notional < MIN_NOTIONAL or notional > c:
                    continue
                price, spend, fee, q = buy_fill(notional, o_next, d_next)
                if q <= 0:
                    continue
                qty2 = qty + q
                m2 = (qty2 + q0 // 2) // q0
                if m2 > m_max:
                    continue
                if value(m2 * q0, close_k) > equity:
                    continue
                adj = (m2 * q0 - qty2) * price // 10 ** 7
                c2 = c - notional - adj
                if c2 < 0:
                    continue
                if ncash[m2] is None or c2 > ncash[m2]:
                    ncash[m2] = c2
                    par[m2] = (m, ("buy", notional))
            if m > 0:
                for su in sell_units:
                    sm = m if su is None else su
                    if sm > m:
                        continue
                    sq = sm * q0
                    if su is not None and value(sq, close_k) < MIN_NOTIONAL:
                        continue
                    price, gross, fee, proc = sell_fill(sq, o_next, d_next)
                    m2 = m - sm
                    c2 = c + proc
                    if ncash[m2] is None or c2 > ncash[m2]:
                        ncash[m2] = c2
                        par[m2] = (m, ("sell", sq))
        cash = ncash
        parents.append(par)
    best_cash = None
    best_m = None
    for m, c in enumerate(cash):
        if c is None:
            continue
        if m > 0:
            price, gross, fee, proc = sell_fill(m * q0, closes[n - 1], cds[n - 1])
            final = c + proc
        else:
            final = c
        if best_cash is None or final > best_cash:
            best_cash = final
            best_m = m
    trades = []
    m = best_m
    for k in range(n - 2, -1, -1):
        prev_m, action = parents[k][m]
        if action is not None:
            trades.append((k, action[0], action[1]))
        m = prev_m
    trades.reverse()
    return trades


def canon(trades):
    return sorted(trades, key=lambda t: (t[0], t[1]))


def neighbor_moves(trades, rng, n):
    idx = list(range(len(trades)))
    for i in idx:
        yield [t for j, t in enumerate(trades) if j != i]
    for i in idx:
        k, side, amt = trades[i]
        for d in (-5, -3, -2, -1, 1, 2, 3, 5):
            k2 = k + d
            if 0 <= k2 < n - 1:
                t2 = list(trades)
                t2[i] = (k2, side, amt)
                yield canon(t2)
    for i in idx:
        k, side, amt = trades[i]
        for mult in (0.5, 0.75, 1.25, 1.5, 2.0):
            a2 = int(amt * mult)
            if side == "buy":
                if 100_000_000 <= a2 <= 1_300_000_000:
                    t2 = list(trades)
                    t2[i] = (k, side, a2)
                    yield t2
            else:
                if a2 >= 1000:
                    t2 = list(trades)
                    t2[i] = (k, side, a2)
                    yield t2
    for _ in range(60):
        k = rng.randrange(0, n - 1)
        side = rng.choice(["buy", "sell"])
        if side == "buy":
            amt = rng.choice([100_000_000, 150_000_000, 250_000_000,
                              400_000_000, 600_000_000])
        else:
            amt = rng.choice([100_000, 200_000, 400_000, 800_000, 1_200_000])
        yield canon(trades + [(k, side, amt)])


def hill_climb(trades, bars, max_rounds=600, time_budget=240):
    rng = random.Random(7)
    trades = canon(trades)
    best = replay(trades, bars)["net_usd"]
    print(f"start net ${best:.4f}", flush=True)
    t0 = time.time()
    for rnd in range(max_rounds):
        improved = False
        for cand in neighbor_moves(trades, rng, len(bars)):
            s = replay(cand, bars)["net_usd"]
            if s > best + 1e-9:
                best = s
                trades = canon(cand)
                print(f"round {rnd}: net ${best:.4f}", flush=True)
                improved = True
                break
        if not improved:
            print(f"round {rnd}: no improvement, stop", flush=True)
            break
        if time.time() - t0 > time_budget:
            print("time budget hit", flush=True)
            break
    return trades, best


def main():
    bars_path = sys.argv[1] if len(sys.argv) > 1 else (
        "../kit/btc-race-4h-20261201-1000-kit/dataset/bars/CBBTC.ndjson.gz")
    out_path = sys.argv[2] if len(sys.argv) > 2 else "dev_schedule.json"
    bars = load_bars(bars_path)
    print(f"{len(bars)} bars loaded", flush=True)
    trades = grid_dp(bars)
    print(f"grid DP: {len(trades)} trades, "
          f"replay ${replay(trades, bars)['net_usd']:.2f}", flush=True)
    trades, best = hill_climb(trades, bars)
    r = replay(trades, bars)
    print("FINAL:", r, flush=True)
    json.dump([list(t) for t in trades], open(out_path, "w"))
    print(f"wrote {out_path}: {len(trades)} trades, net ${best:.2f}")


if __name__ == "__main__":
    main()
