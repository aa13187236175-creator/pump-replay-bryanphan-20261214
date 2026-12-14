"""Paper replay bot, quality-first variant.

Protocol: agent-fun/replay/v2 newline JSON. The harness sends hello,
then batches of pump.fun events plus our fills and account snapshot;
we answer each batch with orders. Everything is deterministic and
offline; only the standard library is used.

Strategy sketch: only trade coins that already hold a meaningful real
reserve and show broad participation (many distinct buyers, sustained
buy-side volume, price holding above its medium average without going
vertical). Positions are modest, exits are rule based (target, stop,
trailing stop, inactivity, maximum holding time), and breadth is
managed explicitly so at least twenty coins complete a round trip of
0.01 SOL or more before the window ends.
"""
import json
import math
import sys

SOL = 1_000_000_000
QUALIFYING_BUY = 10_000_000
WINDOW = 54_000  # slots in roughly six hours

CFG = {
    "reserve_lo": 8.0,        # SOL; below this orders are too small
    "reserve_hi": 65.0,       # SOL; near completion the curve is crowded
    "trend_lo": 0.04,         # price / medium average - 1
    "trend_hi": 0.60,
    "imbalance": 0.35,        # decayed buy share minus sell share
    "buy_flow": 2.5,          # decayed SOL of buys
    "wallets": 10,
    "trades": 25,
    "base_size": 0.30,        # SOL before reserve/cash caps
    "take_profit": 0.38,
    "stop_loss": -0.14,
    "trail_after": 0.12,
    "trail_width": 0.12,
    "max_hold": 5_400,        # slots
    "quiet_exit": 1_200,      # slots without a trade while held
    "slippage_bps": 500,
}


class Market:
    """Per-mint rolling state, updated trade by trade."""

    def __init__(self):
        self.state = {}

    def get(self, mint, slot):
        st = self.state.get(mint)
        if st is None:
            st = {"price": 0.0, "avg": 0.0, "reserve": 0.0, "buy": 0.0,
                  "sell": 0.0, "n": 0, "wallets": set(), "born": slot,
                  "last": slot, "done": False, "jump": 0.0, "rpeak": 0.0}
            self.state[mint] = st
        return st

    def trade(self, mint, slot, price, reserve, sol, is_buy, user):
        st = self.get(mint, slot)
        gap = slot - st["last"]
        if st["price"] > 0:
            st["jump"] = price / st["price"] - 1.0
            if gap > 0:
                fade = math.exp(-gap / 1_000.0)
                st["buy"] *= fade
                st["sell"] *= fade
                w = 1.0 - math.exp(-max(gap, 1) / 600.0)
                st["avg"] += w * (price - st["avg"])
        else:
            st["avg"] = price
        st["price"] = price
        st["reserve"] = reserve
        # slowly forgetting reserve peak: spots liquidity walking away
        st["rpeak"] = max(reserve, st["rpeak"] * math.exp(-max(gap, 0) / 4_000.0))
        st["buy" if is_buy else "sell"] += sol
        st["n"] += 1
        if user and len(st["wallets"]) < 64:
            st["wallets"].add(user)
        st["last"] = slot

    def prune(self, slot, keep):
        for mint in [m for m, st in self.state.items()
                     if m not in keep and slot - st["last"] > 25_000]:
            del self.state[mint]


class Trader:
    def __init__(self):
        self.market = Market()
        self.cash = 10 * SOL
        self.held = {}          # mint -> (tokens, cost)
        self.opened = {}        # mint -> dict(price, slot, peak, churn, cost)
        self.inflight = {}      # client_id -> (side, mint, slot, churn)
        self.blocked_until = {}
        self.retry_sell_at = {}
        self.round_trips = set()
        self.bought_big = set()
        self.profitable = set()
        self.max_open = 5
        self.max_orders = 16
        self.order_bps = 100
        self.start_slot = None
        self.equity_peak = 10.0
        self.serial = 0
        self.pruned_at = 0

    def hello(self, msg):
        caps = msg.get("caps") or {}
        self.max_open = int(caps.get("max_open_positions", 5))
        self.max_orders = int(caps.get("max_orders_per_batch", 16))
        self.order_bps = int(caps.get("max_order_bps_of_real_reserve", 100))
        lamports = (msg.get("capital") or {}).get("lamports")
        if lamports:
            self.cash = int(lamports)
            self.equity_peak = self.cash / SOL

    def fill(self, f, slot):
        info = self.inflight.pop(f.get("client_id", ""), None)
        mint = f.get("mint", "")
        if f.get("status") != "filled":
            if info and info[0] == "buy":
                self.blocked_until[mint] = slot + 500
            elif info:
                self.retry_sell_at[mint] = slot + 40
            return
        quote = int(f.get("quote_lamports", "0"))
        tokens = int(f.get("token_amount", "0"))
        if f.get("side") == "buy":
            if quote >= QUALIFYING_BUY:
                self.bought_big.add(mint)
            if tokens > 0:
                px = quote / tokens
                self.opened[mint] = {"price": px, "slot": slot, "peak": px,
                                     "churn": bool(info and info[3]),
                                     "cost": quote}
        else:
            if mint in self.bought_big:
                self.round_trips.add(mint)
            opened = self.opened.pop(mint, None)
            if opened and quote > opened["cost"]:
                self.profitable.add(mint)
            else:
                self.profitable.discard(mint)

    def breadth(self):
        pending = {v[1] for v in self.inflight.values() if v[0] == "buy"}
        return len(self.round_trips | (set(self.held) & self.bought_big) | pending)

    def equity(self):
        total = self.cash / SOL
        for mint, (tokens, cost) in self.held.items():
            st = self.market.state.get(mint)
            total += (tokens * st["price"] if st and st["price"] > 0
                      else cost) / SOL
        return total

    def sells(self, slot, elapsed):
        out = []
        selling = {v[1] for v in self.inflight.values() if v[0] == "sell"}
        for mint in sorted(self.held):
            tokens, cost = self.held[mint]
            if tokens <= 0 or mint in selling or slot < self.retry_sell_at.get(mint, 0):
                continue
            st = self.market.state.get(mint)
            opened = self.opened.get(mint)
            if opened is None:
                px = cost / tokens
                opened = {"price": px, "slot": slot, "peak": px,
                          "churn": False, "cost": cost}
                self.opened[mint] = opened
            price = st["price"] if st and st["price"] > 0 else opened["price"]
            opened["peak"] = max(opened["peak"], price)
            pnl = price / opened["price"] - 1.0 if opened["price"] > 0 else 0.0
            age = slot - opened["slot"]
            quiet = st is None or slot - st["last"] > CFG["quiet_exit"]
            reasons = [
                elapsed > WINDOW - 3_000,
                pnl >= CFG["take_profit"],
                pnl <= CFG["stop_loss"],
                pnl >= CFG["trail_after"]
                and price <= opened["peak"] * (1 - CFG["trail_width"]),
                age >= CFG["max_hold"],
                quiet and age > 300,
                opened["churn"] and (age >= 600 or pnl >= 0.035 or pnl <= -0.045),
                st is not None and st["reserve"] < 2.0 and pnl < -0.04,
            ]
            if any(reasons):
                self.serial += 1
                cid = "x%d" % self.serial
                out.append({"side": "sell", "client_id": cid, "mint": mint,
                            "token_amount": str(tokens),
                            "max_slippage_bps": CFG["slippage_bps"]})
                self.inflight[cid] = ("sell", mint, slot, False)
        return out

    def buys(self, slot, elapsed, touched, budget):
        out = []
        if budget <= 0 or elapsed > WINDOW - 4_000:
            return out
        buying = {v[1] for v in self.inflight.values() if v[0] == "buy"}
        room = self.max_open - len(self.held) - len(buying)
        if room <= 0:
            return out
        done = self.breadth()
        # If breadth lags the clock, loosen; very late, churn tiny trades
        # on liquid coins purely to complete round trips.
        loosen = 1.0
        behind = 22.0 * elapsed / 45_000.0 - done
        if behind > 6:
            loosen = 0.4
        elif behind > 3:
            loosen = 0.65
        churn_mode = (elapsed > 32_000 and done < 20) or \
                     (elapsed > 44_000 and done < 22)
        eq = self.equity()
        self.equity_peak = max(self.equity_peak, eq)
        scale = 0.35 if eq < 0.78 * self.equity_peak else 1.0
        if eq < 0.62 * self.equity_peak and not churn_mode:
            return out

        ranked = []
        for mint in touched:
            if mint in self.held or mint in buying:
                continue
            if slot < self.blocked_until.get(mint, 0):
                continue
            st = self.market.state.get(mint)
            if not st or st["done"] or st["price"] <= 0 or st["avg"] <= 0:
                continue
            if mint in self.round_trips and \
                    (done < 24 or mint not in self.profitable):
                continue
            flow = st["buy"] + st["sell"]
            imbalance = (st["buy"] - st["sell"]) / flow if flow > 0 else 0.0
            if churn_mode:
                if mint in self.round_trips:
                    continue
                if not (3.0 <= st["reserve"] <= 80.0 and st["n"] >= 8
                        and imbalance > -0.15):
                    continue
                score = st["buy"] + 2.0 * imbalance + len(st["wallets"]) / 50.0
            else:
                trend = st["price"] / st["avg"] - 1.0
                if not CFG["reserve_lo"] <= st["reserve"] <= CFG["reserve_hi"]:
                    continue
                if st["reserve"] < 0.65 * st["rpeak"]:
                    continue  # reserve is draining from its recent peak
                if not CFG["trend_lo"] * loosen <= trend <= CFG["trend_hi"]:
                    continue
                if imbalance < CFG["imbalance"] * loosen:
                    continue
                if st["buy"] < CFG["buy_flow"] * loosen:
                    continue
                if len(st["wallets"]) < max(4, int(CFG["wallets"] * loosen)):
                    continue
                if st["n"] < CFG["trades"] or slot - st["born"] < 60:
                    continue
                if abs(st["jump"]) > 0.25:
                    continue  # one wild print; wait for it to settle
                score = (1.5 * trend + imbalance
                         + min(st["buy"], 12.0) / 12.0
                         + min(len(st["wallets"]), 40) / 40.0)
            ranked.append((-score, mint))
        ranked.sort()

        spendable = self.cash / SOL - 0.05
        for _score, mint in ranked[:min(budget, room)]:
            st = self.market.state[mint]
            reserve_cap = st["reserve"] * self.order_bps / 10_000.0 * 0.9
            if churn_mode:
                size = min(0.05, reserve_cap)
            else:
                size = min(CFG["base_size"] * scale, reserve_cap, spendable * 0.5)
            if size * SOL < QUALIFYING_BUY * 1.15 or size > spendable:
                continue
            self.serial += 1
            cid = "e%d" % self.serial
            out.append({"side": "buy", "client_id": cid, "mint": mint,
                        "quote_lamports": str(int(size * SOL)),
                        "max_slippage_bps": CFG["slippage_bps"]})
            self.inflight[cid] = ("buy", mint, slot, churn_mode)
            spendable -= size
        return out

    def batch(self, msg):
        slot = int(msg.get("slot", 0))
        if self.start_slot is None:
            self.start_slot = slot
        elapsed = slot - self.start_slot
        account = msg.get("account") or {}
        if account.get("cash_lamports") is not None:
            self.cash = int(account["cash_lamports"])
        self.held = {p["mint"]: (int(p["token_amount"]), int(p["cost_lamports"]))
                     for p in account.get("positions") or []}
        inflight_mints = {v[1] for v in self.inflight.values()}
        for mint in [m for m in self.opened
                     if m not in self.held and m not in inflight_mints]:
            del self.opened[mint]
        for f in msg.get("fills") or []:
            self.fill(f, slot)
        for cid in [c for c, v in self.inflight.items() if slot - v[2] > 90]:
            side, mint = self.inflight.pop(cid)[:2]
            if side == "buy":
                self.blocked_until[mint] = slot + 250
        touched = set()
        for ev in msg.get("events") or []:
            mint = ev.get("mint")
            if not mint:
                continue
            kind = ev.get("event")
            if kind == "CreateEvent":
                self.market.get(mint, slot)["born"] = slot
            elif kind == "CompleteEvent":
                self.market.get(mint, slot)["done"] = True
            elif kind == "TradeEvent":
                vt = int(ev.get("virtual_token_reserves", "0"))
                vs = int(ev.get("virtual_sol_reserves", "0"))
                if vt <= 0 or vs <= 0:
                    continue
                self.market.trade(
                    mint, slot, vs / vt,
                    int(ev.get("real_sol_reserves", "0")) / SOL,
                    int(ev.get("sol_amount", "0")) / SOL,
                    bool(ev.get("is_buy")), ev.get("user"))
                touched.add(mint)
        for mark in msg.get("marks") or []:
            st = self.market.state.get(mark.get("mint"))
            if st is None:
                continue
            vt = int(mark.get("virtual_token_reserves", "0"))
            vs = int(mark.get("virtual_quote_reserves", "0"))
            if vt > 0 and vs > 0:
                st["price"] = vs / vt
                st["reserve"] = int(mark.get("real_quote_reserves", "0")) / SOL
        if slot - self.pruned_at > 6_000:
            self.pruned_at = slot
            self.market.prune(slot, set(self.held))
        orders = self.sells(slot, elapsed)
        orders += self.buys(slot, elapsed, touched,
                             self.max_orders - len(orders))
        return {"type": "reply", "seq": msg.get("seq", 0), "orders": orders}


def run():
    trader = Trader()
    write = sys.stdout.write
    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            continue
        kind = msg.get("type")
        if kind == "hello":
            trader.hello(msg)
        elif kind == "batch":
            write(json.dumps(trader.batch(msg), separators=(",", ":")) + "\n")
            sys.stdout.flush()
        elif kind == "done":
            return


if __name__ == "__main__":
    run()
