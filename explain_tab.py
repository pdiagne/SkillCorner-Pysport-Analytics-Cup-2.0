
"""
explain_tab.py -- "Why is this player on both charts?" tab.

Four charts, each relative to other players / teams in the league and tied to the metric chosen in the dropdown:
  A. Where he ranks   B. Is the gap reliable   C. Is it just the general home effect   D. What goes with it
Each chart has its legend in its own panel beside it. Under the charts a DISCUSSION section gives one dynamic
paragraph per chart: the wording (home vs away, higher vs lower, above vs below, consistent vs fragile ...)
is generated from the numbers, so it flips automatically when the direction of a relationship flips.

SHRUNKEN GAP = (home value - away value) x w,  w = n_eff / (n_eff + K),  n_eff = 2*nH*nA/(nH+nA),  K = SHRINK_K (3).
"""
import re
import textwrap
import numpy as np
import pandas as pd
import tkinter as tk
from tkinter import ttk
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

HOME_C, AWAY_C, GREY = "#2980b9", "#e67e22", "#bdc3c7"
PLAYER_C, ALIGN_C, OPP_C, TEAM_C = "#c0392b", "#16a085", "#d5d8dc", "#8e44ad"
N_SUPPORT = 5
LEG_WRAP = 28

SHRUNK_DEF = ("Shrunken gap = (home value - away value) x w, where w = n_eff / (n_eff + K), "
              "n_eff = 2 x home matches x away matches / (home matches + away matches), K = {k}. "
              "Fewer matches -> smaller w -> the gap is pulled towards 0, so one-match differences do not dominate the top/bottom-5 charts.")

OBR_SUBTYPES = ["behind", "coming_short", "cross_receiver", "dropping_off", "overlap",
                "pulling_half_space", "pulling_wide", "run_ahead_of_the_ball", "support", "underlap"]
PHASES = ["build_up", "create", "finish", "direct", "quick_break", "transition", "chaotic", "set_play"]
OBR_FAMILY = (["obr_count", "obr_runs_breaking_line", "obr_runs_pushing_line", "obr_give_and_go",
               "obr_intended_run_behind", "obr_distance_covered_sum", "obr_speed_avg_mean"]
              + [f"obr_{s}" for s in OBR_SUBTYPES])
OBE_FAMILY = ["obe_count", "obe_chain_len_mean"]
PASS_FAMILY = (["passes_attempted", "passes_completed", "passes_progressive", "passes_line_breaking",
                "passes_forward", "passes_backward", "passes_sideways", "passes_short", "passes_medium",
                "passes_long", "n_opponents_bypassed_sum", "epv_total_sum", "pass_completion_pct",
                "overall_pressure_start_id_mean", "overall_pressure_end_id_mean",
                "reception_difficulty_start_id_mean"]
               + [f"passes_{p}" for p in PHASES] + [f"pct_passes_{p}" for p in PHASES])


def family_for(base):
    if base.startswith("obr_"):
        return OBR_FAMILY
    if base.startswith("obe_"):
        return OBE_FAMILY
    if base.startswith(("passes_", "pass_", "pct_passes_", "epv_", "n_opponents", "overall_pressure",
                        "reception_difficulty")):
        return PASS_FAMILY
    return PASS_FAMILY + OBR_FAMILY + OBE_FAMILY


# ---------------------------------------------------------------- metric helpers (mirror AC2_3 aggregation)
def metric_kind(metric):
    """'p90' = sum/min*90, 'mean' = mean of match values, 'sum' = season total (what the season table holds)."""
    if metric.endswith("_p90"):
        return "p90"
    if metric.endswith(("_pct", "_mean")) or metric.startswith("pct_"):
        return "mean"
    return "sum"


def base_col(metric):
    return metric[:-4] if metric.endswith("_p90") else metric


def side_value(rows, col, kind):
    if rows.empty or col not in rows.columns:
        return np.nan
    if kind == "p90":
        mins = rows["minutes_played"].sum()
        return rows[col].sum() / mins * 90 if mins > 0 else np.nan
    return rows[col].sum() if kind == "sum" else rows[col].mean()


def per_match_value(rows, col, kind):
    if col not in rows.columns:
        return pd.Series(np.nan, index=rows.index)
    return rows[col] / rows["minutes_played"] * 90 if kind == "p90" else rows[col]


def raw_delta(rows, col, kind):
    h = side_value(rows[rows["is_home"]], col, kind)
    a = side_value(rows[~rows["is_home"]], col, kind)
    return h - a, h, a


def shrink_weight(nh, na, k):
    if nh <= 0 or na <= 0:
        return np.nan
    eff = 2 * nh * na / (nh + na)
    return eff / (eff + k) if k > 0 else 1.0


def _cutoff(values, positive, n=5):
    v = values[values > 0] if positive else values[values < 0]
    if v.empty:
        return np.nan
    return v.nlargest(n).iloc[-1] if positive else v.nsmallest(n).iloc[-1]


def _rank(values, val):
    pool = values[values > 0] if val > 0 else values[values < 0]
    better = (pool > val).sum() if val > 0 else (pool < val).sum()
    return int(better + 1), int(len(pool))


def _rel(h, a):
    return (h - a) / abs(a) if pd.notna(a) and a != 0 else np.nan


# ---------------------------------------------------------------- league-relative helpers
_GAP_CACHE = {}


def league_gaps(full, col, kind):
    """Home-minus-away gap of EVERY league player for one column (vectorised). Columns: team_name, player_id, gap."""
    key = (col, kind, len(full), float(full["minutes_played"].sum()))
    if key in _GAP_CACHE:
        return _GAP_CACHE[key]
    d = full[["team_name", "player_id", "is_home", col, "minutes_played"]]
    grp = d.groupby(["team_name", "player_id", "is_home"])
    if kind == "p90":
        s = grp[[col, "minutes_played"]].sum()
        v = s[col] / s["minutes_played"] * 90
    elif kind == "sum":
        v = grp[col].sum()
    else:
        v = grp[col].mean()
    w = v.unstack("is_home")
    if True not in w.columns or False not in w.columns:
        out = pd.DataFrame(columns=["team_name", "player_id", "gap"])
    else:
        w = w.dropna(subset=[True, False])
        out = (w[True] - w[False]).replace([np.inf, -np.inf], np.nan).dropna().reset_index(name="gap")
    _GAP_CACHE[key] = out
    return out


def _z(gaps, pid, player_gap):
    o = gaps[gaps["player_id"] != pid]["gap"]
    sd = o.std()
    return (player_gap - o.mean()) / sd if sd and sd > 0 and pd.notna(player_gap) else np.nan


def compute_baseline(gaps, team, pid, player_gap, pos_map, position):
    others = gaps[gaps["player_id"] != pid]
    mates = others[others["team_name"] == team]["gap"]
    peers = others[others["player_id"].map(pos_map) == position]["gap"] if position else others["gap"].iloc[0:0]
    mean, sd = others["gap"].mean(), others["gap"].std()
    explained = np.nan
    if pd.notna(player_gap) and player_gap != 0 and np.sign(mean) == np.sign(player_gap):
        explained = min(abs(mean / player_gap), 1.0) * 100
    return dict(n=len(others), league_mean=mean, league_sd=sd, team_mean=mates.mean(), pos_mean=peers.mean(),
                excess=player_gap - mean, excess_z=(player_gap - mean) / sd if sd and sd > 0 else np.nan,
                pctile=(others["gap"] < player_gap).mean() * 100, explained=explained, player_gap=player_gap)


def team_match_table(full):
    tm = (full.groupby(["match_id", "team_id"])
          .agg(team_name=("team_name", "first"), is_home=("is_home", "first"),
               team_goals=("team_goals", "first"), opp_goals=("opp_goals", "first"),
               team_passes=("passes_attempted", "sum")).reset_index())
    tm["is_home"] = tm["is_home"].astype(bool)
    tm["goal_diff"] = tm["team_goals"] - tm["opp_goals"]
    return tm


def team_edges(tm, team):
    """Each team's home-minus-away edge in goal difference and passes; z of the selected team among all teams."""
    rows = []
    for t, g in tm.groupby("team_name"):
        h, a = g[g["is_home"]], g[~g["is_home"]]
        if len(h) and len(a):
            rows.append((t, h["goal_diff"].mean() - a["goal_diff"].mean(), h["team_passes"].mean() - a["team_passes"].mean()))
    d = pd.DataFrame(rows, columns=["team", "gd_edge", "pass_edge"])
    me = d[d["team"] == team]
    out = dict(n_teams=len(d))
    for c in ("gd_edge", "pass_edge"):
        sd = d[c].std()
        out[c] = me[c].iloc[0] if len(me) else np.nan
        out[c + "_z"] = (out[c] - d[c].mean()) / sd if len(me) and sd > 0 else np.nan
        out[c + "_lg"] = d[c].mean()
    t = tm[tm["team_name"] == team]
    out["n_home"], out["n_away"] = int(t["is_home"].sum()), int((~t["is_home"]).sum())
    return out


def add_context_cols(full, base, kind):
    full = full.copy()
    if base in full.columns and kind in ("p90", "sum"):
        tot = full[base].groupby([full["match_id"], full["team_id"]]).transform("sum")
        ok = (full[base].fillna(0) >= 0).all()      # share is meaningless for signed metrics (e.g. EPV)
        full["_share"] = np.where(ok & (tot > 0), full[base] / tot * 100, np.nan)
    else:
        full["_share"] = np.nan
    return full


# ---------------------------------------------------------------- analytics
def explain_player(match_df, season_df, team, player_id, metric, team_wide, league_wide, shrink_k):
    col = f"{metric}_delta"
    base, kind = base_col(metric), metric_kind(metric)
    lk = "p90" if kind == "sum" else kind            # comparable "rate" basis
    full = add_context_cols(match_df, base, kind)
    rows = full[(full["player_id"] == player_id) & (full["team_name"] == team)].sort_values("match_date").copy()

    raw, h_mean, a_mean = raw_delta(rows, base, kind)
    nh, na = int(rows["is_home"].sum()), int((~rows["is_home"]).sum())
    w = shrink_weight(nh, na, shrink_k)
    shrunk = w * raw if pd.notna(raw) else np.nan
    rate_gap, rate_h, rate_a = raw_delta(rows, base, lk)

    loo = []
    for idx in rows.index:
        sub = rows.drop(idx)
        if sub["is_home"].any() and (~sub["is_home"]).any():
            loo.append((idx, raw_delta(sub, base, lk)[0]))
    loo_vals = [v for _, v in loo if pd.notna(v)]

    positive = bool(shrunk > 0)
    t_vals, l_vals = team_wide[col].dropna(), league_wide[col].dropna()
    pos_map = season_df.drop_duplicates("player_id").set_index("player_id")["position_group"]
    pos = pos_map.get(player_id, None)
    peers = (league_wide[league_wide["player_id"].isin(pos_map[pos_map == pos].index)][col].dropna()
             if pos else l_vals.iloc[0:0])
    trow = team_wide[team_wide["player_id"] == player_id]
    check = (abs(trow[f"{metric}_delta_raw"].iloc[0] - raw) < 1e-6) if (not trow.empty and f"{metric}_delta_raw" in trow) else None

    gaps = league_gaps(full, base, lk)
    baseline = compute_baseline(gaps, team, player_id, rate_gap, pos_map, pos)

    peer_ids = pos_map[pos_map == pos].index
    pv = per_match_value(full[full["player_id"].isin(peer_ids)], base, lk).replace([np.inf, -np.inf], np.nan).dropna()
    band = (pv.quantile(0.25), pv.median(), pv.quantile(0.75)) if len(pv) else (np.nan,) * 3

    drivers = []
    for c in family_for(base):
        if c == base or c not in full.columns or rows[c].fillna(0).abs().sum() == 0:
            continue
        ck = "mean" if metric_kind(c) == "mean" else "p90"
        g = raw_delta(rows, c, ck)
        zc = _z(league_gaps(full, c, ck), player_id, g[0])
        if pd.notna(zc):
            drivers.append(dict(label=c if ck == "mean" else f"{c} /90", z=zc, h=g[1], a=g[2], d=g[0], kind="support"))
    drivers.sort(key=lambda d: abs(d["z"]), reverse=True)
    drivers = drivers[:N_SUPPORT]
    if full["_share"].notna().any() and rows["_share"].notna().any():
        g = raw_delta(rows, "_share", "mean")
        zs = _z(league_gaps(full, "_share", "mean"), player_id, g[0])
        if pd.notna(zs):
            drivers.append(dict(label=f"his share of team {base} %", z=zs, h=g[1], a=g[2], d=g[0], kind="share"))

    ed = team_edges(team_match_table(full), team)
    return dict(
        metric=metric, base=base, kind=kind, lk=lk, col=col, team=team, player_id=player_id, rows=rows,
        player_name=rows["player_name"].mode().iat[0] if not rows.empty else str(player_id), position=pos,
        raw=raw, shrunk=shrunk, w=w, h_mean=h_mean, a_mean=a_mean, nh=nh, na=na, K=shrink_k,
        rate_gap=rate_gap, rate_h=rate_h, rate_a=rate_a, loo=loo, loo_vals=loo_vals, positive=positive,
        team_vals=t_vals, league_vals=l_vals, peer_vals=peers,
        team_cut=_cutoff(t_vals, positive), league_cut=_cutoff(l_vals, positive),
        team_rank=_rank(t_vals, shrunk), league_rank=_rank(l_vals, shrunk),
        peer_rank=_rank(peers, shrunk) if len(peers) else (None, 0),
        check=check, baseline=baseline, band=band, drivers=drivers, edges=ed,
        per_match=per_match_value(rows, base, lk),
    )


def basis_text(e):
    return {"p90": "per 90", "sum": "season total", "mean": "average"}[e["kind"]]


# ---------------------------------------------------------------- dynamic language
def _ord(x):
    n = int(round(x))
    suf = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suf}"


def _lean(x):
    return "home" if x > 0 else "away"


def _pct_margin(gap, cut):
    return (abs(gap) - abs(cut)) / abs(cut) * 100 if pd.notna(cut) and cut else np.nan


def _band_class(v, q1, q3):
    if pd.isna(v) or pd.isna(q1):
        return "n/a"
    return "above the peer band" if v > q3 else "below the peer band" if v < q1 else "inside the peer band"


def discuss_A(e):
    g, pos, name = e["shrunk"], e["positive"], e["player_name"]
    lean, opp = ("home", "away") if pos else ("away", "home")
    tr, tn = e["team_rank"]
    lr, ln = e["league_rank"]
    pr, pn = e["peer_rank"]
    tc, lc = e["team_cut"], e["league_cut"]
    s = (f"A. Where he ranks - {name}'s shrunken gap of {g:+.2f} means his {e['metric']} is higher "
         f"{'at home than away' if pos else 'away than at home'}. "
         f"Among players whose gap also leans {lean}, he is #{tr} of {tn} in {e['team']} and #{lr} of {ln} league-wide, "
         f"{'above' if pos else 'below'} both top-5 cut-offs ({tc:+.2f} team, {lc:+.2f} league), which is why he is on both charts. ")
    mg = _pct_margin(g, lc)
    if pd.notna(mg):
        s += (f"He clears the league cut-off by only {mg:.0f}%, so a small change in one match could drop him off the league chart. "
              if mg < 15 else f"He clears the league cut-off comfortably (by {mg:.0f}%). ")
    if pd.notna(tc) and pd.notna(lc) and abs(lc) > abs(tc):
        s += "The league bar is higher than the team bar, so the league chart is the harder test. "
    if pr:
        s += (f"Among {e['position']} peers he is #{pr} of {pn}, so the {lean}-leaning pattern is not just a position quirk. " if pr <= 3
              else f"Several other {e['position']} peers lean {lean} by a similar or larger amount (he is #{pr} of {pn}), so part of the story is positional. ")
    if e["kind"] == "sum" and e["nh"] != e["na"]:
        more = "home" if e["nh"] > e["na"] else "away"
        s += (f"This ranking uses season totals and he has more {more} matches ({e['nh']}H/{e['na']}A), which "
              + ("inflates" if more == lean else "works against") + " his lean.")
    return s.strip()


def discuss_B(e):
    pos, lean, opp = e["positive"], ("home" if e["positive"] else "away"), ("away" if e["positive"] else "home")
    r, v = e["rows"], e["per_match"]
    hv, av = v[r["is_home"]].dropna(), v[~r["is_home"]].dropna()
    unit = "per 90" if e["lk"] == "p90" else "average"
    s = f"B. Is it reliable - his {e['metric']} ({unit}) averages {e['rate_h']:.2f} at home ({e['nh']} matches) and {e['rate_a']:.2f} away ({e['na']}). "
    if len(hv) and len(av):
        clean = (hv.min() > av.max()) if pos else (av.min() > hv.max())
        s += (f"Every {lean} match is above every {opp} match, so the split is consistent. " if clean else
              f"The match values overlap (home {hv.min():.1f}-{hv.max():.1f}, away {av.min():.1f}-{av.max():.1f}), so it is not a clean home/away split. ")
    q1, med, q3 = e["band"]
    if pd.notna(q1):
        s += (f"Against {e['position']} peers' middle 50% ({q1:.1f}-{q3:.1f}), his home value is {_band_class(e['rate_h'], q1, q3)} and his away value is "
              f"{_band_class(e['rate_a'], q1, q3)}. ")
        dh, da = abs(e["rate_h"] - med), abs(e["rate_a"] - med)
        if max(dh, da) > 1.5 * min(dh, da) and max(dh, da) > 0:
            side, val = ("home", e["rate_h"]) if dh > da else ("away", e["rate_a"])
            hi = val > med
            outside = (val > q3) if hi else (val < q1)
            s += (f"The gap comes mainly from an unusually {'high' if hi else 'low'} {side} output (outside the peer band) rather than the other side. " if outside
                  else f"The {side} side is {'higher' if hi else 'lower'} than the peer median but still within the normal peer range, so the gap is modest in absolute terms. ")
        else:
            s += "Both sides sit a similar distance from the peer norm, so neither side alone explains the gap. "
    mh, ma = r.loc[r.is_home, "minutes_played"].mean(), r.loc[~r.is_home, "minutes_played"].mean()
    short = [(n, m) for n, m in (("home", mh), ("away", ma)) if pd.notna(m) and m < 60]
    if short:
        s += f"Short appearances on the {short[0][0]} side (avg {short[0][1]:.0f} min) make that side noisy. "
    flips = sum(np.sign(x) != np.sign(e["rate_gap"]) for x in e["loo_vals"])
    if min(e["nh"], e["na"]) == 1:
        s += "With only one match on one side this is a single-game comparison."
    elif flips:
        s += f"Dropping one particular match flips the direction in {flips} of {len(e['loo_vals'])} leave-one-out cases, so treat it as fragile."
    else:
        s += "No single match flips the direction, so it is robust to losing any one game."
    return s.strip()


def discuss_C(e):
    b, pg = e["baseline"], e["baseline"]["player_gap"]
    lm, sd, ex = b["league_mean"], b["league_sd"], b["excess_z"]
    unit = "per 90" if e["lk"] == "p90" else "average"
    lean_him = _lean(pg)
    near0 = abs(lm) < 0.1 * sd if pd.notna(sd) else False
    s = (f"C. General home effect - on a {unit} basis the league-average gap is {lm:+.2f} "
         + ("(essentially zero, so typical players show no home/away tilt on this metric)" if near0 else f"(typical players lean {_lean(lm)})")
         + f", while his is {pg:+.2f}, which is {abs(ex):.1f} SD {'above' if ex > 0 else 'below'} the league average ({_ord(b['pctile'])} percentile). ")
    if pd.notna(b["explained"]) and b["explained"] >= 50:
        s += f"The general effect already accounts for about {b['explained']:.0f}% of his gap, so he is not unusual. "
    elif not near0 and np.sign(lm) == np.sign(pg):
        s += f"He leans {lean_him} like the typical player, but the general effect explains only about {b['explained']:.0f}% of his gap. "
    elif not near0:
        s += f"He leans {lean_him} while the typical player leans {_lean(lm)}, so his pattern runs against the general one. "
    else:
        s += f"Nothing in the league-wide tilt explains his {lean_him}-leaning gap. "
    s += ("His gap is outside the ordinary range (league average +/- 1 SD), so he stands out. " if abs(pg - lm) > sd
          else "His gap is inside the ordinary range (+/- 1 SD), so on this basis he is not exceptional. ")
    tm_, pm_ = b["team_mean"], b["pos_mean"]
    if pd.notna(tm_) and pd.notna(pm_):
        s += (f"Teammates average {tm_:+.2f} ({'same direction' if np.sign(tm_) == np.sign(pg) else 'opposite direction'}) and {e['position']} peers "
              f"{pm_:+.2f} ({'same direction' if np.sign(pm_) == np.sign(pg) else 'opposite direction'}).")
    return s.strip()


def discuss_D(e):
    pg, pos = e["rate_gap"], e["positive"]
    lean = "home" if pos else "away"
    sup = [d for d in e["drivers"] if d["kind"] == "support"]
    sh = [d for d in e["drivers"] if d["kind"] == "share"]
    ed, team = e["edges"], e["team"]

    def clause(d):
        return f"{d['label']} is {'higher' if d['h'] > d['a'] else 'lower'} at home ({d['h']:.1f} vs {d['a']:.1f}, z {d['z']:+.1f})"
    s = "D. What goes with it - "
    if sup:
        al = [d for d in sup if np.sign(d["z"]) == np.sign(pg) and abs(d["z"]) >= 0.5]
        op = [d for d in sup if np.sign(d["z"]) != np.sign(pg) and abs(d["z"]) >= 0.5]
        s += f"{len(al)} of {len(sup)} related metrics move in the same direction as his {e['metric']} gap. "
        if al:
            s += "Most supportive: " + "; ".join(clause(d) for d in sorted(al, key=lambda d: -abs(d["z"]))[:2]) + ". "
        if op:
            s += "Pulling the other way: " + "; ".join(clause(d) for d in sorted(op, key=lambda d: -abs(d["z"]))[:2]) + ". "
        s += (f"Together this corroborates a genuine change in how he plays {'at home' if pos else 'away'}. " if len(al) >= max(2, len(sup) // 2 + 1)
              else "That is weak corroboration: the gap may be isolated to this one metric. ")
    if sh:
        d = sh[0]
        rel = _rel(d["h"], d["a"])
        if pd.notna(rel) and abs(rel) >= 0.10:
            s += (f"His share of the team's {e['base']} is {d['h']:.1f}% at home vs {d['a']:.1f}% away, so he does "
                  f"{'more' if rel > 0 else 'less'} of the team's work at home - the change is player-driven. ")
        elif pd.notna(rel):
            s += f"His share of the team's {e['base']} barely changes ({d['h']:.1f}% vs {d['a']:.1f}%), so the whole team shifts together rather than him alone. "
    if pd.notna(ed.get("gd_edge")):
        s += (f"{team}'s goal difference is {abs(ed['gd_edge']):.2f} {'better' if ed['gd_edge'] > 0 else 'worse'} at home than away "
              f"(league average edge {ed['gd_edge_lg']:+.2f}, z {ed['gd_edge_z']:+.1f}) and they make {abs(ed['pass_edge']):.0f} "
              f"{'more' if ed['pass_edge'] > 0 else 'fewer'} passes at home (league {ed['pass_edge_lg']:+.0f}, z {ed['pass_edge_z']:+.1f}). ")
        team_home = ed["pass_edge"] > 0
        s += ("The team context points the same way as his lean, so part of it may reflect how the team plays." if team_home == pos
              else "The team context points the opposite way to his lean, so it does not explain the gap.")
    return s.strip()


def summary_text(e):
    """Header + definition + one dynamic paragraph per chart."""
    eff = 2 * e["nh"] * e["na"] / (e["nh"] + e["na"]) if (e["nh"] + e["na"]) else np.nan
    warn = "" if e["check"] in (None, True) else "  [WARNING: does not match dashboard]"
    L = [f"{e['player_name']} ({e['team']}, {e['position']})  |  metric: {e['metric']}  |  dashboard basis: {basis_text(e)}{warn}",
         "",
         "DEFINITION", "  " + SHRUNK_DEF.format(k=e["K"]),
         f"  For him: n_eff = {eff:.2f}, w = {e['w']:.2f}, so raw {e['raw']:+.2f} x {e['w']:.2f} = {e['shrunk']:+.2f}.",
         "",
         "DISCUSSION", discuss_A(e), "", discuss_B(e), "", discuss_C(e), "", discuss_D(e)]
    return "\n".join(L)


# ---------------------------------------------------------------- plotting
def _dot(color, label, size=7):
    return Line2D([0], [0], marker="o", color="w", markerfacecolor=color, markersize=size, label=textwrap.fill(label, LEG_WRAP))


def _line(label, **kw):
    return Line2D([0], [0], label=textwrap.fill(label, LEG_WRAP), **kw)


def _patch(label, **kw):
    return Patch(label=textwrap.fill(label, LEG_WRAP), **kw)


def _legend_panel(fig, slot, handles, title="Legend"):
    """Legend lives in its own empty axes beside the chart, so it can never cover data."""
    lax = fig.add_subplot(slot)
    lax.axis("off")
    lax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.0, 1.0), frameon=True, framealpha=1.0,
               fontsize=7.5, title=title, title_fontsize=8, labelspacing=0.8, borderaxespad=0.2, alignment="left")
    return lax


def draw_explanation(fig, e):
    fig.clear()
    gs = fig.add_gridspec(2, 4, width_ratios=[1.0, 0.58, 1.0, 0.58])
    r, unit = e["rows"], basis_text(e)
    rate_unit = "per 90" if e["lk"] == "p90" else "average"
    fig.suptitle(f"{e['player_name']} ({e['team']}, {e['position']})  -  metric: {e['metric']}   "
                 f"[A uses the dashboard basis: {unit}; B, C, D use a per-match rate basis: {rate_unit}]",
                 fontsize=10, fontweight="bold")

    ax = fig.add_subplot(gs[0, 0])
    rng = np.random.default_rng(1)
    rows_a = [("League", e["league_vals"], e["league_cut"], e["league_rank"]),
              (f"{e['position']} peers", e["peer_vals"], np.nan, e["peer_rank"]),
              (e["team"], e["team_vals"], e["team_cut"], e["team_rank"])]
    labels = []
    for i, (lab, vals, cut, rk) in enumerate(rows_a):
        y = 2 - i
        ax.scatter(vals, y + rng.normal(0, 0.07, len(vals)), s=14, color=GREY, zorder=2)
        if pd.notna(cut):
            ax.plot([cut, cut], [y - 0.3, y + 0.3], color="k", ls=":", lw=1.2)
        ax.scatter([e["shrunk"]], [y], s=90, color=PLAYER_C, zorder=3, edgecolor="white")
        labels.append(f"{lab}\n{'#%d of %d' % rk if rk[0] else ''}")
    ax.axvline(0, color="black", lw=0.6)
    ax.set_yticks([2, 1, 0])
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_ylim(-0.6, 2.5)
    ax.set_xlabel(f"shrunken gap = (home - away) x w;  w = n_eff/(n_eff + {e['K']}),  n_eff = 2*nH*nA/(nH+nA)\n"
                  "fewer matches -> smaller w -> gap pulled towards 0", fontsize=7)
    ax.set_title(f"A. Where he ranks: dashboard shrunken gap ({unit}, home - away)\n"
                 "> 0 = higher at home, < 0 = higher away", fontsize=8, fontweight="bold")
    _legend_panel(fig, gs[0, 1], [_dot(PLAYER_C, "him", 9), _dot(GREY, "other players"),
                                  _line("top-5 cut-off for that row", color="k", ls=":"),
                                  _line("row label: his rank among players with the same sign of gap", color="w")])

    ax = fig.add_subplot(gs[0, 2])
    q1, med, q3 = e["band"]
    handles = [_dot(HOME_C, "his home matches"), _dot(AWAY_C, "his away matches"),
               _line("his side value (thick line)", color="#555", lw=3)]
    if pd.notna(q1):
        ax.axhspan(q1, q3, color="#85c1e9", alpha=0.35)
        ax.axhline(med, color="#5d6d7e", lw=1, ls="--")
        handles += [_patch(f"{e['position']} peers: middle 50% of match values", color="#85c1e9", alpha=0.5),
                    _line("peer median", color="#5d6d7e", ls="--")]
    handles.append(_line("dot size = minutes played", color="w"))
    rng = np.random.default_rng(0)
    for xpos, flag, c in ((0, True, HOME_C), (1, False, AWAY_C)):
        sub = r[r["is_home"] == flag]
        v = e["per_match"].loc[sub.index]
        ax.scatter(xpos + rng.normal(0, 0.05, len(sub)), v, s=sub["minutes_played"] * 1.6, color=c, alpha=0.85, edgecolor="white", zorder=3)
        if len(v):
            ax.plot([xpos - 0.25, xpos + 0.25], [e["rate_h" if flag else "rate_a"]] * 2, color=c, lw=3)
    ax.set_xticks([0, 1])
    ax.set_xticklabels([f"Home ({e['nh']} matches)", f"Away ({e['na']} matches)"], fontsize=8)
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylabel(rate_unit, fontsize=7)
    ax.set_title(f"B. Is the gap reliable? His match values ({rate_unit}) vs peers", fontsize=8, fontweight="bold")
    _legend_panel(fig, gs[0, 3], handles)

    b = e["baseline"]
    ax = fig.add_subplot(gs[1, 0])
    names = [e["player_name"], "Teammates", f"{e['position']} peers", "League avg"]
    vals = [b["player_gap"], b["team_mean"], b["pos_mean"], b["league_mean"]]
    ax.axvspan(b["league_mean"] - b["league_sd"], b["league_mean"] + b["league_sd"], color="#f4d03f", alpha=0.25)
    ax.barh(range(4), [0 if pd.isna(v) else v for v in vals], color=[PLAYER_C, GREY, "#85c1e9", "#7f8c8d"])
    ax.axvline(0, color="black", lw=0.6)
    ax.set_yticks(range(4))
    ax.set_yticklabels(names, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("raw home - away gap on a per-match rate basis (not shrunken)", fontsize=7)
    ax.set_title(f"C. Is it just the general home effect? Gap ({rate_unit}, home - away)", fontsize=8, fontweight="bold")
    _legend_panel(fig, gs[1, 1], [_patch("him", color=PLAYER_C), _patch("teammates' average", color=GREY),
                                  _patch("position peers' average", color="#85c1e9"),
                                  _patch("league average", color="#7f8c8d"),
                                  _patch("ordinary range: league average +/- 1 SD of players (bars inside it are ordinary)", color="#f4d03f", alpha=0.4)])

    ax = fig.add_subplot(gs[1, 2])
    items = [dict(label=f"{e['metric']} (his gap)", z=b["excess_z"], tag="primary", txt="")]
    for d in e["drivers"]:
        items.append(dict(label=d["label"], z=d["z"], tag=d["kind"], txt=f"{d['h']:.1f} vs {d['a']:.1f}"))
    ed = e["edges"]
    items.append(dict(label="TEAM goal-diff home edge", z=ed["gd_edge_z"], tag="team", txt=f"{ed['gd_edge']:+.2f}"))
    items.append(dict(label="TEAM passes home edge", z=ed["pass_edge_z"], tag="team", txt=f"{ed['pass_edge']:+.0f}"))
    items = [i for i in items if pd.notna(i["z"])]
    prim_sign = np.sign(b["player_gap"])
    cols = [PLAYER_C if i["tag"] == "primary" else TEAM_C if i["tag"] == "team"
            else (ALIGN_C if np.sign(i["z"]) == prim_sign else OPP_C) for i in items]
    ypos = np.arange(len(items))
    ax.barh(ypos, [i["z"] for i in items], color=cols)
    ax.axvline(0, color="black", lw=0.6)
    for x in (-1, 1):
        ax.axvline(x, color="#999", ls=":", lw=0.8)
    for y, i in zip(ypos, items):
        ax.text(i["z"] + (0.05 if i["z"] >= 0 else -0.05), y, i["txt"], fontsize=6.5, va="center", ha="left" if i["z"] >= 0 else "right")
    ax.set_yticks(ypos)
    ax.set_yticklabels([i["label"] for i in items], fontsize=7)
    ax.invert_yaxis()
    lim = max(1.3, np.nanmax(np.abs([i["z"] for i in items])) * 1.35)
    ax.set_xlim(-lim, lim)
    ax.set_xlabel("z = (his gap - league average gap) / SD of league gaps     (z > 0 = higher at home)", fontsize=7)
    ax.set_title("D. What goes with it? Gap in SDs vs other players/teams", fontsize=8, fontweight="bold")
    _legend_panel(fig, gs[1, 3], [_patch("his gap on the chosen metric", color=PLAYER_C),
                                  _patch("related metric, same direction as his gap", color=ALIGN_C),
                                  _patch("related metric, opposite direction", color=OPP_C),
                                  _patch("team-level home edge vs other teams", color=TEAM_C),
                                  _line("+/- 1 SD", color="#999", ls=":"),
                                  _line("number beside bar = home vs away value", color="w")])

    for a in fig.axes:
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
        a.tick_params(labelsize=7)


# ---------------------------------------------------------------- Tk wrapper
class ExplainTab:
    HEADERS = ("DEFINITION", "DISCUSSION")

    def __init__(self, parent, match_df, season_df, agg_team_fn, agg_league_fn, shrink_k):
        self.match_df, self.season_df = match_df, season_df
        self.agg_team_fn, self.agg_league_fn, self.k = agg_team_fn, agg_league_fn, shrink_k
        self.entries, self.team, self._cache = {}, None, {}

        top = tk.Frame(parent)
        top.pack(fill="x", padx=6, pady=6)
        tk.Label(top, text="Player + metric (from the first tab's lists):").pack(side="left")
        self.var = tk.StringVar()
        self.cb = ttk.Combobox(top, textvariable=self.var, state="readonly", width=80)
        self.cb.pack(side="left", padx=6)
        self.cb.bind("<<ComboboxSelected>>", lambda _e: self.draw())
        tk.Label(parent, text=SHRUNK_DEF.format(k=shrink_k), fg="#555", justify="left", anchor="w",
                 wraplength=1500, font=("TkDefaultFont", 8)).pack(fill="x", padx=8)
        self.msg = tk.Label(parent, text="", fg="#c0392b", anchor="w")
        self.msg.pack(fill="x", padx=6)

        outer = tk.Frame(parent)
        outer.pack(fill="both", expand=True)
        self.sc = tk.Canvas(outer, highlightthickness=0, bg="#f0f0f0")
        vs = tk.Scrollbar(outer, orient="vertical", command=self.sc.yview)
        self.sc.configure(yscrollcommand=vs.set)
        vs.pack(side="right", fill="y")
        self.sc.pack(side="left", fill="both", expand=True)
        self.inner = tk.Frame(self.sc, bg="#f0f0f0")
        wid = self.sc.create_window((0, 0), window=self.inner, anchor="nw")
        self.sc.bind("<Configure>", lambda ev: self.sc.itemconfigure(wid, width=ev.width))
        self.inner.bind("<Configure>", lambda ev: self.sc.configure(scrollregion=self.sc.bbox("all")))
        for w in (self.sc, self.inner):
            w.bind("<MouseWheel>", lambda ev: self.sc.yview_scroll(int(-ev.delta / 120), "units"))
            w.bind("<Button-4>", lambda ev: self.sc.yview_scroll(-1, "units"))
            w.bind("<Button-5>", lambda ev: self.sc.yview_scroll(1, "units"))

        self.fig = Figure(figsize=(15, 9), dpi=100, constrained_layout=True)
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.inner)
        self.canvas.get_tk_widget().pack(fill="x")
        self.canvas.get_tk_widget().bind("<MouseWheel>", lambda ev: self.sc.yview_scroll(int(-ev.delta / 120), "units"))
        self.text = tk.Text(self.inner, height=28, wrap="word", bg="#f0f0f0", font=("TkDefaultFont", 9), spacing3=2)
        self.text.tag_configure("h", font=("TkDefaultFont", 9, "bold"), foreground="#1b4f72")
        self.text.tag_configure("b", font=("TkDefaultFont", 9, "bold"))
        self.text.pack(fill="x", padx=6, pady=6)
        self.text.config(state="disabled")

    def refresh(self, team, overlap_results):
        self.team, self.entries = team, {}
        for m, d in overlap_results.items():
            for _, row in d.iterrows():
                self.entries[f"{row['player_name']}  |  {m}  |  shrunk gap {row[f'{m}_delta']:+.2f}"] = (m, row["player_id"])
        keys = list(self.entries)
        self.cb["values"] = keys
        if keys:
            self.var.set(keys[0])
            self.msg.config(text="")
            self.draw()
        else:
            self.var.set("")
            self.fig.clear()
            self.canvas.draw_idle()
            self.msg.config(text="No player is in both the team and league top/bottom 5 for the selected metrics.")
            self._set_text("")

    def _set_text(self, s):
        self.text.config(state="normal")
        self.text.delete("1.0", tk.END)
        for line in s.split("\n"):
            if line.strip() in self.HEADERS:
                self.text.insert(tk.END, line + "\n", "h")
                continue
            mt = re.match(r"^([A-D]\. [^-]+ - )(.*)$", line)
            if mt:
                self.text.insert(tk.END, mt.group(1), "b")
                self.text.insert(tk.END, mt.group(2) + "\n")
            else:
                self.text.insert(tk.END, line + "\n")
        self.text.config(state="disabled")

    def draw(self):
        key = self.var.get()
        if key not in self.entries:
            return
        m, pid = self.entries[key]
        team_wide, _ = self.agg_team_fn(self.team, [m])
        if m not in self._cache:
            self._cache[m] = self.agg_league_fn([m])
        e = explain_player(self.match_df, self.season_df, self.team, pid, m, team_wide, self._cache[m], self.k)
        draw_explanation(self.fig, e)
        self.canvas.draw_idle()
        self._set_text(summary_text(e))
