"""Shared readers for the compact numerics tables (reproducibility/data/numerics).

Used by scripts/numerics_figures.py. Nothing here
touches raw outputs under runs/; every number comes from the compact TSVs.
"""

import csv
import hashlib
import math
import os
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "reproducibility", "data", "numerics")
TABLES_READ = set()  # Reset for each figure, including reads made by helper functions.


def path(name):
    return os.path.join(DATA, name)


def sha256(name):
    h = hashlib.sha256()
    with open(path(name), "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def _conv(v):
    try:
        if v.strip().lstrip("-").isdigit():
            return int(v)
        return float(v)
    except ValueError:
        return v


def read(name):
    with open(path(name), newline="") as f:
        TABLES_READ.add(name)
        return [{k: _conv(v) for k, v in r.items()} for r in csv.DictReader(f, delimiter="\t")]


def summary(campaign):
    """{(n, N): row} of summary_<campaign>.tsv."""
    return {(r["n"], r["N"]): r for r in read(f"summary_{campaign}.tsv")}


def sizes(campaign):
    return sorted({r["n"] for r in read(f"summary_{campaign}.tsv")})


def checkpoints(campaign):
    return sorted({r["N"] for r in read(f"summary_{campaign}.tsv")})


def metrics(campaign):
    return read(f"metrics_{campaign}.tsv")


def units(campaign):
    return read(f"units_{campaign}.tsv")


def first_exact(campaign):
    """Per n: (largest checkpoint where not all replicates are exact,
    smallest checkpoint from which every replicate is exact at it and at all
    later checkpoints, number of replicates)."""
    rows = metrics(campaign)
    by = defaultdict(dict)
    for r in rows:
        by[(r["n"], r["replicate"])][r["N"]] = r["exact_thr"]
    Ns = checkpoints(campaign)
    out = {}
    for n in sizes(campaign):
        reps = sorted(rep for (m, rep) in by if m == n)
        first = None
        for N in reversed(Ns):
            if all(by[(n, rep)][N] == 1 for rep in reps):
                first = N
            else:
                break
        prev = None
        if first is not None and Ns.index(first) > 0:
            prev = Ns[Ns.index(first) - 1]
        out[n] = (prev, first, len(reps))
    return out


def design_rows(model, degree):
    return [r for r in read("design_bias_variance.tsv") if r["model"] == model and r["degree"] == degree]


def design_envelope(model, degree):
    """Per T: (max over instances of the exact worst-coordinate bias,
    max over instances of the pair single-shot sd)."""
    env = defaultdict(lambda: [0.0, 0.0])
    for r in design_rows(model, degree):
        e = env[round(r["T"], 6)]
        e[0] = max(e[0], r["max_bias"])
        e[1] = max(e[1], r["sd_pair_max"])
    Ts = sorted(env)
    return Ts, [env[t][0] for t in Ts], [env[t][1] for t in Ts]


def allowance(campaign):
    bs = {r["b"] for r in metrics(campaign)}
    assert len(bs) == 1, bs
    return bs.pop()


def chosen_window(model, campaign):
    """Window chosen in the design phase, recomputed from the design
    table: b(T) = min(0.01, z_min sd(T) / (5 sqrt(N_max))), with sd(T) the
    largest degree-two pair sd over the model's instances, z_min the z of the
    campaign's smallest size and N_max its largest checkpoint; T is the largest
    grid value whose worst-coordinate bias is at most b(T). Returns (T, b(T)).
    The caller checks b(T) against the allowance stored in the metrics."""
    rows = metrics(campaign)
    nmin = min(r["n"] for r in rows)
    zmin = min(r["z"] for r in rows if r["n"] == nmin)
    Nmax = max(r["N"] for r in rows)
    Ts, bias, sd = design_envelope(model, 2)
    best = None
    for t, x, s in zip(Ts, bias, sd):
        bt = max(1e-5, min(0.01, zmin * s / (5.0 * math.sqrt(Nmax))))
        if x <= bt:
            best = (t, bt)
    return best


def proven_window(campaign, n):
    """1/(4 alpha k) with k = 2 and the alpha_bound of the campaign's units at size n."""
    al = sorted({r["alpha_bound"] for r in units(campaign) if r["n"] == n})
    return 1.0 / (8.0 * al[0]), al


def pull_hist(campaign, n):
    rows = [r for r in read(f"pulls_{campaign}.tsv") if r["n"] == n]
    rows.sort(key=lambda r: r["lo"])
    lo = [r["lo"] for r in rows]
    hi = [r["hi"] for r in rows]
    cnt = [r["count"] for r in rows]
    return lo, hi, cnt


def zvalue(M, delta=0.05):
    return math.sqrt(2.0 * math.log(2.0 * M / delta))


def last_checkpoint_rows(campaign):
    rows = metrics(campaign)
    last = {}
    for r in rows:
        k = (r["n"], r["replicate"])
        if k not in last or r["N"] > last[k]["N"]:
            last[k] = r
    return [last[k] for k in sorted(last)]


# --------------------------------------------------------------------------
# Round two. Same methods as scripts/numerics/collect_round2.jl, so
# that figures and macros agree with runs/numerics/gates/data.json.
# --------------------------------------------------------------------------

# Design constants of the tail campaigns (config/numerics/tails_{a,b}.toml); the power p is not
# recoverable from the tables, the range R is and is read from them in tail_range().
TAIL_POWER = {"tails_a": 1.5, "tails_b": 2.0}


def _mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs)


def _sem(xs):
    xs = list(xs)
    if len(xs) < 2:
        return float("nan")
    m = _mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1) / len(xs))


def lsq_slope(x, y):
    mx, my = _mean(x), _mean(y)
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / sum((a - mx) ** 2 for a in x)


def units_rows(campaign, table="metrics"):
    """{(n, replicate): rows sorted by N} of a per-checkpoint table."""
    by = defaultdict(list)
    for r in read(f"{table}_{campaign}.tsv"):
        by[(r["n"], r["replicate"])].append(r)
    for v in by.values():
        v.sort(key=lambda r: (r["N"], r.get("distance", 0)))
    return dict(sorted(by.items()))


def replicate_first_exact(rows):
    """(N*, censored) of one unit: smallest checkpoint from which recovery is exact at it and at all
    later ones; a unit not exact at its last checkpoint is censored with N* = last checkpoint."""
    first = None
    for r in reversed(rows):
        if r["exact_thr"] == 1:
            first = r["N"]
        else:
            break
    if first is None:
        return rows[-1]["N"], True
    return first, False


def fine_scaling(campaign="rr3_fine"):
    """Per n the N* of every replicate, their geometric mean and the sem of log10 N*; the ratio of
    the geometric means at the largest and smallest n; the weighted least-squares exponent of
    N* ~ n^a (weights 1/sem^2, sem floored by the quantization of the 10^(1/10) checkpoint grid)."""
    U = units_rows(campaign)
    ns = sorted({n for n, _ in U})
    q = 0.1 / math.sqrt(12)
    per, lmean, lsem = {}, [], []
    censored = 0
    for n in ns:
        vals, cens, previous = [], [], []
        for (m, _), rows in U.items():
            if m == n:
                N, c = replicate_first_exact(rows)
                vals.append(N)
                cens.append(c)
                if not c and rows[0]["N"] < N:
                    previous.append(max(r["N"] for r in rows if r["N"] < N))
        censored += sum(cens)
        lg = [math.log10(v) for v in vals]
        s = _sem(lg)
        s = 0.0 if math.isnan(s) else s
        # A two-sided checkpoint bracket exists only if each run was tested on both sides.
        previous_mean = 10 ** _mean([math.log10(v) for v in previous]) if len(previous) == len(vals) else math.nan
        per[n] = {"values": vals, "censored": cens, "geo_mean": 10 ** _mean(lg),
                  "previous_geo_mean": previous_mean, "sem_log10": s}
        lmean.append(_mean(lg))
        lsem.append(max(s, q / math.sqrt(len(lg))))
    ratio = per[ns[-1]]["geo_mean"] / per[ns[0]]["geo_mean"]
    ratio_sem = ratio * math.log(10) * math.sqrt(lsem[-1] ** 2 + lsem[0] ** 2)
    x = [math.log10(n) for n in ns]
    w = [1 / s ** 2 for s in lsem]
    S0, Sx = sum(w), sum(a * b for a, b in zip(w, x))
    Sxx = sum(a * b * b for a, b in zip(w, x))
    Sy = sum(a * b for a, b in zip(w, lmean))
    Sxy = sum(a * b * c for a, b, c in zip(w, x, lmean))
    Dt = S0 * Sxx - Sx ** 2
    last = {k: v[-1] for k, v in U.items()}
    z = {n: _mean(r["z"] for (m, _), r in last.items() if m == n) for n in ns}
    se_c = {n: _mean(r["se_pair_max"] * math.sqrt(r["N"]) for (m, _), r in last.items() if m == n) for n in ns}
    fp = sum(r["coord_fp_pair_thr"] for rows in U.values() for r in rows)
    # curve proportional to z^2, anchored by least squares on log10 of the geometric means
    logc = _mean(lm - math.log10(z[n] ** 2) for lm, n in zip(lmean, ns))
    return {"sizes": ns, "per_n": per, "ratio": ratio, "ratio_sem": ratio_sem,
            "exponent": (S0 * Sxy - Sx * Sy) / Dt, "exponent_sem": math.sqrt(S0 / Dt),
            "z": z, "z2_ratio": z[ns[-1]] ** 2 / z[ns[0]] ** 2, "z2_anchor": 10 ** logc,
            "se_constant": se_c, "fp_pairs_total": fp, "censored": censored,
            "replicates": {n: len(per[n]["values"]) for n in ns}}


def rate_fit(campaign="rate_deg3"):
    """First checkpoint from which every replicate is exact (None if one is censored) and the
    per-replicate least-squares slopes of log E_loc against log N over the checkpoints after it."""
    U = units_rows(campaign)
    fes = [replicate_first_exact(v) for v in U.values()]
    if any(c for _, c in fes):
        return {"first_exact": None}
    fe = max(N for N, _ in fes)
    out = {"first_exact": fe}
    for key in ("loc1_phys_thr", "loc1_phys_supp"):
        sl = []
        for v in U.values():
            after = [r for r in v if r["N"] > fe]
            out["points_after"] = len(after)
            sl.append(lsq_slope([math.log(r["N"]) for r in after], [math.log(r[key]) for r in after]))
        out[key] = (_mean(sl), _sem(sl))
    return out


def tail_range(campaign):
    return max(r["j"] - r["i"] for r in read(f"physical_{campaign}.tsv") if r["class"] == "coupling")


def tail_stats(campaign, n):
    """Tail statistics at size n, as collect_round2.jl: shells resolved at the last checkpoint (kept >= 90 % of the
    true coordinates at that distance, summed over replicates), kept pair coordinates beyond R, ratio
    of the thresholded error (lemma norm) to tail_oracle from 1e6 on, bound violations, and the
    error slope from the first checkpoint with the nearest shell complete (only if >= 3 shells)."""
    R = tail_range(campaign)
    U = {k: v for k, v in units_rows(campaign).items() if k[0] == n}
    B = {k: v for k, v in units_rows(campaign, "by_distance").items() if k[0] == n}
    allr = [r for v in U.values() for r in v]
    Nlast = max(r["N"] for v in B.values() for r in v)
    tc, kt = defaultdict(int), defaultdict(int)
    for v in B.values():
        for r in v:
            if r["N"] == Nlast:
                tc[r["distance"]] += r["true_coeffs"]
                kt[r["distance"]] += r["kept_true"]
    shells = sum(1 for d in tc if tc[d] > 0 and kt[d] >= 0.9 * tc[d])
    slopes, oslopes, rfirst, rlast = [], [], [], []
    if shells >= 3:
        for k, v in B.items():
            full = sorted(r["N"] for r in v if r["distance"] == 1 and r["kept_true"] == r["true_coeffs"])
            if not full:
                continue
            pts = [(math.log(r["N"]), math.log(r["loc1_chi_thr"])) for r in U[k] if r["N"] >= full[0]]
            if len(pts) >= 2:
                slopes.append(lsq_slope([a for a, _ in pts], [b for _, b in pts]))
                # the constant-free curve over the same checkpoints, and the drift of the ratio
                po = [(math.log(r["N"]), math.log(r["tail_oracle"])) for r in U[k] if r["N"] >= full[0]]
                oslopes.append(lsq_slope([a for a, _ in po], [b for _, b in po]))
                fit = sorted((r for r in U[k] if r["N"] >= full[0]), key=lambda r: r["N"])
                rfirst.append(fit[0]["loc1_chi_thr"] / fit[0]["tail_oracle"])
                rlast.append(fit[-1]["loc1_chi_thr"] / fit[-1]["tail_oracle"])
    ratios = [r["loc1_chi_thr"] / r["tail_oracle"] for r in allr if r["N"] >= 1_000_000]
    return {"R": R, "power": TAIL_POWER[campaign], "shells": shells,
            "kept_beyond_R": sum(r["kept_false"] for v in B.values() for r in v if r["distance"] > R),
            "oracle_ratio": (min(ratios), max(ratios)),
            "bound_over_error_min": min(r["tail_bound"] / r["loc1_chi_thr"] for r in allr),
            "violations": sum(r["loc1_chi_thr"] > r["tail_bound"] for r in allr),
            "not_below_naive": sum(r["loc1_chi_thr"] >= r["loc1_chi_naive"] for r in allr),
            "slope": (_mean(slopes), _sem(slopes)) if slopes else None,
            "slope_oracle": _mean(oslopes) if oslopes else None,
            "ratio_fit_first": _mean(rfirst) if rfirst else None,
            "ratio_fit_last": _mean(rlast) if rlast else None,
            "slope_predicted": -(1 - 1 / TAIL_POWER[campaign]) / 2,
            "Nlast": Nlast}


def kept_by_distance(campaign, n, N):
    """{distance: kept fraction of the true coordinates at that distance}, summed over replicates."""
    tc, kt = defaultdict(int), defaultdict(int)
    for r in read(f"by_distance_{campaign}.tsv"):
        if r["n"] == n and r["N"] == N:
            tc[r["distance"]] += r["true_coeffs"]
            kt[r["distance"]] += r["kept_true"]
    return {d: kt[d] / tc[d] for d in sorted(tc) if tc[d] > 0}


def calibration_row(rows):
    """Row of the calibration checkpoint: the largest checkpoint at which b is at most a
    third of the median pair standard error; the first row if there is none."""
    ok = [r for r in rows if r["b"] <= r["se_pair_median"] / 3]
    return ok[-1] if ok else rows[0]
