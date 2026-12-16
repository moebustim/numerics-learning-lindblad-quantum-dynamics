# Block `round2` of the JSON written by collect_results.jl.
# Included by collect_results.jl; uses its helpers (units_of, concat_tsv, write_rows, col, num,
# write_campaign_tables!).

_mean(x) = isempty(x) ? NaN : sum(x) / length(x)
_sem(x) = length(x) > 1 ? sqrt(sum(abs2, x .- _mean(x)) / (length(x) - 1) / length(x)) : NaN

"Least-squares slope of y against x (NaN with fewer than two points)."
function _slope(x, y)
    length(x) >= 2 || return NaN
    xm = _mean(x)
    ym = _mean(y)
    return sum((x .- xm) .* (y .- ym)) / sum(abs2, x .- xm)
end

"Rows of each unit (n, r), sorted by N."
function _by_unit(h, rows)
    cn = col(h, "n")
    cr = col(h, "replicate")
    cN = col(h, "N")
    d = Dict{Tuple{Int,Int},Vector{Vector{String}}}()
    for r in rows
        push!(get!(d, (parse(Int, r[cn]), parse(Int, r[cr])), Vector{String}[]), r)
    end
    for v in values(d)
        sort!(v; by = r -> parse(Int, r[cN]))
    end
    return d
end

"Smallest checkpoint from which recovery is exact at that and every later checkpoint; (N, censored)."
function _first_exact(h, urows)
    cN = col(h, "N")
    ce = col(h, "exact_thr")
    fe = nothing
    for r in reverse(urows)
        num(r[ce]) == 1 || break
        fe = parse(Int, r[cN])
    end
    fe === nothing && return parse(Int, last(urows)[cN]), true
    return fe, false
end

"Calibration checkpoint: largest N with b <= se_pair_median / 3, else the first checkpoint."
function _calib_row(h, urows, b)
    cs = col(h, "se_pair_median")
    k = findlast(r -> b <= num(r[cs]) / 3, urows)
    return urows[k === nothing ? 1 : k]
end

function _pulls(h, U, b)
    rms = [num(_calib_row(h, v, b)[col(h, "pull_rms")]) for v in values(U)]
    ex = [num(last(v)[col(h, "excess_max")]) - num(last(v)[col(h, "z")]) for v in values(U)]
    return (
        rms_min = isempty(rms) ? NaN : minimum(rms),
        rms_max = isempty(rms) ? NaN : maximum(rms),
        excess_max_minus_z = isempty(ex) ? NaN : maximum(ex),
    )
end

_lastv(h, U, k; n = nothing) =
    [num(last(v)[col(h, k)]) for ((nn, _), v) in U if n === nothing || nn == n]
_nmax(h, U) = maximum(parse(Int, last(v)[col(h, "N")]) for v in values(U))

function _rr3_fine(h, rows, U, cfg)
    sizes = sort!(unique(first.(collect(keys(U)))))
    reps = Dict(string(n) => count(k -> k[1] == n, keys(U)) for n in sizes)
    fe = Dict{String,Any}()
    censored = 0
    lmean = Float64[]
    lsem = Float64[]
    q = 0.1 / sqrt(12)       # quantization of log10 N* on the 10^(1/10) checkpoint grid
    for n in sizes
        vals = Int[]
        for ((nn, _), v) in sort!(collect(U); by = first)
            nn == n || continue
            N, c = _first_exact(h, v)
            push!(vals, N)
            censored += c
        end
        l = log10.(vals)
        fe[string(n)] = (geo_mean = 10^_mean(l), sem_log10 = _sem(l), values = vals)
        push!(lmean, _mean(l))
        push!(lsem, max(isnan(_sem(l)) ? 0.0 : _sem(l), q / sqrt(length(l))))
    end
    ns = string(minimum(sizes))
    nl = string(maximum(sizes))
    ratio = fe[nl].geo_mean / fe[ns].geo_mean
    ratio_sem = ratio * log(10) * sqrt(lsem[end]^2 + lsem[1]^2)
    # weighted least squares of mean log N* against log n
    x = log10.(Float64.(sizes))
    w = 1 ./ lsem .^ 2
    S0 = sum(w)
    Sx = sum(w .* x)
    Sxx = sum(w .* x .^ 2)
    Sy = sum(w .* lmean)
    Sxy = sum(w .* x .* lmean)
    D = S0 * Sxx - Sx^2
    expo = length(sizes) >= 2 ? (S0 * Sxy - Sx * Sy) / D : NaN
    expo_sem = length(sizes) >= 2 ? sqrt(S0 / D) : NaN
    zl = _mean(_lastv(h, U, "z"; n = maximum(sizes)))
    zs = _mean(_lastv(h, U, "z"; n = minimum(sizes)))
    fp = sum(Int(num(r[col(h, "coord_fp_pair_thr")])) for r in rows)
    sec = Dict(
        string(n) => _mean([
            num(last(v)[col(h, "se_pair_max")]) * sqrt(num(last(v)[col(h, "N")])) for
            ((nn, _), v) in U if nn == n
        ]) for n in sizes
    )
    return (
        sizes = sizes,
        replicates = reps,
        N_max = _nmax(h, U),
        censored = censored,
        false_positive_pairs_total = fp,
        first_exact = fe,
        ratio_largest_over_smallest = ratio,
        ratio_sem = ratio_sem,
        exponent = expo,
        exponent_sem = expo_sem,
        z2_ratio_predicted = zl^2 / zs^2,
        se_constant = sec,
        pulls = _pulls(h, U, cfg.b),
    )
end

function _tails(h, rows, U, cfg, units)
    p = Float64(cfg.raw["tail_power"])
    R = Int(cfg.raw["tail_range"])
    sizes = sort!(unique(first.(collect(keys(U)))))
    cN = col(h, "N")
    byn = Dict{String,Any}()
    for n in sizes
        UN = Dict(k => v for (k, v) in U if k[1] == n)
        allr = [r for v in values(UN) for r in v]
        viol = count(r -> num(r[col(h, "loc1_chi_thr")]) > num(r[col(h, "tail_bound")]), allr)
        ratios = [
            num(r[col(h, "loc1_chi_thr")]) / num(r[col(h, "tail_oracle")]) for
            r in allr if parse(Int, r[cN]) >= 1_000_000
        ]
        # by_distance tables of these units
        bd = Dict{Int,Vector{Vector{String}}}()
        bh = nothing
        for (nn, r, dir) in units
            nn == n || continue
            pth = joinpath(dir, "by_distance.tsv")
            isfile(pth) || continue
            bh, brs = S.read_tsv(pth)
            bd[r] = brs
        end
        shells = 0
        fpp = 0
        slopes = Float64[]
        if bh !== nothing
            bN = col(bh, "N")
            bdist = col(bh, "distance")
            btc = col(bh, "true_coeffs")
            bkt = col(bh, "kept_true")
            bkf = col(bh, "kept_false")
            fpp = sum(
                sum((parse(Int, x[bkf]) for x in brs if parse(Int, x[bdist]) > R); init = 0) for
                brs in values(bd)
            )
            nlast = maximum(parse(Int, x[bN]) for brs in values(bd) for x in brs)
            tc = Dict{Int,Int}()
            kt = Dict{Int,Int}()
            for brs in values(bd), x in brs
                parse(Int, x[bN]) == nlast || continue
                d = parse(Int, x[bdist])
                tc[d] = get(tc, d, 0) + parse(Int, x[btc])
                kt[d] = get(kt, d, 0) + parse(Int, x[bkt])
            end
            shells = count(d -> tc[d] > 0 && kt[d] >= 0.9 * tc[d], keys(tc))
            if shells >= 3
                for (r, brs) in bd
                    full = sort!([
                        parse(Int, x[bN]) for x in brs if
                        parse(Int, x[bdist]) == 1 && parse(Int, x[bkt]) == parse(Int, x[btc])
                    ])
                    isempty(full) && continue
                    v = UN[(n, r)]
                    pts = [
                        (log(parse(Float64, x[cN])), log(num(x[col(h, "loc1_chi_thr")]))) for
                        x in v if parse(Int, x[cN]) >= first(full)
                    ]
                    length(pts) >= 2 && push!(slopes, _slope(first.(pts), last.(pts)))
                end
            end
        end
        pu = _pulls(h, UN, cfg.b)
        byn[string(n)] = (
            N_max = _nmax(h, UN),
            replicates = length(UN),
            loc1_chi_thresholded = _mean(_lastv(h, UN, "loc1_chi_thr")),
            loc1_chi_naive = _mean(_lastv(h, UN, "loc1_chi_naive")),
            loc1_chi_supplied = _mean(_lastv(h, UN, "loc1_chi_supp")),
            eloc_thresholded = _mean(_lastv(h, UN, "loc1_phys_thr")),
            tail_bound = _mean(_lastv(h, UN, "tail_bound")),
            tail_oracle = _mean(_lastv(h, UN, "tail_oracle")),
            bound_violations = viol,
            oracle_ratio_min = isempty(ratios) ? NaN : minimum(ratios),
            oracle_ratio_max = isempty(ratios) ? NaN : maximum(ratios),
            shells_resolved = shells,
            false_positive_pairs = fpp,
            slope = isempty(slopes) ? nothing : _mean(slopes),
            slope_sem = isempty(slopes) ? nothing : _sem(slopes),
            pull_rms = pu.rms_max,
            excess_max_minus_z = pu.excess_max_minus_z,
        )
    end
    return (power = p, range = R, slope_predicted = round(-(1 - 1 / p) / 2; digits = 4), by_n = byn)
end

"first_exact over replicates (largest, or nothing if a replicate is censored)."
function _fe_all(h, U)
    fes = [_first_exact(h, v) for v in values(U)]
    any(last, fes) && return nothing
    return maximum(first, fes)
end

function _rate(h, rows, U, cfg)
    fe = _fe_all(h, U)
    cN = col(h, "N")
    sl = Dict(k => Float64[] for k in ("loc1_phys_thr", "loc1_phys_supp"))
    npts = 0
    if fe !== nothing
        for v in values(U)
            after = [r for r in v if parse(Int, r[cN]) > fe]
            npts = length(after)
            for k in keys(sl)
                push!(
                    sl[k],
                    _slope(
                        [log(parse(Float64, r[cN])) for r in after],
                        [log(num(r[col(h, k)])) for r in after],
                    ),
                )
            end
        end
    end
    return (
        N_max = _nmax(h, U),
        replicates = length(U),
        first_exact = fe,
        points_after_exact = npts,
        slope_thresholded = _mean(sl["loc1_phys_thr"]),
        slope_thresholded_sem = _sem(sl["loc1_phys_thr"]),
        slope_supplied = _mean(sl["loc1_phys_supp"]),
        slope_supplied_sem = _sem(sl["loc1_phys_supp"]),
        pulls = _pulls(h, U, cfg.b),
    )
end

_proven(h, rows, U, cfg) = (
    T = cfg.T,
    bias_allowance = cfg.b,
    N_max = _nmax(h, U),
    replicates = length(U),
    exact_fraction_at_N_max = _mean(_lastv(h, U, "exact_thr")),
    recall = _mean(_lastv(h, U, "recall_thr")),
    false_positives = Int(sum(_lastv(h, U, "false_positives_thr"))),
    first_exact = _fe_all(h, U),
    eloc = _mean(_lastv(h, U, "loc1_phys_thr")),
    pulls = _pulls(h, U, cfg.b),
)

_transfer(h, rows, U, cfg) = (
    N_max = _nmax(h, U),
    replicates = length(U),
    spurious_edges_total = Int(sum(_lastv(h, U, "edges_spurious_thr"))),
    false_positive_coordinates_total = Int(sum(_lastv(h, U, "false_positives_thr"))),
    recall = _mean(_lastv(h, U, "recall_thr")),
    eloc = _mean(_lastv(h, U, "loc1_phys_thr")),
    max_abs_error_on_support = _mean(_lastv(h, U, "support_max_abs_error")),
    se_max = _mean(_lastv(h, U, "support_se_max")),
    bias_allowance = cfg.b,
    support_pull_rms = _mean(_lastv(h, U, "support_pull_rms")),
)

function collect_round2(list, base, root, dest, files)
    d = TOML.parsefile(list)
    out = Dict{String,Any}()
    names = String[]
    complete = true
    tails = Dict{String,Any}()
    entries = get(d, "campaign", Any[])
    isempty(entries) && error("$list lists no campaign")
    for e in entries
        cpath =
            isabspath(e["config"]) ? e["config"] :
            (isfile(e["config"]) ? e["config"] : joinpath(base, e["config"]))
        cfg = S.load_campaign(cpath)
        name = cfg.name
        units, done = units_of(root, cfg)
        done && push!(names, name)
        get(e, "required", false) && !done && (complete = false)
        isempty(units) && continue
        h, rows = write_campaign_tables!(files, name, units, dest)
        h === nothing && continue
        if cfg.model == "tail_chain"
            bh, brows = concat_tsv(name, units, "by_distance.tsv")
            bh === nothing ||
                push!(files, write_rows(joinpath(dest, "by_distance_$name.tsv"), bh, brows))
        end
        U = _by_unit(h, rows)
        if name == "rr3_fine"
            out[name] = _rr3_fine(h, rows, U, cfg)
        elseif name in ("tails_a", "tails_b")
            tails[name == "tails_a" ? "a" : "b"] = _tails(h, rows, U, cfg, units)
        elseif name == "rate_deg3"
            out[name] = _rate(h, rows, U, cfg)
        elseif name == "proven_window"
            out[name] = _proven(h, rows, U, cfg)
        elseif name == "transfer"
            out[name] = _transfer(h, rows, U, cfg)
        end
    end
    isempty(tails) || (out["tails"] = tails)
    out["complete"] = complete
    out["campaigns"] = names
    return out
end
