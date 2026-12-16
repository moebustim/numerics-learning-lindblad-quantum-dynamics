# Collect campaign outputs under runs/numerics/ into compact tables under
# reproducibility/data/numerics/ (with manifest.toml, sha256 per file) and write
# a summary JSON.
#
# Usage: julia --project=. scripts/numerics/collect_results.jl --out FILE
#        [--root runs/numerics] [--dest reproducibility/data/numerics]
#        [--campaigns config/numerics/campaigns.toml] [--campaigns_r2 config/numerics/campaigns_r2.toml]
#
# The default collection requires both campaign lists. A custom first list may
# stand alone if no second list is present. See collect_round2.jl for the
# additional by_distance_<name>.tsv tables and the JSON block "round2".

using LearningLindbladian
using Printf
using SHA
using TOML

const S = LearningLindbladian.Scale
const DEFAULT_CAMPAIGNS = "config/numerics/campaigns.toml"

const SUMMARY_KEYS = [
    "loc1_chi_thr",
    "loc1_chi_naive",
    "loc1_chi_unif",
    "loc1_chi_supp",
    "loc1_phys_thr",
    "loc1_phys_naive",
    "loc1_phys_unif",
    "loc1_phys_supp",
    "linf_chi_thr",
    "linf_chi_naive",
    "linf_chi_supp",
    "linf_phys_thr",
    "found_thr",
    "total_thr",
    "recall_thr",
    "false_positives_thr",
    "edges_found_thr",
    "edges_missed_thr",
    "edges_spurious_thr",
    "edge_precision_thr",
    "edge_recall_thr",
    "exact_thr",
    "recall_unif",
    "false_positives_unif",
    "exact_unif",
    "se_pair_max",
    "se_pair_median",
    "se_site_max",
    "pull_rms_pair",
    "pull_max_pair",
    "pull_rms",
    "pull_max",
    "support_max_abs_error",
    "support_se_max",
    "support_pull_rms",
    "seconds_sample",
    "seconds_fold",
    "seconds_estimate",
    "seconds_recover",
    "max_cluster",
    "z",
    "M",
]

function parse_args(args)
    o = Dict(
        "root" => "runs/numerics",
        "dest" => "reproducibility/data/numerics",
        "campaigns" => DEFAULT_CAMPAIGNS,
        "out" => "",
        "campaigns_r2" => "",
    )
    k = 1
    while k <= length(args)
        key = lstrip(args[k], '-')
        haskey(o, key) || error("unknown argument $(args[k])")
        o[key] = args[k+1]
        k += 2
    end
    isempty(o["out"]) && error("usage: collect_results.jl --out FILE")
    return o
end

num(x::AbstractString) = (v = tryparse(Float64, x); v === nothing ? NaN : v)

"Collect only configured units. A stale COMPLETE marker cannot stand in for a missing unit."
function units_of(root, cfg)
    expected = S.campaign_units(cfg)
    units =
        [(n, r, S.unit_dir(root, cfg, n, r)) for (n, r) in expected if S.unit_done(root, cfg, n, r)]
    isempty(units) || S._campaign_directory(root, cfg)  # verify the saved settings
    done = length(units) == length(expected) && isfile(joinpath(root, cfg.name, "COMPLETE"))
    return sort!(units), done
end

"Concatenate a per-unit TSV over units, prefixing campaign, n, replicate."
function concat_tsv(name, units, file; filter_row = (n, r, h, row) -> true)
    header = nothing
    rows = Vector{Vector{String}}()
    for (n, r, dir) in units
        p = joinpath(dir, file)
        isfile(p) || continue
        h, rs = S.read_tsv(p)
        header === nothing && (header = h)
        h == header || error("$p: columns differ from the first unit")
        for row in rs
            filter_row(n, r, h, row) && push!(rows, vcat([name, string(n), string(r)], row))
        end
    end
    header === nothing && return nothing, rows
    return vcat(["campaign", "n", "replicate"], header), rows
end

function write_rows(path, header, rows)
    open(path, "w") do io
        println(io, join(header, '\t'))
        for r in rows
            println(io, join(r, '\t'))
        end
    end
    return (path = path, columns = header, rows = length(rows))
end

col(header, key) =
    (k = findfirst(==(key), header); k === nothing ? error("missing column $key") : k)

"Mean and standard error over replicates per (n, N) of the summary keys."
function summarize(name, header, rows)
    groups = Dict{Tuple{Int,Int},Vector{Vector{String}}}()
    cn = col(header, "n")
    cN = col(header, "N")
    for r in rows
        push!(get!(groups, (parse(Int, r[cn]), parse(Int, r[cN])), Vector{String}[]), r)
    end
    keys_ = [k for k in SUMMARY_KEYS if k in header]
    out_header = vcat(
        ["campaign", "n", "N", "replicates"],
        vcat([[k * "_mean", k * "_sem"] for k in keys_]...),
    )
    out = Vector{Vector{String}}()
    for (n, N) in sort!(collect(keys(groups)))
        g = groups[(n, N)]
        R = length(g)
        row = [name, string(n), string(N), string(R)]
        for k in keys_
            v = [num(x[col(header, k)]) for x in g]
            mu = sum(v) / R
            se = R > 1 ? sqrt(sum(abs2, v .- mu) / (R - 1) / R) : NaN
            push!(row, repr(mu), repr(se))
        end
        push!(out, row)
    end
    return out_header, out
end

"Sum per-unit histograms (pulls.tsv / clusters.tsv) per n."
function sum_hist(name, units, file, keycols)
    acc = Dict{Int,Vector{Vector{String}}}()
    header = nothing
    sums = Dict{Int,Vector{Int}}()
    for (n, r, dir) in units
        p = joinpath(dir, file)
        isfile(p) || continue
        h, rs = S.read_tsv(p)
        header = h
        c = col(h, "count")
        v = get!(sums, n, zeros(Int, length(rs)))
        length(v) == length(rs) || error("$p: histogram length differs")
        v .+= [parse(Int, x[c]) for x in rs]
        acc[n] = rs
    end
    header === nothing && return nothing, Vector{Vector{String}}()
    out = Vector{Vector{String}}()
    for n in sort!(collect(keys(sums))), (k, rs) in enumerate(acc[n])
        push!(
            out,
            vcat([name, string(n)], [rs[col(header, c)] for c in keycols], [string(sums[n][k])]),
        )
    end
    return vcat(["campaign", "n"], keycols, ["count"]), out
end

"Write the compact tables of one campaign; returns the concatenated metrics (header, rows)."
function write_campaign_tables!(files, name, units, dest)
    h, rows = concat_tsv(name, units, "metrics.tsv")
    h === nothing && return h, rows
    push!(files, write_rows(joinpath(dest, "metrics_$name.tsv"), h, rows))
    sh, srows = summarize(name, h, rows)
    push!(files, write_rows(joinpath(dest, "summary_$name.tsv"), sh, srows))
    ph, prows = concat_tsv(name, units, "physical.tsv")
    ph === nothing || push!(files, write_rows(joinpath(dest, "physical_$name.tsv"), ph, prows))
    eh, erows = concat_tsv(name, [u for u in units if u[1] <= 64], "edges.tsv")
    eh === nothing || push!(files, write_rows(joinpath(dest, "edges_$name.tsv"), eh, erows))
    hh, hrows = sum_hist(name, units, "pulls.tsv", ["lo", "hi"])
    hh === nothing || push!(files, write_rows(joinpath(dest, "pulls_$name.tsv"), hh, hrows))
    ch, crows = sum_hist(name, units, "clusters.tsv", ["size"])
    ch === nothing || push!(files, write_rows(joinpath(dest, "clusters_$name.tsv"), ch, crows))
    uh = [
        "campaign",
        "n",
        "replicate",
        "seconds_total",
        "seconds_sample",
        "seconds_fold",
        "max_cluster",
        "alpha_bound",
        "threads",
        "model_seed",
        "seed",
    ]
    urows = map(units) do (n, r, dir)
        u = TOML.parsefile(joinpath(dir, "unit.toml"))
        [name, string(n), string(r), (string(get(u, k, "")) for k in uh[4:end])...]
    end
    push!(files, write_rows(joinpath(dest, "units_$name.tsv"), uh, urows))
    return h, rows
end

include(joinpath(@__DIR__, "collect_round2.jl"))

function main(args = ARGS)
    o = parse_args(args)
    root = o["root"]
    dest = o["dest"]
    mkpath(dest)
    d = TOML.parsefile(o["campaigns"])
    entries = get(d, "campaign", Any[])
    isempty(entries) && error("$(o["campaigns"]) lists no campaign")
    base = dirname(dirname(dirname(abspath(o["campaigns"]))))
    files = []
    complete_names = String[]
    complete = true
    data = Dict{String,Any}()
    pull_rms = Float64[]
    pull_maxz = Float64[]
    canary_rms = Float64[]
    canary_maxz = Float64[]
    for e in entries
        cpath = isfile(e["config"]) ? e["config"] : joinpath(base, e["config"])
        cfg = S.load_campaign(cpath)
        name = cfg.name
        units, done = units_of(root, cfg)
        done && push!(complete_names, name)
        get(e, "required", false) && !done && (complete = false)
        isempty(units) && continue
        h, rows = write_campaign_tables!(files, name, units, dest)
        h === nothing && continue
        # acceptance quantities
        cn = col(h, "n")
        cN = col(h, "N")
        lastrows = Dict{Tuple{Int,Int},Vector{String}}()
        for r in rows
            key = (parse(Int, r[cn]), parse(Int, r[col(h, "replicate")]))
            (!haskey(lastrows, key) || parse(Int, r[cN]) > parse(Int, lastrows[key][cN])) &&
                (lastrows[key] = r)
        end
        # Standardized errors test the error bars where the design keeps the bias below z se / 5,
        # which is at each campaign's own largest N. `bias_canary` runs the coef_grid window at ten
        # times that N in order to expose the bias (there it may reach sqrt(10) z / 5 standard
        # errors), so its standardized errors are reported apart.
        prms, pmaxz = name == "bias_canary" ? (canary_rms, canary_maxz) : (pull_rms, pull_maxz)
        for r in values(lastrows)
            push!(prms, num(r[col(h, "pull_rms")]))
            push!(pmaxz, num(r[col(h, "pull_max")]) - num(r[col(h, "z")]))
        end
        sizes = sort!(unique(first.(collect(keys(lastrows)))))
        v(r, k) = num(r[col(h, k)])
        mean_(x) = isempty(x) ? NaN : sum(x) / length(x)
        bysize(n) = [r for ((nn, _), r) in lastrows if nn == n]
        Nmax = maximum(parse(Int, r[cN]) for r in values(lastrows))
        if name in ("coef_grid", "coef_grid_1024")
            byn = Dict{String,Any}()
            for n in sizes
                rs = bysize(n)
                byn[string(n)] = (
                    loc1_chi_thresholded = mean_([v(r, "loc1_chi_thr") for r in rs]),
                    loc1_chi_naive = mean_([v(r, "loc1_chi_naive") for r in rs]),
                    linf_thresholded = mean_([v(r, "linf_chi_thr") for r in rs]),
                    recall = mean_([v(r, "recall_thr") for r in rs]),
                    edge_false_positives = mean_([v(r, "edges_spurious_thr") for r in rs]),
                    N = maximum(parse(Int, r[cN]) for r in rs),
                    replicates = length(rs),
                )
            end
            nl = maximum(sizes)
            ns = minimum(sizes)
            data[name] = (
                sizes = sizes,
                N_max = Nmax,
                by_n = byn,
                naive_over_thresholded_at_largest_n = byn[string(nl)].loc1_chi_naive /
                                                      byn[string(nl)].loc1_chi_thresholded,
                thresholded_largest_over_smallest_n = byn[string(nl)].loc1_chi_thresholded /
                                                      byn[string(ns)].loc1_chi_thresholded,
            )
        elseif name == "struct_rr3"
            exact = Dict{String,Any}()
            first_exact = Dict{String,Any}()
            fp_total = 0
            for n in sizes
                rs = bysize(n)
                exact[string(n)] = mean_([v(r, "exact_thr") for r in rs])
                fp_total += sum(Int(v(r, "edges_spurious_thr")) for r in rs)
                Ns = sort!(unique([parse(Int, r[cN]) for r in rows if parse(Int, r[cn]) == n]))
                fe = nothing
                for N in Ns
                    g = [r for r in rows if parse(Int, r[cn]) == n && parse(Int, r[cN]) == N]
                    if length(g) == length(rs) && all(r -> v(r, "exact_thr") == 1, g)
                        fe = N
                        break
                    end
                end
                first_exact[string(n)] = fe
            end
            data[name] = (
                sizes = sizes,
                N_max = Nmax,
                exact_recovery_fraction_at_N_max = exact,
                edge_false_positives_total = fp_total,
                first_exact_checkpoint = first_exact,
            )
        elseif name == "bias_canary"
            r = first(values(lastrows))
            data[name] = (
                N = parse(Int, r[cN]),
                max_abs_error_on_support = maximum(
                    v(x, "support_max_abs_error") for x in values(lastrows)
                ),
                se_max = maximum(v(x, "support_se_max") for x in values(lastrows)),
                bias_allowance = cfg.b,
                recall = minimum(v(x, "recall_thr") for x in values(lastrows)),
                false_positives = sum(
                    Int(v(x, "false_positives_thr")) + Int(v(x, "edges_spurious_thr")) for
                    x in values(lastrows)
                ),
                support_pull_rms = maximum(v(x, "support_pull_rms") for x in values(lastrows)),
            )
        elseif name == "theory_window"
            data[name] = (
                T = cfg.T,
                N_max = Nmax,
                loc1_chi_thresholded = mean_([v(r, "loc1_chi_thr") for r in values(lastrows)]),
            )
        end
    end
    # Aggregate completion across all required campaigns in both lists.
    r2list =
        isempty(o["campaigns_r2"]) ? joinpath(base, "config", "numerics", "campaigns_r2.toml") :
        o["campaigns_r2"]
    if abspath(o["campaigns"]) == abspath(DEFAULT_CAMPAIGNS) ||
       !isempty(o["campaigns_r2"]) ||
       isfile(r2list)
        data["round2"] = collect_round2(r2list, base, root, dest, files)
        complete = complete && data["round2"]["complete"]
    end
    # manifest
    mf = Dict{String,Any}(
        "schema_version" => 1,
        "status" => complete ? "complete" : "incomplete",
        "scope" => "Compact tables of the numerics campaigns; raw outputs under runs/numerics/",
    )
    mf["files"] = [
        Dict{String,Any}(
            "path" => basename(f.path),
            "bytes" => filesize(f.path),
            "rows" => f.rows,
            "columns" => f.columns,
            "sha256" => bytes2hex(open(sha256, f.path)),
        ) for f in files
    ]
    # Refresh the metadata of tables written or extended by other scripts.
    old = joinpath(dest, "manifest.toml")
    ours = Set(basename(f.path) for f in files)
    if isfile(old)
        for e in get(TOML.parsefile(old), "files", [])
            p = joinpath(dest, e["path"])
            (e["path"] in ours || !isfile(p)) && continue
            e["bytes"] = filesize(p)
            e["sha256"] = bytes2hex(open(sha256, p))
            if endswith(p, ".tsv")
                e["rows"] = countlines(p) - 1
                e["columns"] = split(readline(p), '\t')
            end
            push!(mf["files"], e)
        end
    end
    open(joinpath(dest, "manifest.toml"), "w") do io
        TOML.print(io, mf)
    end
    res = Dict{String,Any}(
        "complete" => complete,
        "campaigns" => complete_names,
        "pulls" => (
            rms_min = isempty(pull_rms) ? NaN : minimum(pull_rms),
            rms_max = isempty(pull_rms) ? NaN : maximum(pull_rms),
            max_minus_z = isempty(pull_maxz) ? NaN : maximum(pull_maxz),
        ),
        "pulls_canary" => (
            rms_max = isempty(canary_rms) ? NaN : maximum(canary_rms),
            max_minus_z = isempty(canary_maxz) ? NaN : maximum(canary_maxz),
        ),
    )
    merge!(res, data)
    mkpath(dirname(abspath(o["out"])))
    open(o["out"], "w") do io
        println(io, S.to_json(res))
    end
    println("wrote $(length(files)) tables to $dest and $(o["out"])")
    return res
end

abspath(PROGRAM_FILE) == abspath(@__FILE__) && main()
