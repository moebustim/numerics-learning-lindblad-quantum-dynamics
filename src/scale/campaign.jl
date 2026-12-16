# Streaming runs with nested checkpoints, and campaigns of resumable units
# (campaign, n, replicate) driven by TOML configurations.

# ------------------------------------------------------------------ one learning run

"""
    LearnerSpec

Everything a run needs: the model (ground truth, used only by the sampler and
the metrics), the time design (`nodes`, shot `fractions`, `degree`), the
checkpoints (total shots, nested prefixes: checkpoint `N` uses the first
`round(N * fraction_k)` shots of node `k`), the random-stream keys and the
decision-rule constants `delta` and `b`.
"""
Base.@kwdef struct LearnerSpec
    model::KickLindbladian
    nodes::Vector{Float64}
    fractions::Vector{Float64}
    degree::Int = 2
    checkpoints::Vector{Int}
    seed::Int
    replicate::Int = 0
    delta::Float64 = 0.05
    b::Float64 = 0.0
    chunk_size::Int = 4096
    batch_chunks::Int = 16
    sv_threshold::Int = 4
    methods::Vector{Symbol} = [:thresholded, :naive, :uniform, :support]
end

checkpoint_shots(spec::LearnerSpec, N::Integer) = [round(Int, N * f) for f in spec.fractions]

"""
    sample_fold!(st, k, sampler, tables, lo, hi; seed, replicate, chunk_size, batch_chunks, wss, Zbuf)

Draw shots `lo:hi` of node `k` (shot `s` is row `(s-1) % chunk_size + 1` of
chunk `cld(s, chunk_size)`, always drawn as a full chunk from
`chunk_rng(seed, replicate, k, chunk)`) and fold them into `st`. Returns
`(sample_seconds, fold_seconds)`.
"""
function sample_fold!(
    st::SuffStats,
    k::Integer,
    s::KickSampler,
    nt::NodeTables,
    lo::Integer,
    hi::Integer;
    seed::Integer,
    replicate::Integer,
    chunk_size::Integer,
    batch_chunks::Integer,
    wss::Vector{SamplerWorkspace},
    Zbuf::Matrix{UInt8},
    progress = nothing,
)
    hi < lo && return (0.0, 0.0)
    cs = chunk_size
    size(Zbuf, 1) >= cs * batch_chunks || throw(DimensionMismatch("buffer too small"))
    tsamp = 0.0
    tfold = 0.0
    c = cld(lo, cs)
    clast = cld(hi, cs)
    while c <= clast
        cb = min(clast, c + batch_chunks - 1)
        nb = cb - c + 1
        t0 = time()
        next = Threads.Atomic{Int}(1)
        ntask = min(length(wss), nb)
        @sync for task = 1:ntask
            Threads.@spawn begin
                ws = wss[task]
                while true
                    q = Threads.atomic_add!(next, 1)
                    q > nb && break
                    Zv = view(Zbuf, ((q-1)*cs+1):(q*cs), :)
                    sample_chunk!(Zv, s, nt, chunk_rng(seed, replicate, k, c + q - 1), ws)
                end
            end
        end
        t1 = time()
        base = (c - 1) * cs
        r0 = max(lo, base + 1) - base
        r1 = min(hi, base + nb * cs) - base
        fold!(st, k, Zbuf, r0, r1)
        t2 = time()
        tsamp += t1 - t0
        tfold += t2 - t1
        progress === nothing || progress(k, base + r1)
        c = cb + 1
    end
    return (tsamp, tfold)
end

"""
    run_learner(spec; on_checkpoint=nothing, progress_io=stdout, label="", progress_seconds=60)

Stream shots node by node up to each checkpoint, estimate, recover with every
method and compute the metrics. Returns a vector of metric rows (one per
checkpoint) and, for the last checkpoint, a `NamedTuple` of details.
`on_checkpoint(row, ctx)` is called after each checkpoint with `ctx` holding
`est`, `recs` and `truth` (valid only during the call).
"""
function run_learner(
    spec::LearnerSpec;
    on_checkpoint = nothing,
    progress_io = stdout,
    label::AbstractString = "",
    progress_seconds::Real = 60,
    details::Bool = true,
)
    m = spec.model
    n = m.n
    K = length(spec.nodes)
    length(spec.fractions) == K || throw(ArgumentError("one shot fraction per node"))
    issorted(spec.checkpoints) || throw(ArgumentError("checkpoints must be increasing"))
    s = KickSampler(m; sv_threshold = spec.sv_threshold)
    nts = [node_tables(s, t) for t in spec.nodes]
    # 64-bit pair counters only when the heaviest node can exceed the UInt32 range (round two)
    wide = maximum(spec.checkpoints) * maximum(spec.fractions) > 0.95 * typemax(UInt32)
    st = SuffStats(n, K; counter = wide ? UInt64 : UInt32)
    est = Estimate(n)
    tables = EstimatorTables()
    truth = true_chi(m)
    tprof = TailProfile(truth)
    M = ncandidates(n)
    z = zvalue(M, spec.delta)
    nthr = Threads.nthreads()
    wss = [SamplerWorkspace(s) for _ = 1:nthr]
    Zbuf = Matrix{UInt8}(undef, spec.chunk_size * spec.batch_chunks, n)
    rows = NamedTuple[]
    last_print = Ref(time())
    tstart = time()
    tsample = 0.0
    tfold = 0.0
    final = nothing
    for (ci, N) in enumerate(spec.checkpoints)
        targets = checkpoint_shots(spec, N)
        for k = 1:K
            prog =
                (kk, done) -> begin
                    if time() - last_print[] >= progress_seconds
                        @printf(
                            progress_io,
                            "[%s] %s node %d: %d / %d shots (checkpoint %.3g), %.0f s elapsed\n",
                            _stamp(),
                            label,
                            kk,
                            done,
                            targets[kk],
                            N,
                            time() - tstart
                        )
                        flush(progress_io)
                        last_print[] = time()
                    end
                end
            ts, tf = sample_fold!(
                st,
                k,
                s,
                nts[k],
                st.shots[k] + 1,
                targets[k];
                seed = spec.seed,
                replicate = spec.replicate,
                chunk_size = spec.chunk_size,
                batch_chunks = spec.batch_chunks,
                wss = wss,
                Zbuf = Zbuf,
                progress = prog,
            )
            tsample += ts
            tfold += tf
        end
        t0 = time()
        w = slope_weights(spec.nodes, st.shots, spec.degree)
        estimate!(est, st, w; tables)
        t1 = time()
        recs = Dict{Symbol,Recovery}()
        mets = Dict{Symbol,Any}()
        sups = Dict{Symbol,Any}()
        for meth in spec.methods
            recs[meth] = recover(est, meth; z, b = spec.b, truth)
            mets[meth] = error_metrics(est, recs[meth], truth)
            if meth in (:thresholded, :uniform)
                sups[meth] = support_metrics(est, recs[meth], truth)
            end
        end
        t2 = time()
        pm = pull_metrics(est, truth)
        ses = se_summary(est)
        stats = SamplerStats()
        foreach(ws -> merge_stats!(stats, ws.stats), wss)
        row = Dict{String,Any}()
        row["N"] = N
        for k = 1:K
            row["shots_node$k"] = st.shots[k]
        end
        row["M"] = M
        row["z"] = z
        row["b"] = spec.b
        for (key, v) in pairs(ses)
            row[string(key)] = v
        end
        for key in (
            :pull_rms_pair,
            :pull_max_pair,
            :pull_rms,
            :pull_max,
            :pull_count,
            :zero_se,
            :support_max_abs_error,
            :support_se_max,
            :support_pull_rms,
            :support_count,
        )
            row[string(key)] = getfield(pm, key)
        end
        abbrev =
            Dict(:thresholded => "thr", :naive => "naive", :uniform => "unif", :support => "supp")
        for meth in spec.methods
            a = abbrev[meth]
            for (key, v) in pairs(mets[meth])
                row["$(key)_$(a)"] = v
            end
            if haskey(sups, meth)
                for (key, v) in pairs(sups[meth])
                    row["$(key)_$(a)"] = v isa Bool ? Int(v) : v
                end
            end
        end
        haskey(recs, :uniform) && (row["nu_uniform"] = recs[:uniform].numax)
        # round-two columns (appended after the round-one columns by _order_row)
        tc = tail_curves(tprof, _numax(est, z, spec.b))
        row["tail_bound"] = tc.bound
        row["tail_oracle"] = tc.oracle
        row["kept_per_site_max"] =
            haskey(recs, :thresholded) ? kept_per_site_max(est, recs[:thresholded]) : -1
        row["excess_max"] = excess_max(est, truth, spec.b)
        row["max_cluster"] = stats.maxcluster
        row["seconds_sample"] = tsample
        row["seconds_fold"] = tfold
        row["seconds_estimate"] = t1 - t0
        row["seconds_recover"] = t2 - t1
        row["threads"] = nthr
        ordered = _order_row(row, spec.methods, K)
        push!(rows, ordered)
        if on_checkpoint !== nothing
            on_checkpoint(ordered, (; est, recs, truth, pulls = pm, spec, stats))
        end
        @printf(
            progress_io,
            "[%s] %s checkpoint N=%.3g: loc1 thr %.4g naive %.4g | se_pair_max %.4g | pull rms %.3f max %.2f (z %.2f) | %.0f s\n",
            _stamp(),
            label,
            N,
            get(row, "loc1_chi_thr", NaN),
            get(row, "loc1_chi_naive", NaN),
            ses.se_pair_max,
            pm.pull_rms_pair,
            pm.pull_max_pair,
            z,
            time() - tstart
        )
        flush(progress_io)
        last_print[] = time()
        if details && ci == length(spec.checkpoints)
            final = _final_details(spec, est, recs, truth, pm, stats)
        end
    end
    return rows, final
end

_stamp() = Dates.format(Dates.now(), "yyyy-mm-dd HH:MM:SS")

"Columns added in round two; they follow the (sorted) round-one columns in this order."
const ROUND2_COLUMNS = ["tail_bound", "tail_oracle", "kept_per_site_max", "excess_max"]

function _order_row(row::Dict{String,Any}, methods, K)
    first = ["N"; ["shots_node$k" for k = 1:K]; "M"; "z"; "b"]
    rest = sort!(setdiff(collect(keys(row)), first, ROUND2_COLUMNS))
    ks = vcat(first, rest, [c for c in ROUND2_COLUMNS if haskey(row, c)])
    return NamedTuple{Tuple(Symbol.(ks))}(Tuple(row[k] for k in ks))
end

function _final_details(spec, est, recs, truth, pm, stats)
    rec = recs[:thresholded]
    n = est.n
    kept = NamedTuple[]
    for p = 1:npairs(est)
        any(view(rec.keep2, :, :, p)) || continue
        i = Int(est.pi[p])
        j = Int(est.pj[p])
        T = _truth_block(truth, i, j)
        for c = 2:16, r = 2:16
            rec.keep2[r, c, p] || continue
            y = est.y2[r, c, p]
            push!(
                kept,
                (
                    kind = "pair",
                    i = i,
                    j = j,
                    index_i = r - 1,
                    index_j = c - 1,
                    re = real(y),
                    im = imag(y),
                    se = sqrt(max(est.v2[r, c, p], 0.0)),
                    true_re = real(T[r, c]),
                    true_im = imag(T[r, c]),
                ),
            )
        end
    end
    ytrue1 = true_local_sums(truth)
    for i = 1:n, r = 2:16
        if rec.keep1[r, i]
            y = est.y1[r, i]
            push!(
                kept,
                (
                    kind = "site_local_sum",
                    i = i,
                    j = 0,
                    index_i = r - 1,
                    index_j = 0,
                    re = real(y),
                    im = imag(y),
                    se = sqrt(max(est.v1[r, i], 0.0)),
                    true_re = real(ytrue1[r, i]),
                    true_im = imag(ytrue1[r, i]),
                ),
            )
        end
        if rec.support1[r, i]
            y = rec.chi1[r, i]
            push!(
                kept,
                (
                    kind = "site_chi",
                    i = i,
                    j = 0,
                    index_i = r - 1,
                    index_j = 0,
                    re = real(y),
                    im = imag(y),
                    se = rec.bound1[r, i],
                    true_re = real(truth.site[r, i]),
                    true_im = imag(truth.site[r, i]),
                ),
            )
        end
    end
    edgeset = [(Int(a), Int(b)) for (a, b) in spec.model.edges]
    tables = [
        meth => recovered_chi(est, recs[meth]; only = edgeset) for
        meth in (:thresholded, :naive, :support) if haskey(recs, meth)
    ]
    phys = physical_parameters(spec.model, tables)
    return (;
        kept,
        physical = phys,
        methods = [first(t) for t in tables],
        pull_hist = pm.hist,
        pull_hist_width = pm.hist_width,
        pull_max = pm.pull_max,
        cluster_hist = copy(stats.hist),
        max_cluster = stats.maxcluster,
    )
end

"Edges with at least one kept pair coordinate, and their status against the truth."
function edge_status(est::Estimate, rec::Recovery, truth::ChiTable)
    rows = Tuple{Int,Int,String}[]
    found = Set{Tuple{Int,Int}}()
    for p = 1:npairs(est)
        any(view(rec.keep2, :, :, p)) || continue
        key = (Int(est.pi[p]), Int(est.pj[p]))
        push!(found, key)
        push!(rows, (key..., haskey(truth.pair, key) ? "found" : "spurious"))
    end
    for key in sort!(collect(keys(truth.pair)))
        key in found || push!(rows, (key..., "missed"))
    end
    return rows
end

# ------------------------------------------------------------------ TSV helpers

_cell(x::AbstractFloat) = isfinite(x) ? repr(Float64(x)) : "NaN"
_cell(x::Bool) = x ? "1" : "0"
_cell(x) = string(x)

function write_tsv(
    path::AbstractString,
    rows::AbstractVector;
    append::Bool = false,
    columns = nothing,
)
    if isempty(rows)
        if columns !== nothing && !(append && isfile(path))
            open(io -> println(io, join(string.(columns), '\t')), path, "w")
        end
        return path
    end
    ks = collect(keys(first(rows)))
    exists = append && isfile(path) && filesize(path) > 0
    open(path, append ? "a" : "w") do io
        exists || println(io, join(string.(ks), '\t'))
        for r in rows
            println(io, join((_cell(getfield(r, k)) for k in ks), '\t'))
        end
    end
    return path
end

"Read a TSV written by `write_tsv` into (header, rows of strings)."
function read_tsv(path::AbstractString)
    lines = readlines(path)
    header = split(lines[1], '\t')
    return String.(header), [String.(split(l, '\t')) for l in lines[2:end] if !isempty(l)]
end

# ------------------------------------------------------------------ campaigns

"""
    CampaignConfig

Parsed campaign TOML. Keys:

    name = "coef_grid"            # campaign name, also the directory under the run root
    model = "coef_grid"           # "coef_grid" (open L x L grid, n = L^2), "struct_rr3" or "tail_chain"
    tail_power = 1.5              # tail_chain only (required there): couplings scale as r^-tail_power
    tail_range = 12               # tail_chain only (required there): couplings up to distance tail_range
    model_seed = 7                # instance seed
    instance = "fixed"            # "fixed": one instance per n; "per_replicate": model_seed + replicate
    sizes = [16, 64, 256]
    replicates = [8, 8, 6]        # one entry per size
    seed = 1000                   # root sampling seed; unit stream seed = seed + 7919 n
    T = 0.15                      # window; nodes = T .* node_fractions (or give `nodes` directly)
    node_fractions = [0.4, 1.0]
    shot_fractions = [0.8, 0.2]
    degree = 2
    checkpoints = [1e5, 3e5, 1e6, 3e6, 1e7, 3e7, 1e8]
    delta = 0.05
    bias_allowance = 0.0          # b in nu = z se + b
    chunk_size = 4096             # optional
    batch_chunks = 16             # optional
    [max_shots]                   # optional per-size cap on the checkpoints, keys are sizes
    "1024" = 3e7
"""
struct CampaignConfig
    path::String
    raw::Dict{String,Any}
    name::String
    model::String
    model_seed::Int
    instance::String
    sizes::Vector{Int}
    replicates::Vector{Int}
    seed::Int
    nodes::Vector{Float64}
    T::Float64
    fractions::Vector{Float64}
    degree::Int
    checkpoints::Vector{Int}
    delta::Float64
    b::Float64
    chunk_size::Int
    batch_chunks::Int
    max_shots::Dict{Int,Int}
end

_toint(x) =
    x isa Integer ? Int(x) : (isinteger(x) ? Int(x) : throw(ArgumentError("not an integer: $x")))

function load_campaign(path::AbstractString)
    d = TOML.parsefile(path)
    get_(k) = haskey(d, k) ? d[k] : throw(ArgumentError("$path: missing key `$k`"))
    T = Float64(get(d, "T", NaN))
    nodes = haskey(d, "nodes") ? Float64.(d["nodes"]) : T .* Float64.(get_("node_fractions"))
    isnan(T) && (T = maximum(nodes))
    sizes = _toint.(get_("sizes"))
    reps = _toint.(get_("replicates"))
    length(reps) == length(sizes) || throw(ArgumentError("$path: one replicate count per size"))
    ms = Dict{Int,Int}()
    for (k, v) in get(d, "max_shots", Dict())
        ms[parse(Int, k)] = _toint(v)
    end
    model = String(get_("model"))
    model in ("coef_grid", "struct_rr3", "tail_chain") ||
        throw(ArgumentError("$path: unknown model $model"))
    if model == "tail_chain"
        (haskey(d, "tail_power") && haskey(d, "tail_range")) ||
            throw(ArgumentError("$path: model tail_chain needs `tail_power` and `tail_range`"))
        Float64(d["tail_power"]) >= 0 ||
            throw(ArgumentError("$path: tail_power must be nonnegative"))
        _toint(d["tail_range"]) >= 1 || throw(ArgumentError("$path: tail_range must be at least 1"))
    end
    return CampaignConfig(
        abspath(path),
        d,
        String(get_("name")),
        model,
        _toint(get_("model_seed")),
        String(get(d, "instance", "fixed")),
        sizes,
        reps,
        _toint(get_("seed")),
        nodes,
        T,
        Float64.(get_("shot_fractions")),
        _toint(get(d, "degree", 2)),
        _toint.(get_("checkpoints")),
        Float64(get(d, "delta", 0.05)),
        Float64(get(d, "bias_allowance", 0.0)),
        _toint(get(d, "chunk_size", 4096)),
        _toint(get(d, "batch_chunks", 16)),
        ms,
    )
end

function campaign_model(cfg::CampaignConfig, n::Integer, replicate::Integer)
    seed = cfg.instance == "per_replicate" ? cfg.model_seed + replicate : cfg.model_seed
    if cfg.model == "coef_grid"
        L = isqrt(n)
        L * L == n || throw(ArgumentError("coef_grid needs a square n, got $n"))
        return coef_grid_model(L; seed)
    elseif cfg.model == "tail_chain"
        return tail_chain_model(
            n;
            power = Float64(cfg.raw["tail_power"]),
            range = _toint(cfg.raw["tail_range"]),
            seed,
        )
    else
        return struct_rr3_model(n; seed)
    end
end

"Units `(n, replicate)` of a campaign in run order."
campaign_units(cfg::CampaignConfig) =
    [(n, r) for (n, R) in zip(cfg.sizes, cfg.replicates) for r = 1:R]

unit_checkpoints(cfg::CampaignConfig, n::Integer) =
    [N for N in cfg.checkpoints if N <= get(cfg.max_shots, n, typemax(Int))]

unit_dir(root::AbstractString, cfg::CampaignConfig, n::Integer, r::Integer) =
    joinpath(root, cfg.name, @sprintf("n%04d_r%02d", n, r))

function unit_spec(cfg::CampaignConfig, n::Integer, r::Integer)
    return LearnerSpec(;
        model = campaign_model(cfg, n, r),
        nodes = cfg.nodes,
        fractions = cfg.fractions,
        degree = cfg.degree,
        checkpoints = unit_checkpoints(cfg, n),
        seed = cfg.seed + 7919 * n,
        replicate = r,
        delta = cfg.delta,
        b = cfg.b,
        chunk_size = cfg.chunk_size,
        batch_chunks = cfg.batch_chunks,
    )
end

# Check the saved settings before skipping or replacing any unit, including direct run_unit calls.
function _campaign_directory(root, cfg)
    cdir = joinpath(root, cfg.name)
    snapshot = joinpath(cdir, "config.toml")
    if !isfile(snapshot)
        isdir(cdir) &&
            !isempty(readdir(cdir)) &&
            error("Missing $snapshot in a nonempty campaign directory. Use a separate --root.")
        mkpath(cdir)
        cp(cfg.path, snapshot)
    end
    isequal(TOML.tryparsefile(snapshot), cfg.raw) || error(
        "Campaign settings differ from $snapshot. Use a separate --root for changed settings.",
    )
    return cdir
end

"""
    run_unit(cfg, n, r; root, io)

Run one unit and write into its directory: `metrics.tsv` (one row per
checkpoint), `edges.tsv` (edge status of the thresholded estimator at every
checkpoint), for `tail_chain` units `by_distance.tsv` (see `by_distance_rows`,
every checkpoint), and for the last checkpoint `kept.tsv`, `physical.tsv`,
`pulls.tsv`, `clusters.tsv`, then `unit.toml` and the `DONE` marker.
"""
function run_unit(cfg::CampaignConfig, n::Integer, r::Integer; root::AbstractString, io = stdout)
    _campaign_directory(root, cfg)
    dir = unit_dir(root, cfg, n, r)
    isdir(dir) && rm(dir; recursive = true)
    mkpath(dir)
    spec = unit_spec(cfg, n, r)
    label = @sprintf("%s n=%d r=%d", cfg.name, n, r)
    t0 = time()
    mpath = joinpath(dir, "metrics.tsv")
    epath = joinpath(dir, "edges.tsv")
    dpath = joinpath(dir, "by_distance.tsv")
    cb =
        (row, ctx) -> begin
            write_tsv(mpath, [row]; append = true)
            es = edge_status(ctx.est, ctx.recs[:thresholded], ctx.truth)
            write_tsv(
                epath,
                [(N = row.N, i = a, j = b, status = s) for (a, b, s) in es];
                append = true,
                columns = ("N", "i", "j", "status"),
            )
            if cfg.model == "tail_chain"
                write_tsv(
                    dpath,
                    by_distance_rows(ctx.est, ctx.recs[:thresholded], ctx.truth, row.N);
                    append = true,
                )
            end
        end
    rows, fin = run_learner(spec; on_checkpoint = cb, progress_io = io, label)
    write_tsv(
        joinpath(dir, "kept.tsv"),
        fin.kept;
        columns = ("kind", "i", "j", "index_i", "index_j", "re", "im", "se", "true_re", "true_im"),
    )
    prow = [
        (
            class = x.class,
            i = x.i,
            j = x.j,
            label = x.label,
            truth = x.truth,
            (Symbol("est_" * string(meth)) => x.est[k] for (k, meth) in enumerate(fin.methods))...,
        ) for x in fin.physical
    ]
    write_tsv(joinpath(dir, "physical.tsv"), prow)
    write_tsv(
        joinpath(dir, "pulls.tsv"),
        [
            (
                lo = (k - 1) * fin.pull_hist_width,
                hi = k == length(fin.pull_hist) ? Inf : k * fin.pull_hist_width,
                count = c,
            ) for (k, c) in enumerate(fin.pull_hist)
        ],
    )
    write_tsv(
        joinpath(dir, "clusters.tsv"),
        [(size = k, count = c) for (k, c) in enumerate(fin.cluster_hist)],
    )
    m = spec.model
    info = Dict{String,Any}(
        "campaign" => cfg.name,
        "n" => n,
        "replicate" => r,
        "seed" => spec.seed,
        "model" => cfg.model,
        "model_seed" => (cfg.instance == "per_replicate" ? cfg.model_seed + r : cfg.model_seed),
        "nodes" => spec.nodes,
        "fractions" => spec.fractions,
        "degree" => spec.degree,
        "checkpoints" => spec.checkpoints,
        "delta" => spec.delta,
        "bias_allowance" => spec.b,
        "alpha_bound" => alpha_bound(m),
        "edges" => length(m.edges),
        "threads" => Threads.nthreads(),
        "seconds_total" => time() - t0,
        "max_cluster" => fin.max_cluster,
        "seconds_sample" => last(rows).seconds_sample,
        "seconds_fold" => last(rows).seconds_fold,
    )
    if cfg.model == "tail_chain"
        info["tail_power"] = Float64(cfg.raw["tail_power"])
        info["tail_range"] = _toint(cfg.raw["tail_range"])
    end
    open(joinpath(dir, "unit.toml"), "w") do f
        TOML.print(f, info)
    end
    touch(joinpath(dir, "DONE"))
    return rows
end

unit_done(root, cfg, n, r) = isfile(joinpath(unit_dir(root, cfg, n, r), "DONE"))

"""
    run_campaign(cfg; root="runs/numerics", resume=false, io=stdout)

Run every unit; with `resume`, units with a `DONE` marker are skipped. Without
`resume`, an existing campaign directory with finished units is an error.
Changed settings require a separate root. Writes `COMPLETE` when all units are done.
"""
function run_campaign(
    cfg::CampaignConfig;
    root::AbstractString = "runs/numerics",
    resume::Bool = false,
    io = stdout,
)
    cdir = _campaign_directory(root, cfg)
    units = campaign_units(cfg)
    if !resume && any(u -> unit_done(root, cfg, u...), units)
        error("campaign directory $cdir already holds finished units; use --resume")
    end
    BLAS.set_num_threads(1)
    for (k, (n, r)) in enumerate(units)
        if unit_done(root, cfg, n, r)
            @printf(
                io,
                "[%s] %s: unit n=%d r=%d already done, skipped (%d/%d)\n",
                _stamp(),
                cfg.name,
                n,
                r,
                k,
                length(units)
            )
            continue
        end
        @printf(
            io,
            "[%s] %s: unit n=%d r=%d starting (%d/%d)\n",
            _stamp(),
            cfg.name,
            n,
            r,
            k,
            length(units)
        )
        flush(io)
        run_unit(cfg, n, r; root, io)
    end
    touch(joinpath(cdir, "COMPLETE"))
    @printf(io, "[%s] %s: COMPLETE\n", _stamp(), cfg.name)
    return cdir
end

"""
    plan_hours(cfg, thr) -> (units, hours)

Compute estimate from throughput constants `thr` (Dict with
`sample_ns_per_qubit_shot_thread`, `pair_ns_per_shot_pair_thread`,
`estimate_us_per_pair_checkpoint_thread`, `threads`).
"""
function plan_hours(cfg::CampaignConfig, thr::AbstractDict)
    ts = Float64(get(thr, "sample_ns_per_qubit_shot_thread", 300.0))
    tp = Float64(get(thr, "pair_ns_per_shot_pair_thread", 2.0))
    te = Float64(get(thr, "estimate_us_per_pair_checkpoint_thread", 20.0))
    threads = Float64(get(thr, "threads", Threads.nthreads()))
    total = 0.0
    units = 0
    for (n, r) in campaign_units(cfg)
        cps = unit_checkpoints(cfg, n)
        isempty(cps) && continue
        Nmax = maximum(cps)
        np = n * (n - 1) / 2
        sec = Nmax * (n * ts + np * tp) * 1e-9 + length(cps) * np * te * 1e-6 * 1.5
        total += sec / threads
        units += 1
    end
    return units, total / 3600
end
