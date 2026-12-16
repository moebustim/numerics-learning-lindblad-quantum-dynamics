# Illustrate full coefficient and support recovery for a five-qubit TFIM ring.
# Run from the repository root:
#   julia --project=. scripts/examples/learn_ring_tfim_dephasing.jl 50000
# Arguments: maximum shots per positive time, then an optional output prefix.
# Edit the model, estimator, and seed constants below for a new demonstration.
# Default outputs are TSV/SVG/TOML files under runs/examples/.
# This one-seed experiment uses empirical regression and uncertified support recovery.

using LearningLindbladian

# ---------------------------------------------------------------------------
# Editable model and learning defaults
# ---------------------------------------------------------------------------
const NQUBITS = 5
const LOCALITY = 2
const FIELD = 0.30
const COUPLING = 0.30
const DEPHASING = 0.30
const ALPHA_BAR = 3.0
const DEGREE = 1
const GROUPS = 1
const STRUCTURE_THRESHOLD = 0.15
const ROOT_SEED = 0x5eed2026
const BACKEND_RELTOL = 2e-8
const BACKEND_ABSTOL = 2e-10
const NUMBER_OF_TIMES = 8

const RING_EDGES = [(1, 2), (2, 3), (3, 4), (4, 5), (1, 5)]

# ---------------------------------------------------------------------------
# Model construction and nested dataset prefixes
# ---------------------------------------------------------------------------
function ring_model()
    hamiltonian = AbstractLocalOperator[]
    x_words = PauliWord[]
    zz_words = PauliWord[]
    for site = 1:NQUBITS
        word = PauliWord([site], "X")
        push!(x_words, word)
        push!(hamiltonian, PauliLocalOperator([site], [PauliTerm(FIELD, word)]))
    end
    jumps = LocalJump[]
    for (left, right) in RING_EDGES
        word = PauliWord([left, right], "ZZ")
        push!(zz_words, word)
        push!(hamiltonian, PauliLocalOperator([left, right], [PauliTerm(COUPLING, word)]))
        push!(
            jumps,
            LocalJump(PauliLocalOperator([left, right], [PauliTerm(1.0, word)]); rate = DEPHASING),
        )
    end
    return LocalLindbladian(NQUBITS; hamiltonian = hamiltonian, jumps = jumps), x_words, zz_words
end

function prefix_dataset(dataset::ProcessShadowDataset, shots::Int)
    records = ProcessShadowRecord[]
    counts = Int[]
    for time_id in eachindex(dataset.design.times)
        available = records_at_time(dataset, time_id)
        count =
            iszero(dataset.design.times[time_id]) ? min(5, length(available)) :
            min(shots, length(available))
        append!(records, view(available, 1:count))
        push!(counts, count)
    end
    design = ProcessShadowDesign(dataset.design.times, counts)
    return ProcessShadowDataset(
        dataset.schema_version,
        dataset.rng_version,
        dataset.nqubits,
        dataset.root_seed,
        dataset.replicate,
        dataset.model,
        dataset.backend,
        dataset.protocol,
        design,
        records,
        dataset.julia_version,
        dataset.backend_package_versions,
    )
end

mean_value(values) = sum(values) / length(values)

# ---------------------------------------------------------------------------
# Coefficient and support diagnostics
# ---------------------------------------------------------------------------
function truth_support(x_words, zz_words)
    identity_word = PauliWord()
    result = Set{PauliPair}()
    for word in vcat(x_words, zz_words)
        push!(result, (word, identity_word))
        push!(result, (identity_word, word))
    end
    for word in zz_words
        push!(result, (word, word))
    end
    return result
end

ptm_value(ptm, output_word, input_word) = ptm.values[(output_word, input_word)]

function edge_estimates(ptm)
    estimates = Dict{Tuple{Int,Int},Tuple{Float64,Float64}}()
    for left = 1:(NQUBITS-1), right = (left+1):NQUBITS
        x_left = PauliWord([left], "X")
        x_right = PauliWord([right], "X")
        y_left_z_right = PauliWord([left, right], "YZ")
        z_left_y_right = PauliWord([left, right], "ZY")
        xx = PauliWord([left, right], "XX")
        coupling =
            (ptm_value(ptm, y_left_z_right, x_left) + ptm_value(ptm, z_left_y_right, x_right)) / 4
        dephasing =
            (
                -ptm_value(ptm, x_left, x_left) - ptm_value(ptm, x_right, x_right) +
                ptm_value(ptm, xx, xx)
            ) / 4
        estimates[(left, right)] = (coupling, dephasing)
    end
    return estimates
end

function support_metrics(estimated, truth)
    true_positives = length(intersect(Set(estimated), truth))
    precision = isempty(estimated) ? 1.0 : true_positives / length(estimated)
    recall = true_positives / length(truth)
    return (; precision, recall, selected = length(estimated))
end

function coefficient_metrics(ptm, result, structure, x_words, zz_words, true_support)
    field_estimates =
        [-ptm_value(ptm, PauliWord([site], "Y"), PauliWord([site], "Z")) / 2 for site = 1:NQUBITS]
    edge_values = edge_estimates(ptm)
    ring_set = Set(RING_EDGES)
    coupling_estimates = [edge_values[edge][1] for edge in RING_EDGES]
    dephasing_estimates = [edge_values[edge][2] for edge in RING_EDGES]
    chord_scores = [
        max(abs(values[1]), abs(values[2])) for (edge, values) in edge_values if !(edge in ring_set)
    ]
    h_field = mean_value(field_estimates)
    h_coupling = mean_value(coupling_estimates)
    g_dephasing = mean_value(dephasing_estimates)
    mean_chord_score = mean_value(chord_scores)
    max_chord_score = maximum(chord_scores)
    errors = vcat(
        field_estimates .- FIELD,
        coupling_estimates .- COUPLING,
        dephasing_estimates .- DEPHASING,
    )
    rmse = sqrt(sum(abs2, errors) / length(errors))
    predicted_edges = Set(
        edge for (edge, values) in edge_values if
        max(abs(values[1]), abs(values[2])) > STRUCTURE_THRESHOLD
    )
    edge_true_positives = length(intersect(predicted_edges, ring_set))
    precision = isempty(predicted_edges) ? 1.0 : edge_true_positives / length(predicted_edges)
    recall = edge_true_positives / length(ring_set)
    generic = support_metrics(keys(threshold_structure(result, STRUCTURE_THRESHOLD)), true_support)
    guarded = support_metrics(keys(structure.accepted), true_support)
    generic_h_field = mean_value(result.hamiltonian[word] for word in x_words)
    generic_h_coupling = mean_value(result.hamiltonian[word] for word in zz_words)
    generic_g_dephasing = mean_value(real(result.dissipative[(word, word)]) for word in zz_words)
    generic_errors = vcat(
        [result.hamiltonian[word] - FIELD for word in x_words],
        [result.hamiltonian[word] - COUPLING for word in zz_words],
        [real(result.dissipative[(word, word)]) - DEPHASING for word in zz_words],
    )
    generic_rmse = sqrt(sum(abs2, generic_errors) / length(generic_errors))
    return (;
        h_field,
        h_coupling,
        g_dephasing,
        mean_chord_score,
        max_chord_score,
        rmse,
        precision,
        recall,
        selected = length(predicted_edges),
        generic_h_field,
        generic_h_coupling,
        generic_g_dephasing,
        generic_rmse,
        generic_precision = generic.precision,
        generic_recall = generic.recall,
        generic_selected = generic.selected,
        guarded_precision = guarded.precision,
        guarded_recall = guarded.recall,
        guarded_selected = guarded.selected,
    )
end

function edge_rows(ptm)
    ring_set = Set(RING_EDGES)
    estimates = edge_estimates(ptm)
    rows = NamedTuple[]
    for left = 1:(NQUBITS-1), right = (left+1):NQUBITS
        h_value, g_value = estimates[(left, right)]
        push!(
            rows,
            (edge = "$(left)$(right)", ring = (left, right) in ring_set, h = h_value, g = g_value),
        )
    end
    sort!(rows; by = row -> (!row.ring, row.edge))
    return rows
end

# ---------------------------------------------------------------------------
# Tables, provenance, and illustrative figure
# ---------------------------------------------------------------------------
function save_results(path, metrics, edges)
    mkpath(dirname(path))
    open(path, "w") do io
        println(
            io,
            "kind\tmethod\tshots_per_positive_time\titem\ttruth\testimate\trmse\tprecision\trecall\tselected\tring\troot_seed\tdegree\talpha_bar\thorizon\tthreshold",
        )
        for (shots, row) in metrics
            for (label, estimate, truth) in (
                ("field_h", row.h_field, FIELD),
                ("coupling_J", row.h_coupling, COUPLING),
                ("dephasing_gamma", row.g_dephasing, DEPHASING),
                ("mean_chord_score", row.mean_chord_score, 0.0),
                ("max_chord_score", row.max_chord_score, 0.0),
            )
                println(
                    io,
                    "coefficient\ttfim_identity\t$shots\t$label\t$truth\t$estimate\t$(row.rmse)\t$(row.precision)\t$(row.recall)\t$(row.selected)\t\t$(ROOT_SEED)\t$(DEGREE)\t$(ALPHA_BAR)\t$(paper_time_horizon(ALPHA_BAR, LOCALITY))\t$(STRUCTURE_THRESHOLD)",
                )
            end
            for (label, estimate, truth) in (
                ("field_h", row.generic_h_field, FIELD),
                ("coupling_J", row.generic_h_coupling, COUPLING),
                ("dephasing_gamma", row.generic_g_dephasing, DEPHASING),
            )
                println(
                    io,
                    "coefficient\talgorithm1\t$shots\t$label\t$truth\t$estimate\t$(row.generic_rmse)\t$(row.generic_precision)\t$(row.generic_recall)\t$(row.generic_selected)\t\t$(ROOT_SEED)\t$(DEGREE)\t$(ALPHA_BAR)\t$(paper_time_horizon(ALPHA_BAR, LOCALITY))\t$(STRUCTURE_THRESHOLD)",
                )
            end
            println(
                io,
                "support\ttfim_pair_score\t$shots\tedges\t1.0\t1.0\t\t$(row.precision)\t$(row.recall)\t$(row.selected)\t\t$(ROOT_SEED)\t$(DEGREE)\t$(ALPHA_BAR)\t$(paper_time_horizon(ALPHA_BAR, LOCALITY))\t$(STRUCTURE_THRESHOLD)",
            )
            println(
                io,
                "support\talgorithm1_threshold\t$shots\tchi_support\t1.0\t1.0\t\t$(row.generic_precision)\t$(row.generic_recall)\t$(row.generic_selected)\t\t$(ROOT_SEED)\t$(DEGREE)\t$(ALPHA_BAR)\t$(paper_time_horizon(ALPHA_BAR, LOCALITY))\t$(STRUCTURE_THRESHOLD)",
            )
            println(
                io,
                "support\talgorithm2_guarded_uncertified\t$shots\tchi_support\t1.0\t1.0\t\t$(row.guarded_precision)\t$(row.guarded_recall)\t$(row.guarded_selected)\t\t$(ROOT_SEED)\t$(DEGREE)\t$(ALPHA_BAR)\t$(paper_time_horizon(ALPHA_BAR, LOCALITY))\t$(STRUCTURE_THRESHOLD)",
            )
        end
        maximum_shots = maximum(first, metrics)
        for row in edges
            println(
                io,
                "edge_coefficient\ttfim_identity_J\t$maximum_shots\t$(row.edge)\t$(row.ring ? COUPLING : 0.0)\t$(row.h)\t\t\t\t\t$(row.ring)\t$(ROOT_SEED)\t$(DEGREE)\t$(ALPHA_BAR)\t$(paper_time_horizon(ALPHA_BAR, LOCALITY))\t$(STRUCTURE_THRESHOLD)",
            )
            println(
                io,
                "edge_coefficient\ttfim_identity_gamma\t$maximum_shots\t$(row.edge)\t$(row.ring ? DEPHASING : 0.0)\t$(row.g)\t\t\t\t\t$(row.ring)\t$(ROOT_SEED)\t$(DEGREE)\t$(ALPHA_BAR)\t$(paper_time_horizon(ALPHA_BAR, LOCALITY))\t$(STRUCTURE_THRESHOLD)",
            )
        end
    end
end

function save_provenance(path, maximum_shots, times, backend)
    versions = backend_package_versions(backend)
    mkpath(dirname(path))
    open(path, "w") do io
        println(io, "schema_version = 1")
        println(io, "process_shadow_schema_version = $(PROCESS_SHADOW_SCHEMA_VERSION)")
        println(io, "root_seed = \"0x$(string(ROOT_SEED, base=16))\"")
        println(io, "julia_version = \"$(VERSION)\"")
        println(io, "time_nodes = [$(join(times, ", "))]")
        println(io, "shots_per_positive_time = $maximum_shots")
        println(io, "zero_time_calibration_shots = 5")
        println(io, "")
        println(io, "[model]")
        println(io, "nqubits = $NQUBITS")
        println(io, "locality = $LOCALITY")
        println(io, "field = $FIELD")
        println(io, "coupling = $COUPLING")
        println(io, "bond_dephasing_rate = $DEPHASING")
        println(io, "dephasing_operator = \"Z_i Z_j on each ring edge\"")
        println(
            io,
            "ring_edges = [$(join(("[$left, $right]" for (left,right) in RING_EDGES), ", "))]",
        )
        println(io, "alpha_bar = $ALPHA_BAR")
        println(io, "")
        println(io, "[backend]")
        println(io, "name = \"QuantumOpticsBackend\"")
        println(io, "reltol = $BACKEND_RELTOL")
        println(io, "abstol = $BACKEND_ABSTOL")
        for (name, version) in pairs(versions)
            println(io, "$(name)_version = \"$version\"")
        end
        println(io, "")
        println(io, "[learning]")
        println(io, "regression = \"empirical_chebyshev\"")
        println(io, "degree = $DEGREE")
        println(io, "groups = $GROUPS")
        println(io, "exact_intercept = true")
        println(io, "trace_preservation = true")
        println(io, "threshold = $STRUCTURE_THRESHOLD")
        println(io, "guarded_theorem_assumptions_established = false")
    end
end

function save_svg(path, metrics, edges)
    width, height = 1180, 495
    left_x0, left_y0, left_w, left_h = 70.0, 55.0, 500.0, 310.0
    right_x0, right_y0, right_w, right_h = 650.0, 55.0, 490.0, 310.0
    shots = [first(entry) for entry in metrics]
    rows = [last(entry) for entry in metrics]
    log_min, log_max = log10(minimum(shots)), log10(maximum(shots))
    x_left(value) = left_x0 + (log10(value) - log_min) / max(log_max - log_min, eps()) * left_w
    learned_values = vcat(
        [row.generic_h_field for row in rows],
        [row.generic_h_coupling for row in rows],
        [row.generic_g_dephasing for row in rows],
    )
    left_minimum = min(0.0, minimum(learned_values), FIELD, COUPLING, DEPHASING)
    left_maximum = max(maximum(learned_values), FIELD, COUPLING, DEPHASING)
    left_padding = max(0.05, 0.08 * (left_maximum - left_minimum))
    left_minimum < 0 && (left_minimum -= left_padding)
    left_maximum += left_padding
    y_left(value) =
        left_y0 + left_h - (value - left_minimum) / (left_maximum - left_minimum) * left_h
    edge_max = max(0.45, maximum(max(abs(row.h), abs(row.g)) for row in edges) * 1.15)
    edge_min = min(-0.1, minimum(min(row.h, row.g) for row in edges) * 1.15)
    y_right(value) = right_y0 + right_h - (value - edge_min) / (edge_max - edge_min) * right_h
    tick_start = floor(edge_min * 10) / 10
    tick_stop = ceil(edge_max * 10) / 10
    colors = Dict(
        "field" => "#2563eb",
        "coupling" => "#d97706",
        "dephasing" => "#059669",
        "spurious" => "#dc2626",
    )
    escape_xml(text) = replace(string(text), "&" => "&amp;", "<" => "&lt;", ">" => "&gt;")
    mkpath(dirname(path))
    open(path, "w") do io
        println(
            io,
            "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"$width\" height=\"$height\" viewBox=\"0 0 $width $height\">",
        )
        println(io, "<rect width=\"100%\" height=\"100%\" fill=\"white\"/>")
        println(
            io,
            "<style>text{font-family:system-ui,sans-serif;fill:#111827}.title{font-size:18px;font-weight:650}.axis{font-size:12px}.legend{font-size:12px}.grid{stroke:#e5e7eb;stroke-width:1}.frame{fill:none;stroke:#6b7280;stroke-width:1}</style>",
        )
        println(
            io,
            "<text class=\"title\" x=\"70\" y=\"24\">Algorithm 1 learning: five-qubit TFIM + bond-parity dephasing</text>",
        )
        println(
            io,
            "<text class=\"axis\" x=\"70\" y=\"43\">full ansatz-free coefficient inversion; one seed with nested prefixes; empirical degree-1 fit (illustrative)</text>",
        )
        for (x0, y0, panel_width, panel_height) in
            ((left_x0, left_y0, left_w, left_h), (right_x0, right_y0, right_w, right_h))
            println(
                io,
                "<rect class=\"frame\" x=\"$x0\" y=\"$y0\" width=\"$panel_width\" height=\"$panel_height\"/>",
            )
        end
        left_tick_start = floor(left_minimum * 10) / 10
        left_tick_stop = ceil(left_maximum * 10) / 10
        for tick = left_tick_start:0.1:left_tick_stop
            y = y_left(tick)
            println(
                io,
                "<line class=\"grid\" x1=\"$left_x0\" x2=\"$(left_x0+left_w)\" y1=\"$y\" y2=\"$y\"/>",
            )
            println(
                io,
                "<text class=\"axis\" x=\"$(left_x0-12)\" y=\"$(y+4)\" text-anchor=\"end\">$(round(tick,digits=1))</text>",
            )
        end
        println(
            io,
            "<line x1=\"$left_x0\" x2=\"$(left_x0+left_w)\" y1=\"$(y_left(FIELD))\" y2=\"$(y_left(FIELD))\" stroke=\"#111827\" stroke-dasharray=\"5 4\" opacity=\"0.55\"/>",
        )
        series = [
            ("field h", :generic_h_field, colors["field"]),
            ("Ising J", :generic_h_coupling, colors["coupling"]),
            ("dephasing gamma", :generic_g_dephasing, colors["dephasing"]),
        ]
        for (label, field, color) in series
            points = join(
                (
                    "$(x_left(shots[index])),$(y_left(getproperty(rows[index],field)))" for
                    index in eachindex(shots)
                ),
                " ",
            )
            println(
                io,
                "<polyline fill=\"none\" stroke=\"$color\" stroke-width=\"2.4\" points=\"$points\"/>",
            )
            for index in eachindex(shots)
                println(
                    io,
                    "<circle cx=\"$(x_left(shots[index]))\" cy=\"$(y_left(getproperty(rows[index],field)))\" r=\"4\" fill=\"$color\"/>",
                )
            end
        end
        for value in shots
            x = x_left(value)
            println(
                io,
                "<text class=\"axis\" x=\"$x\" y=\"$(left_y0+left_h+28)\" text-anchor=\"middle\">$value</text>",
            )
        end
        println(
            io,
            "<text class=\"axis\" x=\"$(left_x0+left_w/2)\" y=\"$(left_y0+left_h+51)\" text-anchor=\"middle\">shots per positive time</text>",
        )
        println(
            io,
            "<text class=\"axis\" transform=\"translate(18 $(left_y0+left_h/2)) rotate(-90)\" text-anchor=\"middle\">Algorithm 1 canonical coefficient</text>",
        )
        legend_x = left_x0 + 10
        for (index, (label, _, color)) in enumerate(series)
            x = legend_x + (index-1) * 108
            println(
                io,
                "<line x1=\"$x\" x2=\"$(x+18)\" y1=\"$(left_y0+16)\" y2=\"$(left_y0+16)\" stroke=\"$color\" stroke-width=\"3\"/>",
            )
            println(
                io,
                "<text class=\"legend\" x=\"$(x+23)\" y=\"$(left_y0+20)\">$(escape_xml(label))</text>",
            )
        end
        for tick = tick_start:0.1:tick_stop
            y = y_right(tick)
            println(
                io,
                "<line class=\"grid\" x1=\"$right_x0\" x2=\"$(right_x0+right_w)\" y1=\"$y\" y2=\"$y\"/>",
            )
            println(
                io,
                "<text class=\"axis\" x=\"$(right_x0-12)\" y=\"$(y+4)\" text-anchor=\"end\">$(round(tick,digits=1))</text>",
            )
        end
        group_width = right_w / length(edges)
        bar_width = group_width * 0.30
        for (index, row) in enumerate(edges)
            center = right_x0 + (index - 0.5) * group_width
            if row.ring
                println(
                    io,
                    "<rect x=\"$(center-group_width/2+1)\" y=\"$right_y0\" width=\"$(group_width-2)\" height=\"$right_h\" fill=\"#ecfdf5\"/>",
                )
            end
            for (offset, value, color) in
                ((-bar_width, row.h, colors["coupling"]), (0.0, row.g, colors["dephasing"]))
                baseline = y_right(0.0)
                value_y = y_right(value)
                y = min(baseline, value_y)
                println(
                    io,
                    "<rect x=\"$(center+offset)\" y=\"$y\" width=\"$bar_width\" height=\"$(abs(value_y-baseline))\" fill=\"$color\"/>",
                )
            end
            println(
                io,
                "<text class=\"axis\" x=\"$center\" y=\"$(right_y0+right_h+28)\" text-anchor=\"middle\">$(row.edge)</text>",
            )
        end
        println(
            io,
            "<text class=\"axis\" x=\"$(right_x0+right_w/2)\" y=\"$(right_y0+right_h+51)\" text-anchor=\"middle\">qubit pair (green background = true ring edge)</text>",
        )
        println(
            io,
            "<text class=\"axis\" transform=\"translate(605 $(right_y0+right_h/2)) rotate(-90)\" text-anchor=\"middle\">signed coefficient</text>",
        )
        println(
            io,
            "<line x1=\"$right_x0\" x2=\"$(right_x0+right_w)\" y1=\"$(y_right(0.3))\" y2=\"$(y_right(0.3))\" stroke=\"#111827\" stroke-dasharray=\"5 4\" opacity=\"0.55\"/>",
        )
        println(
            io,
            "<line x1=\"$(right_x0+12)\" x2=\"$(right_x0+30)\" y1=\"$(right_y0+16)\" y2=\"$(right_y0+16)\" stroke=\"$(colors["coupling"])\" stroke-width=\"5\"/><text class=\"legend\" x=\"$(right_x0+35)\" y=\"$(right_y0+20)\">learned J</text>",
        )
        println(
            io,
            "<line x1=\"$(right_x0+115)\" x2=\"$(right_x0+133)\" y1=\"$(right_y0+16)\" y2=\"$(right_y0+16)\" stroke=\"$(colors["dephasing"])\" stroke-width=\"5\"/><text class=\"legend\" x=\"$(right_x0+138)\" y=\"$(right_y0+20)\">learned gamma</text>",
        )
        final_row = last(rows)
        println(
            io,
            "<text class=\"axis\" x=\"70\" y=\"450\">TFIM pair-score heuristic: precision=$(round(final_row.precision,digits=3)), recall=$(round(final_row.recall,digits=3))</text>",
        )
        println(
            io,
            "<text class=\"axis\" x=\"70\" y=\"472\">Full chi support — Algorithm 1 + threshold: precision=$(round(final_row.generic_precision,digits=3)), recall=$(round(final_row.generic_recall,digits=3)); Algorithm 2 guarded peel (uncertified): precision=$(round(final_row.guarded_precision,digits=3)), recall=$(round(final_row.guarded_recall,digits=3))</text>",
        )
        println(io, "</svg>")
    end
end

# ---------------------------------------------------------------------------
# Command-line experiment workflow
# ---------------------------------------------------------------------------
function main()
    maximum_shots = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 20_000
    output_prefix =
        length(ARGS) >= 2 ? ARGS[2] :
        joinpath(@__DIR__, "..", "..", "runs", "examples", "ring_tfim_dephasing_learning")
    maximum_shots >= 100 || error("maximum_shots must be at least 100")
    model, x_words, zz_words = ring_model()
    horizon = paper_time_horizon(ALPHA_BAR, LOCALITY)
    times = chebyshev_lobatto_times(horizon, NUMBER_OF_TIMES)
    counts = [iszero(time) ? 5 : maximum_shots for time in times]
    design = ProcessShadowDesign(times, counts)
    backend = QuantumOpticsBackend(reltol = BACKEND_RELTOL, abstol = BACKEND_ABSTOL)
    println("Simulating $(sum(counts)) process-shadow shots at $(length(times)) times...")
    dataset = simulate_process_shadows(
        model,
        design;
        backend = backend,
        seed = ROOT_SEED,
        threaded = true,
    )
    candidate_counts =
        unique(sort([max(100, maximum_shots ÷ 16), max(100, maximum_shots ÷ 4), maximum_shots]))
    true_support = truth_support(x_words, zz_words)
    metrics = Pair{Int,NamedTuple}[]
    final_ptm = nothing
    for shots in candidate_counts
        println("Learning from $shots shots per positive time...")
        subset = prefix_dataset(dataset, shots)
        traces = estimate_ptm_time_traces(
            subset,
            LOCALITY;
            groups = GROUPS,
            exact_zero = true,
            trace_preservation = true,
            threaded = true,
        )
        ptm = estimate_ptm_derivatives(traces; degree = DEGREE)
        result = recover_lindbladian_coefficients(ptm)
        structure = guarded_structure_learning(ptm, STRUCTURE_THRESHOLD)
        row = coefficient_metrics(ptm, result, structure, x_words, zz_words, true_support)
        push!(metrics, shots => row)
        println(
            "  TFIM readout: h=$(round(row.h_field,digits=4)), J=$(round(row.h_coupling,digits=4)), gamma=$(round(row.g_dephasing,digits=4)), RMSE=$(round(row.rmse,digits=4)), edge precision=$(round(row.precision,digits=3)), recall=$(round(row.recall,digits=3))",
        )
        println(
            "  Algorithm 1: h=$(round(row.generic_h_field,digits=4)), J=$(round(row.generic_h_coupling,digits=4)), gamma=$(round(row.generic_g_dephasing,digits=4)), RMSE=$(round(row.generic_rmse,digits=4)), support precision=$(round(row.generic_precision,digits=3)), recall=$(round(row.generic_recall,digits=3))",
        )
        println(
            "  Algorithm 2 guarded peeling (uncertified): precision=$(round(row.guarded_precision,digits=3)), recall=$(round(row.guarded_recall,digits=3)), selected=$(row.guarded_selected)",
        )
        final_ptm = ptm
    end
    edges = edge_rows(final_ptm)
    save_results(output_prefix * ".tsv", metrics, edges)
    save_svg(output_prefix * ".svg", metrics, edges)
    save_provenance(output_prefix * ".toml", maximum_shots, times, backend)
    println("Wrote $(output_prefix).tsv, $(output_prefix).svg, and $(output_prefix).toml")
end

if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    main()
end
