# Compare raw and physically projected recovery for a dissipative TFIM ring.
# Run from the repository root:
#   julia --project=. scripts/examples/learn_ring_tfim_damping_scaling.jl 16384 8
# Arguments: maximum shots, independent replicate count, optional output prefix.
# Edit the model, estimator, solver, and seed constants below for a new study.
# Default outputs are replicate/summary TSVs, an SVG, and provenance in runs/examples/.
# Nested prefixes share shots; error bars summarize independent replicate variation.

using LearningLindbladian
using LinearAlgebra
using SparseArrays

const LL = LearningLindbladian

# ---------------------------------------------------------------------------
# Editable model, estimator, and projection defaults
# ---------------------------------------------------------------------------
const NQUBITS = 5
const LOCALITY = 2
const FIELD = 0.24
const COUPLING = 0.31
const BOND_DEPHASING = 0.18
const AMPLITUDE_DAMPING = 0.40
const ALPHA_BAR = 4.0
const DEGREE = 1
const GROUPS = 1
const NUMBER_OF_TIMES = 8
const ROOT_SEED = UInt64(0x5eed_da4d_2026)
const BACKEND_RELTOL = 2e-8
const BACKEND_ABSTOL = 2e-10
const PROJECTION_TOLERANCE = 1e-5
const EXACT_SERIES_ORDER = 18

const RING_EDGES = [(1, 2), (2, 3), (3, 4), (4, 5), (1, 5)]

# ---------------------------------------------------------------------------
# Model construction and deterministic replicate inputs
# ---------------------------------------------------------------------------
function ring_model_and_truth()
    hamiltonian = AbstractLocalOperator[]
    jumps = LocalJump[]
    truth_h = Dict{PauliWord,Float64}()
    truth_G = Dict{PauliPair,ComplexF64}()

    for site = 1:NQUBITS
        x = PauliWord([site], "X")
        y = PauliWord([site], "Y")
        truth_h[x] = FIELD
        push!(hamiltonian, PauliLocalOperator([site], [PauliTerm(FIELD, x)]))

        # sigma^- = (X + iY)/2 in this repository's convention.
        lowering = PauliLocalOperator([site], [PauliTerm(0.5, x), PauliTerm(0.5im, y)])
        push!(jumps, LocalJump(lowering; rate = AMPLITUDE_DAMPING))
        truth_G[(x, x)] = AMPLITUDE_DAMPING / 4
        truth_G[(x, y)] = -im * AMPLITUDE_DAMPING / 4
        truth_G[(y, x)] = im * AMPLITUDE_DAMPING / 4
        truth_G[(y, y)] = AMPLITUDE_DAMPING / 4
    end

    for edge in RING_EDGES
        region = collect(edge)
        zz = PauliWord(region, "ZZ")
        truth_h[zz] = COUPLING
        truth_G[(zz, zz)] = BOND_DEPHASING
        push!(hamiltonian, PauliLocalOperator(region, [PauliTerm(COUPLING, zz)]))
        push!(
            jumps,
            LocalJump(PauliLocalOperator(region, [PauliTerm(1.0, zz)]); rate = BOND_DEPHASING),
        )
    end

    model = LocalLindbladian(NQUBITS; hamiltonian = hamiltonian, jumps = jumps)
    return model, truth_h, truth_G
end

function prefix_dataset(dataset::ProcessShadowDataset, shots::Int)
    records = ProcessShadowRecord[]
    counts = Int[]
    for time_id in eachindex(dataset.design.times)
        available = records_at_time(dataset, time_id)
        count = iszero(dataset.design.times[time_id]) ? 1 : shots
        count <= length(available) || error("prefix exceeds available records")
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

function splitmix64(value::UInt64)
    z = value + 0x9e3779b97f4a7c15
    z = xor(z, z >> 30) * 0xbf58476d1ce4e5b9
    z = xor(z, z >> 27) * 0x94d049bb133111eb
    return xor(z, z >> 31)
end

function shot_grid(maximum_shots::Int)
    maximum_shots >= 512 || error("maximum_shots must be at least 512")
    values = Int[]
    current = maximum_shots
    while current >= 512
        push!(values, current)
        current ÷= 2
    end
    sort!(unique!(values))
    return values
end

# ---------------------------------------------------------------------------
# Physical-parameter and canonical-coefficient diagnostics
# ---------------------------------------------------------------------------
function hermitian_G_entry(dissipative, left, right)
    forward = get(dissipative, (left, right), 0.0 + 0.0im)
    reverse = get(dissipative, (right, left), 0.0 + 0.0im)
    return (forward + conj(reverse)) / 2
end

function physical_parameter_summary(hamiltonian, dissipative)
    fields = Float64[]
    couplings = Float64[]
    dephasing = Float64[]
    damping = Float64[]
    for site = 1:NQUBITS
        x = PauliWord([site], "X")
        y = PauliWord([site], "Y")
        push!(fields, get(hamiltonian, x, 0.0))
        gxx = hermitian_G_entry(dissipative, x, x)
        gxy = hermitian_G_entry(dissipative, x, y)
        gyx = hermitian_G_entry(dissipative, y, x)
        gyy = hermitian_G_entry(dissipative, y, y)
        push!(damping, real(gxx + gyy + im * gxy - im * gyx))
    end
    for edge in RING_EDGES
        zz = PauliWord(collect(edge), "ZZ")
        push!(couplings, get(hamiltonian, zz, 0.0))
        push!(dephasing, real(hermitian_G_entry(dissipative, zz, zz)))
    end
    errors = vcat(
        fields .- FIELD,
        couplings .- COUPLING,
        dephasing .- BOND_DEPHASING,
        damping .- AMPLITUDE_DAMPING,
    )
    return (
        field = sum(fields) / length(fields),
        coupling = sum(couplings) / length(couplings),
        dephasing = sum(dephasing) / length(dephasing),
        damping = sum(damping) / length(damping),
        rmse = sqrt(sum(abs2, errors) / length(errors)),
    )
end

function canonical_relative_error(hamiltonian, dissipative, truth_h, truth_G)
    h_words = union(Set(keys(hamiltonian)), Set(keys(truth_h)))
    g_pairs = union(Set(keys(dissipative)), Set(keys(truth_G)))
    squared_error =
        sum(abs2(get(hamiltonian, word, 0.0) - get(truth_h, word, 0.0)) for word in h_words) + sum(
            abs2(get(dissipative, pair, 0.0 + 0.0im) - get(truth_G, pair, 0.0 + 0.0im)) for
            pair in g_pairs
        )
    squared_truth = sum(abs2, values(truth_h)) + sum(abs2, values(truth_G))
    return sqrt(squared_error / squared_truth)
end

function global_G_minimum_eigenvalue(dissipative)
    words = PauliWord[]
    seen = Set{PauliWord}()
    for (left, right) in LL._nonidentity_k_local_pairs(NQUBITS, LOCALITY)
        left in seen || (push!(words, left); push!(seen, left))
        right in seen || (push!(words, right); push!(seen, right))
    end
    indices = Dict(word => index for (index, word) in enumerate(words))
    matrix = zeros(ComplexF64, length(words), length(words))
    for ((left, right), coefficient) in dissipative
        haskey(indices, left) && haskey(indices, right) || continue
        matrix[indices[left], indices[right]] = coefficient
    end
    matrix = (matrix + matrix') / 2
    return minimum(eigvals(Hermitian(matrix)))
end

# ---------------------------------------------------------------------------
# Noiseless regression-bias reference
# ---------------------------------------------------------------------------
function exact_time_traces(times, truth_h, truth_G)
    pairs = local_ptm_pairs(NQUBITS, LOCALITY)
    full_basis = local_pauli_basis(collect(1:NQUBITS); include_identity = true)
    full_index = Dict(word => index for (index, word) in enumerate(full_basis))
    input_words = unique(pair[2] for pair in pairs)
    input_index = Dict(word => index for (index, word) in enumerate(input_words))
    dimension = length(full_basis)
    initial_columns = zeros(ComplexF64, dimension, length(input_words))
    for (column, word) in enumerate(input_words)
        initial_columns[full_index[word], column] = 1.0
    end

    chi, _, trace_residual = LL._canonical_chi(truth_h, truth_G)
    trace_residual < 1e-12 || error("truth chi is not trace preserving")
    row_indices = Int[]
    column_indices = Int[]
    entries = ComplexF64[]
    for (column, input) in enumerate(full_basis)
        for ((left, right), coefficient) in chi
            first_phase, first_product = LL._multiply_pauli_words(left, input)
            second_phase, output = LL._multiply_pauli_words(first_product, right)
            value = coefficient * first_phase * second_phase
            abs(value) > 1e-15 || continue
            push!(row_indices, full_index[output])
            push!(column_indices, column)
            push!(entries, value)
        end
    end
    generator = sparse(row_indices, column_indices, entries, dimension, dimension)

    powers = Matrix{ComplexF64}[initial_columns]
    for order = 1:EXACT_SERIES_ORDER
        push!(powers, generator * powers[end] / order)
    end
    values = Matrix{Float64}(undef, length(pairs), length(times))
    for (time_position, time) in enumerate(times)
        for (pair_position, (output, input)) in enumerate(pairs)
            row = full_index[output]
            column = input_index[input]
            value = sum(time^order * powers[order+1][row, column] for order = 0:EXACT_SERIES_ORDER)
            abs(imag(value)) < 2e-11 || error("exact PTM oracle developed an imaginary component")
            values[pair_position, time_position] = real(value)
        end
    end
    return PTMTimeTraces(
        NQUBITS,
        LOCALITY,
        times,
        pairs,
        values;
        groups = 1,
        exact_zero = true,
        trace_preservation = true,
    )
end

# ---------------------------------------------------------------------------
# Evaluate raw and projected recovery
# ---------------------------------------------------------------------------
function evaluate_result(result, projected, truth_h, truth_G)
    raw_parameters = physical_parameter_summary(result.hamiltonian, result.dissipative)
    projected_parameters = physical_parameter_summary(projected.hamiltonian, projected.dissipative)
    return (
        raw_parameter_rmse = raw_parameters.rmse,
        projected_parameter_rmse = projected_parameters.rmse,
        raw_canonical_relative_l2 = canonical_relative_error(
            result.hamiltonian,
            result.dissipative,
            truth_h,
            truth_G,
        ),
        projected_canonical_relative_l2 = canonical_relative_error(
            projected.hamiltonian,
            projected.dissipative,
            truth_h,
            truth_G,
        ),
        raw_field = raw_parameters.field,
        raw_coupling = raw_parameters.coupling,
        raw_dephasing = raw_parameters.dephasing,
        raw_damping = raw_parameters.damping,
        projected_field = projected_parameters.field,
        projected_coupling = projected_parameters.coupling,
        projected_dephasing = projected_parameters.dephasing,
        projected_damping = projected_parameters.damping,
        raw_min_global_eigenvalue = global_G_minimum_eigenvalue(result.dissipative),
        projected_min_block_eigenvalue = projected.minimum_projected_block_eigenvalue,
        input_hermiticity_residual = projected.input_hermiticity_residual,
        projection_coordinate_linf = projected.objective_value,
        projection_complex_linf = projected.max_entrywise_correction,
        projection_tp_residual = projected.trace_preservation_residual,
        model_dissipative_reconstruction_residual = projected.model_dissipative_reconstruction_residual,
        projection_status = projected.projection_termination_status,
        refinement_status = projected.refinement_termination_status,
        refinement_used = projected.refinement_used,
    )
end

# ---------------------------------------------------------------------------
# Replicate aggregation and table output
# ---------------------------------------------------------------------------
mean_value(values) = sum(values) / length(values)

function standard_error(values)
    length(values) <= 1 && return 0.0
    center = mean_value(values)
    variance = sum(abs2(value - center) for value in values) / (length(values) - 1)
    return sqrt(variance / length(values))
end

function summarize(rows, counts)
    fields = (
        :raw_parameter_rmse,
        :projected_parameter_rmse,
        :raw_canonical_relative_l2,
        :projected_canonical_relative_l2,
        :raw_field,
        :raw_coupling,
        :raw_dephasing,
        :raw_damping,
        :projected_field,
        :projected_coupling,
        :projected_dephasing,
        :projected_damping,
    )
    summaries = NamedTuple[]
    for shots in counts
        selected = [row for row in rows if row.shots == shots]
        pairs = Pair{Symbol,Float64}[]
        for field in fields
            values = [getproperty(row, field) for row in selected]
            push!(pairs, Symbol(field, :_mean) => mean_value(values))
            push!(pairs, Symbol(field, :_sem) => standard_error(values))
        end
        push!(summaries, (; shots, replicates = length(selected), pairs...))
    end
    return summaries
end

function loglog_slope(summaries, field)
    x = log.([row.shots for row in summaries])
    y = log.([getproperty(row, field) for row in summaries])
    design = hcat(ones(length(x)), x)
    return (design\y)[2]
end

function write_rows(path, rows)
    mkpath(dirname(path))
    fields = propertynames(first(rows))
    open(path, "w") do io
        println(io, join(fields, '\t'))
        for row in rows
            println(io, join((getproperty(row, field) for field in fields), '\t'))
        end
    end
end

# ---------------------------------------------------------------------------
# Provenance and scaling figure
# ---------------------------------------------------------------------------
function write_provenance(
    path,
    maximum_shots,
    replicates,
    times,
    backend,
    exact_metrics,
    slopes,
    rows,
)
    versions = backend_package_versions(backend)
    mkpath(dirname(path))
    open(path, "w") do io
        println(io, "schema_version = 1")
        println(io, "root_seed = \"0x$(string(ROOT_SEED, base=16))\"")
        println(io, "julia_version = \"$(VERSION)\"")
        println(io, "maximum_shots_per_positive_time = $maximum_shots")
        println(io, "independent_replicates = $replicates")
        println(io, "time_nodes = [$(join(times, ", "))]")
        println(io, "")
        println(io, "[model]")
        println(io, "nqubits = $NQUBITS")
        println(io, "locality = $LOCALITY")
        println(io, "field = $FIELD")
        println(io, "coupling = $COUPLING")
        println(io, "bond_dephasing = $BOND_DEPHASING")
        println(io, "onsite_amplitude_damping = $AMPLITUDE_DAMPING")
        println(io, "amplitude_jump = \"(X_i + i Y_i)/2\"")
        println(io, "alpha_bar = $ALPHA_BAR")
        println(io, "ring_edges = [$(join(("[$a, $b]" for (a,b) in RING_EDGES), ", "))]")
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
        println(io, "exact_series_order = $EXACT_SERIES_ORDER")
        println(io, "")
        println(io, "[projection]")
        println(io, "cone = \"all nonempty regions of size at most k\"")
        println(io, "objective = \"real-coordinate linfinity then squared-residual refinement\"")
        println(io, "solver = \"Clarabel\"")
        println(io, "solver_tolerance = $PROJECTION_TOLERANCE")
        println(io, "rank_tolerance = 0.0")
        println(io, "")
        println(io, "[exact_chebyshev_bias]")
        for field in propertynames(exact_metrics)
            value = getproperty(exact_metrics, field)
            encoded = value isa AbstractString ? "\"$value\"" : string(value)
            println(io, "$field = $encoded")
        end
        println(io, "")
        println(io, "[observed_loglog_slopes]")
        for (name, value) in pairs(slopes)
            println(io, "$name = $value")
        end
        println(io, "")
        println(io, "[run_diagnostics]")
        println(
            io,
            "total_simulated_shots = $(replicates * ((NUMBER_OF_TIMES - 1) * maximum_shots + 1))",
        )
        println(io, "analysis_points = $(length(rows))")
        println(io, "refinement_fallbacks = $(count(row -> !row.refinement_used, rows))")
        println(
            io,
            "maximum_trace_preservation_residual = $(maximum(row.projection_tp_residual for row in rows))",
        )
        println(
            io,
            "maximum_model_dissipative_reconstruction_residual = $(maximum(row.model_dissipative_reconstruction_residual for row in rows))",
        )
        println(
            io,
            "minimum_projected_block_eigenvalue = $(minimum(row.projected_min_block_eigenvalue for row in rows))",
        )
    end
end

function escape_xml(value)
    return replace(string(value), "&" => "&amp;", "<" => "&lt;", ">" => "&gt;")
end

function write_scaling_svg(path, summaries, exact_metrics, slopes)
    width, height = 1180, 560
    panels = [
        (
            x0 = 75.0,
            y0 = 75.0,
            width = 470.0,
            height = 360.0,
            raw = :raw_parameter_rmse_mean,
            raw_sem = :raw_parameter_rmse_sem,
            projected = :projected_parameter_rmse_mean,
            projected_sem = :projected_parameter_rmse_sem,
            raw_floor = exact_metrics.raw_parameter_rmse,
            projected_floor = exact_metrics.projected_parameter_rmse,
            title = "Physical h, J, dephasing, and damping RMSE",
            ylabel = "parameter RMSE",
        ),
        (
            x0 = 665.0,
            y0 = 75.0,
            width = 470.0,
            height = 360.0,
            raw = :raw_canonical_relative_l2_mean,
            raw_sem = :raw_canonical_relative_l2_sem,
            projected = :projected_canonical_relative_l2_mean,
            projected_sem = :projected_canonical_relative_l2_sem,
            raw_floor = exact_metrics.raw_canonical_relative_l2,
            projected_floor = exact_metrics.projected_canonical_relative_l2,
            title = "Full canonical coefficient error",
            ylabel = "relative l2 error in (h,G)",
        ),
    ]
    shots = [row.shots for row in summaries]
    x_min, x_max = minimum(shots), maximum(shots)
    x_scale(panel, value) =
        panel.x0 + (log10(value) - log10(x_min)) / (log10(x_max) - log10(x_min)) * panel.width
    colors = (raw = "#c2410c", projected = "#2563eb", reference = "#374151")

    mkpath(dirname(path))
    open(path, "w") do io
        println(
            io,
            "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"$width\" height=\"$height\" viewBox=\"0 0 $width $height\">",
        )
        println(io, "<rect width=\"100%\" height=\"100%\" fill=\"white\"/>")
        println(
            io,
            "<style>text{font-family:system-ui,sans-serif;fill:#111827}.title{font-size:19px;font-weight:650}.subtitle{font-size:12px;fill:#374151}.panel-title{font-size:14px;font-weight:600}.axis{font-size:11px}.legend{font-size:12px}.grid{stroke:#e5e7eb;stroke-width:1}.frame{fill:none;stroke:#6b7280;stroke-width:1}</style>",
        )
        println(
            io,
            "<text class=\"title\" x=\"75\" y=\"27\">Five-qubit ring: TFIM + bond dephasing + onsite amplitude damping</text>",
        )
        println(
            io,
            "<text class=\"subtitle\" x=\"75\" y=\"49\">independent process-shadow runs; full Algorithm 1 inversion; local-PSD projection; degree-$DEGREE empirical Chebyshev fit</text>",
        )

        for (panel_index, panel) in enumerate(panels)
            raw_values = [getproperty(row, panel.raw) for row in summaries]
            projected_values = [getproperty(row, panel.projected) for row in summaries]
            raw_sems = [getproperty(row, panel.raw_sem) for row in summaries]
            projected_sems = [getproperty(row, panel.projected_sem) for row in summaries]
            reference = raw_values[1] .* sqrt.(x_min ./ shots)
            candidates = vcat(
                max.(raw_values .- raw_sems, eps()),
                raw_values .+ raw_sems,
                max.(projected_values .- projected_sems, eps()),
                projected_values .+ projected_sems,
                reference,
            )
            candidates = filter(>(0), candidates)
            y_min = 10.0^floor(log10(minimum(candidates)) - 0.08)
            y_max = 10.0^ceil(log10(maximum(candidates)) + 0.08)
            y_scale(value) =
                panel.y0 + panel.height -
                (log10(max(value, y_min)) - log10(y_min)) / (log10(y_max) - log10(y_min)) *
                panel.height

            println(
                io,
                "<text class=\"panel-title\" x=\"$(panel.x0)\" y=\"$(panel.y0-14)\">$(escape_xml(panel.title))</text>",
            )
            println(
                io,
                "<rect class=\"frame\" x=\"$(panel.x0)\" y=\"$(panel.y0)\" width=\"$(panel.width)\" height=\"$(panel.height)\"/>",
            )
            first_power = ceil(Int, log10(y_min))
            last_power = floor(Int, log10(y_max))
            for power = first_power:last_power
                value = 10.0^power
                y = y_scale(value)
                println(
                    io,
                    "<line class=\"grid\" x1=\"$(panel.x0)\" x2=\"$(panel.x0+panel.width)\" y1=\"$y\" y2=\"$y\"/>",
                )
                println(
                    io,
                    "<text class=\"axis\" x=\"$(panel.x0-10)\" y=\"$(y+4)\" text-anchor=\"end\">10<tspan baseline-shift=\"super\" font-size=\"8\">$power</tspan></text>",
                )
            end
            for shot in shots
                x = x_scale(panel, shot)
                println(
                    io,
                    "<text class=\"axis\" x=\"$x\" y=\"$(panel.y0+panel.height+24)\" text-anchor=\"middle\">$shot</text>",
                )
            end
            println(
                io,
                "<text class=\"axis\" x=\"$(panel.x0+panel.width/2)\" y=\"$(panel.y0+panel.height+48)\" text-anchor=\"middle\">shots per positive time N</text>",
            )
            println(
                io,
                "<text class=\"axis\" transform=\"translate($(panel.x0-52) $(panel.y0+panel.height/2)) rotate(-90)\" text-anchor=\"middle\">$(escape_xml(panel.ylabel))</text>",
            )

            function draw_series(values, sems, color)
                points = join(
                    (
                        "$(x_scale(panel, shots[index])),$(y_scale(values[index]))" for
                        index in eachindex(shots)
                    ),
                    " ",
                )
                println(
                    io,
                    "<polyline fill=\"none\" stroke=\"$color\" stroke-width=\"2.5\" points=\"$points\"/>",
                )
                for index in eachindex(shots)
                    x = x_scale(panel, shots[index])
                    lower = max(values[index] - sems[index], y_min)
                    upper = values[index] + sems[index]
                    println(
                        io,
                        "<line x1=\"$x\" x2=\"$x\" y1=\"$(y_scale(lower))\" y2=\"$(y_scale(upper))\" stroke=\"$color\" stroke-width=\"1.2\"/>",
                    )
                    println(
                        io,
                        "<circle cx=\"$x\" cy=\"$(y_scale(values[index]))\" r=\"4\" fill=\"$color\"/>",
                    )
                end
            end
            draw_series(raw_values, raw_sems, colors.raw)
            draw_series(projected_values, projected_sems, colors.projected)
            reference_points = join(
                (
                    "$(x_scale(panel, shots[index])),$(y_scale(reference[index]))" for
                    index in eachindex(shots)
                ),
                " ",
            )
            println(
                io,
                "<polyline fill=\"none\" stroke=\"$(colors.reference)\" stroke-width=\"1.5\" stroke-dasharray=\"6 5\" points=\"$reference_points\"/>",
            )
            for (floor, color) in
                ((panel.raw_floor, colors.raw), (panel.projected_floor, colors.projected))
                y_min <= floor <= y_max || continue
                println(
                    io,
                    "<line x1=\"$(panel.x0)\" x2=\"$(panel.x0+panel.width)\" y1=\"$(y_scale(floor))\" y2=\"$(y_scale(floor))\" stroke=\"$color\" stroke-width=\"1\" stroke-dasharray=\"2 5\" opacity=\"0.6\"/>",
                )
            end
            min(panel.raw_floor, panel.projected_floor) < y_min && println(
                io,
                "<text class=\"axis\" x=\"$(panel.x0+8)\" y=\"$(panel.y0+panel.height-8)\">noiseless fit floor $(round(panel.projected_floor,sigdigits=2)) (below axis)</text>",
            )
            slope = panel_index == 1 ? slopes.parameter : slopes.canonical
            println(
                io,
                "<text class=\"axis\" x=\"$(panel.x0+panel.width-8)\" y=\"$(panel.y0+18)\" text-anchor=\"end\">PSD slope = $(round(slope,digits=2))</text>",
            )
        end

        legend_y = 520
        for (x, label, color, dash) in (
            (290, "raw Algorithm 1", colors.raw, ""),
            (445, "local-PSD projected", colors.projected, ""),
            (625, "N⁻¹⁄² guide", colors.reference, "6 5"),
        )
            println(
                io,
                "<line x1=\"$x\" x2=\"$(x+24)\" y1=\"$legend_y\" y2=\"$legend_y\" stroke=\"$color\" stroke-width=\"2.5\" stroke-dasharray=\"$dash\"/>",
            )
            println(io, "<text class=\"legend\" x=\"$(x+31)\" y=\"$(legend_y+4)\">$label</text>")
        end
        println(
            io,
            "<text class=\"axis\" x=\"75\" y=\"548\">markers: mean over independent seeds; whiskers: ±1 s.e.m.; in-panel labels report the noiseless degree-$DEGREE fit floors</text>",
        )
        println(io, "</svg>")
    end
end

# ---------------------------------------------------------------------------
# Command-line experiment workflow
# ---------------------------------------------------------------------------
function main()
    maximum_shots = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 16_384
    replicates = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 8
    output_prefix =
        length(ARGS) >= 3 ? ARGS[3] :
        joinpath(@__DIR__, "..", "..", "runs", "examples", "ring_tfim_damping_scaling")
    replicates >= 2 || error("at least two independent replicates are required")
    counts = shot_grid(maximum_shots)
    model, truth_h, truth_G = ring_model_and_truth()
    horizon = paper_time_horizon(ALPHA_BAR, LOCALITY)
    times = chebyshev_lobatto_times(horizon, NUMBER_OF_TIMES)
    backend = QuantumOpticsBackend(reltol = BACKEND_RELTOL, abstol = BACKEND_ABSTOL)

    println("Computing the noiseless channel/fit bias baseline...")
    exact_traces = exact_time_traces(times, truth_h, truth_G)
    exact_ptm = estimate_ptm_derivatives(exact_traces; degree = DEGREE)
    exact_result = recover_lindbladian_coefficients(exact_ptm)
    exact_projected = project_to_valid_lindbladian(
        exact_result;
        alpha_bar = ALPHA_BAR,
        solver_tolerance = PROJECTION_TOLERANCE,
    )
    exact_metrics = evaluate_result(exact_result, exact_projected, truth_h, truth_G)
    println(
        "  noiseless fit parameter RMSE: raw=$(round(exact_metrics.raw_parameter_rmse,sigdigits=4)), PSD=$(round(exact_metrics.projected_parameter_rmse,sigdigits=4))",
    )

    rows = NamedTuple[]
    for replicate = 1:replicates
        seed = splitmix64(ROOT_SEED + UInt64(replicate - 1))
        design = ProcessShadowDesign(times, [iszero(time) ? 1 : maximum_shots for time in times])
        println(
            "Replicate $replicate/$replicates: simulating $(sum(design.shots_per_time)) shots (seed=0x$(string(seed,base=16)))...",
        )
        simulation_start = time()
        dataset =
            simulate_process_shadows(model, design; backend = backend, seed = seed, threaded = true)
        simulation_seconds = time() - simulation_start
        for shots in counts
            analysis_start = time()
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
            projected = project_to_valid_lindbladian(
                result;
                alpha_bar = ALPHA_BAR,
                solver_tolerance = PROJECTION_TOLERANCE,
            )
            metrics = evaluate_result(result, projected, truth_h, truth_G)
            max_fit_residual = maximum(values(ptm.max_fit_residual))
            push!(
                rows,
                (;
                    replicate,
                    seed = string(seed),
                    shots,
                    total_positive_shots = (NUMBER_OF_TIMES - 1) * shots,
                    metrics...,
                    max_fit_residual,
                    simulation_seconds,
                    analysis_seconds = time() - analysis_start,
                ),
            )
            write_rows(output_prefix * ".checkpoint.tsv", rows)
            println(
                "  N=$shots: parameter RMSE raw=$(round(metrics.raw_parameter_rmse,sigdigits=3)), PSD=$(round(metrics.projected_parameter_rmse,sigdigits=3)); canonical relative l2 raw=$(round(metrics.raw_canonical_relative_l2,sigdigits=3)), PSD=$(round(metrics.projected_canonical_relative_l2,sigdigits=3))",
            )
        end
        dataset = nothing
        GC.gc()
    end

    summaries = summarize(rows, counts)
    slopes = (
        parameter = loglog_slope(summaries, :projected_parameter_rmse_mean),
        canonical = loglog_slope(summaries, :projected_canonical_relative_l2_mean),
        raw_parameter = loglog_slope(summaries, :raw_parameter_rmse_mean),
        raw_canonical = loglog_slope(summaries, :raw_canonical_relative_l2_mean),
    )
    write_rows(output_prefix * ".tsv", rows)
    write_rows(output_prefix * "_summary.tsv", summaries)
    write_scaling_svg(output_prefix * ".svg", summaries, exact_metrics, slopes)
    write_provenance(
        output_prefix * ".toml",
        maximum_shots,
        replicates,
        times,
        backend,
        exact_metrics,
        slopes,
        rows,
    )
    checkpoint_path = output_prefix * ".checkpoint.tsv"
    isfile(checkpoint_path) && rm(checkpoint_path)
    final = last(summaries)
    println(
        "Final PSD means: h=$(round(final.projected_field_mean,digits=4)), J=$(round(final.projected_coupling_mean,digits=4)), gamma=$(round(final.projected_dephasing_mean,digits=4)), kappa=$(round(final.projected_damping_mean,digits=4))",
    )
    println(
        "Observed PSD slopes: parameter=$(round(slopes.parameter,digits=3)), canonical=$(round(slopes.canonical,digits=3))",
    )
    println(
        "Wrote $(output_prefix).tsv, $(output_prefix)_summary.tsv, $(output_prefix).svg, and $(output_prefix).toml",
    )
end

if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    main()
end
