# Shared helpers for run_lindblad_experiment.jl and the analysis drivers.
# Start with a public driver; this file defines helpers and has no CLI of its own.
# Scientific settings are read from TOML, rather than edited inside these helpers.
# Reading order: configuration and model -> design -> frozen-run provenance ->
# error metrics and projection -> output helpers -> streaming analysis.

# Shared experiment construction, projection, and reporting.
# Numerical routines are retained from the original production driver.

using LearningLindbladian
using LinearAlgebra
using SHA
using TOML
using UUIDs

const LL = LearningLindbladian

# ---------------------------------------------------------------------------
# Configuration paths, seeds, and fingerprints
# ---------------------------------------------------------------------------
function config_directory(config_path, configured)
    return isabspath(configured) ? configured :
           normpath(joinpath(dirname(config_path), "..", configured))
end

function root_seed(value)
    text = lowercase(String(value))
    startswith(text, "0x") && (text = text[3:end])
    return parse(UInt64, text, base = 16)
end

function configuration_digest(configuration)
    io = IOBuffer()
    TOML.print(io, configuration; sorted = true)
    return bytes2hex(SHA.sha256(take!(io)))
end

# ---------------------------------------------------------------------------
# Geometry and deterministic heterogeneous coefficients
# ---------------------------------------------------------------------------
function ring_edges(nqubits::Int, boundary::String)
    edges = [[site, site + 1] for site = 1:(nqubits-1)]
    if boundary == "periodic"
        nqubits >= 3 || error("a periodic ring requires at least three qubits")
        push!(edges, [1, nqubits])
    elseif boundary != "open"
        error("boundary must be open or periodic")
    end
    return edges
end

function square_grid_edges(side_length::Int)
    side_length >= 2 || error("a square grid side length must be at least two")
    site(row, column) = (row - 1) * side_length + column
    edges = Vector{Vector{Int}}()
    for row = 1:side_length, column = 1:side_length
        column < side_length && push!(edges, [site(row, column), site(row, column + 1)])
        row < side_length && push!(edges, [site(row, column), site(row + 1, column)])
    end
    return edges
end

function _hashed_unit_interval(
    seed::AbstractString,
    family::AbstractString,
    coordinates::Integer...,
)
    digest = SHA.sha256(
        codeunits(
            string(
                "LearningLindbladian/grid-coefficients/v1|",
                seed,
                '|',
                family,
                '|',
                join(coordinates, ','),
            ),
        ),
    )
    bits = UInt64(0)
    for byte in view(digest, 1:8)
        bits = (bits << 8) | UInt64(byte)
    end
    return Float64(bits >> 11) / Float64(UInt64(1) << 53)
end

function _model_coefficient(
    values,
    scalar_key::String,
    range_key::String,
    family::String,
    coordinates::Integer...,
)
    if haskey(values, range_key)
        range = Float64[values[range_key]...]
        length(range) == 2 || error("model.$range_key must contain [minimum, maximum]")
        all(isfinite, range) && range[1] <= range[2] ||
            error("model.$range_key must be a finite ordered interval")
        seed = String(get(values, "coefficient_seed", "grid-heterogeneous-v1"))
        unit = _hashed_unit_interval(seed, family, coordinates...)
        return range[1] + (range[2] - range[1]) * unit
    end
    haskey(values, scalar_key) || error("model must define either $scalar_key or $range_key")
    coefficient = Float64(values[scalar_key])
    isfinite(coefficient) || error("model.$scalar_key must be finite")
    return coefficient
end

function _configured_edges(values, key::String, geometry_edges)
    haskey(values, key) || return [copy(edge) for edge in geometry_edges]
    geometry_by_key = Dict(Tuple(sort(Int[edge...])) => copy(edge) for edge in geometry_edges)
    selected = Vector{Vector{Int}}()
    seen = Set{Tuple{Int,Int}}()
    for raw_edge in values[key]
        edge = Int[raw_edge...]
        length(edge) == 2 || error("model.$key entries must contain two sites")
        edge[1] != edge[2] || error("model.$key cannot contain self-edges")
        edge_key = Tuple(sort(edge))
        haskey(geometry_by_key, edge_key) ||
            error("model.$key contains a non-edge of the configured geometry: $edge")
        edge_key in seen && error("model.$key contains a duplicate edge: $edge")
        push!(seen, edge_key)
        push!(selected, copy(geometry_by_key[edge_key]))
    end
    return selected
end

function _configured_signs(values, key::String, count::Int)
    haskey(values, key) || return ones(Float64, count)
    signs = Float64[values[key]...]
    length(signs) == count || error("model.$key must contain $count signs")
    all(sign -> sign == -1.0 || sign == 1.0, signs) ||
        error("model.$key entries must be exactly -1 or +1")
    return signs
end

_edge_key(edge) = Tuple(sort(Int[edge...]))

# ---------------------------------------------------------------------------
# Resolve the configured physical model
# ---------------------------------------------------------------------------
function model_components(configuration)
    values = configuration["model"]
    n = Int(values["nqubits"])
    n > 0 || error("model.nqubits must be positive")
    geometry = String(get(values, "geometry", "ring"))
    site_coordinates = Tuple{Vararg{Int}}[]
    geometry_edges = Vector{Vector{Int}}()
    if geometry == "ring"
        geometry_edges = ring_edges(n, String(values["boundary"]))
        append!(site_coordinates, [(site,) for site = 1:n])
    elseif geometry == "square_open"
        side = Int(values["side_length"])
        side^2 == n || error("square-grid nqubits must equal side_length^2")
        geometry_edges = square_grid_edges(side)
        append!(
            site_coordinates,
            [(div(site - 1, side) + 1, mod(site - 1, side) + 1) for site = 1:n],
        )
    else
        error("model.geometry must be ring or square_open")
    end

    hamiltonian_edges = _configured_edges(values, "hamiltonian_edges", geometry_edges)
    dephasing_edges = _configured_edges(values, "dephasing_edges", geometry_edges)
    active_edge_keys = union(
        Set(_edge_key(edge) for edge in hamiltonian_edges),
        Set(_edge_key(edge) for edge in dephasing_edges),
    )
    support_edges = [copy(edge) for edge in geometry_edges if _edge_key(edge) in active_edge_keys]
    field_signs = _configured_signs(values, "field_signs", n)
    coupling_signs = _configured_signs(values, "coupling_signs", length(hamiltonian_edges))

    fields = Float64[
        field_signs[site] *
        _model_coefficient(values, "field", "field_range", "field", coordinates...) for
        (site, coordinates) in enumerate(site_coordinates)
    ]
    damping = Float64[
        _model_coefficient(
            values,
            "onsite_amplitude_damping",
            "onsite_amplitude_damping_range",
            "onsite_damping",
            coordinates...,
        ) for coordinates in site_coordinates
    ]
    couplings = Float64[]
    dephasing = Float64[]
    for (edge_index, edge) in enumerate(hamiltonian_edges)
        coordinates = (site_coordinates[edge[1]]..., site_coordinates[edge[2]]...)
        push!(
            couplings,
            coupling_signs[edge_index] *
            _model_coefficient(values, "coupling", "coupling_range", "coupling", coordinates...),
        )
    end
    for edge in dephasing_edges
        coordinates = (site_coordinates[edge[1]]..., site_coordinates[edge[2]]...)
        push!(
            dephasing,
            _model_coefficient(
                values,
                "bond_dephasing",
                "bond_dephasing_range",
                "bond_dephasing",
                coordinates...,
            ),
        )
    end
    all(>=(0), damping) || error("onsite amplitude-damping rates must be nonnegative")
    all(>=(0), dephasing) || error("bond-dephasing rates must be nonnegative")

    local_strength = [2abs(fields[site]) + sqrt(2.0) * damping[site] for site = 1:n]
    for (edge_index, edge) in enumerate(hamiltonian_edges), site in edge
        local_strength[site] += 2abs(couplings[edge_index])
    end
    for (edge_index, edge) in enumerate(dephasing_edges), site in edge
        local_strength[site] += 2dephasing[edge_index]
    end
    return (;
        nqubits = n,
        geometry,
        geometry_edges,
        hamiltonian_edges,
        dephasing_edges,
        support_edges,
        edges = support_edges,
        site_coordinates,
        field_signs,
        coupling_signs,
        fields,
        couplings,
        dephasing,
        damping,
        safe_strength_bound = maximum(local_strength),
    )
end

# ---------------------------------------------------------------------------
# Build the simulatable model and synthetic truth
# ---------------------------------------------------------------------------
function build_model(configuration)
    components = model_components(configuration)
    n = components.nqubits
    hamiltonian = AbstractLocalOperator[]
    truth_h = Dict{PauliWord,Float64}()
    truth_G = Dict{PauliPair,ComplexF64}()
    for site = 1:n
        word = PauliWord([site], "X")
        push!(hamiltonian, PauliLocalOperator([site], [PauliTerm(components.fields[site], word)]))
        truth_h[word] = components.fields[site]
    end
    jumps = LocalJump[]
    for (edge_index, edge) in enumerate(components.hamiltonian_edges)
        word = PauliWord(edge, "ZZ")
        push!(
            hamiltonian,
            PauliLocalOperator(edge, [PauliTerm(components.couplings[edge_index], word)]),
        )
        truth_h[word] = components.couplings[edge_index]
    end
    for (jump_id, edge) in enumerate(components.dephasing_edges)
        word = PauliWord(edge, "ZZ")
        push!(
            jumps,
            LocalJump(
                PauliLocalOperator(edge, [PauliTerm(1.0, word)]);
                rate = components.dephasing[jump_id],
                id = jump_id,
            ),
        )
        truth_G[(word, word)] = components.dephasing[jump_id]
    end
    for site = 1:n
        x = PauliWord([site], "X")
        y = PauliWord([site], "Y")
        lowering = PauliLocalOperator([site], [PauliTerm(0.5, x), PauliTerm(0.5im, y)])
        push!(
            jumps,
            LocalJump(
                lowering;
                rate = components.damping[site],
                id = length(components.dephasing_edges) + site,
            ),
        )
        truth_G[(x, x)] = components.damping[site] / 4
        truth_G[(x, y)] = -im * components.damping[site] / 4
        truth_G[(y, x)] = im * components.damping[site] / 4
        truth_G[(y, y)] = components.damping[site] / 4
    end
    return LocalLindbladian(n; hamiltonian = hamiltonian, jumps = jumps),
    truth_h,
    truth_G,
    components.support_edges
end

# ---------------------------------------------------------------------------
# Compile the declared model-family support
# ---------------------------------------------------------------------------
function model_family_chi_support(nqubits::Int, locality::Int, hamiltonian_edges, dephasing_edges)
    hamiltonian_words = PauliWord[
        (PauliWord([site], "X") for site = 1:nqubits)...,
        (PauliWord(edge, "ZZ") for edge in hamiltonian_edges)...,
    ]
    dissipative_pairs = PauliPair[]
    for edge in dephasing_edges
        word = PauliWord(edge, "ZZ")
        push!(dissipative_pairs, (word, word))
    end
    for site = 1:nqubits
        x = PauliWord([site], "X")
        y = PauliWord([site], "Y")
        append!(dissipative_pairs, [(x, x), (x, y), (y, x), (y, y)])
    end
    return chi_candidate_support(nqubits, locality, hamiltonian_words, dissipative_pairs)
end

model_family_chi_support(nqubits::Int, locality::Int, edges) =
    model_family_chi_support(nqubits, locality, edges, edges)

# ---------------------------------------------------------------------------
# Simulation backend and sampling design
# ---------------------------------------------------------------------------
function build_backend(configuration)
    values = configuration["backend"]
    return QuantumOpticsBackend(
        reltol = Float64(values["reltol"]),
        abstol = Float64(values["abstol"]),
        expansion_tolerance = Float64(values["expansion_tolerance"]),
        precompute_effective_hamiltonian = Bool(
            get(values, "precompute_effective_hamiltonian", false),
        ),
    )
end

function build_design(configuration, model_values = configuration["model"])
    design_values = configuration["design"]
    locality = Int(design_values["locality"])
    locality == 2 || error("the production runner is intentionally k=2")
    alpha_bar = Float64(design_values["alpha_bar"])
    _ = model_values
    safe_bound = model_components(configuration).safe_strength_bound
    alpha_bar + 10eps(alpha_bar) >= safe_bound ||
        error("alpha_bar=$alpha_bar is below the recorded triangle bound $safe_bound")
    horizon = paper_time_horizon(alpha_bar, locality)
    times = chebyshev_lobatto_times(horizon, Int(design_values["number_of_times"]))
    counts = [
        iszero(time) ? Int(design_values["shots_at_zero"]) :
        Int(design_values["shots_per_positive_time"]) for time in times
    ]
    return ProcessShadowDesign(times, counts), locality, safe_bound
end

# ---------------------------------------------------------------------------
# Validate scientific configuration and optional structure promises
# ---------------------------------------------------------------------------
function validate_configuration(configuration)
    all(
        haskey(configuration, section) for
        section in ("run", "model", "design", "backend", "learning", "projection")
    ) || error("config must define run, model, design, backend, learning, and projection")
    model, truth_h, truth_G, _ = build_model(configuration)
    max_locality(model) <= 2 || error("configured model exceeds k=2")
    build_backend(configuration)
    design, locality, _ = build_design(configuration, configuration["model"])
    learning = configuration["learning"]
    String(learning["regression"]) == "empirical_chebyshev" ||
        error("only empirical_chebyshev regression is implemented")
    String(learning["query_mode"]) in ("full", "hypergraph", "model_family", "truth_support") ||
        error("learning.query_mode must be full, hypergraph, model_family, or truth_support")
    degree = Int(learning["degree"])
    1 <= degree < length(design.times) || error("learning.degree must lie in 1:(number_of_times-1)")
    groups = Int(learning["groups"])
    groups > 0 || error("learning.groups must be positive")
    checkpoints = sort!(unique!(Int[learning["shot_checkpoints"]...]))
    !isempty(checkpoints) && all(>(0), checkpoints) ||
        error("learning.shot_checkpoints must be positive and nonempty")
    positive_counts = design.shots_per_time[.!iszero.(design.times)]
    !isempty(positive_counts) && all(==(first(positive_counts)), positive_counts) ||
        error("all positive times must have the same shot allocation")
    last(checkpoints) == first(positive_counts) ||
        error("the final checkpoint must equal shots_per_positive_time")
    first(checkpoints) >= groups || error("the first shot checkpoint must populate every MoM group")
    Bool(learning["exact_zero"]) ||
        design.shots_per_time[findfirst(iszero, design.times)] >= groups ||
        error("shots_at_zero must populate every MoM group when exact_zero=false")
    accuracy = Float64(learning["accuracy_target_linf"])
    isfinite(accuracy) && accuracy > 0 ||
        error("learning.accuracy_target_linf must be finite and positive")
    accuracy_metric = String(get(learning, "accuracy_metric", "canonical_hG"))
    accuracy_metric in ("canonical_hG", "physical_parameters_and_canonical_nuisance") || error(
        "learning.accuracy_metric must be canonical_hG or physical_parameters_and_canonical_nuisance",
    )
    accuracy_metric == "physical_parameters_and_canonical_nuisance" &&
        accuracy >= zero_generator_recovery_error(configuration) &&
        error("the recovery target must be smaller than the zero-generator baseline")
    midpoint_baseline = interval_midpoint_recovery_error(configuration)
    accuracy_metric == "physical_parameters_and_canonical_nuisance" &&
        !isnothing(midpoint_baseline) &&
        accuracy >= midpoint_baseline &&
        error("the recovery target must be smaller than the no-data interval-midpoint baseline")
    projection = configuration["projection"]
    Bool(projection["enabled"]) || error("the production runner requires physical projection")
    projection_method = String(get(projection, "method", "local_psd"))
    projection_method in ("local_psd", "model_family") ||
        error("projection.method must be local_psd or model_family")
    projection_method == "model_family" &&
        String(learning["query_mode"]) != "model_family" &&
        error("model-family projection requires learning.query_mode=model_family")
    String(projection["region_mode"]) in ("all", "hypergraph") ||
        error("projection.region_mode must be all or hypergraph")
    solver_tolerance = Float64(projection["solver_tolerance"])
    isfinite(solver_tolerance) && solver_tolerance > 0 ||
        error("projection.solver_tolerance must be finite and positive")
    rank_tolerance = Float64(projection["rank_tolerance"])
    isfinite(rank_tolerance) && rank_tolerance >= 0 ||
        error("projection.rank_tolerance must be finite and nonnegative")
    Bool(projection["refine"])
    run = configuration["run"]
    Int(run["replicates"]) > 0 || error("run.replicates must be positive")
    Int(run["chunk_size"]) > 0 || error("run.chunk_size must be positive")
    root_seed(run["root_seed"])
    if haskey(configuration, "structure")
        structure = configuration["structure"]
        threshold = Float64(structure["threshold"])
        margin = Float64(structure["margin"])
        amplification = Int(structure["amplification_bound"])
        tail = Float64(structure["tail_bound"])
        isfinite(threshold) && threshold > 0 ||
            error("structure.threshold must be finite and positive")
        isfinite(margin) && 0 < margin < threshold ||
            error("structure.margin must lie strictly between zero and threshold")
        amplification >= 1 || error("structure.amplification_bound must be at least one")
        isfinite(tail) && tail >= 0 || error("structure.tail_bound must be finite and nonnegative")
        amplification * tail <= margin / 2 ||
            error("the declared structure tail exceeds half the margin budget")
        chi_all, _, trace_residual = LL._canonical_chi(truth_h, truth_G)
        trace_residual <= 1e-12 || error("configured truth is not trace preserving")
        identity_pair = (PauliWord(), PauliWord())
        truth_chi = Dict(
            pair => value for
            (pair, value) in chi_all if pair != identity_pair && abs(value) > 1e-12
        )
        isempty(truth_chi) && error("structure learning requires nonzero truth support")
        minimum(abs, values(truth_chi)) > threshold + margin ||
            error("the configured nonzero chi coefficients violate the structure gap")
        exact_plan = supplied_support_plan(
            model.nqubits,
            locality,
            collect(keys(truth_chi));
            support_origin = :oracle_truth,
            selection_fingerprint = "configuration-validation",
        )
        BigInt(amplification) >= exact_plan.amplification ||
            error("structure.amplification_bound is below the exact-support bound")
        if haskey(structure, "expected_support_count")
            Int(structure["expected_support_count"]) == length(truth_chi) ||
                error("structure.expected_support_count does not match the truth")
        end
        haskey(structure, "promise") &&
            isempty(strip(String(structure["promise"]))) &&
            error("structure.promise cannot be empty")
    end
    locality == 2 || error("production runner requires locality two")
    return true
end

# ---------------------------------------------------------------------------
# Immutable run manifests and shard selection
# ---------------------------------------------------------------------------
function manifest_for_config(configuration, config_path; existing = nothing)
    model, _, _, _ = build_model(configuration)
    backend = build_backend(configuration)
    design, locality, _ = build_design(configuration, configuration["model"])
    run_values = configuration["run"]
    replicates = 1:Int(run_values["replicates"])
    identifier = isnothing(existing) ? uuid4() : existing.run_id
    manifest = create_run_manifest(
        model,
        design;
        locality = locality,
        root_seed = root_seed(run_values["root_seed"]),
        replicates = replicates,
        chunk_size = Int(run_values["chunk_size"]),
        backend = backend,
        run_id = identifier,
        repository = normpath(joinpath(@__DIR__, "..")),
        require_clean = true,
        command = copy(ARGS),
    )
    return manifest, model, backend
end

function selected_replicates(manifest, options)
    first_value = get(options, "--replicate-start", first(manifest.replicates))
    last_value = get(options, "--replicate-stop", last(manifest.replicates))
    first_value <= last_value || error("replicate start exceeds stop")
    values = collect(first_value:last_value)
    all(in(manifest.replicates), values) ||
        error("selected replicate range is outside the manifest")
    return values
end

selected_time_ids(manifest, options) =
    haskey(options, "--time-id") ? [options["--time-id"]] : collect(eachindex(manifest.times))

# ---------------------------------------------------------------------------
# Initialize or load a frozen run
# ---------------------------------------------------------------------------
function initialize(configuration, config_path, run_directory)
    path = joinpath(run_directory, "manifest.toml")
    existing = isfile(path) ? read_run_manifest(path) : nothing
    manifest, _, _ = manifest_for_config(configuration, config_path; existing = existing)
    if !isnothing(existing)
        existing.config_hash == manifest.config_hash ||
            error("existing run directory has a different scientific configuration")
        frozen_path = joinpath(run_directory, "input_config.toml")
        isfile(frozen_path) || error("existing run has no frozen input config")
        configuration_digest(TOML.parsefile(frozen_path)) == configuration_digest(configuration) ||
            error("current config differs from the frozen production config")
        println("Run already initialized: $path")
    else
        write_run_manifest(path, manifest)
        mkpath(joinpath(run_directory, "analysis"))
        mkpath(joinpath(run_directory, "logs"))
        cp(config_path, joinpath(run_directory, "input_config.toml"); force = false)
        println("Initialized run $(manifest.run_id) at $run_directory")
    end
    total = sum(manifest.shots_per_time) * length(manifest.replicates)
    println("Planned process-shadow shots: $total")
    println("Configuration hash: $(manifest.config_hash)")
end

function load_frozen(configuration, config_path, run_directory)
    manifest_path = joinpath(run_directory, "manifest.toml")
    isfile(manifest_path) || error("run is not initialized; execute init first")
    manifest = read_run_manifest(manifest_path)
    candidate, model, backend = manifest_for_config(configuration, config_path; existing = manifest)
    candidate.config_hash == manifest.config_hash ||
        error("current config does not match the frozen run manifest")
    frozen_path = joinpath(run_directory, "input_config.toml")
    isfile(frozen_path) || error("run is missing its frozen input config")
    configuration_digest(TOML.parsefile(frozen_path)) == configuration_digest(configuration) ||
        error("current config differs from the frozen production config")
    assert_runtime_provenance(manifest; repository = normpath(joinpath(@__DIR__, "..")))
    return manifest, model, backend
end

# ---------------------------------------------------------------------------
# Recovery error metrics and no-data baselines
# ---------------------------------------------------------------------------
function coefficient_errors(estimate, truth_h, truth_G)
    h_keys = union(keys(estimate.hamiltonian), keys(truth_h))
    g_keys = union(keys(estimate.dissipative), keys(truth_G))
    h_max =
        maximum(abs(get(estimate.hamiltonian, key, 0.0) - get(truth_h, key, 0.0)) for key in h_keys)
    g_max = maximum(
        abs(get(estimate.dissipative, key, 0.0 + 0.0im) - get(truth_G, key, 0.0 + 0.0im)) for
        key in g_keys
    )
    return h_max, g_max
end

function physical_parameter_errors(estimate, components)
    field_error = 0.0
    coupling_error = 0.0
    dephasing_error = 0.0
    damping_error = 0.0
    for site = 1:components.nqubits
        x = PauliWord([site], "X")
        y = PauliWord([site], "Y")
        field_error =
            max(field_error, abs(get(estimate.hamiltonian, x, 0.0) - components.fields[site]))
        damping_estimates = (
            4real(get(estimate.dissipative, (x, x), 0.0 + 0.0im)),
            4real(get(estimate.dissipative, (y, y), 0.0 + 0.0im)),
            -4imag(get(estimate.dissipative, (x, y), 0.0 + 0.0im)),
            4imag(get(estimate.dissipative, (y, x), 0.0 + 0.0im)),
        )
        damping_error = max(
            damping_error,
            maximum(abs(value - components.damping[site]) for value in damping_estimates),
        )
    end
    for (edge_index, edge) in enumerate(components.hamiltonian_edges)
        word = PauliWord(edge, "ZZ")
        coupling_error = max(
            coupling_error,
            abs(get(estimate.hamiltonian, word, 0.0) - components.couplings[edge_index]),
        )
    end
    for (edge_index, edge) in enumerate(components.dephasing_edges)
        word = PauliWord(edge, "ZZ")
        dephasing_error = max(
            dephasing_error,
            abs(
                real(get(estimate.dissipative, (word, word), 0.0 + 0.0im)) -
                components.dephasing[edge_index],
            ),
        )
    end
    return (;
        field_linf = field_error,
        coupling_linf = coupling_error,
        dephasing_linf = dephasing_error,
        damping_linf = damping_error,
        linf = max(field_error, coupling_error, dephasing_error, damping_error),
    )
end

function zero_generator_recovery_error(configuration)
    _, truth_h, truth_G, _ = build_model(configuration)
    components = model_components(configuration)
    zero = (; hamiltonian = Dict{PauliWord,Float64}(), dissipative = Dict{PauliPair,ComplexF64}())
    h_error, g_error = coefficient_errors(zero, truth_h, truth_G)
    return max(h_error, g_error, physical_parameter_errors(zero, components).linf)
end

function interval_midpoint_recovery_error(configuration)
    values = configuration["model"]
    range_keys =
        ("field_range", "coupling_range", "bond_dephasing_range", "onsite_amplitude_damping_range")
    all(haskey(values, key) for key in range_keys) || return nothing
    midpoint(key) = begin
        interval = Float64[values[key]...]
        length(interval) == 2 || error("model.$key must contain two endpoints")
        (interval[1] + interval[2]) / 2
    end
    components = model_components(configuration)
    _, truth_h, truth_G, _ = build_model(configuration)
    hamiltonian = Dict{PauliWord,Float64}()
    dissipative = Dict{PauliPair,ComplexF64}()
    field = midpoint("field_range")
    coupling = midpoint("coupling_range")
    gamma = midpoint("bond_dephasing_range")
    kappa = midpoint("onsite_amplitude_damping_range")
    for site = 1:components.nqubits
        x = PauliWord([site], "X")
        y = PauliWord([site], "Y")
        hamiltonian[x] = components.field_signs[site] * field
        dissipative[(x, x)] = kappa / 4
        dissipative[(x, y)] = -im * kappa / 4
        dissipative[(y, x)] = im * kappa / 4
        dissipative[(y, y)] = kappa / 4
    end
    for (edge_index, edge) in enumerate(components.hamiltonian_edges)
        word = PauliWord(edge, "ZZ")
        hamiltonian[word] = components.coupling_signs[edge_index] * coupling
    end
    for edge in components.dephasing_edges
        word = PauliWord(edge, "ZZ")
        dissipative[(word, word)] = gamma
    end
    midpoint_estimate = (; hamiltonian, dissipative)
    h_error, g_error = coefficient_errors(midpoint_estimate, truth_h, truth_G)
    return max(h_error, g_error, physical_parameter_errors(midpoint_estimate, components).linf)
end

# ---------------------------------------------------------------------------
# Projection onto the declared physical model family
# ---------------------------------------------------------------------------
struct ModelFamilyProjectionResult
    hamiltonian::Dict{PauliWord,Float64}
    dissipative::Dict{PauliPair,ComplexF64}
    model::LocalLindbladian
    fields::Vector{Float64}
    couplings::Vector{Float64}
    dephasing::Vector{Float64}
    damping::Vector{Float64}
end

"""
Least-squares projection onto the declared heterogeneous TFIM + bond
dephasing + onsite amplitude-damping family. Nonnegative dissipative rates
make the returned generator GKSL by construction; no coefficients are pooled
across sites or edges.
"""
function project_to_model_family(estimate, components)
    fields = Float64[]
    couplings = Float64[]
    dephasing = Float64[]
    damping = Float64[]
    hamiltonian = Dict{PauliWord,Float64}()
    dissipative = Dict{PauliPair,ComplexF64}()
    hamiltonian_terms = AbstractLocalOperator[]
    jumps = LocalJump[]
    for site = 1:components.nqubits
        x = PauliWord([site], "X")
        y = PauliWord([site], "Y")
        field = get(estimate.hamiltonian, x, 0.0)
        kappa = max(
            0.0,
            real(get(estimate.dissipative, (x, x), 0.0 + 0.0im)) +
            real(get(estimate.dissipative, (y, y), 0.0 + 0.0im)) -
            imag(get(estimate.dissipative, (x, y), 0.0 + 0.0im)) +
            imag(get(estimate.dissipative, (y, x), 0.0 + 0.0im)),
        )
        isfinite(field) && isfinite(kappa) ||
            error("model-family projection produced a nonfinite onsite coefficient")
        push!(fields, field)
        push!(damping, kappa)
        hamiltonian[x] = field
        push!(hamiltonian_terms, PauliLocalOperator([site], [PauliTerm(field, x)]))
        dissipative[(x, x)] = kappa / 4
        dissipative[(x, y)] = -im * kappa / 4
        dissipative[(y, x)] = im * kappa / 4
        dissipative[(y, y)] = kappa / 4
    end
    for (edge_index, edge) in enumerate(components.hamiltonian_edges)
        word = PauliWord(edge, "ZZ")
        coupling = get(estimate.hamiltonian, word, 0.0)
        isfinite(coupling) || error("model-family projection produced a nonfinite bond coefficient")
        push!(couplings, coupling)
        hamiltonian[word] = coupling
        push!(hamiltonian_terms, PauliLocalOperator(edge, [PauliTerm(coupling, word)]))
    end
    for (edge_index, edge) in enumerate(components.dephasing_edges)
        word = PauliWord(edge, "ZZ")
        gamma = max(0.0, real(get(estimate.dissipative, (word, word), 0.0 + 0.0im)))
        isfinite(gamma) || error("model-family projection produced a nonfinite bond coefficient")
        push!(dephasing, gamma)
        dissipative[(word, word)] = gamma
        push!(
            jumps,
            LocalJump(
                PauliLocalOperator(edge, [PauliTerm(1.0, word)]);
                rate = gamma,
                id = edge_index,
            ),
        )
    end
    for site = 1:components.nqubits
        x = PauliWord([site], "X")
        y = PauliWord([site], "Y")
        push!(
            jumps,
            LocalJump(
                PauliLocalOperator([site], [PauliTerm(0.5, x), PauliTerm(0.5im, y)]);
                rate = damping[site],
                id = length(components.dephasing_edges) + site,
            ),
        )
    end
    model = LocalLindbladian(components.nqubits; hamiltonian = hamiltonian_terms, jumps = jumps)
    return ModelFamilyProjectionResult(
        hamiltonian,
        dissipative,
        model,
        fields,
        couplings,
        dephasing,
        damping,
    )
end

# ---------------------------------------------------------------------------
# Physicality and strength diagnostics
# ---------------------------------------------------------------------------
function _model_dissipative_coefficients(model::LocalLindbladian)
    coefficients = Dict{PauliPair,ComplexF64}()
    for jump in model.jumps
        jump.operator isa PauliLocalOperator ||
            error("model-family projection emitted a non-Pauli jump")
        for left in jump.operator.terms, right in jump.operator.terms
            pair = (left.word, right.word)
            coefficients[pair] =
                get(coefficients, pair, 0.0 + 0.0im) +
                jump.rate * left.coefficient * conj(right.coefficient)
        end
    end
    return coefficients
end

function _model_family_strength_bound(projected::ModelFamilyProjectionResult, components)
    local_strength = [
        2 * abs(projected.fields[site]) + sqrt(2.0) * projected.damping[site] for
        site = 1:components.nqubits
    ]
    for (edge_index, edge) in enumerate(components.hamiltonian_edges), site in edge
        local_strength[site] += 2 * abs(projected.couplings[edge_index])
    end
    for (edge_index, edge) in enumerate(components.dephasing_edges), site in edge
        local_strength[site] += 2 * projected.dephasing[edge_index]
    end
    return maximum(local_strength)
end

function _model_family_diagnostics(raw, projected::ModelFamilyProjectionResult, components)
    reconstructed = _model_dissipative_coefficients(projected.model)
    keys_to_check = union(keys(reconstructed), keys(projected.dissipative))
    reconstruction_residual =
        isempty(keys_to_check) ? 0.0 :
        maximum(
            abs(
                get(reconstructed, pair, 0.0 + 0.0im) -
                get(projected.dissipative, pair, 0.0 + 0.0im),
            ) for pair in keys_to_check
        )
    h_keys = union(keys(raw.hamiltonian), keys(projected.hamiltonian))
    g_keys = union(keys(raw.dissipative), keys(projected.dissipative))
    correction_l2 = sqrt(
        sum(
            abs2(get(projected.hamiltonian, word, 0.0) - get(raw.hamiltonian, word, 0.0)) for
            word in h_keys;
            init = 0.0,
        ) + sum(
            abs2(
                get(projected.dissipative, pair, 0.0 + 0.0im) -
                get(raw.dissipative, pair, 0.0 + 0.0im),
            ) for pair in g_keys;
            init = 0.0,
        ),
    )
    ready =
        max_locality(projected.model) <= 2 &&
        all(isfinite, values(projected.hamiltonian)) &&
        all(
            value -> isfinite(real(value)) && isfinite(imag(value)),
            values(projected.dissipative),
        ) &&
        all(>=(0.0), projected.dephasing) &&
        all(>=(0.0), projected.damping) &&
        reconstruction_residual <= 1e-12
    return (;
        ready,
        eta = NaN,
        correction_l2,
        strength_bound = _model_family_strength_bound(projected, components),
        minimum_eigenvalue = 0.0,
        trace_preservation_residual = 0.0,
        model_reconstruction_residual = reconstruction_residual,
        termination_status = "ANALYTIC_MODEL_FAMILY",
        primal_status = "EXACT",
        refinement_status = "NOT_RUN",
        refinement_used = false,
    )
end

# ---------------------------------------------------------------------------
# Coordinate labels and atomic table output
# ---------------------------------------------------------------------------
word_label(word::PauliWord) =
    isempty(word.sites) ? "I" :
    join(
        (
            string(Char(axis == X_AXIS ? 'X' : axis == Y_AXIS ? 'Y' : 'Z'), site) for
            (site, axis) in zip(word.sites, word.axes)
        ),
        " ",
    )

function atomic_text(writer::Function, path::AbstractString)
    mkpath(dirname(path))
    temporary, io = mktemp(dirname(path))
    close(io)
    try
        open(temporary, "w") do output
            writer(output)
        end
        mv(temporary, path; force = true)
    catch
        isfile(temporary) && rm(temporary; force = true)
        rethrow()
    end
end

function write_coordinate_table(path, raw, projected, truth_h, truth_G)
    atomic_text(path) do io
        println(
            io,
            "kind\tleft\tright\ttruth_re\ttruth_im\traw_re\traw_im\tprojected_re\tprojected_im",
        )
        h_keys = sort!(
            collect(union(keys(raw.hamiltonian), keys(projected.hamiltonian), keys(truth_h)));
            by = word -> (word.sites, word.axes),
        )
        for word in h_keys
            truth = get(truth_h, word, 0.0)
            before = get(raw.hamiltonian, word, 0.0)
            after = get(projected.hamiltonian, word, 0.0)
            println(io, "h\t$(word_label(word))\tI\t$truth\t0.0\t$before\t0.0\t$after\t0.0")
        end
        g_keys = sort!(
            collect(union(keys(raw.dissipative), keys(projected.dissipative), keys(truth_G)));
            by = pair -> (pair[1].sites, pair[1].axes, pair[2].sites, pair[2].axes),
        )
        for pair in g_keys
            truth = get(truth_G, pair, 0.0 + 0.0im)
            before = get(raw.dissipative, pair, 0.0 + 0.0im)
            after = get(projected.dissipative, pair, 0.0 + 0.0im)
            println(
                io,
                "G\t$(word_label(pair[1]))\t$(word_label(pair[2]))\t$(real(truth))\t$(imag(truth))\t$(real(before))\t$(imag(before))\t$(real(after))\t$(imag(after))",
            )
        end
    end
    atomic_text(string(path, ".sha256")) do io
        println(io, bytes2hex(open(SHA.sha256, path)))
    end
end

# ---------------------------------------------------------------------------
# Nested checkpoints and replicate summary statistics
# ---------------------------------------------------------------------------
function learning_checkpoints(configuration, manifest)
    values = sort!(unique!(Int[configuration["learning"]["shot_checkpoints"]...]))
    isempty(values) && error("learning.shot_checkpoints cannot be empty")
    all(>(0), values) || error("shot checkpoints must be positive")
    positive_counts = [
        manifest.shots_per_time[index] for
        index in eachindex(manifest.times) if !iszero(manifest.times[index])
    ]
    isempty(positive_counts) && error("the learning design needs a positive time")
    maximum(values) == minimum(positive_counts) == maximum(positive_counts) ||
        error("the final checkpoint must equal the common positive-time allocation")
    return values
end

function _mean_sem(values)
    n = length(values)
    n > 0 || error("cannot summarize an empty sample")
    mean_value = sum(values) / n
    sem = n == 1 ? NaN : sqrt(sum((value - mean_value)^2 for value in values) / (n - 1) / n)
    return mean_value, sem
end

function _aggregate_rows(summary_rows)
    aggregate = NamedTuple[]
    for checkpoint in sort!(unique(row.shots_per_positive_time for row in summary_rows))
        rows = [row for row in summary_rows if row.shots_per_positive_time == checkpoint]
        raw_errors = [row.raw_selected_linf for row in rows]
        projected_errors = [row.projected_selected_linf for row in rows]
        raw_mean, raw_sem = _mean_sem(raw_errors)
        projected_mean, projected_sem = _mean_sem(projected_errors)
        push!(
            aggregate,
            (;
                shots_per_positive_time = checkpoint,
                replicates = length(rows),
                total_shots_per_replicate = only(unique(row.total_shots for row in rows)),
                raw_linf_mean = raw_mean,
                raw_linf_sem = raw_sem,
                projected_linf_mean = projected_mean,
                projected_linf_sem = projected_sem,
                physicality_gate_fraction = count(row -> row.physicality_gate, rows) / length(rows),
                oracle_accuracy_target_fraction = count(
                    row -> row.oracle_accuracy_target_met,
                    rows,
                ) / length(rows),
            ),
        )
    end
    return aggregate
end

function _loglog_slope(rows, field::Symbol)
    usable = [row for row in rows if getproperty(row, field) > 0]
    length(usable) >= 2 || return NaN
    x = log.(Float64[row.shots_per_positive_time for row in usable])
    y = log.(Float64[getproperty(row, field) for row in usable])
    x_mean = sum(x) / length(x)
    y_mean = sum(y) / length(y)
    denominator = sum((value - x_mean)^2 for value in x)
    iszero(denominator) && return NaN
    return sum((x[index] - x_mean) * (y[index] - y_mean) for index in eachindex(x)) / denominator
end

# ---------------------------------------------------------------------------
# Physicality gate and generic table writing
# ---------------------------------------------------------------------------
function _physicality_ready(projected, refine::Bool)
    first_stage =
        projected.projection_termination_status == "OPTIMAL" &&
        projected.projection_primal_status == "FEASIBLE_POINT"
    second_stage =
        refine ? projected.refinement_used : projected.refinement_termination_status == "NOT_RUN"
    return first_stage &&
           second_stage &&
           projected.minimum_projected_block_eigenvalue >= -1e-8 &&
           projected.trace_preservation_residual <= 1e-8 &&
           projected.model_dissipative_reconstruction_residual <= 1e-8 &&
           projected.trace_budget_violation <= 1e-10
end

function _write_named_rows(path, rows)
    isempty(rows) && error("cannot write an empty table")
    atomic_text(path) do io
        columns = propertynames(first(rows))
        println(io, join(columns, '\t'))
        for row in rows
            println(io, join((getproperty(row, column) for column in columns), '\t'))
        end
    end
end

# ---------------------------------------------------------------------------
# Render a single-run scaling figure
# ---------------------------------------------------------------------------
function write_scaling_svg(
    path,
    aggregate_rows;
    projected_label::AbstractString = "local-PSD projected",
)
    width, height = 840.0, 540.0
    left, right, top, bottom = 92.0, 28.0, 54.0, 78.0
    plot_width = width - left - right
    plot_height = height - top - bottom
    x_values = log10.(Float64[row.shots_per_positive_time for row in aggregate_rows])
    raw_values = Float64[row.raw_linf_mean for row in aggregate_rows]
    projected_values = Float64[row.projected_linf_mean for row in aggregate_rows]
    positive_values = filter(>(0), vcat(raw_values, projected_values))
    plot_floor =
        isempty(positive_values) ? eps(Float64) : max(eps(Float64), minimum(positive_values) * 1e-6)
    raw_plot_values = max.(raw_values, plot_floor)
    projected_plot_values = max.(projected_values, plot_floor)
    reference_values =
        raw_plot_values[1] .* sqrt.(
            first(row.shots_per_positive_time for row in aggregate_rows) ./
            Float64[row.shots_per_positive_time for row in aggregate_rows],
        )
    y_candidates = vcat(raw_plot_values, projected_plot_values, reference_values)
    for row in aggregate_rows
        isfinite(row.raw_linf_sem) && push!(
            y_candidates,
            max(plot_floor, row.raw_linf_mean - row.raw_linf_sem),
            max(plot_floor, row.raw_linf_mean + row.raw_linf_sem),
        )
        isfinite(row.projected_linf_sem) && push!(
            y_candidates,
            max(plot_floor, row.projected_linf_mean - row.projected_linf_sem),
            max(plot_floor, row.projected_linf_mean + row.projected_linf_sem),
        )
    end
    y_logs = log10.(y_candidates)
    x_min, x_max = extrema(x_values)
    y_min, y_max = extrema(y_logs)
    x_max == x_min && (x_min -= 0.5; x_max += 0.5)
    y_max == y_min && (y_min -= 0.5; y_max += 0.5)
    y_padding = 0.08 * (y_max - y_min)
    y_min -= y_padding
    y_max += y_padding
    map_x(value) = left + (value - x_min) / (x_max - x_min) * plot_width
    map_y(value) = top + (y_max - log10(value)) / (y_max - y_min) * plot_height
    points(values) = join(
        ("$(map_x(x_values[index])),$(map_y(values[index]))" for index in eachindex(values)),
        " ",
    )
    atomic_text(path) do io
        println(
            io,
            "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"840\" height=\"540\" viewBox=\"0 0 840 540\">",
        )
        println(io, "<rect width=\"840\" height=\"540\" fill=\"white\"/>")
        println(
            io,
            "<text x=\"420\" y=\"30\" text-anchor=\"middle\" font-family=\"sans-serif\" font-size=\"20\">k=2 coefficient recovery scaling</text>",
        )
        for fraction in range(0.0, 1.0; length = 5)
            y_log = y_min + fraction * (y_max - y_min)
            y = top + (1 - fraction) * plot_height
            label = round(10.0^y_log; sigdigits = 3)
            println(
                io,
                "<line x1=\"$left\" y1=\"$y\" x2=\"$(left + plot_width)\" y2=\"$y\" stroke=\"#e5e7eb\"/>",
            )
            println(
                io,
                "<text x=\"$(left - 10)\" y=\"$(y + 4)\" text-anchor=\"end\" font-family=\"sans-serif\" font-size=\"12\">$label</text>",
            )
        end
        for (index, row) in enumerate(aggregate_rows)
            x = map_x(x_values[index])
            println(
                io,
                "<line x1=\"$x\" y1=\"$(top + plot_height)\" x2=\"$x\" y2=\"$(top + plot_height + 6)\" stroke=\"#111827\"/>",
            )
            println(
                io,
                "<text x=\"$x\" y=\"$(top + plot_height + 24)\" text-anchor=\"middle\" font-family=\"sans-serif\" font-size=\"12\">$(row.shots_per_positive_time)</text>",
            )
            for (mean_field, sem_field, color) in (
                (:raw_linf_mean, :raw_linf_sem, "#2563eb"),
                (:projected_linf_mean, :projected_linf_sem, "#ea580c"),
            )
                mean_value = getproperty(row, mean_field)
                sem_value = getproperty(row, sem_field)
                isfinite(sem_value) || continue
                y1 = map_y(max(plot_floor, mean_value - sem_value))
                y2 = map_y(max(plot_floor, mean_value + sem_value))
                println(
                    io,
                    "<line x1=\"$x\" y1=\"$y1\" x2=\"$x\" y2=\"$y2\" stroke=\"$color\" stroke-width=\"1.5\"/>",
                )
                println(
                    io,
                    "<line x1=\"$(x - 4)\" y1=\"$y1\" x2=\"$(x + 4)\" y2=\"$y1\" stroke=\"$color\"/>",
                )
                println(
                    io,
                    "<line x1=\"$(x - 4)\" y1=\"$y2\" x2=\"$(x + 4)\" y2=\"$y2\" stroke=\"$color\"/>",
                )
            end
        end
        println(
            io,
            "<line x1=\"$left\" y1=\"$top\" x2=\"$left\" y2=\"$(top + plot_height)\" stroke=\"#111827\" stroke-width=\"1.5\"/>",
        )
        println(
            io,
            "<line x1=\"$left\" y1=\"$(top + plot_height)\" x2=\"$(left + plot_width)\" y2=\"$(top + plot_height)\" stroke=\"#111827\" stroke-width=\"1.5\"/>",
        )
        println(
            io,
            "<polyline points=\"$(points(raw_plot_values))\" fill=\"none\" stroke=\"#2563eb\" stroke-width=\"2.5\"/>",
        )
        println(
            io,
            "<polyline points=\"$(points(projected_plot_values))\" fill=\"none\" stroke=\"#ea580c\" stroke-width=\"2.5\"/>",
        )
        println(
            io,
            "<polyline points=\"$(points(reference_values))\" fill=\"none\" stroke=\"#6b7280\" stroke-width=\"2\" stroke-dasharray=\"7 5\"/>",
        )
        for index in eachindex(aggregate_rows)
            x = map_x(x_values[index])
            println(
                io,
                "<circle cx=\"$x\" cy=\"$(map_y(raw_plot_values[index]))\" r=\"4\" fill=\"#2563eb\"/>",
            )
            println(
                io,
                "<circle cx=\"$x\" cy=\"$(map_y(projected_plot_values[index]))\" r=\"4\" fill=\"#ea580c\"/>",
            )
        end
        println(
            io,
            "<text x=\"$(left + plot_width / 2)\" y=\"$(height - 22)\" text-anchor=\"middle\" font-family=\"sans-serif\" font-size=\"15\">shots per positive time</text>",
        )
        println(
            io,
            "<text x=\"22\" y=\"$(top + plot_height / 2)\" transform=\"rotate(-90 22 $(top + plot_height / 2))\" text-anchor=\"middle\" font-family=\"sans-serif\" font-size=\"15\">coefficient max error</text>",
        )
        legend_y = top + 10
        for (offset, color, label, dash) in (
            (0, "#2563eb", "raw coefficient recovery", ""),
            (24, "#ea580c", projected_label, ""),
            (48, "#6b7280", "N^-1/2 reference", "stroke-dasharray=\"7 5\""),
        )
            y = legend_y + offset
            println(
                io,
                "<line x1=\"$(left + 18)\" y1=\"$y\" x2=\"$(left + 54)\" y2=\"$y\" stroke=\"$color\" stroke-width=\"2.5\" $dash/>",
            )
            println(
                io,
                "<text x=\"$(left + 62)\" y=\"$(y + 4)\" font-family=\"sans-serif\" font-size=\"12\">$label</text>",
            )
        end
        any(iszero, vcat(raw_values, projected_values)) && println(
            io,
            "<text x=\"$(left + plot_width - 4)\" y=\"$(top + plot_height - 8)\" text-anchor=\"end\" font-family=\"sans-serif\" font-size=\"11\" fill=\"#6b7280\">zero errors shown at plot floor</text>",
        )
        println(io, "</svg>")
    end
    atomic_text(string(path, ".sha256")) do io
        println(io, bytes2hex(open(SHA.sha256, path)))
    end
end

# ---------------------------------------------------------------------------
# Stream saved shadows through recovery, projection, and reporting
# ---------------------------------------------------------------------------
function analyze(configuration, manifest, model, run_directory, replicates)
    learning = configuration["learning"]
    projection_values = configuration["projection"]
    degree = Int(learning["degree"])
    groups = Int(learning["groups"])
    query_mode = String(learning["query_mode"])
    String(learning["regression"]) == "empirical_chebyshev" ||
        error("only learning.regression=empirical_chebyshev is implemented")
    region_mode = String(projection_values["region_mode"])
    region_mode in ("all", "hypergraph") ||
        error("projection.region_mode must be all or hypergraph")
    projection_method = String(get(projection_values, "method", "local_psd"))
    projection_method in ("local_psd", "model_family") ||
        error("projection.method must be local_psd or model_family")
    accuracy_target = Float64(learning["accuracy_target_linf"])
    isfinite(accuracy_target) && accuracy_target > 0 ||
        error("learning.accuracy_target_linf must be finite and positive")
    checkpoints = learning_checkpoints(configuration, manifest)
    truth_model, truth_h, truth_G, edges = build_model(configuration)
    components = model_components(configuration)
    zero_generator_linf = zero_generator_recovery_error(configuration)
    midpoint_baseline_linf = interval_midpoint_recovery_error(configuration)
    accuracy_metric = String(get(learning, "accuracy_metric", "canonical_hG"))
    accuracy_metric in ("canonical_hG", "physical_parameters_and_canonical_nuisance") || error(
        "learning.accuracy_metric must be canonical_hG or physical_parameters_and_canonical_nuisance",
    )
    model_fingerprint(
        truth_model;
        expansion_tolerance = parse(Float64, manifest.backend_options["expansion_tolerance"]),
    ) == manifest.model_hash || error("analysis truth/model mismatch")
    support_plan = nothing
    query_plan = if query_mode == "full"
        ptm_query_plan(manifest.nqubits, manifest.locality)
    elseif query_mode == "hypergraph"
        support = hypergraph_chi_support(manifest.nqubits, manifest.locality, edges)
        support_plan = supplied_support_plan(
            manifest.nqubits,
            manifest.locality,
            support;
            support_origin = :hypergraph,
            selection_fingerprint = manifest.config_hash,
        )
        support_plan.query_plan
    elseif query_mode == "model_family"
        support = model_family_chi_support(
            manifest.nqubits,
            manifest.locality,
            components.hamiltonian_edges,
            components.dephasing_edges,
        )
        support_plan = supplied_support_plan(
            manifest.nqubits,
            manifest.locality,
            support;
            support_origin = :a_priori_model_family,
            selection_fingerprint = bytes2hex(
                SHA.sha256(
                    codeunits(
                        string(
                            "TFIM+bond-dephasing+onsite-amplitude-damping/v1|",
                            manifest.nqubits,
                            "|H=",
                            join((join(edge, ',') for edge in components.hamiltonian_edges), ';'),
                            "|D=",
                            join((join(edge, ',') for edge in components.dephasing_edges), ';'),
                        ),
                    ),
                ),
            ),
        )
        support_plan.query_plan
    elseif query_mode == "truth_support"
        support = chi_candidate_support(
            manifest.nqubits,
            manifest.locality,
            collect(keys(truth_h)),
            collect(keys(truth_G)),
        )
        support_plan = supplied_support_plan(
            manifest.nqubits,
            manifest.locality,
            support;
            support_origin = :oracle_truth,
            selection_fingerprint = manifest.model_hash,
        )
        support_plan.query_plan
    else
        error("learning.query_mode must be full, hypergraph, model_family, or truth_support")
    end
    exact_zero = Bool(learning["exact_zero"])
    trace_preservation = Bool(learning["trace_preservation"])
    analytic_query_count = trace_preservation ? count(identity, query_plan.analytic_derivative) : 0
    stochastic_query_count = length(query_plan.pairs) - analytic_query_count
    evaluated_pattern_count =
        count(pattern -> !trace_preservation || !iszero(pattern[1]), query_plan.support_patterns)
    refine = Bool(projection_values["refine"])
    summary_rows = NamedTuple[]
    for replicate in replicates
        accumulator = PTMAccumulator(
            manifest,
            query_plan;
            groups = groups,
            exact_zero = exact_zero,
            trace_preservation = trace_preservation,
        )
        previous = 0
        for checkpoint_value in checkpoints
            checkpoint_path = joinpath(
                run_directory,
                "analysis",
                "replicate_$(lpad(replicate, 5, '0')).N_$(lpad(checkpoint_value, 10, '0')).accumulator.h5",
            )
            if isfile(checkpoint_path) && isfile(string(checkpoint_path, ".sha256"))
                accumulator = read_ptm_accumulator(
                    checkpoint_path,
                    query_plan;
                    expected_config_hash = manifest.config_hash,
                )
                accumulator.groups == groups &&
                accumulator.exact_zero == exact_zero &&
                accumulator.trace_preservation == trace_preservation ||
                    error("analysis checkpoint settings do not match the config")
                for time_id in eachindex(manifest.times)
                    sum(view(accumulator.counts, :, time_id)) ==
                    min(checkpoint_value, manifest.shots_per_time[time_id]) ||
                        error("analysis checkpoint has the wrong shot prefix")
                end
                validate_prefix_coverage(
                    accumulator,
                    manifest;
                    replicate = replicate,
                    target = checkpoint_value,
                )
            else
                extend_run_prefix!(
                    accumulator,
                    run_directory,
                    manifest;
                    replicate = replicate,
                    previous = previous,
                    target = checkpoint_value,
                )
                validate_prefix_coverage(
                    accumulator,
                    manifest;
                    replicate = replicate,
                    target = checkpoint_value,
                )
                write_ptm_accumulator(checkpoint_path, accumulator)
            end
            previous = checkpoint_value
            snapshot = snapshot_ptm(accumulator)
            ptm = estimate_ptm_derivatives(snapshot.traces; degree = degree)
            raw_container =
                isnothing(support_plan) ? recover_lindbladian_coefficients(ptm) :
                recover_supplied_support_coefficients(ptm, support_plan)
            raw = isnothing(support_plan) ? raw_container : raw_container.coefficients
            projected = if !Bool(projection_values["enabled"])
                error("production analysis currently requires physical projection")
            elseif projection_method == "model_family"
                project_to_model_family(raw, components)
            else
                active_regions =
                    region_mode == "hypergraph" ?
                    vcat([[site] for site = 1:manifest.nqubits], edges) : nothing
                project_to_valid_lindbladian(
                    raw;
                    active_regions = active_regions,
                    alpha_bar = Float64(configuration["design"]["alpha_bar"]),
                    solver_tolerance = Float64(projection_values["solver_tolerance"]),
                    rank_tolerance = Float64(projection_values["rank_tolerance"]),
                    refine = refine,
                )
            end
            raw_h_max, raw_g_max = coefficient_errors(raw, truth_h, truth_G)
            projected_h_max, projected_g_max = coefficient_errors(projected, truth_h, truth_G)
            raw_parameters = physical_parameter_errors(raw, components)
            projected_parameters = physical_parameter_errors(projected, components)
            raw_recovery_linf = max(raw_parameters.linf, raw_h_max, raw_g_max)
            projected_recovery_linf =
                max(projected_parameters.linf, projected_h_max, projected_g_max)
            diagnostics = if projection_method == "model_family"
                _model_family_diagnostics(raw, projected, components)
            else
                (;
                    ready = _physicality_ready(projected, refine),
                    eta = projected.objective_value,
                    correction_l2 = NaN,
                    strength_bound = NaN,
                    minimum_eigenvalue = projected.minimum_projected_block_eigenvalue,
                    trace_preservation_residual = projected.trace_preservation_residual,
                    model_reconstruction_residual = projected.model_dissipative_reconstruction_residual,
                    termination_status = projected.projection_termination_status,
                    primal_status = projected.projection_primal_status,
                    refinement_status = projected.refinement_termination_status,
                    refinement_used = projected.refinement_used,
                )
            end
            physicality_ready = diagnostics.ready
            strength_class_gate =
                isfinite(diagnostics.strength_bound) &&
                diagnostics.strength_bound <= Float64(configuration["design"]["alpha_bar"]) + 1e-10
            raw_selected_linf =
                accuracy_metric == "physical_parameters_and_canonical_nuisance" ?
                raw_recovery_linf : max(raw_h_max, raw_g_max)
            projected_selected_linf =
                accuracy_metric == "physical_parameters_and_canonical_nuisance" ?
                projected_recovery_linf : max(projected_h_max, projected_g_max)
            selected_accuracy = projected_selected_linf
            accuracy_ready = selected_accuracy <= accuracy_target
            if checkpoint_value == last(checkpoints)
                coordinate_path = joinpath(
                    run_directory,
                    "analysis",
                    "replicate_$(lpad(replicate, 5, '0')).coefficients.tsv",
                )
                write_coordinate_table(coordinate_path, raw, projected, truth_h, truth_G)
            end
            push!(
                summary_rows,
                (;
                    replicate,
                    shots_per_positive_time = checkpoint_value,
                    total_shots = sum(
                        min(checkpoint_value, count) for count in manifest.shots_per_time
                    ),
                    planned_query_count = length(query_plan.pairs),
                    stochastic_query_count,
                    analytic_query_count,
                    planned_support_pattern_count = length(query_plan.support_patterns),
                    evaluated_support_pattern_count = evaluated_pattern_count,
                    degree,
                    groups,
                    max_fit_residual = maximum(values(ptm.max_fit_residual)),
                    raw_h_linf = raw_h_max,
                    raw_G_linf = raw_g_max,
                    projected_h_linf = projected_h_max,
                    projected_G_linf = projected_g_max,
                    raw_parameter_linf = raw_parameters.linf,
                    projected_parameter_linf = projected_parameters.linf,
                    raw_recovery_linf,
                    projected_recovery_linf,
                    raw_selected_linf,
                    projected_selected_linf,
                    zero_generator_recovery_linf = zero_generator_linf,
                    interval_midpoint_recovery_linf = something(midpoint_baseline_linf, NaN),
                    raw_field_linf = raw_parameters.field_linf,
                    raw_coupling_linf = raw_parameters.coupling_linf,
                    raw_dephasing_linf = raw_parameters.dephasing_linf,
                    raw_damping_linf = raw_parameters.damping_linf,
                    projected_field_linf = projected_parameters.field_linf,
                    projected_coupling_linf = projected_parameters.coupling_linf,
                    projected_dephasing_linf = projected_parameters.dephasing_linf,
                    projected_damping_linf = projected_parameters.damping_linf,
                    projection_eta = diagnostics.eta,
                    projection_correction_l2 = diagnostics.correction_l2,
                    projected_strength_bound = diagnostics.strength_bound,
                    strength_class_gate,
                    projection_min_eigenvalue = diagnostics.minimum_eigenvalue,
                    trace_preservation_residual = diagnostics.trace_preservation_residual,
                    model_reconstruction_residual = diagnostics.model_reconstruction_residual,
                    projection_status = diagnostics.termination_status,
                    projection_primal = diagnostics.primal_status,
                    refinement_status = diagnostics.refinement_status,
                    refinement_used = diagnostics.refinement_used,
                    physicality_gate = physicality_ready,
                    oracle_accuracy_target_met = accuracy_ready,
                ),
            )
            println(
                "Analyzed replicate $replicate at N=$checkpoint_value: max raw (h,G)=($raw_h_max,$raw_g_max), projected=($projected_h_max,$projected_g_max), physical=$physicality_ready, accuracy=$accuracy_ready",
            )
        end
    end
    summary_path = joinpath(run_directory, "analysis", "summary.tsv")
    _write_named_rows(summary_path, summary_rows)
    aggregate_rows = _aggregate_rows(summary_rows)
    aggregate_path = joinpath(run_directory, "analysis", "aggregate.tsv")
    _write_named_rows(aggregate_path, aggregate_rows)
    scaling_path = joinpath(run_directory, "analysis", "scaling.svg")
    write_scaling_svg(
        scaling_path,
        aggregate_rows;
        projected_label = projection_method == "model_family" ? "physical model-family projected" :
                          "local-PSD projected",
    )
    atomic_text(joinpath(run_directory, "analysis", "analysis.toml")) do io
        TOML.print(
            io,
            Dict(
                "run_id" => string(manifest.run_id),
                "config_hash" => manifest.config_hash,
                "canonical_config_sha256" => configuration_digest(configuration),
                "frozen_input_file_sha256" =>
                    bytes2hex(open(SHA.sha256, joinpath(run_directory, "input_config.toml"))),
                "query_plan_digest" => query_plan.digest,
                "support_plan_digest" => isnothing(support_plan) ? "none" : support_plan.digest,
                "support_origin" =>
                    isnothing(support_plan) ? "support_free" : string(support_plan.support_origin),
                "selection_fingerprint" =>
                    isnothing(support_plan) ? "not_applicable" : support_plan.selection_fingerprint,
                "candidate_support_size" =>
                    isnothing(support_plan) ?
                    length(local_ptm_pairs(manifest.nqubits, manifest.locality)) - 1 :
                    length(support_plan.candidate_support),
                "diagonal_extension_degree" =>
                    isnothing(support_plan) ? "not_applicable" :
                    string(support_plan.diagonal_extension_degree),
                "support_amplification" =>
                    isnothing(support_plan) ? "not_applicable" : string(support_plan.amplification),
                "query_mode" => query_mode,
                "planned_query_count" => length(query_plan.pairs),
                "stochastic_query_count" => stochastic_query_count,
                "analytic_query_count" => analytic_query_count,
                "planned_support_pattern_count" => length(query_plan.support_patterns),
                "evaluated_support_pattern_count" => evaluated_pattern_count,
                "regression" => String(learning["regression"]),
                "degree" => degree,
                "groups" => groups,
                "exact_zero" => exact_zero,
                "trace_preservation" => trace_preservation,
                "checkpoints" => checkpoints,
                "replicates" => replicates,
                "projection_method" => projection_method,
                "projection_region_mode" => region_mode,
                "projection_solver_tolerance" => Float64(projection_values["solver_tolerance"]),
                "projection_rank_tolerance" => Float64(projection_values["rank_tolerance"]),
                "projection_refine" => refine,
                "physicality_gate_semantics" => "finite k-local GKSL generator and emitted-model reconstruction; alpha_bar is reported separately",
                "accuracy_target_linf" => accuracy_target,
                "accuracy_metric" => accuracy_metric,
                "accuracy_metric_formula" =>
                    accuracy_metric == "physical_parameters_and_canonical_nuisance" ?
                    "max(per-site/per-edge physical-parameter Linf, canonical h Linf, canonical G Linf)" :
                    "max(canonical h Linf, canonical G Linf)",
                "zero_generator_recovery_linf" => zero_generator_linf,
                "interval_midpoint_recovery_linf" =>
                    something(midpoint_baseline_linf, "not_applicable"),
                "geometry" => components.geometry,
                "safe_strength_bound" => components.safe_strength_bound,
                "alpha_bar" => Float64(configuration["design"]["alpha_bar"]),
                "time_horizon" => maximum(manifest.times),
                "edge_count" => length(components.edges),
                "geometry_edge_count" => length(components.geometry_edges),
                "hamiltonian_edge_count" => length(components.hamiltonian_edges),
                "dephasing_edge_count" => length(components.dephasing_edges),
                "physical_parameter_count" =>
                    2 * components.nqubits +
                    length(components.hamiltonian_edges) +
                    length(components.dephasing_edges),
                "raw_empirical_loglog_slope" => _loglog_slope(aggregate_rows, :raw_linf_mean),
                "projected_empirical_loglog_slope" =>
                    _loglog_slope(aggregate_rows, :projected_linf_mean),
                "summary_sha256" => bytes2hex(open(SHA.sha256, summary_path)),
                "aggregate_sha256" => bytes2hex(open(SHA.sha256, aggregate_path)),
                "scaling_svg_sha256" => bytes2hex(open(SHA.sha256, scaling_path)),
                "analysis_runtime" =>
                    runtime_provenance(repository = normpath(joinpath(@__DIR__, ".."))),
            );
            sorted = true,
        )
    end
    all(row -> row.physicality_gate, summary_rows) ||
        error("at least one projected checkpoint failed the numerical physicality gate")
    println("Wrote production analysis to $(joinpath(run_directory, "analysis"))")
end
