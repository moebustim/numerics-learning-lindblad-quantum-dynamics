#!/usr/bin/env julia
# Small end-to-end example: simulate shadows, recover coefficients, project, save.
# Run from the repository root:
#   julia --project=. scripts/run_small_lindblad_example.jl --shots=512
# Edit MODEL_SETTINGS and the time/learning defaults below to explore the model.
# Use --output=PATH to change the default reproduced/small_example directory.
# Outputs: coefficients.tsv, metadata.toml, and an illustrative coefficients.svg.
# The low-shot example demonstrates the workflow; it is not an accuracy guarantee.


module SmallLindbladExample

using LearningLindbladian
using LinearAlgebra
using TOML

include(joinpath(@__DIR__, "common_workflow_helpers.jl"))

# Edit these settings to explore a small open TFIM chain.
# H = -coupling * sum(Z_i Z_{i+1}) - field * sum(X_i).
# Dissipation: dephasing_rate * D[Z_i Z_{i+1}] and damping_rate * D[(X_i+iY_i)/2].
# ---------------------------------------------------------------------------
# Editable model and workflow defaults
# ---------------------------------------------------------------------------
const MODEL_SETTINGS =
    (nqubits = 2, coupling = 0.3, field = 0.2, dephasing_rate = 0.12, damping_rate = 0.08)
const ROOT_SEED = 20261021
const TIME_HORIZON = 0.3
const NUMBER_OF_TIMES = 5
const POLYNOMIAL_DEGREE = 1
const DEFAULT_SHOTS = 512
const DEFAULT_OUTPUT = joinpath(@__DIR__, "..", "reproduced", "small_example")

"""Editable execution settings; model and learning defaults are declared above."""
Base.@kwdef struct ExampleConfig
    shots::Int = DEFAULT_SHOTS
    seed::Int = ROOT_SEED
    output::String = DEFAULT_OUTPUT
    threaded::Bool = true
    dry_run::Bool = false
end

# ---------------------------------------------------------------------------
# Construct the model and known reference coefficients
# ---------------------------------------------------------------------------
function build_model(settings = MODEL_SETTINGS)
    settings.nqubits >= 2 || throw(ArgumentError("this example requires at least two qubits"))
    hamiltonian = PauliLocalOperator[]
    jumps = LocalJump[]
    truth_h = Dict{PauliWord,Float64}()
    truth_G = Dict{PauliPair,ComplexF64}()
    for site = 1:settings.nqubits
        x = PauliWord([site], "X")
        y = PauliWord([site], "Y")
        push!(hamiltonian, PauliLocalOperator(PauliTerm(-settings.field, x)))
        truth_h[x] = -settings.field
        lowering = PauliLocalOperator([site], [PauliTerm(0.5, x), PauliTerm(0.5im, y)])
        push!(jumps, LocalJump(lowering; rate = settings.damping_rate))
        truth_G[(x, x)] = settings.damping_rate / 4
        truth_G[(y, y)] = settings.damping_rate / 4
        truth_G[(x, y)] = -im * settings.damping_rate / 4
        truth_G[(y, x)] = im * settings.damping_rate / 4
    end
    for site = 1:(settings.nqubits-1)
        zz = PauliWord([site, site + 1], "ZZ")
        push!(hamiltonian, PauliLocalOperator(PauliTerm(-settings.coupling, zz)))
        push!(
            jumps,
            LocalJump(PauliLocalOperator(PauliTerm(1.0, zz)); rate = settings.dephasing_rate),
        )
        truth_h[zz] = -settings.coupling
        truth_G[(zz, zz)] = settings.dephasing_rate
    end
    return (; model = LocalLindbladian(settings.nqubits; hamiltonian, jumps), truth_h, truth_G)
end

# ---------------------------------------------------------------------------
# Tabular and visual output helpers
# ---------------------------------------------------------------------------
function word_label(word::PauliWord, nqubits::Int)
    labels = fill('I', nqubits)
    for (site, axis) in zip(word.sites, word.axes)
        labels[site] = axis == X_AXIS ? 'X' : axis == Y_AXIS ? 'Y' : 'Z'
    end
    return join(labels)
end

function coefficient_rows(raw, projected, truth_h, truth_G)
    rows = NamedTuple[]
    h_words = union(keys(raw.hamiltonian), keys(truth_h))
    for word in sort!(collect(h_words); by = word -> word_label(word, raw.nqubits))
        push!(
            rows,
            (;
                kind = "H",
                left = word_label(word, raw.nqubits),
                right = "",
                truth = ComplexF64(get(truth_h, word, 0.0)),
                raw = ComplexF64(get(raw.hamiltonian, word, 0.0)),
                projected = ComplexF64(get(projected.hamiltonian, word, 0.0)),
            ),
        )
    end
    g_pairs = union(keys(raw.dissipative), keys(projected.dissipative), keys(truth_G))
    order(pair) = (word_label(pair[1], raw.nqubits), word_label(pair[2], raw.nqubits))
    for pair in sort!(collect(g_pairs); by = order)
        push!(
            rows,
            (;
                kind = "G",
                left = order(pair)[1],
                right = order(pair)[2],
                truth = get(truth_G, pair, 0.0 + 0.0im),
                raw = get(raw.dissipative, pair, 0.0 + 0.0im),
                projected = get(projected.dissipative, pair, 0.0 + 0.0im),
            ),
        )
    end
    return rows
end

function write_coefficients(path, rows)
    header = (
        :kind,
        :left,
        :right,
        :truth_real,
        :truth_imag,
        :raw_real,
        :raw_imag,
        :projected_real,
        :projected_imag,
    )
    fields = (
        (
            row.kind,
            row.left,
            row.right,
            real(row.truth),
            imag(row.truth),
            real(row.raw),
            imag(row.raw),
            real(row.projected),
            imag(row.projected),
        ) for row in rows
    )
    return write_tsv(path, header, fields)
end

function write_example_svg(path, rows, nqubits, shots)
    # Plot only true nonzero H and diagonal G coordinates; the TSV retains all entries.
    shown = filter(row -> !iszero(row.truth) && (row.kind == "H" || row.left == row.right), rows)
    extent =
        1.15 * maximum(
            (abs(real(value)) for row in shown for value in (row.truth, row.raw, row.projected));
            init = 0.1,
        )
    x(value) = 220 + 620 * (real(value) + extent) / (2extent)
    height = 145 + 30length(shown)
    open(path, "w") do io
        println(
            io,
            "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"900\" height=\"$height\" viewBox=\"0 0 900 $height\">",
        )
        println(
            io,
            "<rect width=\"100%\" height=\"100%\" fill=\"white\"/><g font-family=\"sans-serif\" fill=\"#15263d\">",
        )
        println(
            io,
            "<text x=\"25\" y=\"30\" font-size=\"19\">$nqubits-qubit Lindbladian: low-shot exploratory example</text>",
        )
        println(
            io,
            "<text x=\"25\" y=\"54\" font-size=\"12\">$shots shots per positive time; empirical degree-$POLYNOMIAL_DEGREE fit; selected real coefficients</text>",
        )
        println(
            io,
            "<text x=\"25\" y=\"78\" font-size=\"12\">Truth: black | Raw estimate: orange | Physical projection: blue</text>",
        )
        println(
            io,
            "<line x1=\"$(x(0))\" x2=\"$(x(0))\" y1=\"90\" y2=\"$(height - 40)\" stroke=\"#cad1db\"/>",
        )
        for (index, row) in enumerate(shown)
            y = 100 + 30(index - 1)
            label = row.kind == "H" ? "H[$(row.left)]" : "G[$(row.left), $(row.right)]"
            println(io, "<text x=\"25\" y=\"$(y + 4)\" font-size=\"12\">$label</text>")
            for (value, color, offset) in
                ((row.truth, "#17212d", -5), (row.raw, "#d47318", 0), (row.projected, "#2366ae", 5))
                println(
                    io,
                    "<circle cx=\"$(x(value))\" cy=\"$(y + offset)\" r=\"4\" fill=\"$color\"/>",
                )
            end
        end
        for value in (-extent, 0.0, extent)
            println(
                io,
                "<text x=\"$(x(value))\" y=\"$(height - 23)\" text-anchor=\"middle\" font-size=\"12\">$(round(value; digits=3))</text>",
            )
        end
        println(io, "</g></svg>")
    end
end

# ---------------------------------------------------------------------------
# Run the small scientific workflow
# ---------------------------------------------------------------------------
function run_example(;
    shots::Integer = DEFAULT_SHOTS,
    output::AbstractString = DEFAULT_OUTPUT,
    seed::Integer = ROOT_SEED,
    threaded::Bool = true,
)
    shots > 0 || throw(ArgumentError("shots must be positive"))
    model, truth_h, truth_G = build_model()
    times = chebyshev_lobatto_times(TIME_HORIZON, NUMBER_OF_TIMES)
    design = ProcessShadowDesign(times, [1; fill(Int(shots), NUMBER_OF_TIMES - 1)])
    backend = QuantumOpticsBackend(reltol = 1e-7, abstol = 1e-9)
    dataset = simulate_process_shadows(model, design; backend, seed, threaded)
    raw = learn_coefficients(dataset, 2; degree = POLYNOMIAL_DEGREE, groups = 1, threaded)
    projected = project_to_valid_lindbladian(raw; refine = false)
    rows = coefficient_rows(raw, projected, truth_h, truth_G)
    directory = abspath(output)
    mkpath(directory)
    write_coefficients(joinpath(directory, "coefficients.tsv"), rows)
    write_example_svg(joinpath(directory, "coefficients.svg"), rows, model.nqubits, shots)
    metadata = Dict(
        "description" => "Low-shot exploratory example; no accuracy guarantee or certified structure claim.",
        "julia_version" => string(VERSION),
        "model" => Dict(string(key) => value for (key, value) in pairs(MODEL_SETTINGS)),
        "sampling" => Dict(
            "seed" => seed,
            "times" => times,
            "shots_per_time" => design.shots_per_time,
            "total_channel_uses" => length(dataset.records),
        ),
        "learning" => Dict(
            "method" => "empirical_chebyshev",
            "degree" => POLYNOMIAL_DEGREE,
            "groups" => 1,
            "max_fit_residual" => maximum(values(raw.ptm.max_fit_residual)),
            "raw_coefficient_linf_error" => maximum(abs(row.raw - row.truth) for row in rows),
            "projected_coefficient_linf_error" =>
                maximum(abs(row.projected - row.truth) for row in rows),
        ),
        "projection" => Dict(
            "status" => projected.projection_termination_status,
            "objective" => projected.objective_value,
            "minimum_block_eigenvalue" => projected.minimum_projected_block_eigenvalue,
            "trace_preservation_residual" => projected.trace_preservation_residual,
            "model_reconstruction_residual" =>
                projected.model_dissipative_reconstruction_residual,
        ),
        "figure" => Dict(
            "scope" => "True nonzero Hamiltonian and diagonal dissipative coordinates only; all coefficients are in the TSV.",
        ),
    )
    open(joinpath(directory, "metadata.toml"), "w") do io
        TOML.print(io, metadata; sorted = true)
    end
    return (; model, dataset, raw, projected, rows, metadata, directory)
end

# ---------------------------------------------------------------------------
# Command-line help and option parsing
# ---------------------------------------------------------------------------
function usage(io::IO = stdout)
    println(
        io,
        "usage: julia --project=. scripts/run_small_lindblad_example.jl [--shots=N] [--output=PATH]",
    )
    println(
        io,
        "Defaults: $DEFAULT_SHOTS shots per positive time; output reproduced/small_example.",
    )
    println(io, "Edit MODEL_SETTINGS near the top of this file to change the model.")
    println(io, "Options: --seed=N, --serial, --dry-run, -h/--help.")
    println(
        io,
        "Outputs: coefficients.tsv, metadata.toml, and coefficients.svg (low-shot exploratory).",
    )
end

"""Parse execution overrides without running the experiment or writing files."""
function parse_config(arguments)
    config = ExampleConfig()
    for argument in arguments
        if startswith(argument, "--shots=")
            config = replace_config(config; shots = parse(Int, split(argument, '='; limit = 2)[2]))
        elseif startswith(argument, "--output=")
            config = replace_config(config; output = split(argument, '='; limit = 2)[2])
        elseif startswith(argument, "--seed=")
            config = replace_config(config; seed = parse(Int, split(argument, '='; limit = 2)[2]))
        elseif argument == "--serial"
            config = replace_config(config; threaded = false)
        elseif argument == "--dry-run"
            config = replace_config(config; dry_run = true)
        else
            throw(ArgumentError("unknown option $argument; use --help"))
        end
    end
    validate_config(config)
    return config
end

"""Check user-facing settings before acquisition or output-directory creation."""
function validate_config(config::ExampleConfig)
    config.shots > 0 || throw(ArgumentError("shots must be positive"))
    config.seed >= 0 || throw(ArgumentError("seed must be nonnegative"))
    isempty(config.output) && throw(ArgumentError("output path cannot be empty"))
    return nothing
end

function print_config(config::ExampleConfig, io::IO = stdout)
    println(io, "Small Lindbladian example")
    println(io, "  qubits                 = $(MODEL_SETTINGS.nqubits)")
    println(io, "  shots per positive time = $(config.shots)")
    println(io, "  root seed              = $(config.seed)")
    println(io, "  parallel acquisition   = $(config.threaded && Threads.nthreads() > 1)")
    println(io, "  output                 = $(abspath(config.output))")
    return nothing
end

"""Run the existing numerical workflow from a validated editable configuration."""
function run_example(config::ExampleConfig)
    validate_config(config)
    print_config(config)
    config.dry_run && return nothing
    return run_example(;
        shots = config.shots,
        seed = config.seed,
        output = config.output,
        threaded = config.threaded,
    )
end

function main(arguments = ARGS)
    if arguments == ["--help"] || arguments == ["-h"]
        usage()
        return nothing
    end
    config = parse_config(arguments)
    result = run_example(config)
    isnothing(result) && return nothing
    println("Low-shot exploratory workflow complete: $(result.directory)")
    println(
        "Channel uses: $(length(result.dataset.records)); projection: $(result.projected.projection_termination_status)",
    )
    return result
end

end # module SmallLindbladExample

if abspath(PROGRAM_FILE) == @__FILE__
    SmallLindbladExample.main()
end
