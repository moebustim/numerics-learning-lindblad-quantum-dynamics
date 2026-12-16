# Replay-driver checks that require no archived measurement data.
using Test
using LearningLindbladian

include(joinpath(@__DIR__, "..", "scripts", "reanalyze_learning_methods.jl"))

@testset "Archive comparison reporting and configuration" begin
    replay = ArchiveLearningComparison
    parsed = replay.parse_config([
        "--campaign=cloud_n9",
        "--prefixes=512,8192",
        "--replicates=1,3",
        "--methods=paper_mom,comparison_mean",
        "--dry-run",
    ])
    @test parsed.campaign == "cloud_n9"
    @test parsed.prefixes == [512, 8192]
    @test parsed.replicates == [1, 3]
    @test parsed.dry_run
    @test_throws ArgumentError replay.parse_config(["--campaign=cloud_n9", "--campaign=sparse_n9"])
    @test_throws ArgumentError replay.parse_config(["--simulate"])

    x = PauliWord([1], "X")
    z = PauliWord([2], "Z")
    identity = PauliWord()
    truth = Dict{PauliPair,ComplexF64}((x, x) => 0.2, (x, z) => 0.3, (identity, identity) => -0.2)
    estimate =
        Dict{PauliPair,ComplexF64}((x, x) => 0.21, (z, z) => 0.4, (identity, identity) => -99.0)
    metrics = replay.support_diagnostics(estimate, truth, 0.1, 1e-12)
    @test metrics.selected_support == 2
    @test metrics.true_positive == metrics.false_positive == metrics.false_negative == 1
    @test metrics.support_precision == metrics.support_recall == 0.5
    @test metrics.edge_recall == 0.0
    @test metrics.support_f1 == 0.5
    empty_metrics = replay.support_diagnostics(Dict{PauliPair,ComplexF64}(), truth, 0.1, 1e-12)
    @test empty_metrics.support_precision == 1.0
    @test empty_metrics.support_recall == 0.0

    @test replay.parse_config(["--accumulate-only"]).accumulate_only
    manifest = (; shots_per_time = [1, 100])
    accumulator = (; replicate = 2, counts = [1 4; 0 3])
    @test isnothing(replay.validate_replay_prefix(accumulator, manifest, 2, 7))
    @test_throws ErrorException replay.validate_replay_prefix(accumulator, manifest, 1, 7)
    @test_throws ErrorException replay.validate_replay_prefix(accumulator, manifest, 2, 8)
    mktempdir() do directory
        path = joinpath(directory, "paper_mom.toml")
        coordinates = joinpath(directory, "paper_mom.coefficients.tsv")
        @test !replay.verified_method_complete(path, "contract")
        write(coordinates, "coordinate\tvalue\nX\t0.1\n")
        replay.atomic_toml(
            path,
            Dict(
                "contract_sha256" => "contract",
                "coefficients_sha256" => replay.file_checksum(coordinates),
            ),
        )
        @test replay.verified_method_complete(path, "contract")
        @test_throws ErrorException replay.verified_method_complete(path, "different")
        write(coordinates, "corrupted\n")
        @test_throws ErrorException replay.verified_method_complete(path, "contract")
        rm(coordinates)
        @test !replay.verified_method_complete(path, "contract")
    end
end

@testset "Campaign plans and selected regression preserve the historical family estimator" begin
    replay = ArchiveLearningComparison
    frozen = Dict(
        "model" => Dict{String,Any}(
            "nqubits" => 3,
            "geometry" => "ring",
            "boundary" => "open",
            "field" => 0.2,
            "coupling" => 0.3,
            "bond_dephasing" => 0.1,
            "onsite_amplitude_damping" => 0.4,
        ),
        "learning" => Dict{String,Any}("query_mode" => "model_family"),
    )
    campaign = (
        frozen = frozen,
        manifest = (nqubits = 3, locality = 2, config_hash = "family-regression-test"),
        settings = Dict("degree" => 1),
    )
    prepared = replay.prepare_campaign(campaign)
    plan = replay.family_plan(prepared)
    @test plan === prepared.family_reconstruction_plan
    @test replay.prepare_campaign(prepared).family_reconstruction_plan === plan
    @test replay.prepare_campaign(prepared).components === prepared.components
    @test replay.family_plan(campaign).digest == plan.digest
    @test length(plan.query_plan.pairs) < length(local_ptm_pairs(3, 2))

    # Irregular times and reversed query order prevent accidental positional selection.
    times = [0.0, 0.003, 0.011, 0.025, 0.04]
    pairs = reverse(local_ptm_pairs(3, 2))
    values = [
        (pair[1] == pair[2] ? 1.0 : 0.0) +
        sin(0.13index) * time +
        cos(0.19index) * time^2 +
        0.2sin(index * time) * time^2 for (index, pair) in enumerate(pairs), time in times
    ]
    for degree in (1, 3),
        groups in (1, 7),
        exact_zero in (false, true),
        trace_preservation in (false, true)

        traces = PTMTimeTraces(3, 2, times, pairs, values; groups, exact_zero, trace_preservation)
        original_values = copy(traces.values)
        selected = replay.family_traces(traces, plan)
        @test selected.pairs == plan.query_plan.pairs
        @test selected.times == times
        @test selected.groups == groups
        @test selected.exact_zero == exact_zero
        @test selected.trace_preservation == trace_preservation
        @test traces.pairs == pairs && traces.values == original_values

        # Independent old route: fit every query, then select derivatives and residuals.
        full_fit = estimate_ptm_derivatives(traces; degree, exact_intercept = true)
        old_fit = PTMDerivativeEstimate(
            full_fit.nqubits,
            full_fit.locality,
            full_fit.degree,
            full_fit.time_horizon,
            Dict(pair => full_fit.values[pair] for pair in plan.query_plan.pairs),
            Dict(pair => full_fit.max_fit_residual[pair] for pair in plan.query_plan.pairs),
            full_fit.regression,
            full_fit.exact_intercept,
        )
        expected = recover_supplied_support_coefficients(old_fit, plan).coefficients
        expected_projection = replay.project_to_model_family(expected, prepared.components)
        configured = (; prepared..., settings = Dict("degree" => degree))
        actual, projected, _ = replay.learn_method("historical_family", traces, configured)
        @test isequal(actual.ptm.values, expected.ptm.values)
        @test isequal(actual.ptm.max_fit_residual, expected.ptm.max_fit_residual)
        @test isequal(actual.local_chi, expected.local_chi)
        @test isequal(actual.chi, expected.chi)
        @test isequal(actual.hamiltonian, expected.hamiltonian)
        @test isequal(actual.dissipative, expected.dissipative)
        @test isequal(projected.hamiltonian, expected_projection.hamiltonian)
        @test isequal(projected.dissipative, expected_projection.dissipative)
    end

    traces = PTMTimeTraces(3, 2, times, pairs, values)
    required = first(plan.query_plan.pairs)
    keep = findall(!=(required), pairs)
    missing = PTMTimeTraces(3, 2, times, pairs[keep], values[keep, :])
    @test_throws ArgumentError replay.family_traces(missing, plan)
    @test_throws ArgumentError replay.family_traces(PTMTimeTraces(4, 2, times, pairs, values), plan)
    @test_throws ArgumentError replay.family_traces(PTMTimeTraces(3, 1, times, pairs, values), plan)
    @test_throws ArgumentError replay.family_plan((;
        prepared...,
        manifest = (nqubits = 3, locality = 2, config_hash = "different-acquisition"),
    ))
    @test_throws ArgumentError replay.prepare_campaign((; campaign..., has_family = false))
    @test_throws ArgumentError replay.prepare_campaign((;
        campaign...,
        components = (; prepared.components..., nqubits = 4),
    ))

    full_configuration = deepcopy(frozen)
    full_configuration["learning"]["query_mode"] = "full"
    full_campaign = replay.prepare_campaign((; campaign..., frozen = full_configuration))
    @test isnothing(full_campaign.family_reconstruction_plan)
    @test_throws ArgumentError replay.family_plan(full_campaign)
    @test_throws ArgumentError replay.learn_method("historical_family", traces, full_campaign)
    @test_throws ArgumentError replay.prepare_campaign((;
        full_campaign...,
        family_reconstruction_plan = plan,
    ))
end
