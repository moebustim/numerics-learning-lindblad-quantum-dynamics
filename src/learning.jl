"""
Learning routines for the Pauli--GKSL parameterization in the associated manuscript.

The algebraic stages implement the manuscript's local Fierz inversion,
descending diagonal-extension recursion, and guarded threshold peeling.  The
time-regression stage is deliberately named `:empirical_chebyshev`: it combines
median-of-means shadow estimates with a shifted-Chebyshev QR fit.  This is the
clean-data (`beta = 0`) numerical specialization used by the examples; it is
not presented as an implementation of the externally cited adversarial KKP
regression algorithm, whose numerical constants are not specified in the
manuscript.
"""

# Uses the operator, backend, and shadow layers included above.

# Query coordinates and learning results

"""An ordered pair of output/input Pauli words, also used for chi coordinates."""
const PauliPair = Tuple{PauliWord,PauliWord}

"""
Time traces for local PTM queries `2^-n tr(P exp(tL)(Q))`.
`values[query, time]` follows `pairs` and the sorted, distinct `times`.
`groups` records the median-of-means grouping; `exact_zero` and
`trace_preservation` record the analytic constraints used by the estimator.
"""
struct PTMTimeTraces
    nqubits::Int
    locality::Int
    times::Vector{Float64}
    pairs::Vector{PauliPair}
    values::Matrix{Float64}
    pair_index::Dict{PauliPair,Int}
    groups::Int
    exact_zero::Bool
    trace_preservation::Bool

    function PTMTimeTraces(
        nqubits::Integer,
        locality::Integer,
        times::AbstractVector{<:Real},
        pairs::AbstractVector{PauliPair},
        values::AbstractMatrix{<:Real};
        groups::Integer = 1,
        exact_zero::Bool = true,
        trace_preservation::Bool = true,
    )
        n = Int(nqubits)
        k = Int(locality)
        n > 0 || throw(ArgumentError("nqubits must be positive"))
        1 <= k <= n || throw(ArgumentError("locality must lie in 1:nqubits"))
        time_values = Float64[times...]
        isempty(time_values) && throw(ArgumentError("at least one time is required"))
        all(time -> isfinite(time) && time >= 0, time_values) ||
            throw(ArgumentError("times must be finite and nonnegative"))
        issorted(time_values) || throw(ArgumentError("times must be sorted"))
        allunique(time_values) || throw(ArgumentError("times must be distinct"))
        pair_values = PauliPair[pairs...]
        allunique(pair_values) || throw(ArgumentError("PTM pairs must be unique"))
        size(values) == (length(pair_values), length(time_values)) ||
            throw(DimensionMismatch("values must have one row per pair and one column per time"))
        all(isfinite, values) || throw(ArgumentError("time-trace values must be finite"))
        number_of_groups = Int(groups)
        number_of_groups > 0 || throw(ArgumentError("groups must be positive"))
        index = Dict{PauliPair,Int}(pair => position for (position, pair) in enumerate(pair_values))
        return new(
            n,
            k,
            time_values,
            pair_values,
            Matrix{Float64}(values),
            index,
            number_of_groups,
            exact_zero,
            trace_preservation,
        )
    end
end

"""
Endpoint-derivative estimates for local generator PTM entries, indexed by
`PauliPair`. Fit residuals are diagnostic rather than certified error bounds.
The three-argument constructor accepts externally supplied derivatives and
marks them with `regression = :provided` and no fit residuals.
"""
struct PTMDerivativeEstimate
    nqubits::Int
    locality::Int
    degree::Int
    time_horizon::Float64
    values::Dict{PauliPair,Float64}
    max_fit_residual::Dict{PauliPair,Float64}
    regression::Symbol
    exact_intercept::Bool
end

function PTMDerivativeEstimate(
    nqubits::Integer,
    locality::Integer,
    values::AbstractDict{PauliPair,<:Real},
)
    n = Int(nqubits)
    k = Int(locality)
    1 <= k <= n || throw(ArgumentError("locality must lie in 1:nqubits"))
    copied = Dict{PauliPair,Float64}(pair => Float64(value) for (pair, value) in values)
    all(isfinite, Base.values(copied)) || throw(ArgumentError("PTM derivatives must be finite"))
    return PTMDerivativeEstimate(n, k, 0, 0.0, copied, Dict{PauliPair,Float64}(), :provided, true)
end

"""Recovered independent chi coefficients and their canonical `(h,G)` form."""
struct CoefficientLearningResult
    nqubits::Int
    locality::Int
    ptm::PTMDerivativeEstimate
    local_chi::Dict{PauliPair,ComplexF64}
    chi::Dict{PauliPair,ComplexF64}
    hamiltonian::Dict{PauliWord,Float64}
    dissipative::Dict{PauliPair,ComplexF64}
    hermiticity_residual::Float64
end

"""Output of the manuscript's guarded, descending support-peeling routine."""
struct StructureLearningResult
    nqubits::Int
    locality::Int
    threshold::Float64
    accepted::Dict{PauliPair,ComplexF64}
    local_chi::Dict{PauliPair,ComplexF64}
    assumptions_checked::Bool
    margin::Union{Nothing,Float64}
    amplification_bound::Union{Nothing,Float64}
    tail_bound::Union{Nothing,Float64}
    ptm_error_bound::Union{Nothing,Float64}
end

# Local support enumeration and experimental-design bounds

function _regions_of_size(nqubits::Int, size::Int)
    0 <= size <= nqubits || throw(ArgumentError("invalid subset size"))
    size == 0 && return [Int[]]
    result = Vector{Vector{Int}}()
    current = Vector{Int}(undef, size)
    function visit(start::Int, depth::Int)
        if depth > size
            push!(result, copy(current))
            return
        end
        last_start = nqubits - (size - depth)
        for site = start:last_start
            current[depth] = site
            visit(site + 1, depth + 1)
        end
    end
    visit(1, 1)
    return result
end

function _union_sites(left::PauliWord, right::PauliWord)
    sites = Int[left.sites...]
    append!(sites, right.sites)
    sort!(sites)
    unique!(sites)
    return sites
end

function _exact_pairs_on_region(region::AbstractVector{<:Integer})
    words = local_pauli_basis(region; include_identity = true)
    target = Int[region...]
    pairs = PauliPair[]
    for left in words, right in words
        _union_sites(left, right) == target || continue
        push!(pairs, (left, right))
    end
    return pairs
end

"""
    local_ptm_pairs(nqubits, locality)

Enumerate the deduplicated PTM query set
`{(P,Q): |supp(P) union supp(Q)| <= locality}`.  Its size is
`sum(binomial(nqubits,s) * 15^s for s=0:locality)`.
"""
function local_ptm_pairs(nqubits::Integer, locality::Integer)
    n = Int(nqubits)
    k = Int(locality)
    n > 0 || throw(ArgumentError("nqubits must be positive"))
    1 <= k <= n || throw(ArgumentError("locality must lie in 1:nqubits"))
    pairs = PauliPair[(PauliWord(), PauliWord())]
    for size = 1:k, region in _regions_of_size(n, size)
        append!(pairs, _exact_pairs_on_region(region))
    end
    return pairs
end

"""The manuscript's maximum evolution time `T = 1 / (4 alpha_bar k)`."""
function paper_time_horizon(alpha_bar::Real, locality::Integer)
    strength = Float64(alpha_bar)
    k = Int(locality)
    isfinite(strength) && strength > 0 ||
        throw(ArgumentError("alpha_bar must be finite and positive"))
    k > 0 || throw(ArgumentError("locality must be positive"))
    return inv(4 * strength * k)
end

"""
    paper_polynomial_degree(alpha_bar, k, epsilon_L; ...)

Choose the smallest degree satisfying the explicit Taylor/Markov error budget
derived from the manuscript.  The hidden robust-regression constant remains a
user-visible parameter rather than being silently guessed.
"""
function paper_polynomial_degree(
    alpha_bar::Real,
    locality::Integer,
    epsilon_L::Real;
    output_weight::Integer = 1,
    regression_constant::Real = 3.0,
    maximum_degree::Integer = 256,
)
    target = Float64(epsilon_L)
    isfinite(target) && target > 0 || throw(ArgumentError("epsilon_L must be finite and positive"))
    constant = Float64(regression_constant)
    isfinite(constant) && constant > 0 ||
        throw(ArgumentError("regression_constant must be finite and positive"))
    k = Int(locality)
    k > 0 || throw(ArgumentError("locality must be positive"))
    weight = Int(output_weight)
    weight >= 0 || throw(ArgumentError("output_weight must be nonnegative"))
    a = max(1, cld(weight, k))
    horizon = paper_time_horizon(alpha_bar, k)
    for degree = a:Int(maximum_degree)
        tau = 2.0^(-(degree - a))
        4 * constant * degree^2 * tau / horizon <= target && return degree
    end
    throw(ArgumentError("no degree up to maximum_degree satisfies the requested error budget"))
end

"""Sorted Chebyshev--Lobatto nodes mapped from `[-1,1]` to `[0,T]`."""
function chebyshev_lobatto_times(time_horizon::Real, number_of_times::Integer)
    horizon = Float64(time_horizon)
    count = Int(number_of_times)
    isfinite(horizon) && horizon > 0 ||
        throw(ArgumentError("time_horizon must be finite and positive"))
    count >= 2 || throw(ArgumentError("at least two times are required"))
    return [horizon * (1 - cospi(index / (count - 1))) / 2 for index = 0:(count-1)]
end

"""
Worst-case entrywise amplification of the generic descending recursion at
every support size.  The returned vector is indexed by support size `1:k`.
"""
function generic_inversion_amplification(nqubits::Integer, locality::Integer)
    n = Int(nqubits)
    k = Int(locality)
    1 <= k <= n || throw(ArgumentError("locality must lie in 1:nqubits"))
    factors = ones(Float64, k)
    for size = (k-1):-1:1
        value = 1.0
        for added = 1:(k-size)
            value += binomial(n - size, added) * 3.0^added * factors[size+added]
        end
        factors[size] = value
    end
    return factors
end

# Shared-shot PTM estimation

function _validated_time_records(dataset::ProcessShadowDataset)
    number_of_times = length(dataset.design.times)
    groups = [ProcessShadowRecord[] for _ = 1:number_of_times]
    seen = Set{UInt64}()
    for record in dataset.records
        1 <= record.time_id <= number_of_times ||
            throw(ArgumentError("record has an invalid time id"))
        isequal(record.time, dataset.design.times[record.time_id]) ||
            throw(ArgumentError("record time does not match the dataset design"))
        record.status == SHOT_OK ||
            throw(ArgumentError("failed records must be removed before learning"))
        all(
            length(field) == dataset.nqubits for field in
            (record.input_axes, record.input_eigenvalues, record.output_axes, record.outcomes)
        ) || throw(DimensionMismatch("record fields do not match dataset.nqubits"))
        record.shot_id in seen &&
            throw(ArgumentError("duplicate shot ids cannot be used for learning"))
        key = shot_key(record.shot_id)
        Int(key.replicate) == Int(dataset.replicate) ||
            throw(ArgumentError("record shot key does not match dataset.replicate"))
        Int(key.time_id) == record.time_id ||
            throw(ArgumentError("record shot key does not match record.time_id"))
        push!(seen, record.shot_id)
        push!(groups[record.time_id], record)
    end
    for time_id = 1:number_of_times
        length(groups[time_id]) == dataset.design.shots_per_time[time_id] ||
            throw(ArgumentError("record count does not match the dataset design at time $time_id"))
        sort!(groups[time_id]; by = record -> record.shot_id)
    end
    return groups
end

function _mom_shadow_value(
    records::Vector{ProcessShadowRecord},
    pair::PauliPair,
    number_of_groups::Int,
    protocol::ProcessShadowProtocol,
)
    sums = zeros(Float64, number_of_groups)
    counts = zeros(Int, number_of_groups)
    for (rank, record) in enumerate(records)
        group = mod1(rank, number_of_groups)
        sums[group] += shadow_value(record, pair[1], pair[2], protocol)
        counts[group] += 1
    end
    means = sums ./ counts
    return number_of_groups == 1 ? means[1] : _median(means)
end

function _pack_word(word::PauliWord)
    code = UInt64(0)
    for (site, axis) in zip(word.sites, word.axes)
        code |= UInt64(axis) << (2 * (site - 1))
    end
    return code
end

function _compatible_support_patterns(nqubits::Int, locality::Int)
    patterns = Tuple{UInt64,UInt64,Float64}[(UInt64(0), UInt64(0), 1.0)]
    for size = 1:locality, region in _regions_of_size(nqubits, size)
        for encoded = 0:(3^size-1)
            remainder = encoded
            output_mask = UInt64(0)
            input_mask = UInt64(0)
            output_weight = 0
            input_weight = 0
            for site in region
                membership = remainder % 3
                remainder ÷= 3
                bit = UInt64(1) << (site - 1)
                if membership == 0
                    output_mask |= bit
                    output_weight += 1
                elseif membership == 1
                    input_mask |= bit
                    input_weight += 1
                else
                    output_mask |= bit
                    input_mask |= bit
                    output_weight += 1
                    input_weight += 1
                end
            end
            push!(patterns, (output_mask, input_mask, 3.0^(output_weight + input_weight)))
        end
    end
    return patterns
end

function _record_word_code(mask::UInt64, axes::Vector{PauliAxis}, signs::Vector{Int8})
    code = UInt64(0)
    sign = 1.0
    remaining = mask
    while !iszero(remaining)
        offset = trailing_zeros(remaining)
        site = offset + 1
        code |= UInt64(axes[site]) << (2 * offset)
        sign *= signs[site]
        remaining &= remaining - UInt64(1)
    end
    return code, sign
end

function _single_pass_time_estimates!(
    destination::AbstractVector{Float64},
    records::Vector{ProcessShadowRecord},
    pair_index::Dict{Tuple{UInt64,UInt64},Int},
    patterns::Vector{Tuple{UInt64,UInt64,Float64}},
    number_of_groups::Int,
)
    sums = zeros(Float64, length(destination), number_of_groups)
    counts = zeros(Int, number_of_groups)
    for (rank, record) in enumerate(records)
        group = mod1(rank, number_of_groups)
        counts[group] += 1
        for (output_mask, input_mask, amplitude) in patterns
            output_code, output_sign =
                _record_word_code(output_mask, record.output_axes, record.outcomes)
            input_code, input_sign =
                _record_word_code(input_mask, record.input_axes, record.input_eigenvalues)
            position = pair_index[(output_code, input_code)]
            sums[position, group] += amplitude * output_sign * input_sign
        end
    end
    if number_of_groups == 1
        destination .= view(sums, :, 1) ./ counts[1]
    else
        block_means = zeros(Float64, number_of_groups)
        for position in eachindex(destination)
            for group = 1:number_of_groups
                block_means[group] = sums[position, group] / counts[group]
            end
            destination[position] = _median(block_means)
        end
    end
    return destination
end

"""
    estimate_ptm_time_traces(dataset, locality; groups=5, ...)

Estimate all local channel PTM traces from one shared shadow dataset.  The MoM
block assignment is frozen once by sorted shot id and reused for every query.
At `t=0`, the known identity channel is used by default.  The trace-preserving
row `P=I` is filled analytically at every time.
"""
function estimate_ptm_time_traces(
    dataset::ProcessShadowDataset,
    locality::Integer;
    groups::Integer = 5,
    exact_zero::Bool = true,
    trace_preservation::Bool = true,
    threaded::Bool = true,
)
    k = Int(locality)
    1 <= k <= dataset.nqubits || throw(ArgumentError("locality must lie in 1:dataset.nqubits"))
    number_of_groups = Int(groups)
    number_of_groups > 0 || throw(ArgumentError("groups must be positive"))
    records = _validated_time_records(dataset)
    all(
        (exact_zero && iszero(dataset.design.times[index])) ||
            length(records[index]) >= number_of_groups for index in eachindex(records)
    ) || throw(ArgumentError("groups cannot exceed the shots at any time"))

    order = sortperm(dataset.design.times)
    times = dataset.design.times[order]
    allunique(times) || throw(ArgumentError("learning requires distinct evolution times"))
    time_records = records[order]
    pairs = local_ptm_pairs(dataset.nqubits, k)
    values = Matrix{Float64}(undef, length(pairs), length(times))
    pair_index = Dict(
        (_pack_word(pair[1]), _pack_word(pair[2])) => position for
        (position, pair) in enumerate(pairs)
    )
    patterns = dataset.nqubits <= 32 ? _compatible_support_patterns(dataset.nqubits, k) : nothing

    function estimate_time!(time_position::Int)
        if exact_zero && iszero(times[time_position])
            for (pair_position, pair) in enumerate(pairs)
                values[pair_position, time_position] = pair[1] == pair[2] ? 1.0 : 0.0
            end
        elseif !isnothing(patterns)
            _single_pass_time_estimates!(
                view(values, :, time_position),
                time_records[time_position],
                pair_index,
                patterns,
                number_of_groups,
            )
        else
            for (pair_position, pair) in enumerate(pairs)
                values[pair_position, time_position] = _mom_shadow_value(
                    time_records[time_position],
                    pair,
                    number_of_groups,
                    dataset.protocol,
                )
            end
        end
        if trace_preservation
            for (pair_position, pair) in enumerate(pairs)
                isempty(pair[1].sites) || continue
                values[pair_position, time_position] = isempty(pair[2].sites) ? 1.0 : 0.0
            end
        end
    end

    if threaded && Threads.nthreads() > 1
        Threads.@threads :static for time_position in eachindex(times)
            estimate_time!(time_position)
        end
    else
        for time_position in eachindex(times)
            estimate_time!(time_position)
        end
    end
    return PTMTimeTraces(
        dataset.nqubits,
        k,
        times,
        pairs,
        values;
        groups = number_of_groups,
        exact_zero = exact_zero,
        trace_preservation = trace_preservation,
    )
end

# Endpoint regression in a shifted Chebyshev basis

function _chebyshev_matrix(times::Vector{Float64}, horizon::Float64, degree::Int)
    matrix = Matrix{Float64}(undef, length(times), degree + 1)
    for (row, time) in enumerate(times)
        x = 2time / horizon - 1
        matrix[row, 1] = 1.0
        degree >= 1 && (matrix[row, 2] = x)
        for order = 2:degree
            matrix[row, order+1] = 2x * matrix[row, order] - matrix[row, order-1]
        end
    end
    return matrix
end

"""
    estimate_ptm_derivatives(traces; degree, exact_intercept=true)

Fit time traces in the shifted Chebyshev basis and evaluate the derivative at
the physical endpoint `t=0`. A QR factorization shared across queries solves
the least-squares fits. The stored
`max_fit_residual` is an in-sample diagnostic, not a certified uniform PTM
error bound.
"""
function estimate_ptm_derivatives(
    traces::PTMTimeTraces;
    degree::Integer,
    exact_intercept::Bool = true,
)
    polynomial_degree = Int(degree)
    polynomial_degree >= 1 || throw(ArgumentError("degree must be positive"))
    length(traces.times) >= polynomial_degree + 1 ||
        throw(ArgumentError("at least degree + 1 distinct times are required"))
    iszero(first(traces.times)) ||
        throw(ArgumentError("the empirical endpoint fit requires a t=0 design point"))
    horizon = maximum(traces.times)
    horizon > 0 || throw(ArgumentError("at least one positive time is required"))
    values = Dict{PauliPair,Float64}()
    residuals = Dict{PauliPair,Float64}()
    basis = _chebyshev_matrix(traces.times, horizon, polynomial_degree)
    derivative_weights =
        [(2 / horizon) * (-1.0)^(order - 1) * order^2 for order = 1:polynomial_degree]
    regression_matrix = if exact_intercept
        matrix = Matrix{Float64}(undef, length(traces.times), polynomial_degree)
        for order = 1:polynomial_degree
            matrix[:, order] .= basis[:, order+1] .- (-1.0)^order
        end
        matrix
    else
        basis
    end
    # The time grid and degree are shared by every PTM coordinate.
    regression_factorization = qr(regression_matrix)
    for (position, pair) in enumerate(traces.pairs)
        output_word, input_word = pair
        if traces.trace_preservation && isempty(output_word.sites)
            values[pair] = 0.0
            residuals[pair] = 0.0
            continue
        end
        observations = view(traces.values, position, :)
        if exact_intercept
            intercept = output_word == input_word ? 1.0 : 0.0
            coefficients = regression_factorization \ (observations .- intercept)
            values[pair] = dot(derivative_weights, coefficients)
            fitted = intercept .+ regression_matrix * coefficients
        else
            coefficients = regression_factorization \ observations
            values[pair] = dot(derivative_weights, view(coefficients, 2:length(coefficients)))
            fitted = basis * coefficients
        end
        residuals[pair] = maximum(abs.(fitted .- observations))
    end
    return PTMDerivativeEstimate(
        traces.nqubits,
        traces.locality,
        polynomial_degree,
        horizon,
        values,
        residuals,
        :empirical_chebyshev,
        exact_intercept,
    )
end

# Local Fierz inversion and descending diagonal-extension recovery

function _word_codes(word::PauliWord, region::AbstractVector{<:Integer})
    codes = zeros(UInt8, length(region))
    positions = Dict(site => position for (position, site) in enumerate(region))
    for (site, axis) in zip(word.sites, word.axes)
        position = get(positions, site, 0)
        position == 0 && throw(ArgumentError("Pauli word is not supported on the region"))
        codes[position] = UInt8(axis)
    end
    return codes
end

function _trace_phase_four(first::UInt8, second::UInt8, third::UInt8, fourth::UInt8)
    phase = 1.0 + 0.0im
    label = UInt8(0)
    for code in (first, second, third, fourth)
        phase *= _PAULI_PRODUCT_PHASE[Int(label)+1, Int(code)+1]
        label = xor(label, code)
    end
    iszero(label) || return 0.0 + 0.0im
    return phase
end

function _packed_local_code(word::PauliWord, region::AbstractVector{<:Integer})
    code = UInt64(0)
    for (site, axis) in zip(word.sites, word.axes)
        position = searchsortedfirst(region, site)
        position <= length(region) && region[position] == site ||
            throw(ArgumentError("Pauli word is not supported on the region"))
        code |= UInt64(axis) << (2 * (position - 1))
    end
    return code
end

function _local_trace_phase(
    first::UInt64,
    right::UInt64,
    second::UInt64,
    left::UInt64,
    region_size::Int,
)
    phase = 1.0 + 0.0im
    for position = 0:(region_size-1)
        shift = 2 * position
        phase *= _trace_phase_four(
            UInt8((first >> shift) & 0x03),
            UInt8((right >> shift) & 0x03),
            UInt8((second >> shift) & 0x03),
            UInt8((left >> shift) & 0x03),
        )
    end
    return phase
end

function _local_chi_value(
    local_ptm::Matrix{Float64},
    region::Vector{Int},
    left::PauliWord,
    right::PauliWord,
)
    region_size = length(region)
    left_code = _packed_local_code(left, region)
    right_code = _packed_local_code(right, region)
    number_of_words = size(local_ptm, 1)
    total = 0.0 + 0.0im
    for first_index = 0:(number_of_words-1)
        first_code = UInt64(first_index)
        second_code = xor(first_code, right_code, left_code)
        phase = _local_trace_phase(first_code, right_code, second_code, left_code, region_size)
        total += phase * local_ptm[first_index+1, Int(second_code)+1]
    end
    return total / number_of_words
end

"""Apply the manuscript's local Fierz transform on every exact nonempty fibre."""
function local_chi_marginals(ptm::PTMDerivativeEstimate)
    marginals = Dict{PauliPair,ComplexF64}()
    for size = 1:ptm.locality, region in _regions_of_size(ptm.nqubits, size)
        number_of_words = 4^size
        words = Vector{PauliWord}(undef, number_of_words)
        for word in local_pauli_basis(region; include_identity = true)
            words[Int(_packed_local_code(word, region))+1] = word
        end
        local_ptm = Matrix{Float64}(undef, number_of_words, number_of_words)
        for first_index in eachindex(words), second_index in eachindex(words)
            query = (words[first_index], words[second_index])
            haskey(ptm.values, query) ||
                throw(ArgumentError("PTM derivative table is missing query $query"))
            local_ptm[first_index, second_index] = ptm.values[query]
        end
        for pair in _exact_pairs_on_region(region)
            marginals[pair] = _local_chi_value(local_ptm, region, pair[1], pair[2])
        end
    end
    return marginals
end

function _restrict_word(word::PauliWord, region::AbstractVector{<:Integer})
    region_set = Set(region)
    sites = Int[]
    axes = PauliAxis[]
    for (site, axis) in zip(word.sites, word.axes)
        site in region_set || continue
        push!(sites, site)
        push!(axes, axis)
    end
    return PauliWord(sites, axes)
end

function _propagate_to_restrictions!(
    corrections::Dict{PauliPair,ComplexF64},
    pair::PauliPair,
    coefficient::ComplexF64,
)
    left, right = pair
    support = _union_sites(left, right)
    support_size = length(support)
    support_size <= 1 && return
    left_codes = _word_codes(left, support)
    right_codes = _word_codes(right, support)
    for mask = UInt(1):((UInt(1)<<support_size)-UInt(2))
        retained = Int[]
        removable = true
        for position = 1:support_size
            if !iszero(mask & (UInt(1) << (position - 1)))
                push!(retained, support[position])
            elseif left_codes[position] != right_codes[position]
                removable = false
                break
            end
        end
        removable || continue
        restricted = (_restrict_word(left, retained), _restrict_word(right, retained))
        corrections[restricted] = get(corrections, restricted, 0.0 + 0.0im) + coefficient
    end
    return
end

function _extract_hamiltonian_and_dissipative(
    chi::Dict{PauliPair,ComplexF64},
    nqubits::Int,
    locality::Int,
)
    identity_word = PauliWord()
    hamiltonian = Dict{PauliWord,Float64}()
    dissipative = Dict{PauliPair,ComplexF64}()
    hermiticity_residual = 0.0
    for size = 1:locality, region in _regions_of_size(nqubits, size)
        for word in local_pauli_basis(region; include_identity = false)
            _union_sites(word, identity_word) == region || continue
            left_value = get(chi, (word, identity_word), 0.0 + 0.0im)
            right_value = get(chi, (identity_word, word), 0.0 + 0.0im)
            raw = (im / 2) * (left_value - right_value)
            hermiticity_residual = max(hermiticity_residual, abs(imag(raw)))
            hamiltonian[word] = real(raw)
        end
    end
    # `chi` already contains every exact fibre with union support <= k.
    # Iterating it avoids a quadratic scan over all weight-<=k Pauli words
    # (more than a billion candidate pairs at n=20, k=3).
    for ((left, right), raw) in chi
        isempty(left.sites) && continue
        isempty(right.sites) && continue
        reverse = get(chi, (right, left), 0.0 + 0.0im)
        hermiticity_residual = max(hermiticity_residual, abs(raw - conj(reverse)) / 2)
        # The manuscript defines G[P,Q] = chi[P,Q] directly.  Keep that raw
        # estimate here; the residual above diagnoses, but does not silently
        # project away, finite-sample non-Hermiticity.
        dissipative[(left, right)] = raw
    end
    return hamiltonian, dissipative, hermiticity_residual
end

"""
    recover_lindbladian_coefficients(ptm)

Run the full support-free descending inversion (Algorithm 1 in the manuscript),
then return the unique traceless-gauge canonical Hamiltonian and Kossakowski
coefficients.  Original jump channels or a particular overlapping block
decomposition are not identifiable and are intentionally not returned.
"""
function recover_lindbladian_coefficients(ptm::PTMDerivativeEstimate)
    marginals = local_chi_marginals(ptm)
    corrections = Dict{PauliPair,ComplexF64}()
    chi = Dict{PauliPair,ComplexF64}()
    for size = ptm.locality:-1:1
        for region in _regions_of_size(ptm.nqubits, size)
            for pair in _exact_pairs_on_region(region)
                coefficient = marginals[pair] - get(corrections, pair, 0.0 + 0.0im)
                chi[pair] = coefficient
                _propagate_to_restrictions!(corrections, pair, coefficient)
            end
        end
    end
    hamiltonian, dissipative, residual =
        _extract_hamiltonian_and_dissipative(chi, ptm.nqubits, ptm.locality)
    return CoefficientLearningResult(
        ptm.nqubits,
        ptm.locality,
        ptm,
        marginals,
        chi,
        hamiltonian,
        dissipative,
        residual,
    )
end

"""
    guarded_structure_learning(ptm, threshold; margin, amplification_bound,
                               tail_bound, ptm_error_bound)

Run the paper's guarded sparse peeling algorithm. `assumptions_checked=true`
means that the caller supplied values satisfying the theorem's numerical
inequalities: `0 < margin < threshold`, `B*tail <= margin/2`, and
`ptm_error_bound <= margin/(2B)`. It is deliberately not called a certificate:
the routine cannot establish that the supplied `B`, tail, or uniform PTM-error
bounds are valid for an unknown physical model.
Supply all four bounds together to request these checks; otherwise omit all four.
"""
function guarded_structure_learning(
    ptm::PTMDerivativeEstimate,
    threshold::Real;
    margin::Union{Nothing,Real} = nothing,
    amplification_bound::Union{Nothing,Real} = nothing,
    tail_bound::Union{Nothing,Real} = nothing,
    ptm_error_bound::Union{Nothing,Real} = nothing,
)
    lambda = Float64(threshold)
    isfinite(lambda) && lambda > 0 || throw(ArgumentError("threshold must be finite and positive"))
    supplied = (
        !isnothing(margin),
        !isnothing(amplification_bound),
        !isnothing(tail_bound),
        !isnothing(ptm_error_bound),
    )
    any(supplied) &&
        !all(supplied) &&
        throw(
            ArgumentError(
                "margin, amplification_bound, tail_bound, and ptm_error_bound must be supplied together",
            ),
        )
    assumptions_checked = false
    margin_value = isnothing(margin) ? nothing : Float64(margin)
    amplification_value = isnothing(amplification_bound) ? nothing : Float64(amplification_bound)
    tail_value = isnothing(tail_bound) ? nothing : Float64(tail_bound)
    if all(supplied)
        error_value = Float64(ptm_error_bound)
        isfinite(margin_value) && 0 < margin_value < lambda || throw(
            ArgumentError("margin must be finite and lie strictly between zero and threshold"),
        )
        isfinite(amplification_value) && amplification_value >= 1 ||
            throw(ArgumentError("amplification_bound must be finite and at least one"))
        isfinite(tail_value) && tail_value >= 0 ||
            throw(ArgumentError("tail_bound must be finite and nonnegative"))
        isfinite(error_value) && error_value >= 0 ||
            throw(ArgumentError("ptm_error_bound must be finite and nonnegative"))
        amplification_value * tail_value <= margin_value / 2 ||
            throw(ArgumentError("the supplied tail bound violates B*rho <= margin/2"))
        error_value <= margin_value / (2amplification_value) ||
            throw(ArgumentError("the supplied PTM error violates epsilon_L <= margin/(2B)"))
        assumptions_checked = true
    end

    marginals = local_chi_marginals(ptm)
    corrections = Dict{PauliPair,ComplexF64}()
    accepted = Dict{PauliPair,ComplexF64}()
    for size = ptm.locality:-1:1
        for region in _regions_of_size(ptm.nqubits, size)
            for pair in _exact_pairs_on_region(region)
                coefficient = marginals[pair] - get(corrections, pair, 0.0 + 0.0im)
                abs(coefficient) > lambda || continue
                accepted[pair] = coefficient
                _propagate_to_restrictions!(corrections, pair, coefficient)
            end
        end
    end
    return StructureLearningResult(
        ptm.nqubits,
        ptm.locality,
        lambda,
        accepted,
        marginals,
        assumptions_checked,
        margin_value,
        amplification_value,
        tail_value,
        isnothing(ptm_error_bound) ? nothing : Float64(ptm_error_bound),
    )
end

"""Unconditional thresholding of a full generic coefficient estimate."""
function threshold_structure(result::CoefficientLearningResult, threshold::Real)
    lambda = Float64(threshold)
    isfinite(lambda) && lambda > 0 || throw(ArgumentError("threshold must be finite and positive"))
    return Dict(pair => value for (pair, value) in result.chi if abs(value) > lambda)
end

# End-to-end in-memory learning interfaces

"""
    learn_coefficients(dataset, locality; degree, groups=5, ...)

Estimate shared-shot PTM traces, fit endpoint derivatives, and recover the
generic coefficients with Algorithm 1. Returns a `CoefficientLearningResult`;
physicality is imposed separately with `project_to_valid_lindbladian`.
"""
function learn_coefficients(
    dataset::ProcessShadowDataset,
    locality::Integer;
    degree::Integer,
    groups::Integer = 5,
    exact_zero::Bool = true,
    trace_preservation::Bool = true,
    exact_intercept::Bool = true,
    threaded::Bool = true,
)
    traces = estimate_ptm_time_traces(
        dataset,
        locality;
        groups = groups,
        exact_zero = exact_zero,
        trace_preservation = trace_preservation,
        threaded = threaded,
    )
    ptm = estimate_ptm_derivatives(traces; degree = degree, exact_intercept = exact_intercept)
    return recover_lindbladian_coefficients(ptm)
end

"""
    learn_structure(dataset, locality; degree, threshold, groups=5, ...)

Estimate PTM traces and endpoint derivatives, then run guarded Algorithm 2.
Returns a `StructureLearningResult`; extra keywords supply the peeling bounds.
"""
function learn_structure(
    dataset::ProcessShadowDataset,
    locality::Integer;
    degree::Integer,
    threshold::Real,
    groups::Integer = 5,
    exact_zero::Bool = true,
    trace_preservation::Bool = true,
    exact_intercept::Bool = true,
    threaded::Bool = true,
    kwargs...,
)
    traces = estimate_ptm_time_traces(
        dataset,
        locality;
        groups = groups,
        exact_zero = exact_zero,
        trace_preservation = trace_preservation,
        threaded = threaded,
    )
    ptm = estimate_ptm_derivatives(traces; degree = degree, exact_intercept = exact_intercept)
    return guarded_structure_learning(ptm, threshold; kwargs...)
end
