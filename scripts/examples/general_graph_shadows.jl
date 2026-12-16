# Demonstrate process-shadow simulation on a nongeometric four-qubit model.
# Run from the repository root:
#   julia --project=. scripts/examples/general_graph_shadows.jl
# Edit the operators, design, and seed below; overlap estimates print to stdout.
# This top-level example runs immediately and does not perform generator learning.

using LearningLindbladian

# A four-qubit generator on a small nongeometric hypergraph.
# ---------------------------------------------------------------------------
# Editable Hamiltonian and correlated jump operators
# ---------------------------------------------------------------------------
h14 = PauliLocalOperator([1, 4], [PauliTerm(0.30, PauliWord([1, 4], "XX"))])
h23 = PauliLocalOperator([2, 3], [PauliTerm(-0.20, PauliWord([2, 3], "ZZ"))])

# Correlated lowering on the noncontiguous edge {1, 3}:
# sigma^- tensor sigma^- = (XX + iXY + iYX - YY)/4.
lower13 = PauliLocalOperator(
    [1, 3],
    [
        PauliTerm(0.25, PauliWord([1, 3], "XX")),
        PauliTerm(0.25im, PauliWord([1, 3], "XY")),
        PauliTerm(0.25im, PauliWord([1, 3], "YX")),
        PauliTerm(-0.25, PauliWord([1, 3], "YY")),
    ],
)

model = LocalLindbladian(4; hamiltonian = [h14, h23], jumps = [LocalJump(lower13; rate = 0.4)])

# ---------------------------------------------------------------------------
# Prepare the sampling design and acquire shadows
# ---------------------------------------------------------------------------
design = ProcessShadowDesign([0.0, 0.05, 0.10], 1_000)
dataset = simulate_process_shadows(
    model,
    design;
    seed = 0x5eed,
    backend = QuantumOpticsBackend(reltol = 1e-8, abstol = 1e-10),
)

# ---------------------------------------------------------------------------
# Estimate and print the selected channel overlap
# ---------------------------------------------------------------------------
P = PauliWord([1, 4], "XX")
Q = PauliWord([2], "Z")
for time_id in eachindex(design.times)
    estimate = estimate_overlap(dataset, time_id, P, Q; groups = 5)
    println("t=$(design.times[time_id]): 2^-n Tr[P E_t(Q)] ≈ $estimate")
end
