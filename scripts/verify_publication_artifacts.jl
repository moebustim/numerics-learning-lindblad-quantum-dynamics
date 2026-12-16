#!/usr/bin/env julia
# Check frozen tables, recorded provenance, and exact figure regeneration.
# Run from the repository root:
#   julia --startup-file=no scripts/verify_publication_artifacts.jl
# No configuration edits or raw simulation data are required.
# This wrapper prints verification results and does not start acquisition.
# Its validation helpers live in reproducibility/artifact_tools.jl.

include(joinpath(@__DIR__, "..", "reproducibility", "artifact_tools.jl"))
Base.include(
    PublicationArtifacts,
    joinpath(@__DIR__, "..", "reproducibility", "improved_figures.jl"),
)
isempty(ARGS) || error("usage: julia scripts/verify_publication_artifacts.jl")
tables = PublicationArtifacts.verify_bundle()
figures = PublicationArtifacts.verify_figures()
println("Verified $tables frozen artifacts and $figures reproducible reference figures.")
improved = PublicationArtifacts.verify_improved_bundle()
improved_figures = PublicationArtifacts.verify_improved_figures()
println(
    "Verified $(length(improved.aggregate)) improved aggregate cells and $improved_figures reproducible paper/comparison figures.",
)
println(
    "Scope: checksums, table schemas, recorded provenance links, aggregates, and exact SVG regeneration.",
)
println(
    "This verifies compact exports; it does not rerun raw-data acquisition or certify theorem assumptions.",
)
