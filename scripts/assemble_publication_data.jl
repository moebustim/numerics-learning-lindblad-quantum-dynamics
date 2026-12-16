#!/usr/bin/env julia
# Export compact historical tables using the declared assembly map.
# Run from the repository root:
#   julia --startup-file=no scripts/assemble_publication_data.jl SOURCE_REPOSITORY
# The source is an original acquisition export; the default is this repository.
# Source paths are listed in reproducibility/assembly_plan.toml.
# Outputs go to reproducibility/data/; differing frozen files are rejected.
# This file is a command-line wrapper; including it also executes the export.

include(joinpath(@__DIR__, "..", "reproducibility", "artifact_tools.jl"))
length(ARGS) <= 1 || error("usage: julia scripts/assemble_publication_data.jl [SOURCE_REPOSITORY]")
source = isempty(ARGS) ? PublicationArtifacts.ROOT : abspath(only(ARGS))
count = PublicationArtifacts.assemble(source)
println("Assembled and verified $count byte-identical frozen reference artifacts.")
