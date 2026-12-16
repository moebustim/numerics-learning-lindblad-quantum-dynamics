#!/usr/bin/env julia
# Rebuild the selected paper figures from compact tables; no simulation packages.
# Run: julia --startup-file=no plotter.jl [OUTPUT_DIRECTORY]
# Historical selected baselines: append --reference.
# Fresh numerical rerun: append --rerun=RESULT_DIRECTORY.

include(joinpath(@__DIR__, "reproducibility", "artifact_tools.jl"))
Base.include(PublicationArtifacts, joinpath(@__DIR__, "reproducibility", "improved_figures.jl"))
Base.include(PublicationArtifacts, joinpath(@__DIR__, "reproducibility", "rerun_figures.jl"))

function main_plotter(arguments = ARGS)
    usage = """
    usage: julia plotter.jl [OUTPUT_DIRECTORY] [--improved] [--data=INPUT_DIRECTORY]
           julia plotter.jl --reference [OUTPUT_DIRECTORY]
           julia plotter.jl --rerun=RESULT_DIRECTORY [OUTPUT_DIRECTORY]
    Default: seven selected paper and estimator-comparison SVGs, plus plotting TSVs.
    --reference: three historical baseline SVGs for the same selected campaigns.
    --rerun: independently regenerated data, with its own checksummed provenance.
    """
    arguments in (["--help"], ["-h"]) && (println(usage); return nothing)
    output, data = nothing, nothing
    mode, selected = :paper, false
    index = 1
    while index <= length(arguments)
        argument = arguments[index]
        if argument in ("--improved", "--reference") || startswith(argument, "--rerun=")
            selected && error("select only one plotting mode")
            selected = true
            if startswith(argument, "--rerun=")
                isnothing(data) || error("--rerun and --data are mutually exclusive")
                data = argument[(length("--rerun=")+1):end]
                isempty(data) && error("--rerun requires an input directory")
                mode = :rerun
            else
                mode = argument == "--reference" ? :reference : :paper
            end
        elseif argument == "--data" || startswith(argument, "--data=")
            isnothing(data) || error("an input directory may be supplied only once")
            if argument == "--data"
                index += 1
                index <= length(arguments) || error("--data requires an input directory")
                data = arguments[index]
            else
                data = argument[(length("--data=")+1):end]
            end
            isempty(data) && error("--data requires an input directory")
        elseif startswith(argument, "--")
            error(usage)
        else
            isnothing(output) || error(usage)
            output = argument
        end
        index += 1
    end
    mode == :reference && !isnothing(data) && error("--reference uses the frozen reference bundle")
    output = if isnothing(output)
        mode == :rerun ? joinpath(abspath(data), "figures") : joinpath(@__DIR__, "figures")
    else
        abspath(output)
    end
    count = if mode == :reference
        PublicationArtifacts.write_figures(output)
    elseif mode == :rerun
        PublicationArtifacts.write_rerun_figures(output; data = abspath(data))
    else
        data =
            isnothing(data) ? joinpath(PublicationArtifacts.DATA, "improved_learning") :
            abspath(data)
        PublicationArtifacts.write_improved_figures(output; data)
    end
    println("Regenerated $count $(string(mode)) SVG figures in $output")
    return nothing
end

abspath(PROGRAM_FILE) == abspath(@__FILE__) && main_plotter()
