#!/usr/bin/env julia
# Check or apply the repository's Julia formatting without changing parsed syntax.
# Run: julia --project=dev dev/format.jl --check  (or --write)

using JuliaFormatter

"""List maintained Julia files, excluding raw data and verification checkouts."""
function julia_sources(repository)
    paths = String[]
    for directory in ("src", "scripts", "test", "dev", "reproducibility")
        root = joinpath(repository, directory)
        isdir(root) || continue
        for (parent, _, filenames) in walkdir(root), filename in filenames
            endswith(filename, ".jl") && push!(paths, joinpath(parent, filename))
        end
    end
    plotter = joinpath(repository, "plotter.jl")
    isfile(plotter) && push!(paths, plotter)
    return sort!(paths)
end

# Source locations are the only syntax-tree differences allowed during formatting.
function without_source_locations(value)
    value isa Expr || return value
    return Expr(
        value.head,
        [
            without_source_locations(argument) for
            argument in value.args if !(argument isa LineNumberNode)
        ]...,
    )
end

function syntax_tree(text)
    return without_source_locations(Meta.parseall(text))
end

function main(arguments = ARGS)
    arguments in (["--check"], ["--write"]) ||
        error("usage: julia --project=dev dev/format.jl --check|--write")
    repository = normpath(joinpath(@__DIR__, ".."))
    changed = String[]
    paths = julia_sources(repository)
    for path in paths
        original = read(path, String)
        formatted = format_text(original; indent = 4, margin = 100, format_docstrings = false)
        formatted = rstrip(formatted) * "\n"
        syntax_tree(original) == syntax_tree(formatted) ||
            error("formatter changed parsed syntax: $(relpath(path, repository))")
        if original != formatted
            push!(changed, relpath(path, repository))
            arguments == ["--write"] && write(path, formatted)
        end
    end
    println("Checked $(length(paths)) Julia files; $(length(changed)) need formatting.")
    foreach(println, changed)
    arguments == ["--check"] && !isempty(changed) && exit(1)
end

abspath(PROGRAM_FILE) == abspath(@__FILE__) && main()
