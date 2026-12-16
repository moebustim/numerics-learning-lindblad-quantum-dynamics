#!/usr/bin/env julia
# Export maintained working files without private Git history or generated acquisitions.
# Inspect first: julia --startup-file=no dev/prepare_public_release.jl --dry-run
# Export: julia --startup-file=no dev/prepare_public_release.jl --output=reproduced/public_release/source
# The destination must be new or empty. A checksum receipt is written beside it.

module PublicRelease

using Dates
using SHA
using TOML

const ROOT = normpath(joinpath(@__DIR__, ".."))
const SOURCE_DIRECTORIES =
    ("src", "scripts", "config", "test", "docs", "reproducibility", "figures", "dev", ".github")
const ROOT_FILES = (
    "Project.toml",
    "Manifest.toml",
    "README.md",
    "CITATION.cff",
    "LICENSE",
    "plotter.jl",
    "figure-pdf.sha256",
    "requirements.txt",
    ".gitignore",
    ".gitattributes",
    ".JuliaFormatter.toml",
)
const EXTENSIONS = Set((
    ".jl",
    ".toml",
    ".md",
    ".yml",
    ".yaml",
    ".json",
    ".cff",
    ".txt",
    ".sh",
    ".tsv",
    ".svg",
    ".tex",
    ".bib",
    ".py",
))
const EXCLUDED_DIRECTORIES =
    Set(("runs", "results", "reproduced", "checkpoints", "node_modules", "__pycache__"))
const SELECTED_DATA = Set(("cloud_n9", "grid_n16", "gapped_n9", "improved_learning", "numerics"))
const REFERENCE_PDFS = (
    "figures/robustness/fig_components.pdf",
    "figures/robustness/fig_tails.pdf",
    "figures/robustness/fig_transfer.pdf",
)
const MAXIMUM_FILE_BYTES = 10 * 1024^2
const MAXIMUM_EXPORT_BYTES = 50 * 1024^2

checksum(path) = bytes2hex(open(SHA.sha256, path))
normalized(path) = Sys.iswindows() ? lowercase(normpath(abspath(path))) : normpath(abspath(path))

function within(path, parent)
    relative = relpath(normalized(path), normalized(parent))
    parts = splitpath(relative)
    return !isabspath(relative) && (isempty(parts) || first(parts) != "..")
end

"""Reject links, junctions, and any resolved path outside the intended directory."""
function checked_existing(path, parent)
    (ispath(path) || islink(path)) || error("path is missing: $path")
    islink(path) && error("symbolic links are not exported: $path")
    resolved = realpath(path)
    normalized(resolved) == normalized(path) || error("redirected filesystem path: $path")
    within(resolved, parent) || error("path escapes the allowed directory: $path")
    return resolved
end

function checked_ancestors(path, root)
    candidate = abspath(path)
    within(candidate, root) || error("path escapes the source workspace: $path")
    while normalized(candidate) != normalized(root)
        if ispath(candidate) || islink(candidate)
            checked_existing(candidate, root)
        end
        parent = dirname(candidate)
        parent != candidate || error("filesystem root reached unexpectedly")
        candidate = parent
    end
    return nothing
end

function excluded_name(name)
    lowered = lowercase(name)
    startswith(name, ".") && return true
    lowered in ("thumbs.db", "desktop.ini") && return true
    return occursin(r"^(credentials|secrets?|tokens?)([._-]|$)", lowered)
end

function inspect_file(path, root)
    checked_existing(path, root)
    isfile(path) || error("expected a regular source file: $path")
    filesize(path) <= MAXIMUM_FILE_BYTES || error("source file exceeds 10 MiB: $path")
    contents = read(path, String)
    # Scan ASCII credential patterns in both text and binary PDFs.
    for pattern in (
        r"-----BEGIN (?:OPENSSH |RSA |EC |DSA )?PRIVATE KEY-----"a,
        r"\bgh[pousr]_[A-Za-z0-9]{30,}\b"a,
        r"\bAKIA[A-Z0-9]{16}\b"a,
    )
        occursin(pattern, contents) && error("possible credential in source file: $path")
    end
    return Dict{String,Any}(
        "path" => replace(relpath(path, root), '\\' => '/'),
        "bytes" => filesize(path),
        "sha256" => checksum(path),
    )
end

"""Enumerate current maintained files, including untracked additions and excluding deletions."""
function source_inventory(root = ROOT)
    root = realpath(root)
    records = Dict{String,Any}[]
    excluded = String[]
    for name in ROOT_FILES
        path = joinpath(root, name)
        isfile(path) || error("required release file is missing: $name")
        push!(records, inspect_file(path, root))
    end
    for name in SOURCE_DIRECTORIES
        directory = joinpath(root, name)
        checked_existing(directory, root)
        isdir(directory) || error("required source directory is missing: $name")
        for (parent, directories, filenames) in walkdir(directory; follow_symlinks = false)
            checked_existing(parent, root)
            filter!(directories) do child
                path = joinpath(parent, child)
                checked_existing(path, root)
                relative = replace(relpath(path, root), '\\' => '/')
                keep = !excluded_name(child) && !(lowercase(child) in EXCLUDED_DIRECTORIES)
                keep &= relative != "figures/numerics"
                if normalized(parent) == normalized(joinpath(root, "reproducibility", "data"))
                    keep &= child in SELECTED_DATA
                end
                keep || push!(excluded, relative * "/")
                return keep
            end
            for filename in filenames
                path = joinpath(parent, filename)
                checked_existing(path, root)
                relative = replace(relpath(path, root), '\\' => '/')
                extension = lowercase(splitext(filename)[2])
                keep = !excluded_name(filename) && extension in EXTENSIONS
                keep |= relative in REFERENCE_PDFS
                if normalized(parent) == normalized(joinpath(root, "reproducibility", "data"))
                    keep &= filename == "manifest.toml"
                end
                if keep
                    push!(records, inspect_file(path, root))
                else
                    push!(excluded, relative)
                end
            end
        end
    end
    sort!(records; by = record -> record["path"])
    length(unique(record["path"] for record in records)) == length(records) ||
        error("duplicate export path")
    sum(record["bytes"] for record in records) <= MAXIMUM_EXPORT_BYTES ||
        error("source export exceeds 50 MiB; review generated files")
    return (; root, records, excluded = sort!(excluded))
end

function validate_destination(output, root)
    root = realpath(root)
    destination = abspath(isabspath(output) ? output : joinpath(root, output))
    allowed = joinpath(root, "reproduced")
    within(destination, allowed) && normalized(destination) != normalized(allowed) ||
        error("export destination must be strictly inside reproduced/")
    checked_ancestors(destination, root)
    if ispath(destination)
        isdir(destination) && isempty(readdir(destination)) ||
            error("export destination must be new or empty")
    end
    receipt = destination * ".manifest.toml"
    checked_ancestors(receipt, root)
    (ispath(receipt) || islink(receipt)) && error("export checksum receipt already exists")
    return (; destination, receipt)
end

"""Copy a checked source snapshot; never overwrite existing files or initialize Git."""
function prepare_release(output = "reproduced/public_release/source"; root = ROOT, dry_run = false)
    inventory = source_inventory(root)
    locations = validate_destination(output, inventory.root)
    if !dry_run
        mkpath(locations.destination)
        for record in inventory.records
            source = joinpath(inventory.root, record["path"])
            target = joinpath(locations.destination, record["path"])
            checked_existing(source, inventory.root)
            checksum(source) == record["sha256"] || error("source changed during export: $source")
            checked_ancestors(target, inventory.root)
            mkpath(dirname(target))
            cp(source, target; force = false, follow_symlinks = false)
            checksum(source) == checksum(target) == record["sha256"] ||
                error("source/destination checksum mismatch: $source")
        end
        copied = Set(
            replace(relpath(joinpath(parent, name), locations.destination), '\\' => '/') for
            (parent, _, names) in walkdir(locations.destination) for name in names
        )
        copied == Set(record["path"] for record in inventory.records) ||
            error("exported file inventory differs from the source snapshot")
        receipt = Dict(
            "schema_version" => 1,
            "created_utc" => string(Dates.now(Dates.UTC)),
            "scope" => "Current maintained working files; excludes Git history, raw runs, caches and unselected datasets.",
            "source_directory" => inventory.root,
            "export_directory" => locations.destination,
            "files" => inventory.records,
            "excluded_maintained_paths" => inventory.excluded,
        )
        open(locations.receipt, "w") do io
            TOML.print(io, receipt; sorted = true)
        end
    end
    return (; inventory..., locations..., dry_run)
end

function main(arguments = ARGS)
    output, dry_run = "reproduced/public_release/source", false
    for argument in arguments
        if argument in ("--help", "-h")
            println(
                "usage: julia dev/prepare_public_release.jl [--dry-run] [--output=reproduced/DIRECTORY]",
            )
            return nothing
        elseif argument == "--dry-run"
            dry_run = true
        elseif startswith(argument, "--output=")
            output = argument[(length("--output=")+1):end]
            isempty(output) && error("--output requires a destination")
        else
            error("unknown argument: $argument")
        end
    end
    result = prepare_release(output; dry_run)
    verb = dry_run ? "Would export" : "Exported"
    println(
        "$verb $(length(result.records)) maintained files ($(sum(record["bytes"] for record in result.records)) bytes).",
    )
    println("Source folder: $(result.destination)")
    println("Checksum receipt: $(result.receipt)")
    println("Git history and generated acquisitions are excluded; no Git operation was performed.")
    !isempty(result.excluded) &&
        println("Skipped $(length(result.excluded)) unsupported or excluded maintained paths.")
    return nothing
end

end

abspath(PROGRAM_FILE) == abspath(@__FILE__) && PublicRelease.main()
