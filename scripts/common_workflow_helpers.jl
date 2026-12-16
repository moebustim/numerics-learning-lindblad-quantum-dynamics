# Shared configuration and table helpers for the editable example drivers.
# Like common_dense_chain_learning.jl in the public companion repository, this
# file is included by its callers. It contains no learning or simulation logic.

"""Return a configuration with selected fields replaced, retaining its concrete type."""
function replace_config(config::T; kwargs...) where {T}
    fields = fieldnames(T)
    values = Dict{Symbol,Any}(field => getfield(config, field) for field in fields)
    for (field, value) in kwargs
        haskey(values, field) || throw(ArgumentError("unknown configuration field: $field"))
        values[field] = value
    end
    return T(; (field => values[field] for field in fields)...)
end

"""
    write_tsv(path, header, rows)

Write the drivers' unquoted tab-separated fields in the supplied column order.
Callers own the schema and create the output directory. The existing TSV bytes
and numeric formatting are preserved; no table-library dependency is needed.
"""
function write_tsv(path::AbstractString, header, rows)
    open(path, "w") do io
        println(io, join(header, '\t'))
        for row in rows
            println(io, join(row, '\t'))
        end
    end
    return nothing
end
