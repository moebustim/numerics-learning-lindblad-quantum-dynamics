# Included inside PublicationArtifacts. Rendering uses frozen tables only.
# Read from top to bottom: SVG primitives, experiment-specific curves, then file I/O.

# SVG escaping, labels, and curve validation.
xml(value) = replace(string(value), '&'=>"&amp;", '<'=>"&lt;", '>'=>"&gt;", '"'=>"&quot;")
fmt(value) = @sprintf("%.3f", value)
tick(value) = @sprintf("%.2g", value)

function curve(label, x, y; errors = zeros(length(y)), color = "#1764a0", dashed = false)
    length(x) == length(y) == length(errors) || error("curve dimensions differ")
    all(isfinite, vcat(x, y, errors)) || error("nonfinite curve")
    all(>=(0), errors) || error("negative error bar")
    return (; label, x = Float64.(x), y = Float64.(y), errors = Float64.(errors), color, dashed)
end

"""Deterministic vector plot, with explicit units, scales, uncertainty, and captions."""
function chart(title, subtitle, ylabel, curves; logy = true, notes = String[], ylimits = nothing)
    xs = vcat((c.x for c in curves)...)
    all(>(0), xs) || error("nonpositive logarithmic x coordinate")
    ys = vcat((vcat(c.y-c.errors, c.y+c.errors) for c in curves)...)
    logy && !all(>(0), ys) && error("nonpositive logarithmic y coordinate/error bar")
    xlo, xhi = extrema(log10.(xs))
    xhi > xlo || error("plot needs two distinct x values")
    xpad = (xhi-xlo)*0.045
    xlo -= xpad
    xhi += xpad
    transform = logy ? log10 : identity
    if isnothing(ylimits)
        ylo, yhi = extrema(transform.(ys))
        ypad = max((yhi-ylo)*0.09, 0.025)
        ylo -= ypad
        yhi += ypad
    else
        ylo, yhi = transform.(ylimits)
    end
    left, right, top, bottom = 105.0, 855.0, 105.0, 395.0
    px(x) = left + (log10(x)-xlo)/(xhi-xlo)*(right-left)
    py(y) = bottom - (transform(y)-ylo)/(yhi-ylo)*(bottom-top)
    extra_legend_height = 23 * max(cld(length(curves), 2) - 2, 0)
    height = 590 + extra_legend_height
    io = IOBuffer()
    println(
        io,
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"900\" height=\"$height\" viewBox=\"0 0 900 $height\" role=\"img\">",
    )
    println(
        io,
        "<title>$(xml(title))</title><desc>$(xml(join(vcat([subtitle],notes), "; ")))</desc>",
    )
    println(
        io,
        "<rect width=\"900\" height=\"$height\" fill=\"white\"/><g font-family=\"Arial, Helvetica, sans-serif\" fill=\"#17212b\">",
    )
    println(
        io,
        "<text x=\"45\" y=\"37\" font-size=\"23\" font-weight=\"bold\">$(xml(title))</text>",
    )
    println(io, "<text x=\"45\" y=\"65\" font-size=\"14\">$(xml(subtitle))</text>")
    for (dimension, lo, hi) in ((:x, xlo, xhi), (:y, ylo, yhi))
        if dimension == :y && !logy
            ticks = [value for value = 0.0:0.2:1.0 if lo <= value <= hi]
        else
            ticks = [Float64(i) for i = ceil(Int, lo):floor(Int, hi)]
            if length(ticks) < 2
                ticks = sort!([
                    exponent + log10(mantissa) for exponent = floor(Int, lo):ceil(Int, hi) for
                    mantissa in (1.0, 2.0, 5.0) if lo <= exponent + log10(mantissa) <= hi
                ])
            end
        end
        for position in ticks
            value = dimension == :x || logy ? 10.0^position : position
            if dimension == :x
                x=fmt(px(value))
                println(
                    io,
                    "<path d=\"M$x $top V$bottom\" stroke=\"#e2e6ea\"/><text x=\"$x\" y=\"420\" font-size=\"12\" text-anchor=\"middle\">$(tick(value))</text>",
                )
            else
                y=fmt(py(value))
                println(
                    io,
                    "<path d=\"M$left $y H$right\" stroke=\"#e2e6ea\"/><text x=\"94\" y=\"$(fmt(py(value)+4))\" font-size=\"12\" text-anchor=\"end\">$(tick(value))</text>",
                )
            end
        end
    end
    println(io, "<path d=\"M$left $top V$bottom H$right\" stroke=\"#17212b\" fill=\"none\"/>")
    println(
        io,
        "<text x=\"480\" y=\"451\" text-anchor=\"middle\" font-size=\"14\">Channel uses per independent replicate (log scale)</text>",
    )
    println(
        io,
        "<text transform=\"translate(28 250) rotate(-90)\" text-anchor=\"middle\" font-size=\"14\">$(xml(ylabel))</text>",
    )
    for (index, c) in enumerate(curves)
        points=join(("$(fmt(px(x))),$(fmt(py(y)))" for (x, y) in zip(c.x, c.y)), " ")
        dash=c.dashed ? " stroke-dasharray=\"7 5\"" : ""
        println(
            io,
            "<polyline points=\"$points\" fill=\"none\" stroke=\"$(c.color)\" stroke-width=\"2\"$dash/>",
        )
        for (x, y, e) in zip(c.x, c.y, c.errors)
            cx, cy=fmt(px(x)), fmt(py(y))
            if e > 0
                upper, lower=fmt(py(y+e)), fmt(py(y-e))
                println(
                    io,
                    "<path d=\"M$cx $upper V$lower M$(fmt(px(x)-4)) $upper H$(fmt(px(x)+4)) M$(fmt(px(x)-4)) $lower H$(fmt(px(x)+4))\" stroke=\"$(c.color)\"/>",
                )
            end
            c.dashed || println(io, "<circle cx=\"$cx\" cy=\"$cy\" r=\"3.4\" fill=\"$(c.color)\"/>")
        end
        lx=105+(index-1)%2*375
        ly=480+div(index-1, 2)*23
        println(
            io,
            "<path d=\"M$lx $ly h28\" stroke=\"$(c.color)\" stroke-width=\"2\"$dash/><text x=\"$(lx+36)\" y=\"$(ly+4)\" font-size=\"12\">$(xml(c.label))</text>",
        )
    end
    for (i, note) in enumerate(notes)
        println(
            io,
            "<text x=\"45\" y=\"$(541+extra_legend_height+(i-1)*18)\" font-size=\"11\" fill=\"#48535f\">$(xml(note))</text>",
        )
    end
    println(io, "</g></svg>")
    return String(take!(io))
end

# Frozen experiment tables and the three selected reference figure definitions.
function table_rows(data, id, name)
    return last(read_table(joinpath(data, id, name)))
end

"""Return filename-to-SVG text for all candidate figures after verifying the frozen bundle."""
function render_figures(data = DATA)
    verify_bundle(data)
    output=Dict{String,String}()
    # Known-family grids: maximum errors, accuracy target, and no-data baseline.
    for (id, title) in [("grid_n16", "Grid n=16"), ("cloud_n9", "Cloud grid n=9")]
        rows=table_rows(data, id, "aggregate.tsv")
        sort!(rows; by = r->number(r, "shots_per_positive_time"))
        metadata=TOML.parsefile(joinpath(data, id, "analysis.toml"))
        x=[number(r, "total_shots_per_replicate") for r in rows]
        curves=[
            curve(
                "Raw recovery",
                x,
                [number(r, "raw_linf_mean") for r in rows];
                errors = [number(r, "raw_linf_sem") for r in rows],
            ),
            curve(
                "Model-family projection",
                x,
                [number(r, "projected_linf_mean") for r in rows];
                errors = [number(r, "projected_linf_sem") for r in rows],
                color = "#bc4b22",
            ),
            curve(
                "Predeclared target 0.05",
                [first(x), last(x)],
                fill(metadata["accuracy_target_linf"], 2);
                color = "#35734c",
                dashed = true,
            ),
            curve(
                "No-data midpoint baseline",
                [first(x), last(x)],
                fill(metadata["interval_midpoint_recovery_linf"], 2);
                color = "#697481",
                dashed = true,
            ),
        ]
        output["reference_$(id)_coefficients.svg"]=chart(
            "$title: coefficient recovery",
            "Known operator family; heterogeneous parameters; $(length(metadata["replicates"])) independent seeds",
            "Maximum recovery error (log scale)",
            curves;
            notes = [
                "Mean +/- one SEM; metric includes individual physical parameters and canonical nuisance entries.",
                "Coefficient learning with a supplied model family; this plot does not demonstrate graph discovery.",
            ],
        )
    end
    # Unknown-support grid: independent-replicate precision and recall only.
    rows=filter(r->r["scope"]=="replicate", table_rows(data, "gapped_n9", "summary.tsv"))
    checkpoints=sort(unique(number(r, "shots_per_positive_time") for r in rows))
    curves=[]
    for (algorithm, label, color) in [
            ("algorithm1_threshold", "Threshold", "#1764a0"),
            ("algorithm2_guarded", "Guarded", "#bc4b22"),
        ],
        metric in ("precision", "recall")

        values=[
            [
                number(r, metric) for
                r in rows if r["algorithm"]==algorithm && number(r, "shots_per_positive_time")==shot
            ] for shot in checkpoints
        ]
        push!(
            curves,
            curve(
                "$label $metric",
                7 .* checkpoints .+ 1,
                mean_value.(values);
                errors = sem_value.(values),
                color = color,
                dashed = metric=="recall",
            ),
        )
    end
    output["reference_gapped_n9_support.svg"]=chart(
        "Gapped grid n=9: support discovery",
        "Full canonical-chi candidates; threshold 0.115; six independent seeds",
        "Mean precision / recall",
        curves;
        logy = false,
        ylimits = (0.0, 1.05),
        notes = [
            "Mean +/- one SEM over independent replicates; post-hoc pooled rows are excluded.",
            "Empirical degree-one regression; oracle gap diagnostics do not establish the theorem's PTM-error premise.",
        ],
    )
    return output
end

# Persist or verify deterministic SVG bytes and their data-manifest link.
"""Write all rendered figures and their checksum manifest; return the figure count."""
function write_figures(output = joinpath(ROOT, "figures"); data = DATA)
    rendered=render_figures(data)
    mkpath(output)
    records=Dict{String,Any}[]
    for name in sort!(collect(keys(rendered)))
        path=joinpath(output, name)
        write(path, rendered[name])
        push!(records, Dict("path"=>name, "sha256"=>sha256_file(path)))
    end
    open(joinpath(output, "manifest.toml"), "w") do io
        TOML.print(
            io,
            Dict(
                "schema_version"=>1,
                "data_manifest_sha256"=>sha256_file(joinpath(data, "manifest.toml")),
                "figures"=>records,
            );
            sorted = true,
        )
    end
    return length(records)
end

"""Require saved figure bytes and checksums to agree with fresh frozen-data rendering."""
function verify_figures(directory = joinpath(ROOT, "figures"); data = DATA)
    rendered=render_figures(data)
    manifest=TOML.parsefile(joinpath(directory, "manifest.toml"))
    manifest["data_manifest_sha256"]==sha256_file(joinpath(data, "manifest.toml")) ||
        error("figure/data manifest mismatch")
    Set(r["path"] for r in manifest["figures"])==Set(keys(rendered)) ||
        error("figure inventory mismatch")
    for record in manifest["figures"]
        path=joinpath(directory, record["path"])
        sha256_file(path)==record["sha256"] || error("figure checksum mismatch: $path")
        read(path, String)==rendered[record["path"]] ||
            error("figure cannot be regenerated from frozen tables: $path")
    end
    return length(rendered)
end
