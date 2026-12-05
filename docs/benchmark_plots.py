import json
from pathlib import Path

from bokeh.layouts import column
from bokeh.models import (
    ColumnDataSource,
    DataTable,
    Div,
    FactorRange,
    TableColumn,
    Whisker,
)
from bokeh.palettes import Category10_10, Category20_20
from bokeh.plotting import figure

REPORTS = Path(__file__).parent / "benchmarks"
WIDTH = {"sizing_mode": "stretch_width"}


def report(script):
    return json.loads((REPORTS / f"{script}.json").read_text())


def heading(found, *details):
    parts = [f"Commit <code>{found['commit']}</code>, {found['date'][:10]}", *details]
    return Div(text="; ".join(parts) + ".", **WIDTH)


def table(rows, names, height=None):
    source = ColumnDataSource({name: [row.get(name) for row in rows] for name in names})
    columns = [TableColumn(field=name, title=name) for name in names]
    return DataTable(
        source=source,
        columns=columns,
        autosize_mode="fit_columns",
        index_position=None,
        height=height or 30 + 26 * len(rows),
        **WIDTH,
    )


def cpus(found):
    return f"{found['environment']['cpu_count']} CPUs on the machine"


def search_quality():
    found = report("search_quality")
    rows = [
        {"metric": metric, "selection": selection} | figures
        for selection, metrics in found["results"].items()
        for metric, figures in metrics.items()
    ]
    rows.sort(key=lambda row: row["metric"])
    source = ColumnDataSource({name: [row[name] for row in rows] for name in rows[0]})
    source.data["factor"] = list(zip(source.data["metric"], source.data["selection"]))
    chart = figure(
        y_range=FactorRange(*reversed(source.data["factor"])),
        height=40 + 26 * len(rows),
        title="Mean over queries (dot) with its interval (whisker)",
        tooltips=[
            ("mean", "@mean"),
            ("interval", "@low to @high"),
            ("queries", "@queries"),
        ],
        **WIDTH,
    )
    chart.scatter(x="mean", y="factor", size=8, source=source)
    chart.add_layout(
        Whisker(
            source=source, base="factor", lower="low", upper="high", dimension="width"
        )
    )
    return column(
        heading(found, f"{found['sample']:,} sampled galaxies", cpus(found)),
        chart,
        table(rows, ("metric", "selection", "mean", "low", "high", "queries")),
        **WIDTH,
    )


def compression_quality():
    found = report("compression_quality")
    rows = [
        {
            "mode": mode,
            "selected slots": size,
            "bytes per galaxy": round(measured["bytes_per_galaxy"]),
            "spearman median": round(figures["spearman_median"], 4),
            "spearman 5th percentile": round(figures["spearman_p5"], 4),
            "top 10 median": round(figures["top10_median"], 4),
            "identity change": round(
                figures["identity_exact"] - figures["identity"], 4
            ),
            "relevance change": None
            if figures["relevance"] is None
            else round(abs(figures["relevance"] - figures["relevance_exact"]), 4),
        }
        for mode, measured in found["modes"].items()
        for size, figures in measured["sizes"].items()
    ]
    source = ColumnDataSource({name: [row[name] for row in rows] for name in rows[0]})
    source.data["factor"] = list(
        zip(source.data["mode"], source.data["selected slots"])
    )
    chart = figure(
        x_range=FactorRange(*source.data["factor"]),
        y_range=(0, 1.05),
        height=320,
        title="Stored predictions: top-10 overlap with exact rankings, by mode and selection size",
        tooltips=[
            ("Spearman median", "@{spearman median}"),
            ("top 10 median", "@{top 10 median}"),
        ],
        **WIDTH,
    )
    chart.vbar(x="factor", top="top 10 median", width=0.8, source=source)
    chart.xaxis.major_label_orientation = 1.2
    first = next(iter(found["modes"].values()))
    return column(
        heading(
            found,
            f"{first['queries']} queries over {first['sample']:,} sampled galaxies per mode",
        ),
        chart,
        table(rows, list(rows[0])),
        **WIDTH,
    )


def token_embedding_quality():
    found = report("token_embedding_quality")
    ranks = found["ranks"]
    curves = {name: matrix["stored"] for name, matrix in found["matrices"].items()} | {
        f"{name}, combined": combined for name, combined in found["combined"].items()
    }
    chart = figure(
        x_axis_type="log",
        x_axis_label="k",
        y_range=(0, 1.05),
        height=420,
        title="Share of the exact top 10 found with the stored vectors, by k",
        **WIDTH,
    )
    for (name, curve), color in zip(curves.items(), Category20_20):
        chart.line(
            ranks,
            [curve[str(rank)]["top10"] for rank in ranks],
            legend_label=name,
            color=color,
            line_width=2,
        )
    chart.legend.location = "bottom_right"
    chart.legend.click_policy = "hide"
    last = str(ranks[-1])
    rows = [
        {
            "matrix": name,
            f"top 10 at k = {last}": matrix["stored"][last]["top10"],
            f"top 100 at k = {last}": matrix["stored"][last]["top100"],
            f"positive MDS top 10 at k = {last}": matrix["positive"][last]["top10"],
            f"energy at k = {last}": matrix["energy"][last],
            "negative share": matrix["negative_share"],
            "antisymmetric share": matrix.get("antisymmetric_share"),
            "symmetric part's top 10": matrix.get("symmetric", {}).get("top10"),
        }
        for name, matrix in found["matrices"].items()
    ]
    return column(
        heading(
            found,
            f"every one of {found['galaxies']:,} galaxies as a query",
            found["device"],
        ),
        chart,
        table(rows, list(rows[0])),
        **WIDTH,
    )


def aion_prediction_embedding_quality():
    found = report("aion_prediction_embedding_quality")
    ranks = found["ranks"]
    exact = {"score": "S", "share": "S / S_sat", "fit": "S − S_sat"}
    truths = exact | {"aion_prediction": "the AION prediction Gram"}
    charts = []
    for truth, label in truths.items():
        chart = figure(
            x_axis_type="log",
            x_axis_label="k",
            y_range=(0, 1.05),
            height=360,
            title=f"Share of the top 10 by {label} found with the stored vectors, by k",
            **WIDTH,
        )
        for (name, block), color in zip(found["blocks"].items(), Category20_20):
            if truth in block["stored"][str(ranks[0])]:
                chart.line(
                    ranks,
                    [block["stored"][str(rank)][truth]["top10"] for rank in ranks],
                    legend_label=name,
                    color=color,
                    line_width=2,
                )
        chart.legend.location = "bottom_right"
        chart.legend.click_policy = "hide"
        charts.append(chart)
    last = str(ranks[-1])
    rows = [
        {
            "block": name,
            "galleries": block["galleries"],
            **{
                f"own rank by {label}, median": block["own_rank"]
                .get(truth, {})
                .get("p50")
                for truth, label in exact.items()
            },
            **{
                f"own data in top 10 by {label}": block["own_rank"]
                .get(truth, {})
                .get("top10")
                for truth, label in exact.items()
            },
            **{
                f"AION prediction Gram's top 10 by {label}": block[
                    "aion_prediction_gram"
                ]
                .get(truth, {})
                .get("top10")
                for truth, label in exact.items()
            },
            f"energy at k = {last}": block["energy"][last],
        }
        for name, block in found["blocks"].items()
    ]
    return column(
        heading(
            found,
            f"every one of {found['galaxies']:,} galaxies as a query",
            found["device"],
        ),
        *charts,
        table(rows, list(rows[0])),
        **WIDTH,
    )


def recalled(exact, reverse):
    return {
        "R@1": exact["r1"],
        "R@10": exact["r10"],
        "median rank": exact["median"],
        "reverse R@1": reverse["r1"],
        "reverse R@10": reverse["r10"],
        "reverse median rank": reverse["median"],
    }


def retrieval_quality():
    found = report("retrieval_quality")
    ranks = [str(rank) for rank in found["ranks"]]
    rows, full = [], []
    for test, measured in found["tests"].items():
        row = {
            "set": test,
            "galaxies": measured["galaxies"],
            "score": "AION",
        } | recalled(**measured["aion"])
        rows.append(row | {f"R@10 at k = {rank}": "" for rank in ranks})
        full.append(row)
        for role in ("token", "aion_prediction"):
            for group in ("combined", "blocks"):
                for name, exact in measured[role]["exact"][group].items():
                    row = {
                        "set": test,
                        "galaxies": measured["galaxies"],
                        "score": f"{role} {name}",
                    } | recalled(exact, measured[role]["reverse"][group][name])
                    rows.append(
                        row
                        | {
                            f"R@10 at k = {rank}": measured[role][rank][group][name][
                                "r10"
                            ]
                            for rank in ranks
                        }
                    )
                    if group == "combined":
                        full.append(row)
    source = ColumnDataSource(
        {
            "factor": [(row["set"], row["score"]) for row in full],
            "r1": [row["R@1"] for row in full],
            "r10": [row["R@10"] for row in full],
            "reverse": [row["reverse R@10"] for row in full],
        }
    )
    chart = figure(
        x_range=FactorRange(*source.data["factor"]),
        y_range=(0, 1.05),
        height=420,
        title="Share in the top 10 by full-object scores: each galaxy, ranked from its encoding (bars), and each encoding, ranked from its galaxy (dots)",
        tooltips=[("R@1", "@r1"), ("R@10", "@r10"), ("reverse R@10", "@reverse")],
        **WIDTH,
    )
    chart.vbar(x="factor", top="r10", width=0.8, source=source)
    chart.scatter(x="factor", y="reverse", size=8, color="black", source=source)
    chart.xaxis.major_label_orientation = 0.8
    return column(
        heading(found, f"ranked among {found['galaxies']:,} galaxies", found["device"]),
        chart,
        table(rows, list(rows[0]), height=600),
        **WIDTH,
    )


def fitted(measured):
    return {
        "galaxies": measured["galaxies"],
        **{
            f"{model} χ²ν, median": values["p50"]
            for model, values in measured["chi2"].items()
        },
        "recovered, median": measured["recovered"]["p50"],
    }


def aion_prediction_quality():
    found = report("aion_prediction_quality")
    modes = found["modes"]
    source = ColumnDataSource(
        {
            "mode": list(modes),
            **{
                share: [measured["recovered"][share] for measured in modes.values()]
                for share in ("p5", "p50", "p95")
            },
        }
    )
    recovered = figure(
        x_range=list(modes),
        height=300,
        title="Share recovered, median and 5th to 95th percentile over galaxies",
        **WIDTH,
    )
    recovered.vbar(x="mode", top="p50", width=0.8, source=source)
    recovered.segment(
        x0="mode", y0="p5", x1="mode", y1="p95", color="black", source=source
    )
    recovered.xaxis.major_label_orientation = 0.8
    charts = [recovered]
    for key in ("radius", "rest_wavelength"):
        chart = figure(
            height=300,
            x_axis_label=key.replace("_", " "),
            y_axis_label="mean normalized residual",
            title=f"Residuals by {key.replace('_', ' ')}",
            **WIDTH,
        )
        lines = [
            (mode, model)
            for mode, measured in modes.items()
            if key in measured
            for model in ("aion_prediction", "floor")
        ]
        for (mode, model), color in zip(lines, Category10_10):
            chart.line(
                modes[mode][key]["centers"],
                modes[mode][key][model],
                legend_label=f"{mode} {model}",
                color=color,
                line_width=2,
            )
        chart.legend.click_policy = "hide"
        charts.append(chart)
    rows = [{"mode": mode} | fitted(measured) for mode, measured in modes.items()]
    pulls = [
        {
            "value": name,
            **{f"{model}, median |pull|": value for model, value in values.items()},
        }
        for measured in modes.values()
        for name, values in measured.get("median_absolute_pull", {}).items()
    ]
    quartiles = [
        {"mode": mode, "S/N per pixel": " to ".join(map(str, quartile["snr"]))}
        | fitted(quartile)
        for mode, measured in modes.items()
        for quartile in measured.get("by_snr", [])
    ]
    return column(
        heading(found, found["device"]),
        *charts,
        table(rows, list(rows[0])),
        table(pulls, list(pulls[0])),
        table(quartiles, list(quartiles[0])),
        **WIDTH,
    )


def search_performance():
    found = report("search_performance")
    stages_by_round = [
        (name, str(position), measured["stages"])
        for name, rounds in found["stages"]["rounds"].items()
        for position, measured in enumerate(rounds)
    ]
    stages = list(stages_by_round[0][2])
    source = ColumnDataSource(
        {"factor": [(name, position) for name, position, _ in stages_by_round]}
        | {
            stage: [measured[stage]["p50_ms"] for _, _, measured in stages_by_round]
            for stage in stages
        }
    )
    chart = figure(
        x_range=FactorRange(*source.data["factor"]),
        height=320,
        y_axis_label="median time (ms)",
        title="Search stages by version and round",
        tooltips="$name: @$name ms",
        **WIDTH,
    )
    chart.vbar_stack(
        stages,
        x="factor",
        width=0.8,
        color=Category10_10[: len(stages)],
        legend_label=stages,
        source=source,
    )
    current = found["stages"]["rounds"]["current"][0]
    timings = (
        {
            "agreement matrix build": current["matrices"]["agreements"],
            "All query map": current["matrices"]["saliency"],
        }
        | {
            f"whole search, {matches.replace('=', ' ')}": figures
            for matches, figures in current["searches"].items()
        }
        | {
            f"any-position {name.replace('_', ' ')}": figures
            for name, figures in current["anywhere"].items()
        }
        | {
            f"whole modes, {name.replace('_', ' ')}": figures
            for name, figures in current.get("modes", {}).items()
        }
    )
    versions = ", ".join(
        f"{name} <code>{commit[:7]}</code>" for name, commit in found["commits"].items()
    )
    return column(
        heading(found, f"versions: {versions}", cpus(found["stages"])),
        chart,
        Div(text="Current commit:", **WIDTH),
        table(
            [{"timing": name} | figures for name, figures in timings.items()],
            ("timing", "p50_ms", "p95_ms", "runs"),
        ),
        **WIDTH,
    )
