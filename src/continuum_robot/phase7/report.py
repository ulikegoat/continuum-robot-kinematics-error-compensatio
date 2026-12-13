"""Report sealed outputs without model deserialization or command search."""
from ast import literal_eval
from pathlib import Path

import numpy as np
import pandas as pd

from . import experiments as e
from . import protocol as p

REVISED = {"a_cdf", "a_ffnn_improvement", "a_knn_improvement"}


def verified_results(context=None):
    if context is None:
        frame, groups, hashes = p.checked_inputs()
        _, context = p.targets(frame, groups, hashes, p.frozen(hashes))
    paths = {}
    for kind in ("A", "B"):
        directory = e.root(kind, False) / "evaluation"
        p.require(p.sealed(directory, e.scoring_context(kind, context, False)), f"Run score-{kind.lower()}")
        paths[kind] = directory
    return paths


def table(path: Path):
    frame = e.csv(path)
    if path.name == "checks.csv":
        for column in ("forward_xyz_mm", "shape_xyz_mm"):
            frame[column] = frame[column].map(
                lambda text: "(" + ", ".join(f"{v:.6f}" for v in literal_eval(text)) + ")")
        for column in ("max_angle_diff_rad", "tip_diff_mm"):
            frame[column] = frame[column].map(lambda v: f"{v:.2e}")

    def cell(value):
        if pd.isna(value):
            return "n/a"
        return f"{value:.6f}" if isinstance(value, float) else str(value)
    lines = ["| " + " | ".join(frame.columns) + " |", "|" + "---|" * len(frame.columns)]
    lines.extend("| " + " | ".join(map(cell, row)) + " |" for row in frame.itertuples(index=False, name=None))
    return "\n".join(lines)


def write_report(context, diagnostic=False):
    paths = verified_results(context)
    a, b = paths["A"], paths["B"]
    if diagnostic:
        from . import diagnostics, pcc_checks
        comparison_b = diagnostics.compare(context)
        p.require(p.sealed(pcc_checks.FOLDER, pcc_checks.context()), "Run pcc-checks first")
        b = diagnostics.BASE / "evaluation"
    surrogate = p.load(e.S_EVAL / "summary.json")["metrics"]["RMSE_norm"]
    scores = e.csv(b / "metrics.csv").set_index("method")
    gap = scores.loc["PCC", "RMSE_mm"] - scores.loc["FFNN", "RMSE_mm"]
    comparison = "No comparable pair of RMSEs." if pd.isna(gap) else (
        f"Estimated RMSE(PCC) minus RMSE(FFNN): {gap:.6f} mm. "
        f"The absolute gap is {'larger than' if abs(gap) > surrogate else 'at most'} the test RMSE of S "
        f"({surrogate:.6f} mm). These RMSEs can cover different successful subsets.")
    lines = ["# Phase 7: " + p.UNITS, "", "Geometry: " + context["geometry"],
             "Targets SHA-256: " + context["targets_sha256"], ""]
    if diagnostic:
        lines += ["Geometry freeze SHA-256: " + context["freeze_sha256"],
                  "## PCC validation and verification", table(p.OUT / "validation/comparison.csv"),
                  "The chosen constant centreline is a modelling assumption, not a physical identification.",
                  table(pcc_checks.FOLDER / "checks.csv"),
                  "Arc angle from the base-to-tip chord. Agreement checked to 1e-12 rad and 1e-12 mm."]
    lines += ["## A. Recorded endpoint errors [mm]", table(a / "metrics.csv"), "",
              "Paired changes (positive = improvement; equality within 1e-6 mm).", table(a / "paired.csv"),
              "Exact retrieval reuses a recording, not an independent trial.", ""]
    for row in e.csv(a / "paired.csv").itertuples():
        if not row.worsened:
            lines.append(f"No deterioration for {row.method} within the stated tolerance.")
        if not row.improved:
            lines.append(f"No improvement for {row.method} within the stated tolerance.")
    lines += ["", "## S. Held-out direct XYZ prediction [mm]", table(e.S_EVAL / "metrics.csv"),
              "", "## B. Surrogate-estimated errors [mm]", table(b / "metrics.csv"), "", comparison,
              "S introduces uncertainty. Its aggregate RMSE is not a bound for an individual command. "
              "Continuous IK has not been measured on the robot.",
              "Error statistics use scored cases. Rates use all 500 attempts; boundary counts use valid returns."]
    if diagnostic:
        lines += ["[B v2 per-target results](experiment_b_v2/evaluation/results.csv) | "
                  "[Comparison to archived B](experiment_b_v2/comparison/comparison.json)",
                  f"{diagnostics.ITERATIONS}. Range: {comparison_b['iterations_min']} to "
                  f"{comparison_b['iterations_max']} in {comparison_b['iterations_present']} selected runs. "
                  "max_nfev=120 is a per-start function-evaluation budget, not an iteration cap.",
                  "The B plots are the archived control plots, retained after numerical agreement was checked."]
    figures = p.ROOT / "figures/publication/phase7"
    if diagnostic:
        p.require(all((figures / f"{name}_v2.png").is_file() for name in REVISED),
                  "Generate the three revised A figures first")
    for image in sorted(figures.glob("*.png")):
        if (diagnostic and image.stem in REVISED) or (not diagnostic and image.stem.endswith("_v2")):
            continue
        lines.extend(["", f"![{image.stem}](../../../figures/publication/phase7/{image.name})"])
    path = p.OUT / ("report_v2.md" if diagnostic else "report.md")
    path.write_text("\n\n".join(lines) + "\n", encoding="utf-8")
    print(comparison, path)


def publication(save, colors, clean):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    folders = verified_results()
    a = e.csv(folders["A"] / "results.csv")
    b = e.csv(folders["B"] / "results.csv")
    wide = a.pivot(index="target_index", columns="method", values="recorded_error_mm")
    limit = max(1., wide[["PCC", "FFNN"]].max().max()) * 1.04
    fig, ax = plt.subplots(figsize=(4.8, 4.5), layout="constrained")
    ax.scatter(wide.PCC, wide.FFNN, color=colors["FFNN"], s=10, alpha=.62)
    ax.plot([0, limit], [0, limit], "--", color="#505050", lw=1)
    ax.set(aspect="equal", xlim=(0, limit), ylim=(0, limit), xlabel="PCC [assumed mm]",
           ylabel="PCC + FFNN [assumed mm]", title="A · Recorded error (below diagonal: improvement)")
    clean(ax, "both")
    save(fig, "a_paired")
    for kind, frame, column, label in (("A", a, "recorded_error_mm", "Recorded endpoint"),
                                        ("B", b, "estimated_error_mm", "Surrogate S estimate")):
        if kind == "A":
            fig, (ax, detail) = plt.subplots(1, 2, figsize=(8.4, 3.6), layout="constrained",
                                             gridspec_kw={"width_ratios": [1.35, 1]})
            detail.set(xlim=(0, 4.2), ylim=(.95, 1.002), title="Compensated methods (detail)",
                       xlabel="Threshold [assumed mm]")
            clean(detail, "both")
        else:
            fig, ax = plt.subplots(figsize=(5.8, 3.4), layout="constrained")
        for method, group in frame.groupby("method", sort=False):
            errors = np.sort(group[column].dropna().to_numpy(float))
            legend = f"{method} ({len(errors)}/{len(group)})"
            x, y = np.r_[0., errors], np.arange(len(errors)+1)/len(group)
            if kind == "A":
                style = dict(color=colors[method], linestyle="--" if method == "KNN" else "-")
                ax.step(np.r_[x, frame[column].max()], np.r_[y, y[-1]], where="post", label=legend, **style)
                if method != "PCC":
                    detail.step(np.r_[x, max(4.2, x[-1])], np.r_[y, y[-1]], where="post",
                                label=method, **style)
            else:
                ax.step(x, y, where="post", label=legend, color=colors[method])
        ax.set(xlabel="Endpoint error threshold [assumed mm]", ylabel="Fraction of all targets",
               title=f"{kind} · {label} error", ylim=(0, 1.02), xlim=(0, None))
        clean(ax)
        if kind == "A":
            fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncol=3, frameon=False)
        else:
            ax.legend(loc="upper center", bbox_to_anchor=(.5, -.22), ncol=3, frameon=False)
        save(fig, "a_cdf_v2" if kind == "A" else "b_cdf")

    examples = e.csv(folders["A"] / "examples.csv")
    for (model, case), rows in examples.groupby(["comparison", "case"]):
        target = rows.iloc[0][e.TARGET].to_numpy(float)
        fig = plt.figure(figsize=(8, 4.2), layout="constrained")
        grid = fig.add_gridspec(2, 2, height_ratios=(3, 1.35))
        for j, axis in enumerate(("y", "z")):
            ax = fig.add_subplot(grid[0, j])
            for row in rows.itertuples():
                end = [row.recorded_x, getattr(row, "recorded_" + axis)]
                ax.plot([target[0], end[0]], [target[j+1], end[1]], color=colors[row.method],
                        marker="o", markevery=[1], ms=5, lw=1)
            ax.scatter(target[0], target[j+1], marker="+", s=90, c="black", zorder=5)
            ax.set(xlabel="X [assumed mm]", ylabel=f"{axis.upper()} [assumed mm]", aspect="equal")
            if case == "improvement":
                # Expand the displayed X interval, never stretch the physical distances.
                left, right = ax.get_xlim()
                bottom, top = ax.get_ylim()
                centre = (left + right) / 2
                half = max((right - left) / 2, .75 * (top - bottom))
                ax.set_xlim(centre - half, centre + half)
                ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
                ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
            clean(ax, "both")
        ax = fig.add_subplot(grid[1, :])
        ax.axis("off")
        def coords(values):
            return ", ".join(f"{value:.3f}" for value in values)
        cells = [[row.method, coords(row[e.U]), coords(row[["recorded_x", "recorded_y", "recorded_z"]]),
                  f"{row.predicted_distance_mm:.4f}", f"{row.recorded_error_mm:.4f}"] for _, row in rows.iterrows()]
        tab = ax.table(cellText=cells, colLabels=["Method", "Command [mm]", "Recorded XYZ", "Pred. dist.", "Recorded dist."],
                       colWidths=[.11, .26, .33, .14, .16], cellLoc="center", bbox=[0, 0, 1, 1])
        tab.auto_set_font_size(False)
        tab.set_fontsize(8)
        for (i, j), cell in tab.get_celld().items():
            cell.set_edgecolor("#dddddd")
            if i and not j:
                cell.get_text().set_color(colors[cells[i-1][0]])
        fig.suptitle(f"A · {model} {case} vs PCC · target (+) {coords(target)} [assumed mm]", fontsize=10)
        name = f"a_{model.lower()}_{case}"
        save(fig, name + "_v2" if name in REVISED else name)

    fig, ax = plt.subplots(figsize=(6, 3.2), layout="constrained")
    for method, group in b.groupby("method", sort=False):
        ax.scatter(group.target_index, group.estimated_error_mm, s=6, alpha=.7, color=colors[method],
                   label=f"{method}: {group.estimated_error_mm.count()}/{len(group)} scored")
    ax.set(xlabel="Sample order (not a trajectory)", ylabel="Estimated error [assumed mm]",
           title="B · Surrogate S estimates for converged commands")
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.22), ncol=2, frameon=False)
    clean(ax)
    save(fig, "b_by_target")
