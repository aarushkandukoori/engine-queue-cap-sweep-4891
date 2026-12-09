"""Entry point: sweep the local queue cap of a toy batching engine.

Toy illustration on synthetic data generated here with fixed seeds. It shows
what this toy setup does and nothing more.
Inspired by Novotny et al., Cap-and-Track: Optimizing LLM Inference Request
Dispatch Across Shifting Capacity (arXiv:2611.24891).

Run from the repo root:  python3 src/run_demo.py
Writes results/results.json and results/figure.png.

The figure uses matplotlib when it is installed. Otherwise a small built-in
standard-library PNG writer (src/png_plot.py) draws the same two panels.
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import png_plot  # noqa: E402
import toy_engine as te  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "results")

QUEUE_CAPS = [0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512]
# Two synthetic output length mixes: (median tokens, lognormal sigma, seed).
MIXES = {"short": (12.0, 0.5, 101), "long": (40.0, 0.8, 202)}
NEAR_BEST = 0.01  # a cap counts as near best within 1% of the sweep maximum
STYLE = {"short": ("black", "o"), "long": ("dimgray", "s")}
RGB = {"short": (0, 0, 0), "long": (110, 110, 110)}


def sweep(median, sigma, seed):
    """Run the toy engine once per queue cap with the same seed."""
    return [te.simulate(c, median, sigma, seed) for c in QUEUE_CAPS]


def near_best_index(rows):
    """Index of the smallest cap whose goodput is within NEAR_BEST of the max."""
    top = max(r["goodput"] for r in rows)
    for i, r in enumerate(rows):
        if r["goodput"] >= (1.0 - NEAR_BEST) * top:
            return i
    return len(rows) - 1


def print_table(name, rows, best):
    """Print a short plain-text table for one mix."""
    print("")
    print(f"{name} output mix (synthetic)")
    print("  cap   goodput/tick  busy   useful  timeout  refused  wait")
    for c, r in zip(QUEUE_CAPS, rows):
        mark = " <- smallest cap within 1% of best goodput" if c == best else ""
        print(f"  {c:>4}  {r['goodput']:>12.3f}  {r['busy_share']:.3f}"
              f"  {r['useful_share']:.3f}   {r['timeout_share']:.3f}"
              f"    {r['refusal_share']:.3f}  {r['mean_wait']:6.1f}{mark}")


def make_figure_mpl(plt, results, bests, path):
    """Two panels with matplotlib: slot-tick shares and timeout share."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.5, 4.8))
    x = list(range(len(QUEUE_CAPS)))
    for name, rows in results.items():
        color, marker = STYLE[name]
        ax1.plot(x, [r["busy_share"] for r in rows], linestyle=":",
                 marker=marker, mfc="white", color=color,
                 label=f"{name}: busy slots")
        ax1.plot(x, [r["useful_share"] for r in rows], linestyle="-",
                 marker=marker, color=color,
                 label=f"{name}: slots on in-time work")
        ax2.plot(x, [r["timeout_share"] for r in rows], linestyle="-",
                 marker=marker, color=color, label=name)
        dash = "--" if name == "short" else "-."
        for ax in (ax1, ax2):
            ax.axvline(QUEUE_CAPS.index(bests[name]), color=color,
                       linestyle=dash, linewidth=0.9)
    for ax in (ax1, ax2):
        ax.set_xticks(x)
        ax.set_xticklabels([str(c) for c in QUEUE_CAPS], rotation=45)
        ax.set_xlabel("engine queue cap (requests)")
        ax.set_ylim(0.0, 1.05)
        ax.grid(alpha=0.3)
    ax1.set_ylabel("share of slot-ticks")
    ax1.set_title("(a) slot use", fontsize=10)
    ax2.set_ylabel("timed-out share of admitted requests")
    ax2.set_title("(b) timeouts", fontsize=10)
    ax1.legend(fontsize=7, loc="lower center")
    ax2.legend(fontsize=7, loc="upper left")
    fig.suptitle("Toy engine queue cap sweep (synthetic data). "
                 "Vertical lines: smallest cap within 1% of best goodput",
                 fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=120)
    plt.close(fig)


def make_figure_png(results, bests, path):
    """Same two panels drawn with the standard-library PNG canvas."""
    width, height = 900, 620
    cv = png_plot.Canvas(width, height)
    black, grid = (0, 0, 0), (225, 225, 225)
    markers = {name: STYLE[name][1] for name in STYLE}
    vdash = {"short": (8, 4), "long": (3, 3)}
    busy_dash = (2, 4)
    n = len(QUEUE_CAPS)
    top, bottom = 70, 460
    panels = [(70, 430), (520, 880)]
    ymax = 1.05

    def fx(i, x0, x1):
        pad = 14
        return x0 + pad + i * (x1 - x0 - 2 * pad) / (n - 1)

    def fy(v):
        return bottom - (bottom - top) * v / ymax

    cv.text(width / 2, 12, "Toy engine queue cap sweep (synthetic data)",
            anchor="center")
    cv.text(width / 2, 30, "Vertical lines: smallest cap within 1% of best "
            "goodput", anchor="center")
    titles = ["(a) share of slot-ticks",
              "(b) timed-out share of admitted requests"]

    # Axes, grid, ticks and labels.
    for (x0, x1), title in zip(panels, titles):
        for k in range(6):
            v = 0.2 * k
            y = fy(v)
            cv.line(x0, y, x1, y, grid)
            cv.text(x0 - 6, y - 5, f"{v:.1f}", anchor="right")
        for i, c in enumerate(QUEUE_CAPS):
            x = fx(i, x0, x1)
            cv.line(x, top, x, bottom, grid)
            cv.text(x, bottom + 8, str(c), anchor="center")
        cv.line(x0, top, x1, top, black)
        cv.line(x0, bottom, x1, bottom, black)
        cv.line(x0, top, x0, bottom, black)
        cv.line(x1, top, x1, bottom, black)
        cv.text((x0 + x1) / 2, bottom + 30, "engine queue cap (requests)",
                anchor="center")
        cv.text((x0 + x1) / 2, top - 18, title, anchor="center")

    # Vertical near-best markers, then the data series on top.
    for name in results:
        for x0, x1 in panels:
            xi = fx(QUEUE_CAPS.index(bests[name]), x0, x1)
            cv.line(xi, top, xi, bottom, RGB[name], 1, vdash[name])
    for name, rows in results.items():
        col, mk = RGB[name], markers[name]
        series = [
            (0, [r["busy_share"] for r in rows], busy_dash, True),
            (0, [r["useful_share"] for r in rows], None, False),
            (1, [r["timeout_share"] for r in rows], None, False),
        ]
        for p, vals, dash, hollow in series:
            x0, x1 = panels[p]
            pts = [(fx(i, x0, x1), fy(v)) for i, v in enumerate(vals)]
            for a, b in zip(pts, pts[1:]):
                cv.line(a[0], a[1], b[0], b[1], col, width=2, dash=dash)
            for x, y in pts:
                cv.marker(x, y, col, mk, 4, hollow)

    # Legends below each panel.
    entries_a, entries_b = [], []
    for name in results:
        entries_a.append((name, f"{name}: busy slots", busy_dash, True))
        entries_a.append((name, f"{name}: slots on in-time work", None,
                          False))
        entries_b.append((name, name, None, False))
    for (x0, _), entries in zip(panels, (entries_a, entries_b)):
        for k, (name, label, dash, hollow) in enumerate(entries):
            y = 530 + 16 * k
            cv.line(x0, y, x0 + 30, y, RGB[name], 2, dash)
            cv.marker(x0 + 15, y, RGB[name], markers[name], 4, hollow)
            cv.text(x0 + 40, y - 5, label)
    cv.save(path)


def make_figure(results, bests, path):
    """Draw the figure with matplotlib if available, else the PNG fallback."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        make_figure_png(results, bests, path)
        return "built-in PNG writer (matplotlib not installed)"
    make_figure_mpl(plt, results, bests, path)
    return "matplotlib"


def main():
    """Run the sweep, print a summary, write JSON and the figure."""
    os.makedirs(OUT_DIR, exist_ok=True)
    print("Toy illustration on synthetic data. Engine queue cap sweep.")
    print(f"slots={te.SLOTS} timeout={te.TIMEOUT} ticks "
          f"dispatch_every={te.DISPATCH_EVERY} oversupply={te.OVERSUPPLY}")

    results, bests, summary = {}, {}, {}
    for name, (median, sigma, seed) in MIXES.items():
        rows = sweep(median, sigma, seed)
        i = near_best_index(rows)
        results[name] = rows
        bests[name] = QUEUE_CAPS[i]
        print_table(name, rows, QUEUE_CAPS[i])
        summary[f"{name}_q_near_best"] = QUEUE_CAPS[i]
        summary[f"{name}_goodput_at_q"] = round(rows[i]["goodput"], 4)
        summary[f"{name}_useful_q0"] = round(rows[0]["useful_share"], 4)
        summary[f"{name}_useful_at_q"] = round(rows[i]["useful_share"], 4)
        summary[f"{name}_timeout_qmax"] = round(rows[-1]["timeout_share"], 4)
    summary["timeout_ticks"] = te.TIMEOUT
    summary["dispatch_every"] = te.DISPATCH_EVERY
    assert len(summary) <= 12

    with open(os.path.join(OUT_DIR, "results.json"), "w") as f:
        json.dump(summary, f, indent=2)
    backend = make_figure(results, bests, os.path.join(OUT_DIR, "figure.png"))

    print("")
    for name in MIXES:
        print(f"{name} mix: smallest cap within 1% of best goodput is "
              f"{summary[name + '_q_near_best']} requests. Useful slot share "
              f"goes from {summary[name + '_useful_q0']:.3f} at cap 0 to "
              f"{summary[name + '_useful_at_q']:.3f} there. Timeout share at "
              f"cap {QUEUE_CAPS[-1]} is {summary[name + '_timeout_qmax']:.3f}.")
    print(f"Figure drawn with: {backend}")
    print("Wrote results/results.json and results/figure.png")


if __name__ == "__main__":
    main()
