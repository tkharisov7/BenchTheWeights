"""Rebuild the article figures with Python, NumPy, Matplotlib and SciencePlots.

Run this file from any directory. It reads the public ledgers beside figures/.
The paired cohort ends at R477 even when the live dashboard advances.
"""
import csv
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import scienceplots  # registers the science and no-latex styles

HERE = Path(__file__).resolve().parent
LEDGER = HERE.parent / "autoresearch"


def rows(name):
    with (LEDGER / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def axes(ax, both=False):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(top=False, right=False, direction="out", length=3)
    ax.minorticks_off()
    if both:
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0, pad=7)


def bottleneck(ink, sub, blue, orange, bg):
    target = {(int(r["round"]), r["author"]): r for r in rows("development.tsv")
              if r["case"] == "target" and 457 <= int(r["round"]) <= 477}
    assert len(target) == 42
    assert all(r["scored"] in {"yes", "no", "unknown"} for r in target.values())
    rounds = sorted(range(457, 478), key=lambda n: (target[n, "Codex"]["task"] == "task-10", n))
    assert all(target[n, "Codex"]["task"] == target[n, "Neon"]["task"] for n in rounds)
    split = sum(target[n, "Codex"]["task"] != "task-10" for n in rounds)
    assert split == 14
    fig, ax = plt.subplots(figsize=(7.6, 1.68))
    pos = [i + (i >= split) * .95 for i in range(len(rounds))]
    for y, author in enumerate(("Neon", "Codex")):
        for x, n in zip(pos, rounds):
            r = target[n, author]
            won = int(r["seeds"]) == 2 and float(r["min_gain_pp"]) > 0
            if won:
                ax.plot(x, y, "D", color=orange, ms=8.5)
            elif r["scored"] == "yes":
                ax.plot(x, y, "o", color=blue, ms=8.5)
            elif r["scored"] == "no":
                ax.plot(x, y, "o", mfc="none", mec=sub, mew=1.05, ms=7.7)
            else:
                ax.text(x, y, "?", va="center", ha="center", weight="bold", fontsize=13)
    for lo, hi, label in [(0, split-1, "Below 75%"), (split, len(pos)-1, "Task 10")]:
        a, b = pos[lo]-.35, pos[hi]+.35
        ax.plot([a, b], [1.66]*2, color=sub, lw=.65)
        ax.text((a+b)/2, 1.94, label, ha="center", va="bottom", fontsize=12)
    ax.set(ylim=(-.57, 2.59), xlim=(-.58, pos[-1]+.58))
    ax.set_xticks(pos, rounds, rotation=90, fontsize=9.5)
    ax.set_yticks([0, 1], ["Neon", "Codex"], fontsize=12)
    ax.tick_params(which="both", length=0, top=False, right=False)
    ax.minorticks_off()
    for s in ax.spines.values():
        s.set_visible(False)
    return fig


def matching(ink, sub, blue, orange, bg):
    # Synthetic squared-cosine block affinities for three heads per side.
    a = np.array([[[18, 2, 1], [2, 3, 21], [1, 17, 3]],
                  [[16, 2, 1], [1, 2, 19], [2, 20, 3]]]) / 100
    fig, cells = plt.subplots(1, 3, figsize=(7.35, 2.33), gridspec_kw={"wspace": .39})
    cmap = LinearSegmentedColormap.from_list("affinity", [bg, blue])
    order = [0, 2, 1]
    for ax, values, label in zip(cells[:2], a, ("Even", "Odd")):
        ax.pcolormesh(np.arange(4) - .5, np.arange(4) - .5, values, cmap=cmap,
                      vmin=0, vmax=.21, edgecolors="face", linewidth=.3)
        ax.set(aspect="equal", ylim=(2.5, -.5))
        ax.set_xticks(range(3), [r"$K_1$", r"$K_2$", r"$K_3$"])
        ax.set_yticks(range(3), [r"$Q_1$", r"$Q_2$", r"$Q_3$"])
        for i, j in np.ndindex(values.shape):
            ax.text(j, i, f"{values[i, j]:.2f}", ha="center", va="center",
                    color=bg if order[i] == j else ink,
                    weight="bold" if order[i] == j else "normal", fontsize=11)
        ax.tick_params(which="both", length=0)
        ax.set_title(label, pad=6)
        ax.minorticks_off()
        for s in ax.spines.values():
            s.set_visible(False)
    ax = cells[-1]
    ax.set(xlim=(-.35, 1.35), ylim=(2.55, -.55))
    ax.set_box_aspect(1)
    ax.axis("off")
    for i, j in enumerate(order):
        col = sub if i == j else blue
        if i == 2:
            ax.plot([0, 1], [i, j], color=bg, lw=5.5)
        ax.plot([0, 1], [i, j], "-o", lw=1.45, ms=5, color=col)
        ax.text(-.13, i, f"$Q_{i+1}$", va="center", ha="right")
        ax.text(1.13, i, f"$K_{i+1}$", va="center")
    ax.set_title(r"$\pi=(1,3,2)$", pad=6)
    return fig


def probes(ink, sub, blue, orange, bg):
    fig, (ax, shrink) = plt.subplots(1, 2, figsize=(7.35, 2.96), gridspec_kw={"wspace": .36})
    h = .65
    x = np.array([-h, 0, h])
    y = np.array([-.060, .020, .060])
    fit = np.poly1d(np.polyfit(x, y, 2))
    peak = -fit[1] / (2 * fit[2])
    new = h + .6 * (peak - h)
    assert np.allclose([peak, new], [.975, .845])
    for a in (ax, shrink):
        axes(a)
    ax.axhline(0, color=sub, linewidth=.6)
    for left, right, style in [(-.67, h, "-"), (h, 1.23, "--")]:
        t = np.linspace(left, right, 80)
        ax.plot(t, fit(t), style, lw=1.45, color=blue)
    ax.plot(x, y, "o", ms=6, color=blue)
    ax.plot(peak, fit(peak), "o", color=ink, mfc=bg, ms=5)
    ax.vlines(new, -.075, fit(new), color=orange, ls=":", lw=1.35)
    ax.annotate(r"$x_{\rm next}$", (new, -.033), xytext=(new-.1, -.033),
                color=orange, ha="right", va="center")
    ax.set(xlim=(-.8, 1.26), ylim=(-.075, .08), xticks=[-.65, 0, .65, .975],
           yticks=[-.06, -.03, 0, .03, .06], xlabel=r"$x$", ylabel=r"$g(x)$")
    ax.set_xticklabels(["−0.65", "0", "0.65", r"$x_*$"])
    t = np.linspace(0, 5, 1001)
    lam = (t*t-1)/(t*t+1)
    shrink.plot(t, np.where(lam > .05, lam, 0), color=blue, lw=1.45)
    shrink.plot([0, 2, 2], [.6, .6, 0], ":", lw=1.05, color=sub)
    shrink.plot(2, .6, "D", ms=5.8, color=orange)
    shrink.set(xlim=(0, 5), ylim=(-.04, 1), xticks=range(6), yticks=[0, .3, .6, 1],
               xlabel=r"$r$", ylabel=r"$\lambda(r)$")
    return fig


def centroid(ink, sub, blue, orange, bg):
    # Left is geometry in a whitened row plane. Right is task 12, development seed 1.
    fig, (geo, obs) = plt.subplots(1, 2, figsize=(7.35, 3), gridspec_kw={"wspace": .43})
    geo.set(xlim=(-1.45, 1.42), ylim=(-.26, 1.74), aspect="equal")
    geo.axis("off")
    geo.axvline(0, ymin=.07, ymax=.9, color=sub, ls="--", lw=.8)
    geo.annotate("", (1.34, 0), (-1.3, 0), arrowprops=dict(arrowstyle="->", color=sub))
    geo.text(1.32, -.18, r"$u$", ha="center")
    geo.plot([-1, 1], [1, 1], ":", color=sub)
    for t in [0, 1, 2]:
        x = 1-t
        c = [sub, blue, orange][t]
        geo.annotate("", (x, 1), (0, 0), arrowprops=dict(arrowstyle="-|>", lw=1.4, color=c))
        geo.text(x, 1.16, f"$t={t}$", ha="center", color=c)
    axes(obs)
    # Dodge the two estimates at t=1 so their error bars remain visible.
    obs.errorbar([.5, .955, 2], [.025246, .026958, .025246],
                 yerr=[.005646, .005647, .005743], fmt="o", color=blue, lw=1.25,
                 capsize=3, ms=6.5, label="Screen")
    obs.errorbar([1.045], [.020383], yerr=[.004911], fmt="D", color=orange,
                 lw=1.25, capsize=3, ms=6, label="Check")
    obs.set(xlim=(.2, 2.3), ylim=(.009, .038), xticks=[.5, 1, 2],
            yticks=[.01, .02, .03], xlabel=r"$t$", ylabel="Paired gain")
    obs.set_xticklabels(["0.5", "1", "2"])
    obs.legend(loc="lower right", ncol=2, fontsize=10, handletextpad=.15,
               columnspacing=.65, borderaxespad=.18)
    return fig


def task_mix(ink, sub, blue, orange, bg):
    # Archived 2.5% and 97.5% paired task bootstrap endpoints, percentage points.
    intervals = {188: (.19559, 2.09935), 420: (-.04919, .17578), 435: (-.07578, 1.05270),
                 443: (-.03035, 1.34445), 476: (0., .30509)}
    ledger = {int(r["round"]): r for r in rows("results.tsv")}
    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    axes(ax, both=True)
    ax.axvline(0, color=sub, lw=.85, ls="--")
    for i, (n, (lo, hi)) in enumerate(intervals.items()):
        delta = float(ledger[n]["signed_delta_pp"])
        marker, col = ("o", blue) if ledger[n]["status"] == "keep" else ("D", orange)
        ax.errorbar(delta, i, xerr=[[delta-lo], [hi-delta]], fmt=marker,
                    color=col, capsize=3, lw=1.5, ms=6.2)
    ax.set_yticks(range(len(intervals)), [f"R{n}" for n in intervals])
    ax.set(xlim=(-.18, 2.22), ylim=(4.6, -.6), xticks=np.arange(0, 2.1, .5),
           xlabel="Change in mean recovery (pp)")
    return fig


def draw(theme, suffix):
    ink, sub, blue, orange, bg = theme
    style = {"font.size": 12, "mathtext.fontset": "stix", "axes.titlesize": 12,
             "axes.labelcolor": ink, "axes.edgecolor": sub, "text.color": ink,
             "xtick.color": ink, "ytick.color": ink, "xtick.labelsize": 10.8,
             "ytick.labelsize": 10.8, "axes.linewidth": .75, "savefig.pad_inches": .09,
             "figure.facecolor": bg, "savefig.facecolor": bg, "axes.facecolor": bg,
             "svg.hashsalt": "btw-r477", "svg.fonttype": "path"}
    with plt.style.context(["science", "no-latex", style]):
        for stem, plot in [("bottleneck", bottleneck), ("head-matching", matching),
                           ("three-probes", probes), ("centroid", centroid), ("task-mix", task_mix)]:
            fig = plot(*theme)
            out = HERE / f"{stem}{suffix}.svg"
            fig.savefig(out, metadata={"Date": None})
            lines = out.read_text(encoding="utf-8").splitlines()
            out.write_text("".join(s.rstrip() + "\n" for s in lines), encoding="utf-8")
            plt.close(fig)


if __name__ == "__main__":
    draw(("#15191e", "#57616b", "#075995", "#a33f00", "#ffffff"), "")
    draw(("#edf2f7", "#a5b0bb", "#80c9ff", "#ffaf71", "#0d1117"), "-dark")
