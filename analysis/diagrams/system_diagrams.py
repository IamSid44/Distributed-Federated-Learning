"""System diagrams for the report and slides (matplotlib only).

    python analysis/diagrams/system_diagrams.py [name ...]

Writes figures/diagrams/<name>.png (300 dpi) and .pdf for: arch_macro, round_lifecycle,
client_pipeline, aggregation_pipeline, deployment_map.

Every label follows the code and docs: phase names from dfl/coordinator/state.py (Phase enum),
failpoints from docs/02-raft-and-rounds.md section 2.10, the pipeline order from
dfl/plugins/transforms.py, ports and roles from dfl/deploy/plan.py and dfl/deploy/lan.py.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "figures" / "diagrams"

# ------------------------------------------------------------------ style
INK = "#1B2430"
MUTED = "#5B6574"
CTRL, CTRL_BG, CTRL_STRONG = "#1F5FA8", "#E6F0FA", "#BCD6F2"      # control plane (blue)
DATA, DATA_BG = "#13806F", "#E0F3EF"                              # data plane (teal)
CLI, CLI_BG = "#5B6574", "#EFF1F4"                                # clients, platform (grey)
FAULT, FAULT_BG = "#C62828", "#FCE9E7"                            # faults (red)
WHITE = "#FFFFFF"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "pdf.fonttype": 42,
})

PT = 0.139  # data units (1 unit = 0.1 in on a 16x9 in canvas) per typographic point
TEXT_CHECKS: list = []


def canvas(title: str, subtitle: str | None = None):
    fig = plt.figure(figsize=(16, 9))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 160)
    ax.set_ylim(0, 90)
    ax.set_aspect("equal")
    ax.axis("off")
    T(ax, 3, 86.3, title, fs=20, w="bold", ha="left")
    if subtitle:
        T(ax, 3, 82.2, subtitle, fs=11.5, c=MUTED, ha="left")
    return fig, ax


def T(ax, x, y, s, fs=10.0, c=INK, w="normal", ha="center", va="center", style="normal",
      z=6, bg=None, rot=0, ls=1.25, check=None):
    kw = {}
    if bg:
        kw["bbox"] = dict(boxstyle="round,pad=0.18", fc=bg, ec="none")
    t = ax.text(x, y, s, fontsize=fs, color=c, fontweight=w, ha=ha, va=va, fontstyle=style,
                zorder=z, rotation=rot, linespacing=ls, **kw)
    if check:
        TEXT_CHECKS.append((ax, t, check))
    return t


def rbox(ax, x, y, w, h, fc=WHITE, ec=INK, lw=1.4, ls="-", r=1.1, z=2, alpha=1.0):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec,
                       lw=lw, ls=ls, zorder=z, alpha=alpha, mutation_aspect=1)
    ax.add_patch(p)
    return p


def node(ax, cx, cy, w, h, lines, fc=WHITE, ec=INK, lw=1.5, ls="-", z=3, r=1.1):
    """Centered box with stacked text lines: [(text, fs, weight, color), ...]; fits are checked."""
    rbox(ax, cx - w / 2, cy - h / 2, w, h, fc=fc, ec=ec, lw=lw, ls=ls, z=z, r=r)
    hs = []
    for ln in lines:
        text, fs = ln[0], ln[1]
        n = text.count("\n") + 1
        extra = ln[4] if len(ln) > 4 else 0.0
        hs.append(n * fs * PT * 1.28 + extra)
    total = sum(hs)
    y = cy + total / 2
    for ln, hh in zip(lines, hs):
        text, fs = ln[0], ln[1]
        wt = ln[2] if len(ln) > 2 else "normal"
        col = ln[3] if len(ln) > 3 else INK
        T(ax, cx, y - hh / 2, text, fs=fs, w=wt, c=col, z=z + 1,
          check=(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2))
        y -= hh


def arrow(ax, p0, p1, c=INK, lw=1.6, ls="-", both=False, rad=0.0, z=4, head=9, shrink=0.0):
    st = "<|-|>" if both else "-|>"
    a = FancyArrowPatch(p0, p1, arrowstyle=st, mutation_scale=head, lw=lw, color=c, ls=ls,
                        connectionstyle=f"arc3,rad={rad}", zorder=z, shrinkA=shrink, shrinkB=shrink,
                        capstyle="butt", joinstyle="miter")
    ax.add_patch(a)
    return a


def poly_arrow(ax, pts, c=INK, lw=1.6, ls="-", z=4, head=9):
    xs, ys = zip(*pts[:-1])
    ax.plot(xs + (pts[-1][0],), ys + (pts[-1][1],), color=c, lw=lw, ls=ls, zorder=z,
            solid_capstyle="butt", dash_capstyle="butt")
    # arrow head on the final segment
    arrow(ax, pts[-2], pts[-1], c=c, lw=lw, ls="-", z=z, head=head)


def chip(ax, cx, cy, text, fc=FAULT_BG, ec=FAULT, tc=None, fs=8.8, w=None, h=3.6, z=7):
    w = w or (len(text) * fs * 0.0105 * 7.2 / 7.2 * 1.0 + 2.0) * 1.0
    rbox(ax, cx - w / 2, cy - h / 2, w, h, fc=fc, ec=ec, lw=1.1, r=1.2, z=z)
    T(ax, cx, cy, text, fs=fs, c=tc or ec, w="bold", z=z + 1, check=(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2))


def container(ax, x, y, w, h, title, ec, fc, ls="-", tfs=11.5, tc=None, lw=1.6, tpos="tl"):
    rbox(ax, x, y, w, h, fc=fc, ec=ec, lw=lw, ls=ls, r=1.6, z=1)
    if title:
        if tpos == "tl":
            T(ax, x + 1.8, y + h - 2.4, title, fs=tfs, c=tc or ec, w="bold", ha="left")
        else:
            T(ax, x + w / 2, y + 2.2, title, fs=tfs, c=tc or ec, w="bold")


def bolt(ax, cx, cy, s=1.0, c=FAULT, z=8):
    pts = [(0.15, 1.0), (-0.55, -0.1), (-0.05, -0.1), (-0.25, -1.0), (0.6, 0.2), (0.08, 0.2)]
    ax.add_patch(Polygon([(cx + px * s, cy + py * s) for px, py in pts], closed=True, fc=c, ec=c,
                         lw=0.4, zorder=z))


def badge(ax, cx, cy, n, r=2.05):
    ax.add_patch(Circle((cx, cy), r, fc=FAULT, ec=WHITE, lw=1.4, zorder=9))
    T(ax, cx, cy - 0.05, str(n), fs=10, c=WHITE, w="bold", z=10)


def save(fig, ax, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.canvas.draw()
    check_text(fig, ax, name)
    for ext, kw in (("png", dict(dpi=300)), ("pdf", {})):
        fig.savefig(OUT / f"{name}.{ext}", **kw)
    plt.close(fig)
    print("wrote", OUT / f"{name}.png")


def check_text(fig, ax, name):
    """Report text that spills out of its box and text that overlaps other text."""
    r = fig.canvas.get_renderer()
    inv = ax.transData.inverted()

    def ext(t):
        bb = t.get_window_extent(r)
        (x0, y0), (x1, y1) = inv.transform((bb.x0, bb.y0)), inv.transform((bb.x1, bb.y1))
        return x0, y0, x1, y1

    for a, t, box in TEXT_CHECKS:
        if a is not ax:
            continue
        x0, y0, x1, y1 = ext(t)
        bx0, by0, bx1, by1 = box
        if x0 < bx0 + 0.3 or x1 > bx1 - 0.3 or y0 < by0 + 0.1 or y1 > by1 - 0.1:
            print(f"  [{name}] text spills box: {t.get_text()[:40]!r} "
                  f"text=({x0:.1f},{y0:.1f},{x1:.1f},{y1:.1f}) box=({bx0:.1f},{by0:.1f},{bx1:.1f},{by1:.1f})")
    TEXT_CHECKS.clear()
    ts = [t for t in ax.texts if t.get_text().strip()]
    es = [ext(t) for t in ts]
    for i in range(len(ts)):
        for j in range(i + 1, len(ts)):
            a, b = es[i], es[j]
            ox = min(a[2], b[2]) - max(a[0], b[0])
            oy = min(a[3], b[3]) - max(a[1], b[1])
            if ox > 0.4 and oy > 0.4:
                print(f"  [{name}] text overlap: {ts[i].get_text()[:28]!r} / {ts[j].get_text()[:28]!r} ({ox:.1f}x{oy:.1f})")
    for t, e in zip(ts, es):
        if e[0] < 0 or e[2] > 160 or e[1] < 0 or e[3] > 90:
            print(f"  [{name}] text clipped by canvas: {t.get_text()[:40]!r}")


# ====================================================================== 1. macro architecture
def arch_macro():
    fig, ax = canvas("Architecture: control plane and data plane",
                     "Only metadata and hashes go through consensus; tensors go to a content-addressed, replicated blob store.")

    # ---- clients
    container(ax, 3, 15, 44, 62, "N clients", CLI, CLI_BG, ls="--")
    ys = [64.5, 49.5, 22.5]
    names = ["client 1", "client 2", "client N"]
    for y, nm in zip(ys, names):
        node(ax, 25, y, 38, 11.5, [
            (nm, 11.5, "bold", INK),
            ("private shard $D_k$ never leaves", 8.8, "normal", MUTED),
            ("train → clip → noise → quantize → mask", 8.6, "normal", INK),
        ], fc=WHITE, ec=CLI)
    T(ax, 25, 36.2, "⋮", fs=18, c=MUTED)

    # ---- control plane
    container(ax, 86, 36, 71, 42, "Control plane: 3 coordinator replicas, Raft", CTRL, CTRL_BG)
    node(ax, 100.5, 61.0, 25, 11, [("replica 1", 11.5, "bold", INK), ("Raft leader", 10, "bold", CTRL)],
         fc=CTRL_STRONG, ec=CTRL, lw=2.2)
    node(ax, 142.5, 67.0, 25, 8.6, [("replica 2", 11, "bold", INK), ("follower", 9, "normal", MUTED)],
         fc=WHITE, ec=CTRL)
    node(ax, 142.5, 55.0, 25, 8.6, [("replica 3", 11, "bold", INK), ("follower", 9, "normal", MUTED)],
         fc=WHITE, ec=CTRL)
    arrow(ax, (113.2, 63.6), (130.0, 67.0), c=CTRL, lw=1.7, both=True)
    arrow(ax, (113.2, 58.4), (130.0, 55.0), c=CTRL, lw=1.7, both=True)
    T(ax, 121.5, 69.6, "AppendEntries", fs=9, c=CTRL, w="bold", bg=CTRL_BG)
    arrow(ax, (150.8, 62.7), (150.8, 59.5), c=CTRL, lw=1.5, ls=":", both=True, head=7)
    T(ax, 133.0, 61.5, "RequestVote", fs=9, c=CTRL, w="bold", bg=CTRL_BG)
    # round log
    rbox(ax, 88.5, 37.8, 66, 11.5, fc=WHITE, ec=CTRL, lw=1.3, ls="--", r=1.0, z=2)
    T(ax, 90, 47.2, "Replicated round log: metadata and hashes only", fs=9.4, c=CTRL, w="bold", ha="left")
    T(ax, 90, 43.3, "OpenRound · KeysCommitted · UpdateAccepted(client, hash, $n_k$)\n"
      "DeadlineExtended · SurvivorsCommitted · Aggregated(hash) · Committed(hash)",
      fs=8.4, c=INK, ha="left", ls=1.5)
    T(ax, 153.5, 40.0, "≈ 3.1 kB per round", fs=9.4, c=CTRL, w="bold", ha="right")

    # ---- data plane
    container(ax, 86, 13.5, 71, 18.5, None, DATA, DATA_BG)
    T(ax, 155.2, 29.6, "Data plane: blob store", fs=11.5, c=DATA, w="bold", ha="right")
    node(ax, 102.5, 21.0, 27, 8.8, [("blob node A", 11, "bold", INK), ("disk, SHA-256 keys", 8.8, "normal", MUTED)],
         fc=WHITE, ec=DATA)
    node(ax, 140.5, 21.0, 27, 8.8, [("blob node B", 11, "bold", INK), ("disk, SHA-256 keys", 8.8, "normal", MUTED)],
         fc=WHITE, ec=DATA)
    arrow(ax, (116.0, 21.0), (127.0, 21.0), c=DATA, lw=1.7, both=True)
    T(ax, 121.5, 24.2, "replicate", fs=8.8, c=DATA, w="bold")
    T(ax, 121.5, 17.7, "anti-entropy", fs=8.8, c=DATA, w="bold")
    T(ax, 121.5, 14.9, "1 MB chunks · 2 replicas · ≈ 30 MB of tensors per round", fs=8.6, c=DATA, ha="center")

    # leader -> data plane (aggregation), dashed
    arrow(ax, (100.5, 36.0), (100.5, 25.6), c=DATA, lw=2.0, ls=(0, (4, 3)), both=True, head=10)
    T(ax, 102.6, 34.0, "get inputs, put aggregate", fs=8.6, c=DATA, ha="left")

    # ---- client <-> control (thin)
    arrow(ax, (47, 66.5), (87.8, 63.4), c=CTRL, lw=1.5)
    arrow(ax, (87.8, 57.2), (47, 59.6), c=CTRL, lw=1.5)
    T(ax, 66.5, 71.6, "Join · Heartbeat · SecAgg msgs\nSubmitUpdate(term, round_id, hash, $n_k$)", fs=8.8,
      c=CTRL, w="bold", ls=1.4)
    T(ax, 66.5, 54.2, "RoundStart(term, round_id, model_hash)", fs=8.8, c=CTRL, w="bold")
    # ---- client <-> blob (thick)
    arrow(ax, (47, 28.0), (87.6, 25.4), c=DATA, lw=6.0, head=8)
    arrow(ax, (87.6, 18.0), (47, 20.4), c=DATA, lw=6.0, head=8)
    T(ax, 66.5, 31.7, "PutBlob(update)", fs=9.6, c=DATA, w="bold")
    T(ax, 66.5, 15.1, "GetBlob(model)", fs=9.6, c=DATA, w="bold")

    # tensors-never-through-Raft callout
    rbox(ax, 50.5, 38.0, 32, 10.4, fc=WHITE, ec=INK, lw=1.6, r=1.2, z=3)
    T(ax, 66.5, 45.5, "Tensors never go through Raft", fs=10.3, w="bold", z=5, check=(50.5, 38.0, 82.5, 48.4))
    T(ax, 66.5, 41.2, "log: hashes, a few kB per round\nblob store: the tensors, MB per round", fs=8.4, c=MUTED, z=5, ls=1.4,
      check=(50.5, 38.0, 82.5, 48.4))
    # proxy chips on the link bundles
    chip(ax, 66.5, 62.0, "chaos proxy", w=14.5, fs=8.2)
    chip(ax, 66.5, 23.2, "chaos proxy", w=14.5, fs=8.2)

    # ---- platform strip
    container(ax, 3, 1.2, 154, 10.3, None, CLI, WHITE, ls="--", lw=1.3)
    T(ax, 4.8, 9.6, "Platform", fs=9.5, c=MUTED, w="bold", ha="left")
    items = [
        ("Chaos engine + userspace proxy", "delay, loss, partition, kill, failpoints", FAULT, FAULT_BG),
        ("Invariant checkers C1–C10", "post-run, plus live L-C1 … L-C9", CLI, CLI_BG),
        ("Live dashboard", "collector, live checkers, replay", CLI, CLI_BG),
        ("Run registry", "runs/<id>/: config, meta, metrics, logs", CLI, CLI_BG),
    ]
    xs = [23.0, 62.0, 98.0, 137.0]
    ws = [36.0, 34.0, 32.0, 38.0]
    for (t1, t2, ec, fc), cx, w in zip(items, xs, ws):
        node(ax, cx, 5.2, w, 6.0, [(t1, 9.2, "bold", INK), (t2, 8.0, "normal", MUTED)], fc=fc, ec=ec, lw=1.3)
    save(fig, ax, "arch_macro")


# ====================================================================== 2. round lifecycle
def round_lifecycle():
    fig, ax = canvas("Round lifecycle as a replicated state machine",
                     "State advances only by applying committed Raft log entries (edge labels). Red markers are the eight leader failpoints.")

    def rep(cx, cy, w, h, name, code, sub=None):
        lines = [(name, 12, "bold", CTRL), (f"({code})", 8.6, "normal", MUTED)]
        if sub:
            lines.append((sub, 8.2, "normal", INK))
        node(ax, cx, cy, w, h, lines, fc=CTRL_BG, ec=CTRL, lw=2.0)

    def step(cx, cy, w, h, name, sub=None):
        lines = [(name, 12, "bold", INK)]
        if sub:
            lines.append((sub, 8.6, "normal", MUTED))
        node(ax, cx, cy, w, h, lines, fc=WHITE, ec=MUTED, lw=1.6, ls=(0, (5, 2.5)))

    yA, yB = 57.0, 31.0
    hA = 12.5
    # row A
    step(19, yA, 15, hA, "open", "leader-driven")
    rep(44, yA, 17, hA, "KEYS", "keys", "SecAgg only")
    step(71, yA, 16, hA, "shares", "SecAgg only")
    rep(106, yA, 27, hA, "COLLECTING", "collecting", "UpdateAccepted, DeadlineExtended")
    rep(143, yA, 26, hA, "SURVIVORS", "survivors_committed", "SecAgg only")
    # row B
    step(143, yB, 26, 11.5, "unmasking", "SecAgg only")
    rep(106, yB, 27, 11.5, "AGGREGATED", "aggregated")
    rep(55, yB, 27, 11.5, "COMMITTED", "committed")

    # entry arrow
    arrow(ax, (1.2, yA), (11.5, yA), c=INK, lw=1.8)
    T(ax, 6.4, yA + 4.6, "Open-\nRound", fs=8.4, c=CTRL, w="bold", ls=1.3)
    # forward edges (row A)
    arrow(ax, (26.5, yA), (35.5, yA), c=INK, lw=1.8)
    T(ax, 31.0, yA + 3.0, "SecAgg", fs=8.4, c=MUTED)
    arrow(ax, (52.5, yA), (63.0, yA), c=INK, lw=1.8)
    T(ax, 57.8, yA + 4.6, "keys\nadvertised", fs=8.4, c=MUTED, ls=1.3)
    arrow(ax, (79.0, yA), (92.5, yA), c=INK, lw=1.8)
    T(ax, 85.8, yA + 4.6, "Keys-\nCommitted", fs=8.4, c=CTRL, w="bold", ls=1.3)
    arrow(ax, (119.5, yA), (130.0, yA), c=INK, lw=1.8)
    T(ax, 124.8, yA + 4.6, "Survivors-\nCommitted", fs=8.4, c=CTRL, w="bold", ls=1.3)
    # down edges
    arrow(ax, (143, yA - hA / 2), (143, yB + 11.5 / 2), c=INK, lw=1.8)
    T(ax, 141.3, 44.0, "unmask\nrequests", fs=8.4, c=MUTED, ha="right", ls=1.3)
    arrow(ax, (130.0, yB), (119.5, yB), c=INK, lw=1.8)
    T(ax, 124.8, yB + 4.0, "Aggregated", fs=8.4, c=CTRL, w="bold")
    arrow(ax, (92.5, yB), (68.5, yB), c=INK, lw=1.8)
    T(ax, 80.5, yB + 2.6, "Committed", fs=8.8, c=CTRL, w="bold")
    # plain path
    arrow(ax, (106, yA - hA / 2), (106, yB + 11.5 / 2), c=DATA, lw=2.6)
    T(ax, 108.0, 44.0, "plain: Aggregated", fs=8.8, c=DATA, w="bold", ha="left")
    poly_arrow(ax, [(19, yA - hA / 2), (19, 45.3), (98.0, 45.3), (98.0, yA - hA / 2)], c=DATA, lw=2.6)
    T(ax, 57.5, 47.6, "plain FedAvg: OpenRound goes straight to COLLECTING (skips KEYS, SURVIVORS, unmasking)",
      fs=8.8, c=DATA, w="bold")

    # ABORTED bar
    rbox(ax, 30, 70.4, 126, 8.6, fc=FAULT_BG, ec=FAULT, lw=2.0, r=1.2)
    T(ax, 93, 76.0, "ABORTED  (aborted)", fs=12, c=FAULT, w="bold", check=(30, 70.4, 156, 79.0))
    T(ax, 93, 72.3, "fewer than K inputs by deadline T (after one DeadlineExtended)  ·  a SecAgg group below its "
      "threshold t  ·  takeover during KEYS  ·  non-finite update",
      fs=8.6, c=INK, check=(30, 70.4, 156, 79.0))
    for x in (44, 106, 143):
        arrow(ax, (x, yA + hA / 2), (x, 70.4), c=FAULT, lw=1.7, ls=(0, (4, 2.5)), head=9)
    T(ax, 141.2, 66.8, "round reopens under a new id", fs=8.2, c=FAULT, ha="right", style="italic")

    # failpoint badges
    badge(ax, 3.6, yA - 0.2, 1)            # before_open (on the entry edge)
    badge(ax, 26.0, yA + 6.3, 2)           # after_open
    badge(ax, 52.5, yA + 6.3, 3)           # keys
    badge(ax, 93.0, yA + 6.3, 4)           # collecting
    badge(ax, 119.5, yA - 6.3, 5)          # after_deadline
    badge(ax, 156.0, yB + 5.7, 6)          # unmasking
    badge(ax, 119.5, yB - 5.7, 7)          # after_aggregated
    badge(ax, 68.5, yB - 5.7, 8)           # after_committed

    # legend
    rbox(ax, 3, 0.8, 154, 21.0, fc=WHITE, ec=CLI, lw=1.2, r=1.4, z=1)
    rbox(ax, 5, 15.3, 4.2, 2.6, fc=CTRL_BG, ec=CTRL, lw=1.6, r=0.6)
    T(ax, 10.6, 16.6, "replicated phase: entered only by applying a committed log command", fs=8.8, ha="left")
    rbox(ax, 5, 11.0, 4.2, 2.6, fc=WHITE, ec=MUTED, lw=1.4, ls=(0, (4, 2)), r=0.6)
    T(ax, 10.6, 12.3, "leader-driven step between two log commands (not a state)", fs=8.8, ha="left")
    arrow(ax, (5, 7.4), (9.2, 7.4), c=DATA, lw=2.4, head=8)
    T(ax, 10.6, 7.4, "plain-FedAvg skip path", fs=8.8, ha="left")
    arrow(ax, (5, 3.9), (9.2, 3.9), c=FAULT, lw=1.6, ls=(0, (4, 2.5)), head=8)
    T(ax, 10.6, 3.9, "Aborted can end any open phase", fs=8.8, ha="left")

    bolt(ax, 55.5, 17.0, s=1.5)
    T(ax, 58.0, 17.0, "Failpoint: leader proposes ChaosMark, waits for it to commit, then os._exit(137)", fs=9.2, c=FAULT,
      w="bold", ha="left")
    fps = [
        ("1", "before_open", "before OpenRound is proposed"),
        ("2", "after_open", "right after OpenRound commits"),
        ("3", "keys", "after key rosters are sent (SecAgg)"),
        ("4", "collecting", "after the first accepted update"),
        ("5", "after_deadline", "collection closed, before aggregating"),
        ("6", "unmasking", "after unmask requests went out (SecAgg)"),
        ("7", "after_aggregated", "after Aggregated commits"),
        ("8", "after_committed", "after Committed commits"),
    ]
    for i, (n, nm, desc) in enumerate(fps):
        col, row = divmod(i, 4)
        x0 = 56.0 + col * 51.0
        y0 = 12.8 - row * 3.0
        badge(ax, x0 + 1.4, y0, n, r=1.35)
        T(ax, x0 + 3.6, y0, nm, fs=8.8, c=INK, w="bold", ha="left")
        T(ax, x0 + 18.8, y0, desc, fs=7.8, c=MUTED, ha="left")
    save(fig, ax, "round_lifecycle")


# ====================================================================== 3. client pipeline
def client_pipeline():
    fig, ax = canvas("One client's update path",
                     "Fixed order: train → clip → weight → noise → quantize → mask → upload "
                     "(weighting after clipping keeps the DP sensitivity at C).")
    w, h = 33.5, 27.0
    xs = [20.0, 59.0, 98.0, 137.0]

    def stage(cx, cy, num, title, eq_lines, note, kind="req", tag=None):
        ec, fc, ls = {"req": (CLI, WHITE, "-"), "opt": (CTRL, CTRL_BG, "-"), "io": (DATA, DATA_BG, "-")}[kind]
        rbox(ax, cx - w / 2, cy - h / 2, w, h, fc=fc, ec=ec, lw=2.0, r=1.5, z=2)
        # number disc
        ax.add_patch(Circle((cx - w / 2 + 3.2, cy + h / 2 - 3.2), 2.2, fc=ec, ec="none", zorder=5))
        T(ax, cx - w / 2 + 3.2, cy + h / 2 - 3.25, str(num), fs=10.5, c=WHITE, w="bold", z=6)
        T(ax, cx - w / 2 + 6.4, cy + h / 2 - 3.2, title, fs=12, w="bold", ha="left", c=INK,
          check=(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2))
        if tag:
            T(ax, cx + w / 2 - 1.2, cy + h / 2 - 7.3, tag, fs=7.8, c=ec, w="bold", ha="right", style="italic")
        y = cy + h / 2 - 11.3
        for eq in eq_lines:
            T(ax, cx, y, eq, fs=12.0, c=INK, check=(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2))
            y -= 5.4
        T(ax, cx, cy - h / 2 + 4.6, note, fs=8.4, c=MUTED, ls=1.35,
          check=(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2))

    y1, y2 = 63.0, 27.0
    stage(xs[0], y1, 1, "Local shard", [r"$D_k$, $n_k=|D_k|$"],
          "private data stays on the client;\nfetch $w_t$ with GetBlob(model_hash),\nhash verified first", kind="io")
    stage(xs[1], y1, 2, "Local training",
          [r"$w_k=\mathrm{SGD}_E(w_t;\,D_k)$", r"$\Delta_k=w_k-w_t$"],
          "E local epochs. optional FedProx:\nadd $\\frac{\\mu}{2}\\Vert w-w_t\\Vert^2$ to the loss", kind="req", tag="FedProx optional")
    stage(xs[2], y1, 3, "Clip",
          [r"$\Delta_k\leftarrow\Delta_k\cdot\min\!\left(1,\dfrac{C}{\Vert\Delta_k\Vert_2}\right)$"],
          "bounds the raw update:\nafter clipping $\\Vert\\Delta_k\\Vert_2\\leq C$", kind="req")
    stage(xs[3], y1, 4, "Weight",
          [r"$\Delta_k\leftarrow\omega_k\,\Delta_k$", r"$\omega_k=\min(n_k/n_{\mathrm{cap}},\,1)$"],
          "SecAgg: $\\omega_k=n_k/65536$ and\n$\\omega_k$ is sent as an extra coordinate", kind="req")
    stage(xs[0], y2, 5, "DP noise share",
          [r"$\Delta_k\leftarrow\Delta_k+\mathcal{N}\!\left(0,\dfrac{\sigma^2C^2}{K}\right)\!I$"],
          "shares of any $K$ survivors sum to\n$\\mathcal{N}(0,\\sigma^2C^2)$; seeded by (client, round)", kind="opt", tag="dp.mode = distributed")
    stage(xs[1], y2, 6, "Quantize",
          [r"$q_k=\lfloor 2^{s}\,\Delta_k\rceil_{\mathrm{stoch}}$", r"$\mathrm{group\ sum}\ <\ 2^{31}$ (no wrap)"],
          "stochastic rounding is unbiased;\n$s$ chosen from $C$, $\\sigma$, $K$, group size", kind="opt", tag="DP / SecAgg")
    stage(xs[2], y2, 7, "SecAgg mask",
          [r"$y_k=q_k+\mathrm{PRG}(b_k)$", r"$+\sum_{j>k}m_{kj}-\sum_{j<k}m_{kj}\ \ (\mathrm{mod}\ 2^{32})$"],
          "pairwise masks $m_{kj}$ cancel in the sum;\nself-mask $b_k$ and key are Shamir-shared", kind="opt", tag="secagg.enabled")
    stage(xs[3], y2, 8, "Upload",
          [r"$h=\mathrm{SHA256}(y_k)$", r"PutBlob($y_k$) → blob node"],
          "then SubmitUpdate(term, round_id, $h$, $n_k$)\nto the Raft leader; only $h$ is logged", kind="io")

    # arrows within rows
    for i in range(3):
        arrow(ax, (xs[i] + w / 2 + 0.3, y1), (xs[i + 1] - w / 2 - 0.3, y1), c=INK, lw=2.2, head=12)
        arrow(ax, (xs[i] + w / 2 + 0.3, y2), (xs[i + 1] - w / 2 - 0.3, y2), c=INK, lw=2.2, head=12)
    # wrap arrow
    ymid = (y1 - h / 2 + y2 + h / 2) / 2
    poly_arrow(ax, [(xs[3], y1 - h / 2), (xs[3], ymid), (xs[0], ymid), (xs[0], y2 + h / 2)], c=INK, lw=2.2, head=12)
    # legend
    lx = 4.0
    for fc, ec, txt, wd in [(WHITE, CLI, "always", 20), (CTRL_BG, CTRL, "optional (config)", 36), (DATA_BG, DATA, "blob store I/O", 32)]:
        rbox(ax, lx, 3.4, 3.8, 2.6, fc=fc, ec=ec, lw=1.6, r=0.6)
        T(ax, lx + 5.2, 4.7, txt, fs=9.2, ha="left")
        lx += wd
    T(ax, 156, 4.7, "all randomness is derived from one root seed: derive_seed(root, client, round), never from arrival order",
      fs=8.8, c=MUTED, ha="right")
    save(fig, ax, "client_pipeline")


# ====================================================================== 4. aggregation pipeline
def aggregation_pipeline():
    fig, ax = canvas("Server-side aggregation",
                     "The server learns only the (group) sum of masked updates; the result is a deterministic function of the logged inputs.")

    # ----- panel A
    container(ax, 3, 51.0, 154, 28.0, "A.  Secure aggregation and FedAvg, within one group (or the whole cohort)", CTRL, WHITE, tfs=11.5)
    bw, bh, by = 25.2, 18.0, 63.8
    cxs = [17.6, 48.8, 80.0, 111.2, 142.4]
    boxes = [
        ("1  Masked uploads", [r"$y_k$, $k\in S$"], "from the blob store,\nsorted by client id", CLI_BG, CLI),
        ("2  Sum mod $2^{32}$", [r"$\sum_{k\in S}y_k\ \ (\mathrm{mod}\ 2^{32})$"],
         "pairwise masks $m_{kj}$\ncancel inside $S$", CTRL_BG, CTRL),
        ("3  Remove leftovers", [r"$b_k$ for $k\in S$", r"$m_{kj}$ for dropouts $D$"],
         "Shamir reconstruction, after\nSurvivorsCommitted(S, D) is logged", CTRL_BG, CTRL),
        ("4  Decode fixed point", [r"$\left(\sum\omega_k\Delta_k,\ \sum\omega_k\right)$"],
         "integer sum divided by $2^{s}$;\nweights ride in an extra coordinate", CTRL_BG, CTRL),
        ("5  Weighted mean", [r"$w_{t+1}=\sum_{k\in A_t}\dfrac{n_k}{\sum_j n_j}\,w_k$"],
         r"$=\,w_t+\eta_s\,\dfrac{\sum\omega_k\Delta_k}{\sum\omega_k}$", DATA_BG, DATA),
    ]
    for cx, (ttl, eqs, note, fc, ec) in zip(cxs, boxes):
        rbox(ax, cx - bw / 2, by - bh / 2, bw, bh, fc=fc, ec=ec, lw=1.9, r=1.4, z=2)
        chk = (cx - bw / 2, by - bh / 2, cx + bw / 2, by + bh / 2)
        T(ax, cx, by + bh / 2 - 2.4, ttl, fs=10.0, w="bold", check=chk)
        y = by + 2.6
        for e in eqs:
            T(ax, cx, y, e, fs=11.0, check=chk)
            y -= 4.2
        T(ax, cx, by - bh / 2 + 3.6, note, fs=8.0, c=MUTED, ls=1.3, check=chk)
    for i in range(4):
        arrow(ax, (cxs[i] + bw / 2 + 0.3, by), (cxs[i + 1] - bw / 2 - 0.3, by), c=INK, lw=2.0, head=11)
    T(ax, 4.8, 52.7, r"$S$ = survivors, $D$ = dropouts ($S\cup D=U_2$, the key holders).  "
      "Plain FedAvg skips steps 2–3 and sums the fixed-point updates directly.",
      fs=8.4, c=MUTED, ha="left")

    # ----- panel B
    container(ax, 3, 19.6, 154, 30.0, "B.  Privacy and robustness together: SecAgg inside groups of size g, a robust rule across groups",
              DATA, WHITE, tfs=11.5)
    gx = [14.0, 33.0, 52.0]
    gy = 33.5
    for i, x in enumerate(gx):
        bad = (i == 1)
        ec = FAULT if bad else CLI
        fc = FAULT_BG if bad else CLI_BG
        rbox(ax, x - 8.3, gy - 6.0, 16.6, 12.0, fc=fc, ec=ec, lw=1.7, r=1.2, z=2)
        T(ax, x, gy + 4.0, f"group {i + 1}", fs=9.0, w="bold", c=INK)
        for j in range(4):
            px = x - 5.1 + j * 3.4
            attacker = bad and j == 2
            ax.add_patch(Circle((px, gy - 0.2), 1.25, fc=FAULT if attacker else WHITE,
                                ec=FAULT if attacker else CLI, lw=1.4, zorder=5))
        T(ax, x, gy - 3.9, "g clients", fs=8.2, c=MUTED)
    T(ax, 59.8, gy, "…", fs=13, c=MUTED)
    arrow(ax, (62.0, gy), (67.0, gy), c=INK, lw=1.8, head=10)
    T(ax, 64.5, gy + 3.2, "SecAgg\nper group", fs=7.8, c=CTRL, w="bold", ls=1.2)
    mx = 76.0
    labs = [r"mean $\bar{\Delta}_1$", r"mean $\bar{\Delta}_2$", r"mean $\bar{\Delta}_G$"]
    for i, yy in enumerate([gy + 6.5, gy, gy - 6.5]):
        bad = (i == 1)
        node(ax, mx, yy, 14.0, 4.8, [(labs[i], 9.4, "bold", FAULT if bad else INK)],
             fc=FAULT_BG if bad else WHITE, ec=FAULT if bad else CLI, lw=1.4, r=1.0)
        arrow(ax, (mx + 7.2, yy), (89.8, gy + (yy - gy) * 0.35), c=INK, lw=1.5, head=8)
    node(ax, 101.0, gy, 22.0, 17.5, [
        ("Robust rule", 10.8, "bold", INK),
        ("across group means", 8.4, "normal", MUTED, 0.6),
        ("median", 9.4, "normal", INK),
        (r"trimmed mean ($\beta$)", 9.4, "normal", INK),
        ("Krum / Multi-Krum", 9.4, "normal", INK),
    ], fc=DATA_BG, ec=DATA, lw=1.9, r=1.4)
    arrow(ax, (112.3, gy), (123.0, gy), c=INK, lw=1.8, head=10)
    node(ax, 138.0, gy, 26.0, 9.0, [("global update", 10, "bold", INK), (r"$w_{t+1}=w_t+\eta_s\,\Delta_t$", 9.2, "normal", INK, 0.6)],
         fc=WHITE, ec=DATA, lw=1.8)
    rbox(ax, 115.0, 22.6, 40.5, 5.6, fc=WHITE, ec=FAULT, lw=1.3, r=1.0, z=2)
    T(ax, 135.25, 25.4, r"poisoned group: $P=1-(1-f)^g$,  $f=0.2,\ g=5\Rightarrow 0.67$",
      fs=8.6, c=FAULT, w="bold", check=(115, 22.6, 155.5, 28.2))
    T(ax, 4.8, 21.3, r"$g=1$: full robustness, no privacy.   One group: full privacy, nothing to compare.   "
      r"Krum guarantee needs $G>2f'+2$ groups ($f'$ = poisoned groups).",
      fs=8.2, c=MUTED, ha="left")

    # ----- panel C: determinism
    container(ax, 3, 1.0, 154, 16.6, "Deterministic aggregation: any leader recomputes the same bytes (checker C3)", CLI, CLI_BG, tfs=10.5, ls="--")
    chain = [("sort by client id", 17.0), ("int64 fixed point,\n24 fractional bits", 23.0), ("integer sum\n(order-free)", 19.0),
             ("decode once", 15.0)]
    x = 6.0
    ycc = 7.0
    for i, (t, wd) in enumerate(chain):
        node(ax, x + wd / 2, ycc, wd, 7.4, [(t, 8.4, "bold", INK)], fc=WHITE, ec=CLI, lw=1.3, r=1.0)
        if i < len(chain) - 1:
            arrow(ax, (x + wd + 0.2, ycc), (x + wd + 2.8, ycc), c=INK, lw=1.4, head=8)
        x += wd + 3.0
    arrow(ax, (x - 2.8, ycc), (x + 0.6, ycc), c=INK, lw=1.4, head=8)
    x += 0.8
    node(ax, x + 11.5, ycc, 23.0, 7.4, [("Aggregated(result_hash)", 8.2, "bold", CTRL), ("committed in the Raft log", 7.6, "normal", MUTED)],
         fc=CTRL_BG, ec=CTRL, lw=1.3, r=1.0)
    xe = x + 23.0
    T(ax, xe + 3.2, ycc, "=", fs=18, w="bold", c=DATA)
    node(ax, 156.0 - 17.5, ycc, 35.0, 7.4, [("recompute from logged inputs", 8.2, "bold", DATA),
                                            ("new leader, or checker C3: bit for bit", 7.4, "normal", MUTED)],
         fc=DATA_BG, ec=DATA, lw=1.3, r=1.0)
    save(fig, ax, "aggregation_pipeline")


# ====================================================================== 5. deployment map
def deployment_map():
    fig, ax = canvas("Deployment tiers",
                     "The same plan.json, node agents and chaos proxies run on a cluster, on LAN machines, or on one laptop.")

    KIND = {"ctrl": (CTRL_BG, CTRL), "data": (DATA_BG, DATA), "cli": (CLI_BG, CLI), "plat": (FAULT_BG, FAULT)}

    def chips(cx, y, w, items, step=4.3, h=3.6, fs=7.8):
        for txt, kind in items:
            fc, ec = KIND[kind]
            rbox(ax, cx - w / 2, y - h / 2, w, h, fc=fc, ec=ec, lw=1.0, r=0.8, z=3)
            T(ax, cx, y, txt, fs=fs, c=INK, z=5, check=(cx - w / 2, y - h / 2, cx + w / 2, y + h / 2))
            y -= step

    # ---------------- A: SLURM cluster (left, tall)
    container(ax, 3, 3, 77, 76.5, "A   SLURM CPU cluster", CTRL, WHITE, tfs=13)
    T(ax, 5, 72.2, "sbatch only, no root, shared nodes. 3 to 5 nodes per job; ports 20000 + (jobid mod 400) × 100", fs=8.4, c=MUTED, ha="left")
    node(ax, 17.5, 65.4, 24, 7.8, [("operator browser", 9.4, "bold", INK), ("dashboard / replay", 8.2, "normal", MUTED)],
         fc=WHITE, ec=CLI, lw=1.4)
    node(ax, 59.0, 65.4, 38, 7.8, [("login node", 9.8, "bold", INK), ("sbatch deploy.sbatch · squeue · no work here", 8.2, "normal", MUTED)],
         fc=CLI_BG, ec=CLI, lw=1.4)
    arrow(ax, (29.7, 65.4), (40.0, 65.4), c=CLI, lw=1.6, ls=(0, (3, 2)), both=True, head=8)
    T(ax, 34.8, 68.6, "SSH tunnel", fs=8.4, c=MUTED, w="bold")
    nw = 23.0
    r1y, r1h, r2y, r2h = 50.5, 20.0, 28.5, 17.0

    def cnode(cx, cy, h, title, procs):
        rbox(ax, cx - nw / 2, cy - h / 2, nw, h, fc=WHITE, ec=CTRL, lw=1.6, r=1.3, z=2)
        T(ax, cx, cy + h / 2 - 2.2, title, fs=9.6, w="bold", check=(cx - nw / 2, cy - h / 2, cx + nw / 2, cy + h / 2))
        chips(cx, cy + h / 2 - 6.0, nw - 3.0, procs)

    n1x = [16.5, 41.5, 66.5]
    n2x = [29.0, 54.0]
    cnode(n1x[0], r1y, r1h, "node n0", [("coordinator r0 (Raft)", "ctrl"), ("engine, collector, dashboard", "plat"), ("agent + chaos proxy", "plat")])
    cnode(n1x[1], r1y, r1h, "node n1", [("coordinator r1 (Raft)", "ctrl"), ("agent + chaos proxy", "plat")])
    cnode(n1x[2], r1y, r1h, "node n2", [("coordinator r2 (Raft)", "ctrl"), ("agent + chaos proxy", "plat")])
    cnode(n2x[0], r2y, r2h, "node n3", [("blob node 1", "data"), ("clients (round-robin)", "cli"), ("agent + chaos proxy", "plat")])
    cnode(n2x[1], r2y, r2h, "node n4", [("blob node 2", "data"), ("clients (round-robin)", "cli"), ("agent + chaos proxy", "plat")])
    # interconnect bus
    rbox(ax, 5, 13.6, 73, 3.8, fc=FAULT_BG, ec=FAULT, lw=1.2, ls="--", r=1.0, z=1)
    T(ax, 41.5, 15.5, "cluster network: every cross-node link passes the dialing node's chaos proxy", fs=8.4, c=FAULT, w="bold")
    for x in n1x:
        ax.plot([x, x], [r1y - r1h / 2, 17.4], color=FAULT, lw=1.0, ls=":", zorder=1)
    for x in n2x:
        ax.plot([x, x], [r2y - r2h / 2, 17.4], color=FAULT, lw=1.0, ls=":", zorder=1)
    rbox(ax, 5, 4.6, 73, 7.4, fc=CLI_BG, ec=CLI, lw=1.2, r=1.0, z=1)
    T(ax, 41.5, 9.7, "node-local disk: /tmp/$USER/dfl/<jobid>  (Raft logs, blobs)", fs=8.4, c=INK, w="bold")
    T(ax, 41.5, 6.5, "collect push / merge → shared FS runs/<id>/  → post-run checkers C1–C10", fs=8.4, c=MUTED)

    # ---------------- B: GPU server
    container(ax, 83, 52.5, 74, 27.0, "B   GPU server (no scheduler, tmux)", DATA, WHITE, tfs=13)
    T(ax, 85, 72.2, "emulation only: hundreds of virtual clients, grids sharded with claim files", fs=8.4, c=MUTED, ha="left")
    for cx, l1, l2, l3, l4 in [
        (101.0, "GPU 0", "RTX PRO 6000, shared", "grid workers q0a–q0d", "FedLoRA lane: Qwen2.5 1.5B"),
        (139.0, "GPU 1", "RTX PRO 6000, 48 GB MIG slice", "grid workers q1a–q1c", "FedLoRA lane: Qwen2.5 0.5B"),
    ]:
        node(ax, cx, 61.0, 34.0, 14.0, [
            (l1, 10.4, "bold", INK), (l2, 8.2, "normal", MUTED, 0.6),
            (l3, 8.6, "normal", DATA), (l4, 8.6, "normal", DATA),
        ], fc=DATA_BG, ec=DATA, lw=1.6)

    # ---------------- C: LAN
    container(ax, 83, 24.0, 74, 26.0, "C   Two GPU laptops on a LAN", CTRL, WHITE, tfs=13)
    T(ax, 85, 45.2, "started by hand: dfl.deploy.lan plan, prepare, agent; with 2 hosts roles wrap around", fs=8.2, c=MUTED, ha="left")
    for cx, nm, procs in [(101.0, "machine A", [("coord r0, r2 · blob 2", "ctrl"), ("clients · driver · dashboard", "cli"), ("lan agent + chaos proxy", "plat")]),
                          (139.0, "machine B", [("coord r1 · blob 1", "ctrl"), ("clients", "cli"), ("lan agent + chaos proxy", "plat")])]:
        rbox(ax, cx - 16.5, 28.6, 33.0, 14.9, fc=WHITE, ec=CTRL, lw=1.5, r=1.2, z=2)
        T(ax, cx, 41.5, nm, fs=9.6, w="bold")
        chips(cx, 38.0, 30.4, procs, step=3.8, h=3.2)
    arrow(ax, (117.8, 36.0), (122.2, 36.0), c=CTRL, lw=1.6, both=True, head=8)
    T(ax, 120.0, 38.9, "TCP", fs=8, c=CTRL, w="bold")
    T(ax, 120.0, 25.9, "inbound TCP 21000–21099 on every machine (agent at +10, proxy links from +20)", fs=8.0, c=MUTED)

    # ---------------- D: laptop
    container(ax, 83, 2.0, 74, 19.5, "D   Single laptop, offline fallback", CLI, WHITE, tfs=13)
    T(ax, 85, 15.8, "python -m dfl.deploy.local: everything on loopback (127.0.0.1)", fs=8.4, c=MUTED, ha="left")
    items = [("coordinators\nr0 r1 r2", CTRL_BG, CTRL), ("blob nodes\n1 2", DATA_BG, DATA), ("N clients", CLI_BG, CLI),
             ("agent +\nchaos proxy", FAULT_BG, FAULT), ("dashboard", CLI_BG, CLI)]
    wx = 85.0
    for t, fc, ec in items:
        node(ax, wx + 6.4, 8.6, 12.4, 8.0, [(t, 8.0, "bold", INK)], fc=fc, ec=ec, lw=1.3, r=1.0)
        wx += 14.2
    save(fig, ax, "deployment_map")


ALL = {
    "arch_macro": arch_macro,
    "round_lifecycle": round_lifecycle,
    "client_pipeline": client_pipeline,
    "aggregation_pipeline": aggregation_pipeline,
    "deployment_map": deployment_map,
}

if __name__ == "__main__":
    names = sys.argv[1:] or list(ALL)
    for n in names:
        ALL[n]()
