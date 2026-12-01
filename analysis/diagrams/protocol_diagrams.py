"""Protocol / sequence diagrams for the report and slides (matplotlib only).

    python analysis/diagrams/protocol_diagrams.py            # all five
    python analysis/diagrams/protocol_diagrams.py seq_secagg swim_protocol

Writes figures/diagrams/<name>.png (300 dpi) and .pdf. Every label is taken from the code or
docs (docs/02, 03, 04, 06); measured numbers are those quoted in docs/06-experiments-and-results.md.

    seq_secagg        one SecAgg / SecAgg+ round (Bonawitz et al., Bell et al.)
    seq_failover      leader crash in a COLLECTING round and takeover
    raft_log_vs_blob  what goes through the Raft log vs the blob store
    gossip_topologies five n = 16 gossip graphs and their spectral gaps
    swim_protocol     SWIM failure detection
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import networkx as nx  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "figures" / "diagrams"
sys.path.insert(0, str(REPO))

# ------------------------------------------------------------------ style
BLUE = "#1F5FA8"    # control plane: coordinator, Raft
TEAL = "#0E7C7B"    # data plane / cryptographic material / blob store
GREY = "#5B6470"    # clients, acks, neutral
RED = "#C0392B"     # faults
INK = "#1B1F24"
LIGHT = "#D5D9DE"
TINT = {BLUE: "#EAF1FA", TEAL: "#E6F4F3", GREY: "#F1F3F5", RED: "#FBEAE8"}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "dejavusans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
})


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight", pad_inches=0.15)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print("wrote", OUT / f"{name}.png")


# ------------------------------------------------------------------ sequence-diagram toolkit
class Seq:
    """y grows downwards (data units ~ 0.9 inch); x are lifeline positions."""

    def __init__(self, width_in: float, height_in: float, xlim, ylim, fs: float = 11.5):
        self.fig = plt.figure(figsize=(width_in, height_in))
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(*xlim)
        self.ax.set_ylim(ylim[1], ylim[0])  # inverted
        self.ax.axis("off")
        self.fs = fs
        self.lifelines: dict[str, tuple[float, str]] = {}
        self.top = ylim[0]

    def finish(self, ymax, ytop=-1.4):
        """Fix the y range and size the figure so one data unit is the same length on both axes."""
        xl = self.ax.get_xlim()
        w_in = self.fig.get_size_inches()[0]
        self.ax.set_ylim(ymax, ytop)
        self.fig.set_size_inches(w_in, w_in * (ymax - ytop) / (xl[1] - xl[0]))

    # -- lifelines
    def head(self, key, x, y, label, color, w=2.5, h=0.85, sub=None):
        self.lifelines[key] = (x, color)
        self.ax.add_patch(FancyBboxPatch((x - w / 2, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                         fc=color, ec=color, lw=1, zorder=5))
        self.ax.text(x, y + h / 2 + (0.02 if sub is None else -0.13), label, ha="center", va="center",
                     color="white", fontsize=self.fs + 0.5, fontweight="bold", zorder=6)
        if sub:
            self.ax.text(x, y + h / 2 + 0.22, sub, ha="center", va="center", color="white",
                         fontsize=self.fs - 2, zorder=6)
        self._head_bottom = y + h

    def draw_lifelines(self, y_end, color_override=None):
        for key, (x, c) in self.lifelines.items():
            col = (color_override or {}).get(key, LIGHT)
            self.ax.plot([x, x], [self._head_bottom, y_end], color=col, lw=1.4, ls=(0, (5, 4)), zorder=1)

    def x(self, key):
        return self.lifelines[key][0]

    # -- messages
    def msg(self, y, a, b, text, color=TEAL, ls="-", lw=1.8, dy=0.1, fs=None, label_x=None, ha="center",
            bold=False, shrink=0.0, text_color=None, label_below=False, head=True):
        xa = a if isinstance(a, (int, float)) else self.x(a)
        xb = b if isinstance(b, (int, float)) else self.x(b)
        d = 1 if xb > xa else -1
        arr = FancyArrowPatch((xa + d * shrink, y), (xb - d * shrink, y), arrowstyle="-|>" if head else "-",
                              mutation_scale=15, lw=lw, color=color, ls=ls, zorder=3, shrinkA=0, shrinkB=0)
        self.ax.add_patch(arr)
        if text:
            lx = (xa + xb) / 2 if label_x is None else label_x
            self.ax.text(lx, y + (dy + 0.04 if label_below else -dy), text, ha=ha,
                         va="top" if label_below else "bottom", fontsize=fs or self.fs,
                         color=text_color or (INK if color != RED else RED), fontweight="bold" if bold else "normal",
                         zorder=4, bbox=dict(fc="white", ec="none", pad=1.2, alpha=0.92))

    def bcast(self, y, a, targets, text, **kw):
        for i, t in enumerate(targets):
            self.msg(y, a, t, text if i == len(targets) - 1 else "", **kw)

    def commit(self, y, a, b, text, gap=0.34, **kw):
        """Raft round trip: propose (solid) and 'committed on a majority' (dashed return)."""
        self.msg(y, a, b, text, color=BLUE, lw=2.2, **kw)
        self.msg(y + gap, b, a, "", color=BLUE, ls=(0, (4, 3)), lw=1.4)
        self.ax.text((self.x(a) + self.x(b)) / 2, y + gap + 0.07, "majority stored: committed", ha="center",
                     va="top", fontsize=self.fs - 3, color=BLUE, style="italic", zorder=4,
                     bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.9))

    # -- boxes
    def note(self, xc, y, w, text, color=GREY, h=None, fs=None, ls="-", ha="center", bold=False, lw=1.3,
             tcolor=None, fill=True):
        lines = text.count("\n") + 1
        h = h or (0.26 + 0.29 * lines)
        x0 = xc - w / 2
        self.ax.add_patch(FancyBboxPatch((x0, y), w, h, boxstyle="round,pad=0.0,rounding_size=0.1",
                                         fc=TINT[color] if fill else "white", ec=color, lw=lw, ls=ls, zorder=4))
        tx = xc if ha == "center" else x0 + 0.12
        self.ax.text(tx, y + h / 2, text, ha=ha, va="center", fontsize=fs or self.fs - 0.5,
                     color=tcolor or INK, fontweight="bold" if bold else "normal", zorder=5, linespacing=1.25)
        return h

    def band(self, y, label, x0, x1, color=BLUE):
        self.ax.plot([x0, x1], [y, y], color=color, lw=1.2, alpha=0.55, zorder=0)
        self.ax.text(x0, y - 0.05, label, ha="left", va="bottom", fontsize=self.fs + 0.5, color=color,
                     fontweight="bold", zorder=4)

    def cross(self, x, y, color=RED, s=0.13, lw=2.6):
        self.ax.plot([x - s, x + s], [y - s, y + s], color=color, lw=lw, zorder=7, solid_capstyle="round")
        self.ax.plot([x - s, x + s], [y + s, y - s], color=color, lw=lw, zorder=7, solid_capstyle="round")

    def side(self, x0, y, w, text, color=TEAL, title=None, fs=None):
        """Annotation card with a coloured left bar."""
        lines = text.count("\n") + 1 + (1 if title else 0)
        h = 0.16 + 0.262 * lines
        self.ax.add_patch(FancyBboxPatch((x0, y), w, h, boxstyle="round,pad=0.0,rounding_size=0.08",
                                         fc=TINT[color], ec="none", zorder=2))
        self.ax.add_patch(plt.Rectangle((x0, y), 0.09, h, fc=color, ec="none", zorder=3))
        yy = y + 0.1
        if title:
            self.ax.text(x0 + 0.22, yy, title, ha="left", va="top", fontsize=(fs or self.fs - 1) + 0.3,
                         color=color, fontweight="bold", zorder=4)
            yy += 0.3
        self.ax.text(x0 + 0.22, yy, text, ha="left", va="top", fontsize=fs or self.fs - 1.2, color=INK,
                     zorder=4, linespacing=1.28)
        return h


# ================================================================== 1. SecAgg(+) round
def seq_secagg():
    s = Seq(19.2, 17.6, (-0.4, 19.6), (-1.1, 17.4), fs=11.5)
    ax = s.ax
    ax.text(-0.3, -0.95, "One SecAgg / SecAgg+ round: secure aggregation of K masked updates behind a Raft-replicated leader",
            fontsize=15.5, fontweight="bold", color=INK, va="center")
    ci, cj, L, R, B = 1.7, 4.7, 8.2, 11.3, 14.0
    s.head("ci", ci, 0, "Client i", GREY, w=2.3)
    s.head("cj", cj, 0, "Client j", GREY, w=2.3)
    s.head("L", L, 0, "Leader", BLUE, w=2.5, sub="coordinator")
    s.head("R", R, 0, "Raft followers", BLUE, w=2.7, sub="log replicas")
    s.head("B", B, 0, "Blob store", TEAL, w=2.4, sub="tensors by hash")
    W0, W1 = -0.3, 14.9
    SIDE, SW = 15.35, 4.1

    y = 1.45
    # ---- round 0
    s.band(y, "Round 0   AdvertiseKeys", W0, W1, TEAL)
    y += 0.5
    s.note((ci + cj) / 2, y, 5.6, "each client draws two X25519 pairs:\nc (encrypts shares) and s (agrees masks)")
    y += 1.4
    s.msg(y, "ci", "L", r"AdvertiseKeys($c_{\mathrm{pk}}$, $s_{\mathrm{pk}}$)", label_x=(cj + L) / 2 + 0.2)
    y += 0.62
    s.msg(y, "cj", "L", r"AdvertiseKeys($c_{\mathrm{pk}}$, $s_{\mathrm{pk}}$)", label_x=(cj + L) / 2 + 0.2)
    y += 0.8
    s.msg(y, "L", "ci", r"KeyRoster: public keys of $U_1$", color=TEAL, label_x=(ci + cj) / 2 + 0.5)
    ya = y
    y += 0.62
    s.msg(y, "L", "cj", r"KeyRoster: public keys of $U_1$", label_x=(cj + L) / 2 - 0.3)
    s.side(SIDE, ya - 0.55, SW, "roster = only the k Harary-graph\nneighbours N(i), not all of U1\n(k = 2·ceil(log2 n), even)", TEAL,
           title="SecAgg+")
    y += 0.6

    # ---- round 1
    s.band(y, "Round 1   ShareKeys", W0, W1, TEAL)
    y += 0.5
    s.note((ci + cj) / 2, y, 5.6, "draw self-mask seed b;  Shamir-split s_sk and b\n(t_sh-of-n), AES-GCM-seal share j for client j")
    y += 1.45
    s.msg(y, "ci", "L", r"ShareKeys: $\mathrm{Enc}_{c_{ij}}$(shares for each j)", label_x=(cj + L) / 2 + 0.3)
    y += 0.62
    s.msg(y, "cj", "L", r"ShareKeys: $\mathrm{Enc}_{c_{ji}}$(shares for each i)", label_x=(cj + L) / 2 + 0.3)
    yb = y
    y += 0.7
    s.msg(y, "L", "B", "put(roster blob)", color=TEAL, label_x=(L + B) / 2 + 0.1)
    y += 0.62
    s.commit(y, "L", "R", r"propose KeysCommitted($U_2$, roster hash)")
    s.side(SIDE, y - 0.2, SW, "leader relays ciphertexts it cannot\nread; delivers them only AFTER the\nKEYS commit, so everyone masks\nagainst exactly the committed U2",
           BLUE, title="Raft before delivery")
    y += 1.2
    s.msg(y, "L", "ci", r"ShareBundle: ciphertexts from $U_2$", label_x=(ci + cj) / 2 + 0.6)
    y += 0.62
    s.msg(y, "L", "cj", r"ShareBundle: ciphertexts from $U_2$", label_x=(cj + L) / 2 - 0.4)
    s.side(SIDE, yb - 0.1, SW, "ShareBundle holds only shares from\nthe member's neighbours in U2", TEAL, title="SecAgg+")
    y += 0.65

    # ---- round 2
    s.band(y, "Round 2   MaskedInput  (ordinary SubmitUpdate, tensor in the blob store)", W0, W1, TEAL)
    y += 0.5
    s.note((ci + cj) / 2 + 0.2, y, 6.9,
           r"$y_i = x_i + \mathrm{PRG}(b_i) + \Sigma_{j}\ \pm\mathrm{PRG}(s_{ij})\ \ (\mathrm{mod}\ 2^{32})$" "\n"
           r"sign +: i < j,  sign −: i > j;  $x_i$ = fixed-point $w_i\Delta_i$",
           h=0.95, fs=12)
    ym = y
    s.side(SIDE, ym - 0.1, SW, "the sum runs only over j in N(i) ∩ U2,\nso masks are PRG-expanded for k peers\ninstead of n − 1", TEAL, title="SecAgg+")
    y += 1.7
    s.msg(y, "ci", "B", r"put($y_i$)", color=TEAL, lw=3.0, label_x=(L + B) / 2 + 0.6)
    y += 0.62
    s.msg(y, "cj", "B", r"put($y_j$)", color=TEAL, lw=3.0, label_x=(L + B) / 2 + 0.6)
    y += 0.75
    s.msg(y, "ci", "L", r"SubmitUpdate(hash($y_i$), fence (term, round))", color=GREY, label_x=(cj + L) / 2 - 0.1)
    y += 0.62
    s.msg(y, "cj", "L", r"SubmitUpdate(hash($y_j$), fence (term, round))", color=GREY, label_x=(cj + L) / 2 - 0.1)
    s.note(12.0, y - 0.95, 4.5, "client d ∈ U2 crashes before uploading:\nit ends up in the dropout set D",
           color=RED, tcolor=RED, fs=10.6)
    y += 0.95
    s.commit(y, "L", "R", r"propose UpdateAccepted(client, hash, $n_k$)")
    y += 0.95
    s.msg(y, "L", "ci", "ACCEPTED", color=GREY, ls=(0, (4, 3)), lw=1.4, label_x=(ci + cj) / 2 + 0.6)
    s.msg(y + 0.4, "L", "cj", "ACCEPTED", color=GREY, ls=(0, (4, 3)), lw=1.4, label_x=(cj + L) / 2 - 0.5)
    y += 1.1

    # ---- survivors
    s.band(y, "Deadline   fix the survivor set in the log BEFORE any unmask request", W0, W1, BLUE)
    y += 0.5
    s.note(L, y, 4.6, r"S = $U_2$ ∩ accepted,   D = $U_2$ \ S", color=BLUE, h=0.5, bold=False)
    y += 0.85
    s.commit(y, "L", "R", r"propose SurvivorsCommitted(S, D)")
    s.side(SIDE, y - 0.9, SW, "after this the state machine refuses\nany further accept and any change of\nS and D; a successor leader reads\nthem from the log (checker C9)",
           BLUE, title="Why it goes through Raft")
    y += 1.15

    # ---- round 3
    s.band(y, "Round 3   Unmask", W0, W1, TEAL)
    y += 0.55
    s.msg(y, "L", "ci", "UnmaskRequest(S, D)", color=BLUE, label_x=(ci + cj) / 2 + 0.6)
    y += 0.62
    s.msg(y, "L", "cj", "UnmaskRequest(S, D)", color=BLUE, label_x=(cj + L) / 2 - 0.4)
    s.side(SIDE, y - 0.8, SW, "each survivor gets only the part of\nS and D inside its neighbourhood\n(O(k) bytes); leader first checks\nunmask_feasible(): ≥ t survivors",
           TEAL, title="SecAgg+")
    y += 0.7
    s.note((ci + cj) / 2, y, 6.2, "RevealStore: refuse if S ∩ D ≠ ∅, i ∉ S, or |S| < t;\nrecord (round, peer, kind) with fsync, THEN reply")
    y += 1.5
    s.msg(y, "ci", "L", "Unmask: b-shares of every p ∈ S,  s_sk-shares of every d ∈ D", color=TEAL, label_x=(cj + L) / 2 - 0.2, dy=0.1)
    y += 0.62
    s.msg(y, "cj", "L", "(same rule)", color=TEAL, label_x=(cj + L) / 2 + 0.5)
    s.side(SIDE, y - 0.9, SW, "never both share types for the same\nclient, across restarts and leaders:\nelse the server reads x_p\n(checker C7)", RED,
           title="Invariant")
    y += 0.8
    s.msg(y, "L", "B", "get(y_p for p ∈ S)", color=TEAL, lw=2.4, label_x=(L + B) / 2)
    y += 0.7
    s.note(L, y, 8.2,
           r"rebuild $b_p$ for p ∈ S and $s_{\mathrm{sk},d}$ for d ∈ D (Shamir, ≥ t shares), then strip the masks:" "\n"
           r"$\Sigma_{S}\, y_p - \Sigma_{S}\,\mathrm{PRG}(b_p) \mp \Sigma_{d\in D}\Sigma_{p\sim d}\,\pm\mathrm{PRG}(s_{pd}) = \Sigma_{S}\, x_p$",
           color=TEAL, h=1.0, fs=11.8)
    y += 1.55

    # ---- commit
    s.band(y, "Aggregate and commit", W0, W1, BLUE)
    y += 0.55
    s.msg(y, "L", "B", "put(aggregate)", color=TEAL, lw=2.4, label_x=(L + B) / 2)
    y += 0.7
    s.commit(y, "L", "R", "propose Aggregated(result hash, accepted-set hash)")
    y += 1.1
    s.commit(y, "L", "R", "propose Committed(new model hash)")
    y += 1.1
    s.msg(y, "L", "ci", "RoundCommitted(model hash)", color=BLUE, label_x=(ci + cj) / 2 + 0.8)
    s.msg(y + 0.4, "L", "cj", "RoundCommitted(model hash)", color=BLUE, label_x=(cj + L) / 2 - 0.4)
    y += 0.85
    s.draw_lifelines(y)
    # legend
    lx, ly = SIDE, 0.05
    for i, (c, t) in enumerate([(BLUE, "control plane (leader, Raft)"), (TEAL, "crypto material / tensors"),
                                (GREY, "client-side steps and acks"), (RED, "fault / safety invariant")]):
        ax.add_patch(plt.Rectangle((lx, ly + i * 0.34), 0.3, 0.2, fc=c, ec="none"))
        ax.text(lx + 0.45, ly + i * 0.34 + 0.1, t, fontsize=10.5, va="center", color=INK)
    s.finish(y + 0.2)
    save(s.fig, "seq_secagg")


# ================================================================== 2. leader failover
def seq_failover():
    s = Seq(17.0, 16.4, (-0.3, 17.0), (-1.1, 16.4), fs=11.5)
    ax = s.ax
    ax.text(-0.2, -0.95, "Leader crash in a COLLECTING round: election, re-join, resume from the log",
            fontsize=15.5, fontweight="bold", color=INK, va="center")
    cl, l1, l2, g, bl = 4.7, 7.5, 10.4, 13.1, 15.6
    s.head("c", cl, 0, "Clients", GREY, w=2.1, sub="c1 … cK")
    s.head("l1", l1, 0, "Leader L1", BLUE, w=2.2, sub="term t")
    s.head("l2", l2, 0, "Follower F", BLUE, w=2.2, sub="becomes L2")
    s.head("g", g, 0, "Follower G", BLUE, w=2.2, sub="votes")
    s.head("b", bl, 0, "Blob store", TEAL, w=1.7)
    W0, W1 = -0.2, 16.9

    y = 1.4
    marks = {}
    s.band(y, "Normal operation:  round r is COLLECTING in term t", W0 + 3.0, W1, BLUE)
    y += 0.6
    s.msg(y, "c", "l1", "SubmitUpdate  fence (t, r)", color=GREY, label_x=(cl + l1) / 2)
    y += 0.75
    s.bcast(y, "l1", ["l2", "g"], "AppendEntries: UpdateAccepted(c1)", color=BLUE, lw=2.0, label_x=(l1 + g) / 2)
    y += 0.6
    s.msg(y, "l1", "c", "ACCEPTED", color=GREY, ls=(0, (4, 3)), lw=1.4, label_x=(cl + l1) / 2)
    y += 0.75

    s.band(y, "Crash", W0 + 3.0, W1, RED)
    y += 0.5
    marks["crash"] = y + 0.5
    s.note(l1 + 0.6, y, 6.6, "failpoint 'collecting': propose ChaosMark, wait for it to commit,\nthen os._exit(137), an abrupt exit like SIGKILL",
           color=RED, tcolor=INK, h=0.95)
    y += 1.2
    s.cross(l1, y, s=0.17)
    s.ax.text(l1 + 0.3, y, "L1 down; its log keeps only entries a majority has", ha="left", va="center", fontsize=10.8, color=RED)
    ycrash = y
    y += 0.7

    s.band(y, "Election (Raft, deployment timing)", W0 + 3.0, W1, BLUE)
    y += 0.5
    s.note((l2 + g) / 2, y, 6.0, "no heartbeats (they were every 100 ms);\nrandomised election timeout 1–2 s", color=GREY)
    y += 1.1
    s.note(l2, y, 3.3, "F's timer fires first:\ncandidate, term t+1", color=BLUE)
    y += 1.2
    s.msg(y, "l2", "g", "RequestVote(t+1, last_log_index, last_log_term)", color=BLUE, lw=2.0, label_x=(l2 + g) / 2 - 0.4)
    y += 0.68
    s.msg(y, "g", "l2", "vote granted (log at least as up to date)", color=BLUE, ls=(0, (4, 3)), lw=1.5, label_x=(l2 + g) / 2 - 0.2)
    y += 0.5
    s.note(l2 - 0.1, y, 4.3, "L2 = F leads term t+1\nappends no-op, wait_ready()", color=BLUE, bold=True)
    marks["elected"] = y + 0.35
    y += 1.35
    s.commit(y, "l2", "g", "AppendEntries(no-op) in term t+1", label_x=(l2 + g) / 2)
    ax.text(g + 0.3, y + 0.17, "state machine now holds every\nentry earlier leaders committed", ha="left", va="center",
            fontsize=10.2, color=BLUE, style="italic")
    y += 1.0

    s.band(y, "Clients find the new leader", W0 + 3.0, W1, GREY)
    y += 0.55
    s.msg(y, "c", "l1", "Heartbeat / Subscribe stream", color=RED, lw=1.6, ls=(0, (4, 3)), label_x=(cl + l1) / 2 - 0.45, shrink=0.1)
    s.cross(l1 - 0.25, y, s=0.13)
    s.note(11.4, y - 0.35, 5.0, "process death closes the stream at once;\na silent partition: leader_misses = 2\nmissed heartbeats (every 2 s)", color=GREY, fs=10.3)
    y += 0.95
    s.msg(y, "c", "g", "Join", color=GREY, label_x=cl + 1.4, ha="center")
    y += 0.6
    s.msg(y, "g", "c", "NOT_LEADER (leader_hint = L2)", color=GREY, ls=(0, (4, 3)), lw=1.4, label_x=cl + 2.8)
    y += 0.7
    s.msg(y, "c", "l2", "Join, Subscribe", color=GREY, label_x=(cl + l2) / 2)
    y += 0.6
    s.msg(y, "l2", "c", "ACCEPTED (term t+1)", color=GREY, ls=(0, (4, 3)), lw=1.4, label_x=(cl + l2) / 2)
    y += 0.65
    s.note(l2 + 1.0, y, 5.8, "_await_rejoin: wait up to 2 × dead_after_s for the\nlast round's contributors, then _resume(r)", color=BLUE, fs=10.8)
    y += 1.15

    s.band(y, "L2 resumes round r from the log", W0 + 3.0, W1, BLUE)
    y += 0.5
    s.note(l2 + 1.0, y, 5.6, "phase in log = collecting: accepted updates are\nalready in the log; keep the LOGGED deadline", color=BLUE, fs=10.8)
    y += 1.15
    s.msg(y, "l2", "c", "RoundStart  fence (t+1, r), same deadline", color=BLUE, label_x=(cl + l2) / 2)
    y += 0.8
    s.msg(y, "c", "l2", "SubmitUpdate  fence (t, r)   [old term]", color=GREY, label_x=(cl + l2) / 2)
    y += 0.6
    s.msg(y, "l2", "c", "REJECTED_STALE_TERM  (t < t+1)", color=RED, ls=(0, (4, 3)), lw=1.8, label_x=(cl + l2) / 2)
    y += 0.8
    s.msg(y, "c", "l2", "resend under fence (t+1, r)", color=GREY, label_x=(cl + l2) / 2)
    y += 0.55
    s.commit(y, "l2", "g", "UpdateAccepted(c2)", label_x=(l2 + g) / 2)
    y += 0.9
    s.msg(y, "l2", "c", "ACCEPTED", color=GREY, ls=(0, (4, 3)), lw=1.4, label_x=(cl + l2) / 2)
    y += 0.65
    s.msg(y, "c", "l2", "re-offer c1's update (kept until commit)", color=GREY, label_x=(cl + l2) / 2)
    y += 0.55
    s.msg(y, "l2", "c", "DUPLICATE: the accept from L1 survived", color=GREY, ls=(0, (4, 3)), lw=1.4, label_x=(cl + l2) / 2)
    y += 0.8

    s.band(y, "Close, aggregate, commit", W0 + 3.0, W1, BLUE)
    y += 0.5
    s.note(l2 + 0.9, y, 6.3, "at the logged deadline: snapshot accepted set;\nfixed-point sum, sorted by client id: deterministic", color=TEAL, fs=10.8)
    y += 1.45
    s.msg(y, "l2", "b", "put(aggregate)", color=TEAL, lw=2.4, label_x=(l2 + bl) / 2 + 0.3)
    y += 0.6
    s.commit(y, "l2", "g", "Aggregated(result hash), then Committed(model hash)", label_x=(l2 + g) / 2 - 0.6)
    y += 0.95
    s.msg(y, "l2", "c", "RoundCommitted(model hash)", color=BLUE, label_x=(cl + l2) / 2)
    marks["commit"] = y
    y += 0.6
    s.note((cl + g) / 2 + 0.9, y, 9.6, "final model is bit-identical to the no-fault run with the same seed\n(30 of 30 plain and 30 of 40 SecAgg runs; the 10 exceptions: kills during SecAgg key exchange abort and reopen the round)",
           color=TEAL, fs=10.8)
    y += 1.3
    s.draw_lifelines(y, color_override={"l1": "#E7B5AE"})

    # time axis on the left, with measured numbers (docs/06, E5)
    xa = 0.55
    ax.plot([xa, xa], [marks["crash"], marks["commit"]], color=GREY, lw=2.0, zorder=2)
    ax.add_patch(FancyArrowPatch((xa, marks["commit"] - 0.4), (xa, marks["commit"]), arrowstyle="-|>", mutation_scale=15, color=GREY, lw=2.0))
    for yy, txt, col in [(marks["crash"], "t = 0\nleader killed", RED),
                         (marks["elected"], "+1.1 to 1.7 s\nL2 elected\n(median per failpoint)", BLUE),
                         (marks["commit"], "+1.7 to 6.2 s\nnext round commits", TEAL)]:
        ax.plot([xa - 0.12, xa + 0.12], [yy, yy], color=col, lw=2.6, zorder=3)
        ax.text(xa + 0.3, yy, txt, ha="left", va="center", fontsize=10.8, color=col, fontweight="bold", linespacing=1.2)
    ax.text(xa + 0.3, (marks["elected"] + marks["commit"]) / 2 + 0.9,
            "≈ 2 s if the crash is\nmid-round; ≈ 6 s between\nrounds (L2 waits for\nclients to re-join)", ha="left", va="center",
            fontsize=10, color=GREY, linespacing=1.25)
    s.finish(y + 0.1)
    save(s.fig, "seq_failover")


# ================================================================== 3. Raft log vs blob store
def raft_log_vs_blob():
    fig = plt.figure(figsize=(15.5, 11.2))
    ax = fig.add_axes([0.0, 0.29, 1.0, 0.70])
    ax.set_xlim(0, 15.5)
    ax.set_ylim(8.35, 0)
    ax.axis("off")
    ax.text(0.1, 0.3, "Per round, the Raft log carries hashes and decisions; the blob store carries the tensors",
            fontsize=15.5, fontweight="bold", color=INK, va="center")

    def lane(x0, w, title, sub, color, rows, y0=0.95):
        ax.add_patch(FancyBboxPatch((x0, y0), w, 6.75, boxstyle="round,pad=0.0,rounding_size=0.15", fc="white", ec=color, lw=2))
        ax.add_patch(FancyBboxPatch((x0, y0), w, 0.85, boxstyle="round,pad=0.0,rounding_size=0.15", fc=color, ec=color))
        ax.text(x0 + 0.25, y0 + 0.30, title, color="white", fontsize=14, fontweight="bold", va="center")
        ax.text(x0 + 0.25, y0 + 0.64, sub, color="white", fontsize=10.5, va="center")
        yy = y0 + 1.1
        for name, body, size in rows:
            ax.add_patch(FancyBboxPatch((x0 + 0.2, yy), w - 0.4, 0.78, boxstyle="round,pad=0.0,rounding_size=0.08",
                                        fc=TINT[color], ec=color, lw=1.0))
            ax.text(x0 + 0.38, yy + 0.2, name, fontsize=11.3, fontweight="bold", color=color, va="center")
            ax.text(x0 + 0.38, yy + 0.53, body, fontsize=10.2, color=INK, va="center")
            ax.text(x0 + w - 0.35, yy + 0.39, size, fontsize=10.5, color=color, va="center", ha="right", fontweight="bold")
            yy += 0.9

    lane(0.2, 7.0, "Raft log", "3 replicas, fsynced; every entry committed on a majority", BLUE, [
        ("OpenRound", "round id, base model hash, cohort, deadline,\nconfig hash", "one"),
        ("KeysCommitted", "per group: key holders U2, roster hash (SecAgg)", "per group"),
        ("UpdateAccepted", "(client, update hash, n_k, weight) for each accepted client", "K entries"),
        ("SurvivorsCommitted", "per group: survivors S, dropouts D (SecAgg)", "per group"),
        ("Aggregated", "result hash, accepted-set hash", "one"),
        ("Committed", "new model hash, accepted count", "one"),
    ])
    lane(8.3, 7.0, "Blob store", "content-addressed by SHA-256, replicated on 2 blob nodes", TEAL, [
        ("Base model", "the round's starting weights", "1 tensor"),
        ("Client updates", "one (masked) vector per client, model-sized", "K tensors"),
        ("Roster blob", "public keys of U1 (SecAgg)", "small"),
        ("Aggregate", "the unmasked weighted sum", "1 tensor"),
        ("New model", "base + server_lr × aggregate", "1 tensor"),
    ])
    # pointers: log entries carry only hashes of blobs
    for (ya, yb) in [(2.55, 2.05), (3.45, 3.0), (4.3, 4.6)]:
        pass
    ax.add_patch(FancyArrowPatch((7.25, 4.6), (8.25, 4.6), arrowstyle="-|>", mutation_scale=22, color=INK, lw=2.4))
    ax.text(7.75, 4.3, "hash", ha="center", va="bottom", fontsize=11.5, fontweight="bold", color=INK)
    ax.text(7.75, 4.95, "pointer", ha="center", va="top", fontsize=10.5, color=INK)
    ax.text(0.2, 8.0, "A log entry names a blob by its hash and never holds the tensor: a new leader replays the log, then fetches blobs by hash.",
            fontsize=11, color=GREY, style="italic", va="center")

    # bars
    ax2 = fig.add_axes([0.20, 0.065, 0.73, 0.15])
    vals = [("Raft log, per round (3.1 kB)", 3.1e3, BLUE),
            ("client to coordinator control traffic (68 kB)", 68e3, GREY),
            ("blob store tensors, per round (30 MB)", 30e6, TEAL)]
    for i, (lab, v, c) in enumerate(vals):
        ax2.barh(i, v, color=c, height=0.62, zorder=3)
    ax2.set_xscale("log")
    ax2.set_xlim(1e3, 2e8)
    ax2.set_yticks(range(3))
    ax2.set_yticklabels([v[0] for v in vals], fontsize=11)
    ax2.invert_yaxis()
    ax2.set_xticks([1e3, 1e4, 1e5, 1e6, 1e7, 1e8])
    ax2.set_xticklabels(["1 kB", "10 kB", "100 kB", "1 MB", "10 MB", "100 MB"], fontsize=10.5)
    ax2.grid(axis="x", color=LIGHT, lw=0.8, zorder=0)
    for sp in ("top", "right", "left"):
        ax2.spines[sp].set_visible(False)
    ax2.tick_params(axis="y", length=0)
    ax2.text(3.1e3 * 1.25, 0, "0.010 % of the data", va="center", fontsize=10.5, color=BLUE, fontweight="bold")
    ax2.text(68e3 * 1.25, 1, "0.23 % of the data", va="center", fontsize=10.5, color=GREY, fontweight="bold")
    ax2.text(30e6 / 1.25, 2, "30 MB", va="center", ha="right", fontsize=10.5, color="white", fontweight="bold")
    fig.text(0.20, 0.0, "CIFAR-10, SecAgg+ on every round, 200 rounds, 5 client nodes (docs/06, E5 integration run): Raft log 627 kB per replica = 3.1 kB per round. "
             "Bars on a log axis.", fontsize=9.8, color=GREY, va="bottom")
    save(fig, "raft_log_vs_blob")


# ================================================================== 4. gossip topologies
def _gap_data():
    from dfl.gossip import topology as T

    return T


def gossip_topologies():
    T = _gap_data()
    n = 16
    kinds = [("ring", "Ring"), ("torus", "2-D torus (4 × 4)"), ("regular", "Random 4-regular"),
             ("exponential", "Exponential"), ("complete", "Complete")]
    fig = plt.figure(figsize=(18.5, 8.8))
    gs = fig.add_gridspec(2, 5, height_ratios=[1.0, 0.85], hspace=0.12, wspace=0.06, left=0.03, right=0.985, top=0.9, bottom=0.08)
    fig.text(0.03, 0.965, "Gossip learning topologies on n = 16 nodes: the spectral gap sets how fast models reach consensus",
             fontsize=16, fontweight="bold", color=INK, va="center")
    gaps = {}
    for col, (k, title) in enumerate(kinds):
        adj = T.build(k, n, 4, 0)
        w = T.mixing(adj)
        gap = T.spectral_gap(w)
        deg = T.degrees(adj)
        gaps[k] = gap
        ax = fig.add_subplot(gs[0, col])
        g = nx.from_numpy_array(adj.astype(int))
        ang = np.linspace(0, 2 * np.pi, n, endpoint=False) + np.pi / 2
        pos = {i: (np.cos(a), np.sin(a)) for i, a in enumerate(ang)}
        if k == "torus":
            r, c = T.torus_shape(n)
            pos = {y * c + x: (x, -y) for y in range(r) for x in range(c)}
        ecol = {"ring": BLUE, "torus": BLUE, "regular": BLUE, "exponential": BLUE, "complete": BLUE}[k]
        alpha, lw = (0.9, 2.0) if k in ("ring", "torus") else ((0.55, 1.2) if k != "complete" else (0.22, 0.7))
        for u, v in g.edges:
            (x0, y0), (x1, y1) = pos[u], pos[v]
            wrap = k == "torus" and (abs(x0 - x1) > 1.5 or abs(y0 - y1) > 1.5)
            if wrap:
                horizontal = abs(x0 - x1) > 1.5
                rad = -0.55 if horizontal else 0.55
                if horizontal:
                    rad = 0.5 if y0 == 0 else -0.5 if y0 == -3 else 0.5
                else:
                    rad = -0.5 if x0 in (0, 1) else 0.5
                ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-", connectionstyle=f"arc3,rad={rad}",
                                             color=ecol, alpha=0.45, lw=1.3, ls=(0, (4, 3)), zorder=1))
            else:
                ax.plot([x0, x1], [y0, y1], color=ecol, alpha=alpha, lw=lw, zorder=1, solid_capstyle="round")
        xs, ys = zip(*[pos[i] for i in range(n)])
        ax.scatter(xs, ys, s=300 if k != "complete" else 230, color=GREY, edgecolor="white", linewidth=1.5, zorder=3)
        for i in range(n):
            ax.text(*pos[i], str(i), ha="center", va="center", fontsize=8.5, color="white", fontweight="bold", zorder=4)
        ax.set_aspect("equal")
        ax.axis("off")
        lim = 1.35 if k != "torus" else None
        if lim:
            ax.set_xlim(-lim, lim)
            ax.set_ylim(-lim, lim)
        else:
            ax.set_xlim(-1.0, 4.0)
            ax.set_ylim(-4.0, 1.0)
        dtxt = f"degree {int(deg.min())}" if deg.min() == deg.max() else f"degree {int(deg.min())} to {int(deg.max())}"
        ax.set_title(f"{title}\n{dtxt}   ·   gap {gap:.3f}", fontsize=13.2, fontweight="bold", color=INK, pad=6, linespacing=1.4)

    # bottom: gap vs n, from the same functions
    ax = fig.add_subplot(gs[1, :])
    ns = [8, 16, 32, 64, 128, 256]
    style = {"ring": (GREY, "o"), "torus": (TEAL, "s"), "regular": (BLUE, "^"), "exponential": (RED, "D"), "complete": (INK, "x")}
    labels = dict(kinds)
    labels["torus"] = "2-D torus"
    for k, _ in kinds:
        vals = []
        for m in ns:
            try:
                a = T.build(k, m, 4, 0)
                vals.append(T.spectral_gap(T.mixing(a)))
            except Exception:
                vals.append(np.nan)
        c, mk = style[k]
        ax.plot(ns, vals, color=c, marker=mk, lw=2.2, ms=7, label=labels[k])
        ax.text(ns[-1] * 1.07, vals[-1], f"{vals[-1]:.3f}" if vals[-1] >= 0.01 else f"{vals[-1]:.4f}", fontsize=10.5, color=c, va="center", fontweight="bold")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(ns)
    ax.set_xticklabels([str(m) for m in ns], fontsize=11)
    ax.tick_params(axis="y", labelsize=11)
    ax.set_xlim(7, 340)
    ax.set_xlabel("number of nodes n", fontsize=12)
    ax.set_ylabel("spectral gap 1 − |λ₂(W)|", fontsize=12)
    ax.grid(color=LIGHT, lw=0.8, which="major")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(ncol=5, loc="lower left", frameon=False, fontsize=11.5)
    ax.set_title("The ring's gap collapses as n grows; random-regular and exponential graphs lose it far more slowly",
                 fontsize=12.5, loc="left", color=INK)
    fig.text(0.03, 0.012, "W = Metropolis weights, W_ij = 1 / (1 + max(d_i, d_j)), built with dfl/gossip/topology.py; the disagreement shrinks by about |λ₂| per mixing step. "
             "The exponential graph links i to i ± 2^m, so it has degree 7 at n = 16 and about 2 log2 n in general.", fontsize=9.8, color=GREY)
    save(fig, "gossip_topologies")


# ================================================================== 5. SWIM
def swim_protocol():
    s = Seq(17.4, 15.6, (-0.3, 17.1), (-1.1, 15.6), fs=11.5)
    ax = s.ax
    ax.text(-0.2, -0.95, "SWIM failure detection: ping, indirect ping, suspect, then dead unless the member refutes",
            fontsize=15.5, fontweight="bold", color=INK, va="center")
    m, h, t, o = 2.0, 5.6, 9.0, 12.6
    s.head("m", m, 0, "Member M", BLUE, w=2.3, sub="prober")
    s.head("h", h, 0, "Helpers H1 .. Hk", GREY, w=2.9, sub="k = indirect_k = 3")
    s.head("t", t, 0, "Target T", GREY, w=2.3, sub="crashed, or just slow")
    s.head("o", o, 0, "Other members", BLUE, w=2.6, sub="gossip fan-out")
    W0, W1 = -0.2, 14.0
    SIDE, SW = 14.35, 2.9

    y = 1.4
    s.band(y, "Protocol period (1 s): probe the next member of a shuffled round-robin order", W0, W1, BLUE)
    y += 0.6
    s.msg(y, "m", "t", "Ping(seq) + piggybacked updates", color=BLUE, lw=2.0, label_x=(m + t) / 2)
    s.cross(t - 0.35, y, s=0.14)
    ys0 = y
    y += 0.5
    s.note((m + h) / 2 + 0.2, y, 4.6, "no Ack within ping_timeout (300 ms)", color=RED, tcolor=RED, h=0.5)
    y += 1.0

    s.band(y, "Indirect probe", W0, W1, GREY)
    y += 0.6
    s.msg(y, "m", "h", "PingReq(seq, T)  to k = 3 random members", color=BLUE, lw=2.0, label_x=(m + h) / 2)
    y += 0.7
    s.msg(y, "h", "t", "Ping(seq')", color=BLUE, lw=2.0, label_x=(h + t) / 2)
    s.cross(t - 0.35, y, s=0.14)
    y += 0.5
    s.note((h + t) / 2, y, 6.2, "no Ack, so no relayed Ack back to M by the end of the period", color=RED, tcolor=RED, h=0.5)
    y += 1.0

    s.band(y, "Suspicion", W0, W1, BLUE)
    y += 0.55
    s.note(m + 0.6, y, 5.3, "T marked SUSPECT (incarnation i);\nsuspicion timer starts (suspect_s = 3 s)", color=BLUE, bold=False)
    y += 1.2
    s.msg(y, "m", "o", "Ping(seq) + piggyback: suspect(T, i)", color=BLUE, lw=2.0, label_x=(m + o) / 2 - 0.5)
    ys1 = y
    y += 0.62
    s.msg(y, "o", "m", "Ack + piggyback (anything it learned)", color=GREY, ls=(0, (4, 3)), lw=1.4, label_x=(m + o) / 2 - 0.5)
    s.side(SIDE, ys1 - 0.5, SW, "infection style:\nan update is sent\nceil(3·log2(n+1)) times,\n≤ 8 per message", BLUE, title="Dissemination", fs=10.4)
    y += 0.6
    s.msg(y, "m", "t", "later probes name T as suspect", color=BLUE, ls=(0, (4, 3)), lw=1.4, label_x=(m + t) / 2)
    y += 0.9

    # alt frame
    fx0, fx1 = W0 + 0.1, W1
    yf0 = y
    ax.add_patch(plt.Rectangle((fx0, yf0), fx1 - fx0, 6.6, fc="none", ec=GREY, lw=1.4, zorder=1))
    ax.add_patch(FancyBboxPatch((fx0, yf0), 0.75, 0.38, boxstyle="round,pad=0.0,rounding_size=0.05", fc=GREY, ec=GREY, zorder=2))
    ax.text(fx0 + 0.375, yf0 + 0.19, "alt", color="white", fontsize=11, fontweight="bold", ha="center", va="center", zorder=3)
    y += 0.55
    ax.text(fx0 + 0.95, y - 0.08, "[ T is alive after all: slow, or packets were lost ]", fontsize=11.5, fontweight="bold", color=TEAL, va="center")
    y += 0.65
    s.note(t, y, 3.9, "T hears it is suspected:\nrefute, incarnation i + 1", color=TEAL, bold=False)
    y += 1.2
    s.msg(y, "t", "m", "Ack + Alive(T, i+1)", color=TEAL, lw=2.0, label_x=(m + t) / 2)
    y += 0.65
    s.msg(y, "m", "o", "Alive(T, i+1) piggybacked", color=TEAL, lw=2.0, label_x=(m + o) / 2 - 0.5)
    s.side(SIDE, y - 1.4, SW, "higher incarnation\nwins; at equal\nincarnation\nDEAD > SUSPECT >\nALIVE", TEAL, title="Merge rule", fs=10.4)
    y += 0.55
    s.note((m + h) / 2 + 0.6, y, 5.2, "suspicion cleared everywhere", color=TEAL, h=0.5)
    y += 0.95
    ax.plot([fx0, fx1], [y, y], color=GREY, lw=1.2, ls=(0, (6, 4)), zorder=1)
    y += 0.5
    ax.text(fx0 + 0.95, y - 0.08, "[ T is dead: no refutation before the suspicion timer expires ]", fontsize=11.5, fontweight="bold", color=RED, va="center")
    y += 0.65
    s.note(m + 1.2, y, 5.6, "after suspect_s = 3 s still suspected:\nDEAD (confirmed), removed from the probe order", color=RED, tcolor=INK)
    y += 1.2
    s.msg(y, "m", "o", "Dead(T, i) piggybacked", color=RED, lw=2.0, label_x=(m + o) / 2 - 0.5)
    s.side(SIDE, y - 0.55, SW, "gossip learning then\nrebuilds its mixing\nmatrix over survivors", GREY, title="Consumer", fs=10.4)
    y += 0.65
    s.draw_lifelines(y + 0.0)
    for p in ax.patches:
        if isinstance(p, plt.Rectangle) and abs(p.get_y() - yf0) < 1e-9 and p.get_width() > 10:
            p.set_height(y + 0.25 - yf0)

    # timeline strip
    y_t = y + 1.55
    ax.text(W0, y_t - 0.7, "Timeline of one detection (measured in E14: 5 seeds, 16 to 256 members)", fontsize=12.5, fontweight="bold", color=INK, va="center")
    x0, x1 = 0.6, 11.8   # 0 .. 4 s maps to x0 .. x1
    sx = lambda sec: x0 + (x1 - x0) * sec / 4.0
    ax.plot([x0, x1], [y_t + 0.15, y_t + 0.15], color=GREY, lw=2.2, zorder=2)
    for sec, lab, col in [(0, "0 s\nPing T", BLUE), (0.3, "0.3 s\nPingReq", BLUE), (1.0, "1 s\nSUSPECT", BLUE), (4.0, "4 s\nDEAD", RED)]:
        ax.plot([sx(sec)] * 2, [y_t - 0.02, y_t + 0.32], color=col, lw=3, zorder=3)
        ax.text(sx(sec), y_t + 0.5, lab, ha="center", va="top", fontsize=11, color=col, fontweight="bold", linespacing=1.2)
    ax.annotate("", xy=(sx(4.0), y_t - 0.28), xytext=(sx(1.0), y_t - 0.28), arrowprops=dict(arrowstyle="<->", color=BLUE, lw=1.8))
    ax.text((sx(1.0) + sx(4.0)) / 2, y_t - 0.32, "suspicion timeout", ha="center", va="bottom", fontsize=10.8, color=BLUE)
    ax.add_patch(FancyBboxPatch((12.7, y_t - 0.55), 4.3, 2.0, boxstyle="round,pad=0.0,rounding_size=0.1", fc=TINT[TEAL], ec="none"))
    ax.add_patch(plt.Rectangle((12.7, y_t - 0.55), 0.09, 2.0, fc=TEAL, ec="none"))
    ax.text(13.0, y_t - 0.42, "from the crash to DEAD", fontsize=11, fontweight="bold", color=TEAL, va="top")
    ax.text(13.0, y_t - 0.05, "timeout + about 2 s:\n4.5 to 5.3 s  (timeout 3 s)\n7.5 to 8.2 s  (timeout 6 s)\nindependent of group size;\n2 msgs/s per member, any N",
            fontsize=10.6, color=INK, va="top", linespacing=1.3)
    s.finish(y_t + 1.7)
    save(s.fig, "swim_protocol")


ALL = {"seq_secagg": seq_secagg, "seq_failover": seq_failover, "raft_log_vs_blob": raft_log_vs_blob,
       "gossip_topologies": gossip_topologies, "swim_protocol": swim_protocol}

if __name__ == "__main__":
    for name in (sys.argv[1:] or ALL):
        ALL[name]()
