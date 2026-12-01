"""Build the presentation deck (presentation/DFL_presentation.pptx) with python-pptx.

Run from anywhere:  python scripts/build_slides.py

Every number on a slide comes from README.md (Headline results), docs/06-experiments-and-results.md,
report/REPORT.md or the CSVs in figures/. Figures are the committed PNGs in figures/ and
figures/diagrams/; the very tall sequence diagrams are cropped into horizontal bands under
figures/diagrams/slides/ (regenerated on every run).
"""
from __future__ import annotations

import re
from pathlib import Path

from lxml import etree
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
DIA = FIG / "diagrams"
CROP = DIA / "slides"
OUT = ROOT / "presentation" / "DFL_presentation.pptx"

# ----------------------------------------------------------------------------- theme
NAVY = RGBColor(0x12, 0x27, 0x4A)
ACCENT = RGBColor(0x1F, 0x6F, 0xB8)
RED = RGBColor(0xC0, 0x39, 0x2B)
GREEN = RGBColor(0x1B, 0x8A, 0x6B)
TEXT = RGBColor(0x1F, 0x29, 0x37)
GRAY = RGBColor(0x6B, 0x72, 0x80)
LIGHT = RGBColor(0xEE, 0xF3, 0xF9)
LIGHTRED = RGBColor(0xFD, 0xEC, 0xEA)
LIGHTGREEN = RGBColor(0xE3, 0xF4, 0xEE)
RULE = RGBColor(0xC9, 0xD3, 0xE0)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
FONT = "Calibri"
SW, SH = 13.333, 7.5

# ----------------------------------------------------------------------------- crops
# Tight bands of the tall sequence diagrams. Boxes are given in the coordinates of the diagram as it
# looks when scaled to a fixed width (secagg: 1456 px wide, failover: 1394, swim: 1705), so
# (x0, x1, y0, y1) are "display" pixels; the original PNGs are 5850, 5190 and 5310 px wide.
BANDS = {
    # name: (source png, display width, x0, x1, y0, y1)
    "secagg_survive": ("seq_secagg", 1456, 440, 1115, 1540, 1655),   # SurvivorsCommitted through Raft
    "secagg_unmask": ("seq_secagg", 1456, 20, 700, 1672, 1895),      # UnmaskRequest(S, D), RevealStore
    "secagg_keys": ("seq_secagg", 1456, 20, 1110, 640, 960),          # ShareKeys, KeysCommitted, ShareBundle
    "failover_election": ("seq_failover", 1394, 560, 1290, 745, 1110),   # election, no-op
    "failover_find": ("seq_failover", 1394, 290, 1180, 1140, 1530),      # clients re-join the new leader
    "failover_stale": ("seq_failover", 1394, 290, 1100, 1715, 2090),     # stale-term reject, resend
    "failover_close": ("seq_failover", 1394, 250, 1290, 2100, 2430),     # DUPLICATE, aggregate, commit
    "failover_note": ("seq_failover", 1394, 250, 1300, 2445, 2530),      # bit-identical note (regenerated)
    "swim_top": ("seq_swim", 1705, 20, 1070, 300, 725),               # ping, indirect ping
}
SRC = {"seq_secagg": "seq_secagg.png", "seq_failover": "seq_failover.png", "seq_swim": "swim_protocol.png"}


def trim_white(im, pad=24, thr=245):
    g = im.convert("L").point(lambda v: 255 if v < thr else 0)
    bb = g.getbbox()
    if not bb:
        return im
    x0, y0, x1, y1 = bb
    return im.crop((max(0, x0 - pad), max(0, y0 - pad), min(im.width, x1 + pad), min(im.height, y1 + pad)))


def make_crops() -> dict[str, Path]:
    CROP.mkdir(parents=True, exist_ok=True)
    out: dict[str, Path] = {}

    def save(name, im, maxw=4200):
        if im.width > maxw:
            im = im.resize((maxw, round(im.height * maxw / im.width)), Image.LANCZOS)
        p = CROP / f"{name}.png"
        im.convert("RGB").save(p, optimize=True)
        out[name] = p

    for n in ["arch_macro", "round_lifecycle", "client_pipeline", "aggregation_pipeline", "deployment_map"]:
        im = Image.open(DIA / f"{n}.png")
        save(n, trim_white(im.crop((0, 280, im.width, im.height))), 3600)   # drop the baked-in title strip
    im = Image.open(DIA / "raft_log_vs_blob.png")
    save("raft_log_vs_blob", trim_white(im.crop((0, 190, im.width, im.height))), 3000)
    save("gossip_topologies", Image.open(DIA / "gossip_topologies.png"), 3600)
    srcs = {k: Image.open(DIA / v) for k, v in SRC.items()}
    for name, (src, dw, x0, x1, y0, y1) in BANDS.items():
        im = srcs[src]
        f = im.width / dw
        save(name, im.crop((round(x0 * f), round(y0 * f), round(x1 * f), round(y1 * f))))
    return out


CHIP_BLUE, CHIP_GRAY, CHIP_TEAL, CHIP_RED = (RGBColor(0x1F, 0x5E, 0xA8), RGBColor(0x5B, 0x64, 0x72),
                                              RGBColor(0x0F, 0x7B, 0x78), RGBColor(0xC0, 0x39, 0x2B))
CHIPS = {  # lifeline x (display px of the full diagram) -> label, colour
    "seq_secagg": [(161, "Client i", CHIP_GRAY), (376, "Client j", CHIP_GRAY), (628, "Leader", CHIP_BLUE),
                   (850, "Raft followers", CHIP_BLUE), (1043, "Blob store", CHIP_TEAL)],
    "seq_failover": [(408, "Clients", CHIP_GRAY), (630, "Leader L1 (dead)", CHIP_RED),
                     (858, "Follower F = L2", CHIP_BLUE), (1073, "Follower G", CHIP_BLUE),
                     (1271, "Blob store", CHIP_TEAL)],
    "seq_swim": [(236, "Member M", CHIP_BLUE), (583, "Helpers H1..Hk", CHIP_GRAY), (910, "Target T", CHIP_GRAY)],
}
CHIP_H = 0.34


def band(slide, name, x, y, w, maxh=None, scale_w=None, chips=True):
    """Draw one cropped sequence-diagram band with native lifeline labels above it.
    w = display width in inches (or scale_w = inches per image pixel); returns bottom y."""
    src, dw, x0, x1, y0, y1 = BANDS[name]
    path = CROP / f"{name}.png"
    im = Image.open(path)
    if scale_w is not None:
        pw = im.width * scale_w
    else:
        pw = w
        if maxh is not None:
            pw = min(pw, (maxh - CHIP_H) * im.width / im.height)
    ph = pw * im.height / im.width
    vis = [c for c in CHIPS[src] if x0 + 25 <= c[0] <= x1 - 25] if chips else []
    xs = [c[0] for c in vis]
    gap_in = min((b - a) for a, b in zip(xs, xs[1:])) / (x1 - x0) * pw if len(xs) > 1 else 1.9
    cw = min(1.65, 0.94 * gap_in)
    for lx, label, col in vis:
        if True:
            cx = x + (lx - x0) / (x1 - x0) * pw
            left = min(max(cx - cw / 2, x), x + pw - cw)
            r = rect(slide, left, y, cw, CHIP_H - 0.06, fill=col)
            tbox(slide, left, y - 0.01, cw, CHIP_H - 0.04, [{"text": label, "size": 14, "bold": True, "color": WHITE}],
                 align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, margin=0.02)
    p = slide.shapes.add_picture(str(path), Inches(x), Inches(y + CHIP_H), Inches(pw), Inches(ph))
    p.line.color.rgb = RULE
    p.line.width = Pt(0.75)
    return y + CHIP_H + ph


def stack(slide, names, x, y, w, h, gap=0.1):
    """Several bands one above the other at one common scale (shrunk if too tall)."""
    ims = [Image.open(CROP / f"{n}.png") for n in names]
    sc = w / max(i.width for i in ims)
    tot = sum(i.height * sc + CHIP_H for i in ims) + gap * (len(ims) - 1)
    if tot > h:
        sc *= (h - sum(CHIP_H for _ in ims) - gap * (len(ims) - 1)) / (tot - sum(CHIP_H for _ in ims) - gap * (len(ims) - 1))
    cy = y
    for n in names:
        cy = band(slide, n, x, cy, None, scale_w=sc, chips=(n != "failover_note")) + gap
    return cy


# ----------------------------------------------------------------------------- text helpers
TOKEN = re.compile(r"(\*\*.+?\*\*|\[\[.+?\]\]|\{\{.+?\}\})")


def runs(p, text, size, color=TEXT, bold=False):
    for part in TOKEN.split(text):
        if not part:
            continue
        b, c, t = bold, color, part
        if part.startswith("**"):
            t, b = part[2:-2], True
        elif part.startswith("[["):
            t, b, c = part[2:-2], True, RED
        elif part.startswith("{{"):
            t, b, c = part[2:-2], True, ACCENT
        r = p.add_run()
        r.text = t
        f = r.font
        f.name, f.size, f.bold = FONT, Pt(size), b
        f.color.rgb = c


def set_bullet(p, char="•", indent=0.28, color=ACCENT):
    pPr = p._p.get_or_add_pPr()
    pPr.set("marL", str(int(Inches(indent))))
    pPr.set("indent", str(-int(Inches(indent))))
    for tag in ("a:buNone", "a:buChar", "a:buClr"):
        for e in pPr.findall(qn(tag)):
            pPr.remove(e)
    clr = etree.SubElement(pPr, qn("a:buClr"))
    s = etree.SubElement(clr, qn("a:srgbClr"))
    s.set("val", "%02X%02X%02X" % (color[0], color[1], color[2]))
    bu = etree.SubElement(pPr, qn("a:buChar"))
    bu.set("char", char)


def paras(tf, items, size=18, color=TEXT, bullet=False, after=6, align=PP_ALIGN.LEFT, bold=False):
    first = True
    for it in items:
        d = {"text": it} if isinstance(it, str) else dict(it)
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.alignment = d.get("align", align)
        p.space_after = Pt(d.get("after", after))
        p.line_spacing = 1.0
        runs(p, d["text"], d.get("size", size), d.get("color", color), d.get("bold", bold))
        if d.get("bullet", bullet):
            set_bullet(p)


def tbox(slide, x, y, w, h, items, size=18, color=TEXT, bullet=False, after=6,
         align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, bold=False, margin=0.05):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(margin)
    tf.margin_top = tf.margin_bottom = Inches(0.03)
    if isinstance(items, str):
        items = [items]
    paras(tf, items, size, color, bullet, after, align, bold)
    return tb


def rect(slide, x, y, w, h, fill=LIGHT, line=None, shape=MSO_SHAPE.ROUNDED_RECTANGLE, lw=1.0, radius=0.04):
    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = radius
    if fill is None:
        s.fill.background()
    else:
        s.fill.solid()
        s.fill.fore_color.rgb = fill
    if line is None:
        s.line.fill.background()
    else:
        s.line.color.rgb = line
        s.line.width = Pt(lw)
    s.shadow.inherit = False
    return s


def stat(slide, x, y, w, h, big, label, color=ACCENT, fill=LIGHT, bigsize=36, labsize=17):
    rect(slide, x, y, w, h, fill=fill)
    rect(slide, x, y + 0.08, 0.07, h - 0.16, fill=color, shape=MSO_SHAPE.RECTANGLE)
    tbox(slide, x + 0.2, y + 0.04, w - 0.3, h - 0.08,
         [{"text": big, "size": bigsize, "bold": True, "color": color, "after": 0},
          {"text": label, "size": labsize, "color": TEXT, "after": 0}],
         anchor=MSO_ANCHOR.MIDDLE)


def card(slide, x, y, w, h, head, body, color=ACCENT, fill=LIGHT, hsize=22, bsize=20):
    rect(slide, x, y, w, h, fill=fill)
    rect(slide, x, y + 0.1, 0.07, h - 0.2, fill=color, shape=MSO_SHAPE.RECTANGLE)
    items = [{"text": head, "size": hsize, "bold": True, "color": color, "after": 4}]
    if isinstance(body, str):
        body = [body]
    for b in body:
        items.append(b if isinstance(b, dict) else {"text": b, "size": bsize, "after": 4})
    tbox(slide, x + 0.2, y + 0.08, w - 0.3, h - 0.16, items)


def banner(slide, x, y, w, h, text, color=RED, fill=LIGHTRED, size=19):
    rect(slide, x, y, w, h, fill=fill, line=color, lw=1.25)
    tbox(slide, x + 0.15, y, w - 0.3, h, [{"text": text, "size": size}],
         anchor=MSO_ANCHOR.MIDDLE, align=PP_ALIGN.LEFT)


def table(slide, x, y, colw, rows, size=16, rowh=0.45, header=True, firstbold=False, hfill=NAVY, zebra=True):
    n, m = len(rows), len(colw)
    gf = slide.shapes.add_table(n, m, Inches(x), Inches(y), Inches(sum(colw)), Inches(rowh * n))
    tbl = gf.table
    tblPr = tbl._tbl.tblPr
    tblPr.set("firstRow", "0")
    tblPr.set("bandRow", "0")
    for e in tblPr.findall(qn("a:tableStyleId")):
        tblPr.remove(e)
    for j, cw in enumerate(colw):
        tbl.columns[j].width = Inches(cw)
    for i in range(n):
        tbl.rows[i].height = Inches(rowh)
        for j in range(m):
            c = tbl.cell(i, j)
            c.margin_left = c.margin_right = Inches(0.09)
            c.margin_top = c.margin_bottom = Inches(0.04)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            hdr = header and i == 0
            c.fill.solid()
            c.fill.fore_color.rgb = hfill if hdr else (LIGHT if (zebra and i % 2 == 0) else WHITE)
            tf = c.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            runs(p, rows[i][j], size, WHITE if hdr else TEXT, bold=hdr or (firstbold and j == 0))
    return tbl


def pic(slide, path, x, y, w, h, valign="center", border=True):
    im = Image.open(path)
    r = min(w / im.width, h / im.height)
    pw, ph = im.width * r, im.height * r
    px = x + (w - pw) / 2
    py = y + (h - ph) / 2 if valign == "center" else y
    p = slide.shapes.add_picture(str(path), Inches(px), Inches(py), Inches(pw), Inches(ph))
    if border:
        p.line.color.rgb = RULE
        p.line.width = Pt(0.75)
    return p


# ----------------------------------------------------------------------------- deck scaffolding
class Deck:
    def __init__(self):
        self.prs = Presentation()
        self.prs.slide_width = Inches(SW)
        self.prs.slide_height = Inches(SH)
        self.layout = self.prs.slide_layouts[6]
        self.cum = 0
        self.main_secs = 0
        self.timed = []       # (slide_no, title, secs, optional_rank)
        self.notes_words = []
        self.skip_rank = {}

    @staticmethod
    def mmss(s):
        return f"{s // 60}:{s % 60:02d}"

    def slide(self, section, title, speech, secs=None, skip=None, backup=False, bar=ACCENT):
        s = self.prs.slides.add_slide(self.layout)
        no = len(self.prs.slides)
        rect(s, 0, 0, SW, 0.12, fill=GRAY if backup else bar, shape=MSO_SHAPE.RECTANGLE)
        tbox(s, 0.5, 0.2, 9.5, 0.32, [{"text": section.upper(), "size": 13, "bold": True,
                                       "color": GRAY if backup else ACCENT}])
        if title:
            tbox(s, 0.5, 0.5, 12.3, 0.75, [{"text": title, "size": 32, "bold": True, "color": NAVY}],
                 anchor=MSO_ANCHOR.MIDDLE)
        self.footer(s, no)
        self.set_notes(s, no, title, speech, secs, skip, backup)
        return s

    def footer(self, s, no):
        tbox(s, 0.5, 7.08, 8, 0.3, [{"text": "Distributed Federated Learning  |  Topic 26  |  Gottumukkula, Sand",
                                    "size": 11, "color": GRAY}])
        tb = s.shapes.add_textbox(Inches(11.8), Inches(7.08), Inches(1.0), Inches(0.3))
        p = tb.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.RIGHT
        fld = etree.SubElement(p._p, qn("a:fld"))
        fld.set("id", "{B6F15528-21DE-4FAA-801E-634DDDAF4B2B}")
        fld.set("type", "slidenum")
        rPr = etree.SubElement(fld, qn("a:rPr"))
        rPr.set("lang", "en-US")
        rPr.set("sz", "1100")
        sf = etree.SubElement(rPr, qn("a:solidFill"))
        etree.SubElement(sf, qn("a:srgbClr")).set("val", "6B7280")
        lat = etree.SubElement(rPr, qn("a:latin"))
        lat.set("typeface", FONT)
        etree.SubElement(fld, qn("a:t")).text = str(no)

    def set_notes(self, s, no, title, speech, secs, skip, backup):
        if backup or secs is None:
            tag = "[BACKUP | untimed, use only if asked]"
        else:
            self.cum += secs
            self.main_secs += secs
            tag = f"[{self.mmss(secs)} | cum {self.mmss(self.cum)}]"
            if skip:
                tag += f" [optional | skip #{skip} if over time]"
                self.skip_rank[skip] = no
            self.timed.append((no, title, secs, skip))
        self.notes_words.append((no, len(speech.split())))
        s.notes_slide.notes_text_frame.text = tag + "\n" + speech

    def section_band(self, no_title_big, sub, lines, backup=False):
        """Navy hero slide used for title, thank-you and backup divider."""
        raise NotImplementedError


def hero(deck, title, sub_items, bottom_items, speech, secs, backup=False, big=40):
    s = deck.prs.slides.add_slide(deck.layout)
    no = len(deck.prs.slides)
    rect(s, 0, 0, SW, 4.35, fill=NAVY, shape=MSO_SHAPE.RECTANGLE)
    rect(s, 0.6, 4.35, 2.2, 0.09, fill=GRAY if backup else ACCENT, shape=MSO_SHAPE.RECTANGLE)
    tbox(s, 0.6, 0.9, 12.1, 2.0, [{"text": title, "size": big, "bold": True, "color": WHITE}],
         anchor=MSO_ANCHOR.MIDDLE)
    tbox(s, 0.6, 3.0, 12.1, 1.2, sub_items, color=RGBColor(0xC9, 0xDB, 0xF0))
    tbox(s, 0.6, 4.75, 12.1, 2.2, bottom_items, color=TEXT)
    deck.footer(s, no)
    deck.set_notes(s, no, title, speech, secs, None, backup)
    return s


# ============================================================================= build
def build():
    crops = make_crops()
    D = Deck()
    prs = D.prs
    prs.core_properties.title = "Distributed Federated Learning: replicated coordinator, SecAgg, Byzantine robustness"
    prs.core_properties.author = "Siddarth Gottumukkula, Shlok Sand"

    # ------------------------------------------------------------------ 1 title
    hero(D,
         "Distributed Federated Learning with a Replicated Coordinator, Secure Aggregation and Byzantine Robustness",
         [{"text": "Distributed Systems Course Project  |  Topic 26  |  December 2026", "size": 20}],
         [{"text": "Siddarth Gottumukkula (2023102040)", "size": 24, "bold": True, "after": 2},
          {"text": "Shlok Sand (2023111017)", "size": 24, "bold": True, "after": 14},
          {"text": "Built from scratch: Raft, secure aggregation, robust aggregation, chaos engine, ten invariant checkers.",
           "size": 18, "color": GRAY}],
         "Good morning. We are Siddarth and Shlok. Our project turns the federated-learning server into a proper "
         "distributed system: replicated, private from the server, robust to lying clients, and checked "
         "automatically under injected faults. In ten minutes: the problem, why it is hard, our design, and what "
         "the measurements say. SKIP_ORDER_PLACEHOLDER",
         10, big=34)

    # ------------------------------------------------------------------ 2 problem
    s = D.slide("1  Problem definition", "Train one model on data that never leaves its owners",
                "Federated learning moves training to the data. Each client trains on its private shard and sends "
                "only a model update; a server averages the updates, round after round. That one sentence hides "
                "four distributed-systems problems. The server is a single point of failure. The server is a "
                "privacy risk. Clients can lie. And clients are slow, flaky and non-identical. Our goal is to make "
                "the coordinator itself a fault-tolerant, private and robust distributed system.", 25)
    tbox(s, 0.5, 1.5, 5.6, 5.3, [
        "{{Federated learning:}} clients train on private shards and send only model updates; a server averages them (FedAvg), round after round.",
        "{{The catch:}} that innocent server is a hidden distributed system.",
        "{{Our goal:}} a coordinator that survives crashes, learns only sums, resists liars and tolerates slow clients.",
    ], size=22, bullet=True, after=16)
    card(s, 6.4, 1.5, 3.2, 2.5, "Single point of failure", "Coordinator dies mid-round: which updates counted?", color=RED, fill=LIGHTRED)
    card(s, 9.75, 1.5, 3.2, 2.5, "Privacy risk", "One update can be inverted back into the training image.", color=RED, fill=LIGHTRED)
    card(s, 6.4, 4.2, 3.2, 2.5, "Clients can lie", "A few attackers plant a backdoor in the global model.", color=RED, fill=LIGHTRED)
    card(s, 9.75, 4.2, 3.2, 2.5, "Slow, flaky, skewed", "Stragglers, crashes and non-IID data set round time and accuracy.", color=RED, fill=LIGHTRED)

    # ------------------------------------------------------------------ 3 why hard
    s = D.slide("2  Why it is hard", "Hard on the systems side, the ML side and the security side",
                "Why is this hard? On the systems side every round waits for stragglers, so you need deadlines and "
                "a minimum participation K; updates are model-sized, about 30 megabytes a round in our runs; and "
                "the coordinator can die mid-round. On the ML side, data is non-IID: on CIFAR-10, two classes per "
                "client costs up to 13.5 points. On the security side, one update can be inverted back to the "
                "training image, and a backdoor reaches 99 to 100 percent success on undefended FedAvg. And the two "
                "defenses fight each other: secure aggregation hides updates, robust aggregation needs to see them.", 30)
    card(s, 0.5, 1.45, 4.0, 4.0, "Systems", [
        {"text": "**Stragglers, sync:** a round waits for the slowest client", "size": 20, "after": 10},
        {"text": "**Communication:** model-sized updates, about 30 MB per round", "size": 20, "after": 10},
        {"text": "**Fault tolerance:** the coordinator can die mid-round", "size": 20, "after": 10}])
    card(s, 4.65, 1.45, 4.0, 4.0, "Machine learning", [
        {"text": "**Non-IID data:** CIFAR-10, two classes per client loses up to 13.5 points", "size": 20, "after": 10},
        {"text": "**Partial participation:** only K of the cohort may arrive", "size": 20, "after": 10},
        {"text": "**MNIST hides it:** every split reaches 98 to 99%", "size": 20, "after": 10}])
    card(s, 8.8, 1.45, 4.0, 4.0, "Security", [
        {"text": "**Privacy:** an update inverts to its image (33.7 dB PSNR)", "size": 20, "after": 10},
        {"text": "**Byzantine clients:** a backdoor hits 99 to 100% success on undefended FedAvg (MNIST)", "size": 20, "after": 10}],
         color=RED, fill=LIGHTRED)
    banner(s, 0.5, 5.65, 12.3, 1.15,
           "[[Privacy vs robustness tension:]] secure aggregation hides individual updates; robust aggregation "
           "needs to compare them. Doing both at once is the open design problem.", size=20)

    # ------------------------------------------------------------------ 4 current approaches
    s = D.slide("3  Current approaches", "Each weakness has a published answer",
                "The literature has an answer for each piece. FedAvg and FedProx for training under heterogeneity, "
                "FedBuff for stragglers. SecAgg and SecAgg-plus for privacy. Median, trimmed mean, Krum and FLTrust "
                "for Byzantine clients. Differential privacy for a formal guarantee. And gossip learning with SWIM "
                "membership if you drop the server entirely.", 20)
    table(s, 0.5, 1.5, [2.7, 5.0, 4.6], [
        ["Family", "Representative methods", "What it gives"],
        ["Centralized FL", "FedAvg (McMahan '17), FedProx (Li '20), FedBuff (Nguyen '22)", "Local epochs, drift control, buffered async for stragglers"],
        ["Secure aggregation", "SecAgg (Bonawitz '17), SecAgg+ (Bell '20)", "Server sees only the sum; SecAgg+ makes cost (poly)logarithmic"],
        ["Robust aggregation", "Median, trimmed mean (Yin '18), Krum (Blanchard '17), FLTrust (Cao '21)", "Bounds the influence of Byzantine clients"],
        ["Differential privacy", "DP-FedAvg (McMahan '18), RDP accounting (Mironov '17)", "Formal (epsilon, delta) bound on what the model reveals"],
        ["Decentralized", "D-PSGD (Lian '17), CHOCO (Koloskova '19), SWIM (Das '02)", "No server: gossip averaging plus failure detection"],
    ], size=19, rowh=0.86, firstbold=True)

    # ------------------------------------------------------------------ 5 drawbacks
    s = D.slide("4  Drawbacks of current approaches", "But each answer is studied in isolation",
                "But each answer is studied in isolation. They assume a coordinator that never dies. Secure "
                "aggregation's unmasking is a stateful protocol, and the papers do not say what happens if the "
                "leader crashes in the middle. Robust rules need plaintext updates, which secure aggregation hides, "
                "and grouping to reconcile them amplifies poisoning. And robustness results from MNIST do not "
                "transfer: on CIFAR-10 most rules let the backdoor through.", 20)
    tbox(s, 0.5, 1.5, 8.2, 5.4, [
        "**Reliable-server assumption.** The coordinator is assumed never to die mid-round.",
        "**SecAgg unmasking is stateful.** What if the leader crashes after masks are exchanged?",
        "**Robust rules need plaintext updates,** which SecAgg hides; grouping reconciles them but amplifies poisoning.",
        "**Defenses do not transfer:** rules validated on MNIST fail on CIFAR-10.",
        "**Gossip drops the server** but has no global commit point and needs its own membership protocol.",
    ], size=22, bullet=True, after=16)
    stat(s, 9.0, 1.6, 3.85, 2.1, "68 to 98%", "backdoor success through median, trimmed mean, norm clipping and FLTrust on CIFAR-10", color=RED, fill=LIGHTRED, bigsize=34)
    stat(s, 9.0, 3.95, 3.85, 2.1, "1 - (1 - f)^g", "poisoned-group probability once robust rules run over SecAgg groups of size g", color=RED, fill=LIGHTRED, bigsize=30)

    # ------------------------------------------------------------------ 6 thesis
    s = D.slide("5  Our solution", "Treat each FL weakness as a classic distributed-systems guarantee",
                "Our thesis: treat each weakness as a classic distributed-systems guarantee. A crashing server "
                "becomes consensus plus fencing tokens plus idempotent resubmission. A curious server becomes "
                "threshold secret sharing, with the survivor set committed before anyone unmasks. Liars become a "
                "robust rule over secure-aggregation groups, with the poisoning cost stated up front. Slow clients "
                "become deadlines and minimum participation. And every guarantee has a checker that runs after "
                "every run.", 25)
    table(s, 0.5, 1.45, [2.6, 3.4, 4.0, 2.3], [
        ["FL weakness", "Guarantee we state", "Classic mechanism", "Checked by"],
        ["Server is a single point of failure", "No committed round lost, no update counted twice", "Raft consensus, fencing tokens, idempotent resubmission", "C1 to C6"],
        ["Server is a privacy risk", "Server learns only (group) sums, even across failover", "SecAgg+ threshold sharing; survivors committed before unmasking", "C7, C9 (C8 oracle)"],
        ["Clients can lie", "Bounded poisoning while keeping privacy", "Robust rule over SecAgg groups; P(poisoned) = 1 - (1 - f)^g", "E6, E8"],
        ["Clients are slow or flaky", "Rounds still commit with at least K inputs", "Deadlines, minimum participation K, async FedBuff", "C6, E4, E11"],
        ["Results must be reproducible", "Same seed, same model; aggregate recomputable", "Deterministic fixed-point aggregation", "C3, C10"],
    ], size=17, rowh=0.8, firstbold=True)
    tbox(s, 0.5, 6.35, 12.3, 0.6, [{"text": "No FL framework: PyTorch, gRPC, cryptography and Opacus supply primitives only; everything else is ours.",
                                    "size": 16, "color": GRAY}])

    # ------------------------------------------------------------------ 7 core ideas
    s = D.slide("5  Our solution", "Six ideas carry the design",
                "Six ideas carry the design. A control plane that is a Raft log of metadata and hashes only. A data "
                "plane that is a content-addressed blob store for the tensors. Deterministic fixed-point "
                "aggregation, so any leader recomputes the same bytes. Fencing tokens, term and round, on every "
                "message. Survivors committed in the log before unmasking. And groups plus a robust rule, with "
                "poisoned-group probability one minus one minus f to the g. Checkers C1 to C10 and a chaos engine "
                "try to break all of it.", 25)
    tiles = [
        ("1  Control plane = Raft log", "Metadata and hashes only: about 3.1 kB per round"),
        ("2  Data plane = blob store", "Content-addressed (SHA-256), 2 replicas: about 30 MB per round"),
        ("3  Deterministic aggregation", "int64 fixed point in client-id order: any leader recomputes the same bytes"),
        ("4  Fencing tokens", "Every message carries (term, round_id); stale terms are rejected"),
        ("5  Survivors before unmasking", "SurvivorsCommitted goes through Raft before any unmask request"),
        ("6  Groups + robust rule", "SecAgg inside groups, median or Krum across them; P(poisoned) = 1 - (1 - f)^g"),
    ]
    for i, (h, b) in enumerate(tiles):
        card(s, 0.5 + (i % 3) * 4.15, 1.45 + (i // 3) * 2.3, 4.0, 2.15, h, b, hsize=22, bsize=20)
    banner(s, 0.5, 6.15, 12.3, 0.72,
           "{{Verified by:}} checkers C1 to C10 after every run, and a chaos engine that tries to break it.",
           color=ACCENT, fill=LIGHT, size=20)

    # ------------------------------------------------------------------ 8 architecture
    s = D.slide("6  How it works: architecture", "Architecture: a control plane and a data plane",
                "Macro view. N clients keep their data private. Three coordinator replicas run Raft, and the log "
                "holds only hashes. Two blob nodes store the tensors by SHA-256. Clients talk to the leader for "
                "control and to the blob nodes for data. Underneath is a platform strip: a userspace chaos proxy on "
                "every link, the checkers, a live dashboard and a run registry.", 20)
    pic(s, crops["arch_macro"], 0.3, 1.35, 10.5, 5.6)
    tbox(s, 10.9, 1.5, 2.15, 5.4, [
        "**N clients** keep shards private",
        "**3 Raft replicas:** log = hashes only",
        "**2 blob nodes:** tensors by SHA-256",
        "**Platform:** chaos proxy, checkers, dashboard",
    ], size=17, bullet=True, after=12)

    # ------------------------------------------------------------------ 9 plane
    s = D.slide("6  How it works: architecture", "Why two planes: the log stays tiny",
                "Why split the planes? The Raft log is 3.1 kilobytes per round, while a round moves about 30 "
                "megabytes of tensors, so control traffic is 0.23 percent of the data. That is what lets every "
                "replica keep its whole log, 627 kilobytes for 200 rounds, with no snapshots.", 15, skip=5)
    pic(s, crops["raft_log_vs_blob"], 0.4, 1.4, 8.1, 5.55)
    stat(s, 8.75, 1.5, 4.1, 1.55, "0.23%", "client-to-coordinator control traffic, as a share of the data", bigsize=38)
    tbox(s, 8.75, 3.3, 4.1, 3.6, [
        "A log entry names a blob by hash and never holds a tensor",
        "A new leader replays the log, then fetches blobs by hash",
        "627 kB of log per replica for 200 rounds: no snapshots needed",
    ], size=18, bullet=True, after=11)

    # ------------------------------------------------------------------ 10 lifecycle
    s = D.slide("6  How it works: the round", "A round is a replicated state machine with eight failpoints",
                "The round is a state machine advanced only by committed log entries: open, keys, collecting, "
                "survivors, unmasking, aggregated, committed, with abort paths. Plain FedAvg skips the SecAgg "
                "states. The eight red markers are failpoints where we kill the leader on purpose, from before "
                "open to after committed. A SecAgg round is refused Aggregated until every group's survivor set "
                "is committed.", 20)
    pic(s, crops["round_lifecycle"], 0.3, 1.35, 10.5, 5.6)
    tbox(s, 10.9, 1.5, 2.15, 5.4, [
        "**Committed log entries** advance the state",
        "**Plain FedAvg** skips the SecAgg states",
        "**8 failpoints** (red): the leader dies there",
        "**Abort:** fewer than K inputs, or a group below t",
    ], size=17, bullet=True, after=12)

    # ------------------------------------------------------------------ 11 aggregation
    s = D.slide("6  How it works: the round", "Aggregation: masked sum, groups, deterministic result",
                "On the server, masked uploads are summed mod 2 to the 32, leftover masks are removed using Shamir "
                "reconstruction, then the sum is decoded from fixed point and divided by the weights. For "
                "robustness, SecAgg runs inside groups of size g and a robust rule runs across the group means. "
                "Aggregation is deterministic: sorted by client id, int64 fixed point, so a new leader, or the "
                "checker, recomputes exactly the same bytes.", 20)
    pic(s, crops["aggregation_pipeline"], 0.3, 1.35, 10.5, 5.6)
    tbox(s, 10.9, 1.5, 2.15, 5.4, [
        "**SecAgg:** sum mod 2³², Shamir removes leftover masks",
        "**Groups:** robust rule across group means",
        "**Deterministic:** C3 recomputes it bit for bit",
    ], size=17, bullet=True, after=12)

    # ------------------------------------------------------------------ 12 secagg sequence
    s = D.slide("6  How it works: SecAgg+ sequence", "Survivors are committed before anyone unmasks",
                "This is the crucial moment of the SecAgg-plus sequence. At the deadline the leader proposes "
                "SurvivorsCommitted: survivors S and dropouts D go through Raft before any unmask request. After "
                "that the state machine refuses any new accept, and a successor leader reads S and D from the "
                "log. Clients refuse to reveal both share types for the same peer, across restarts and leaders. "
                "Those are checkers C9 and C7. Only then does the leader rebuild the masks and recover the sum.", 25)
    stack(s, ["secagg_survive", "secagg_unmask"], 0.3, 1.35, 10.4, 5.6)
    tbox(s, 10.85, 1.45, 2.2, 5.4, [
        "**Top:** S and D go through Raft first (C9)",
        "**Then** the state machine refuses new accepts",
        "**Bottom:** unmask requests carry S, D; clients never reveal both share types (C7)",
    ], size=17, bullet=True, after=12)

    # ------------------------------------------------------------------ 13 failover a
    s = D.slide("6  How it works: failover sequence", "Leader crash: election, no-op, new leader",
                "Failover, part one. A failpoint kills the leader; followers stop hearing heartbeats; the first "
                "election timer, one to two seconds, fires; a candidate wins term t plus one, appends a no-op and "
                "serves only once that no-op is applied. Measured: 1.1 to 1.7 seconds to a new leader.", 10, skip=3)
    band(s, "failover_election", 0.3, 1.35, 10.4, maxh=5.6)
    tbox(s, 10.85, 1.45, 2.2, 3.7, [
        "**Failpoint:** ChaosMark commits, then the leader exits",
        "**Timeout** 1 to 2 s: F becomes candidate, term t+1",
        "**No-op** committed before it serves",
    ], size=17, bullet=True, after=10)
    stat(s, 10.85, 5.35, 2.2, 1.5, "1.1-1.7 s", "to a new leader (median)", bigsize=26, labsize=15)

    # ------------------------------------------------------------------ 14 failover b
    s = D.slide("6  How it works: failover sequence", "Fencing and idempotency: no update lost, none counted twice",
                "Part two: clients find the new leader, which resumes the round from the log and keeps the logged "
                "deadline. A client's old-term upload is rejected as stale term, then resubmitted under the new "
                "fence. A client re-offers anything not yet committed, and gets DUPLICATE if the earlier accept "
                "survived. So an update counts at most once, and none is lost.", 20)
    band(s, "failover_stale", 0.3, 1.35, 10.4, maxh=5.6)
    tbox(s, 10.85, 1.45, 2.2, 5.4, [
        "**Old-term upload** is rejected as stale",
        "**Client resends** under the new fence (t+1, r)",
        "**Accepted once,** then committed through Raft",
        "**DUPLICATE** if the first accept survived (C2)",
    ], size=17, bullet=True, after=11)

    # ------------------------------------------------------------------ 15 checkers
    s = D.slide("6  How it works: verification", "Ten invariant checkers and a chaos engine",
                "Ten checkers run after every deployed run, trusting only the log prefix a majority agree on. One "
                "leader per term, updates counted once, the aggregate recomputed bit for bit from the blobs, "
                "replicas agreeing on model hashes, no late upload accepted, K inputs to commit, never both share "
                "types, unmasking only after survivors are committed, same seed same model. The chaos engine "
                "breaks things: failpoints, a userspace proxy for delay, loss and partitions, and scenarios "
                "triggered by time, round or phase.", 20)
    table(s, 0.4, 1.45, [0.75, 6.85], [
        ["", "Invariant"],
        ["C1", "At most one leader per term"],
        ["C2", "An update counts once, in its own round"],
        ["C3", "Applied delta = aggregate of the logged inputs (bit for bit)"],
        ["C4", "Replicas that applied a round agree on its model hash"],
        ["C5", "Late or stale-term uploads are never accepted"],
        ["C6", "A round commits only with at least K inputs"],
        ["C7", "No client reveals both SecAgg share types for a peer"],
        ["C8", "Masked sum = plain sum (test oracle)"],
        ["C9", "Unmasking only after survivor sets are committed"],
        ["C10", "Same config and seed give the same final model"],
    ], size=16, rowh=0.46, firstbold=True)
    tbox(s, 8.5, 1.45, 4.5, 0.5, [{"text": "Chaos engine (no root needed)", "size": 22, "bold": True, "color": RED}])
    tbox(s, 8.5, 2.05, 4.5, 4.8, [
        "**8 failpoints** kill the leader at an exact phase",
        "**Userspace TCP proxy:** delay, bandwidth, loss, partitions",
        "**Scenarios** keyed on time, round or phase",
        "**Live checkers** L-C1 to L-C9 and liveness monitors on the dashboard",
    ], size=19, bullet=True, after=13)

    # ------------------------------------------------------------------ 16 demo
    s = D.slide("6  Live demo", "What you will see live",
                "You will see this live. A dashboard with a cluster grid, a phase timeline with the chaos overlay, "
                "accuracy and backdoor attack success, communication per round, test loss, and a checker board; "
                "the screenshot is a replay of the 200-round integration run. Five acts: emulation equals "
                "deployment, a leader kill in several phases, SecAgg-plus with a dying client and failover, "
                "Byzantine attackers where attack success flips with group size, and mixed chaos on three hosts. "
                "Each act ends with one verdict, green or red.", 18)
    pic(s, str(ROOT / "figures" / "dashboard_replay.png"), 0.5, 1.4, 5.8, 3.25)
    tbox(s, 0.5, 4.75, 5.8, 1.2, [
        "**Panels:** cluster grid (role, term, attackers), phase timeline with fault bands, accuracy and "
        "backdoor ASR, communication (bytes per round, control share), test loss, live checkers L-C1 to L-C9",
    ], size=14, after=4)
    table(s, 6.5, 1.45, [0.6, 3.7, 2.15], [
        ["Act", "What we do", "Must stay green"],
        ["1", "Emulation, then 3 replicas, same seed", "Same final hash"],
        ["2", "Kill the leader in several phases", "C1, C2, C4"],
        ["3", "SecAgg+, a client dies, leader fails over", "C1 to C4, C7, C9"],
        ["4", "Byzantine attackers, group size g", "ASR flips with g"],
        ["5", "Mixed chaos on 3 hosts", "C1, C2, C4 to C6"],
    ], size=16, rowh=0.62)
    tbox(s, 6.5, 5.3, 6.35, 0.4, [{"text": "Optional act 6: FedLoRA on a GPU", "size": 15, "color": GRAY}])
    banner(s, 0.5, 6.05, 12.3, 0.8,
           "Every act ends with one verdict:  ALL CHECKERS GREEN  or  NOT GREEN: <which>",
           color=GREEN, fill=LIGHTGREEN, size=21)

    # ------------------------------------------------------------------ 17 setup
    s = D.slide("7  How it compares", "Experimental setup",
                "Setup in one breath. Emulation and deployment share the same plugin objects. Deployment is "
                "separate processes over gRPC: three Raft replicas, two blob nodes, N clients, on one to five "
                "SLURM CPU nodes. MNIST is our specification baseline but too easy; the real tests are CIFAR-10 "
                "and FEMNIST. Three seeds unless stated. LoRA runs on Qwen2.5 1.5B with Dolly.", 13, skip=6)
    card(s, 0.5, 1.45, 6.05, 2.6, "Two modes, same plugins",
         "Emulation: in-process, simulated clock, hundreds of clients. Deployment: separate OS processes over gRPC with 3 Raft replicas, 2 blob nodes and N clients.")
    card(s, 6.8, 1.45, 6.05, 2.6, "Workloads",
         "MNIST CNN (1.66M parameters, too easy), CIFAR-10 (N = 100, cohort 20), FEMNIST (200 writers), Dolly-15k with Qwen2.5-1.5B (LoRA).")
    card(s, 0.5, 4.3, 6.05, 2.55, "Hardware",
         "Deployed runs on 1 to 5 SLURM CPU nodes; sweeps and FedLoRA on a GPU server. Faults injected per link by userspace proxies.")
    card(s, 6.8, 4.3, 6.05, 2.55, "Protocol",
         "3 seeds unless stated; E0 to E14 plus a Raft simulator; every deployed run ends with C1 to C10; ranges, not single points.")

    # ------------------------------------------------------------------ 18 E0 + Raft
    s = D.slide("7  How it compares: foundations", "E0 and Raft: same model everywhere, safe under random faults",
                "Two foundations. E0: the in-process emulation and a ten-process gRPC deployment give "
                "bit-identical models, same SHA-256, maximum weight difference zero, in three of three seeds. "
                "That is why the big sweeps can run in emulation. And our own Raft passes 10,000 randomized "
                "fault schedules with 3 replicas and 2,000 with 5; five planted bugs are each caught.", 20)
    pic(s, FIG / "e0_modes.png", 0.45, 1.5, 6.4, 4.5)
    tbox(s, 0.45, 6.1, 6.4, 0.7, [{"text": "E0: accuracy per round, emulation vs deployment, 3 seeds (curves overlap exactly)",
                                   "size": 15, "color": GRAY}])
    stat(s, 7.1, 1.5, 5.75, 1.6, "bit-identical", "emulation = 10-process gRPC deployment; 3 of 3 seeds, same SHA-256", bigsize=34)
    stat(s, 7.1, 3.3, 5.75, 1.6, "10,000 + 2,000", "random fault schedules (3 / 5 replicas) pass on our own Raft", bigsize=34)
    stat(s, 7.1, 5.1, 5.75, 1.6, "5 of 5", "planted Raft bugs each caught by the harness", bigsize=34)

    # ------------------------------------------------------------------ 19 E5
    s = D.slide("7  How it compares: failover (E5)", "Kill the leader at every phase: 80 of 80 runs pass",
                "Failover. We kill the leader at each of eight phases, plain and with SecAgg: 80 of 80 runs pass "
                "every checker. A new leader appears in 1.1 to 1.7 seconds and the next round commits 1.7 to 6.2 "
                "seconds after the crash: about 2 seconds mid-round, about 6 between rounds. Plain runs are "
                "bit-identical to the no-fault run. The only exceptions are SecAgg kills during key exchange: the "
                "round aborts and reopens, which is safe by design.", 25)
    pic(s, FIG / "e5_failover.png", 0.45, 1.35, 12.4, 3.4)
    stat(s, 0.5, 4.9, 4.0, 1.3, "80 / 80", "failpoint runs pass C1 to C9", color=GREEN, fill=LIGHTGREEN, bigsize=34)
    stat(s, 4.65, 4.9, 4.0, 1.3, "1.1-1.7 s", "to elect a new leader (median)", bigsize=34)
    stat(s, 8.8, 4.9, 4.05, 1.3, "1.7-6.2 s", "until the next round commits", bigsize=34)
    tbox(s, 0.5, 6.3, 12.3, 0.7, [
        {"text": "Bit-identical to the no-fault run in 30/30 plain and 30/40 SecAgg runs; the 10 exceptions are SecAgg kills in "
                 "after_open or keys: the round aborts and reopens by design.", "size": 17}])

    # ------------------------------------------------------------------ 20 integration
    s = D.slide("7  How it compares: integration run", "200 SecAgg+ rounds under mixed chaos: all checkers green",
                "The stress test: 200 SecAgg-plus rounds on CIFAR-10 under repeated leader kills, partitions, "
                "follower pauses and client crashes. All checkers stayed green: 24 leader terms, 3,995 updates "
                "counted once, 200 aggregates recomputed bit for bit. The Raft log stayed at 3.1 kilobytes a "
                "round. And honestly: seven of 23 leader changes were caused by the missing pre-vote, not by faults.", 20)
    pic(s, FIG / "sys_integration.png", 0.4, 1.4, 8.5, 5.5)
    stat(s, 9.1, 1.45, 3.8, 1.45, "200 rounds", "CIFAR-10, SecAgg+, about 20 minutes", color=GREEN, fill=LIGHTGREEN, bigsize=32)
    tbox(s, 9.1, 3.05, 3.8, 3.9, [
        "**Faults:** 11 leader faults, 10 follower pauses, 27 client kills",
        "**C1 to C9 green:** 24 leader terms, 3,995 updates counted once, 200 aggregates recomputed",
        "**Clean round 2.9 s;** key exchange (1.3 s) is the largest phase",
        "[[No pre-vote:]] 7 of 23 elections were needless",
    ], size=17, bullet=True, after=9)

    # ------------------------------------------------------------------ 21 E7
    s = D.slide("7  How it compares: secure aggregation (E7)", "SecAgg+ is logarithmic, and pays in aborts",
                "Secure aggregation cost. Per-client cost on a log-log plot grows with slope 1.04 for classic "
                "SecAgg and 0.20 for SecAgg-plus, so effectively logarithmic: 10 milliseconds at n equals 1000. "
                "The price is liveness: SecAgg-plus aborts rounds above roughly 10 percent dropout. Classic never "
                "aborted in our runs, but its server cost explodes: 3.2 seconds at n equals 200 against 0.055.", 20)
    pic(s, FIG / "e7_secagg_cost.png", 0.4, 1.4, 7.7, 5.5)
    stat(s, 8.3, 1.45, 4.55, 1.5, "0.20 vs 1.04", "log-log slope of per-client CPU in n: SecAgg+ vs classic", bigsize=32)
    tbox(s, 8.3, 3.1, 4.55, 3.8, [
        "**SecAgg+:** 4 ms at n = 10, 10 ms at n = 1000",
        "**Server at n = 200:** 3.2 s classic vs 0.055 s SecAgg+",
        "[[Price:]] SecAgg+ aborts above about 10% dropout (30%: 50 to 100% of rounds)",
    ], size=20, bullet=True, after=13)

    # ------------------------------------------------------------------ 22 E1
    s = D.slide("7  How it compares: non-IID (E1)", "Skew costs up to 13.5 points on CIFAR-10",
                "Non-IID. On CIFAR-10 centralized training gets 78.6 percent, FedAvg on IID data 76.6, Dirichlet "
                "0.1 gets 68.9, and two classes per client 65.1, a loss of up to 13.5 points. On FEMNIST, real "
                "writer skew costs 4 points: 82.0 against 85.9.", 12, skip=4)
    pic(s, FIG / "cifar_e1_accuracy.png", 0.45, 1.4, 6.1, 3.95)
    pic(s, FIG / "femnist_e1_accuracy.png", 6.75, 1.4, 6.1, 3.95)
    tbox(s, 0.5, 5.5, 12.3, 1.5, [
        "**CIFAR-10:** centralized 78.6% | FedAvg IID 76.6% | Dirichlet 0.1: 68.9% | two classes per client: 65.1%",
        "**FEMNIST:** natural writer split 82.0% vs IID 85.9% (centralized 85.3%): real feature skew costs 4 points",
    ], size=20, bullet=True, after=10)

    # ------------------------------------------------------------------ 23 E8
    s = D.slide("7  How it compares: attacks and defenses (E8)", "Only Krum and Multi-Krum stop a backdoor on CIFAR-10",
                "Attacks against defenses, 378 runs per dataset. Undefended FedAvg suffers 95 to 98 percent "
                "backdoor success on CIFAR-10. Only Krum and Multi-Krum stop the plain backdoor, at most 6 "
                "percent, but they pay in clean accuracy: Krum keeps 32.8 percent against 64.7. Median, trimmed "
                "mean, norm clipping and FLTrust let it through. On MNIST median and trimmed mean worked: "
                "robustness does not transfer from MNIST.", 25)
    pic(s, FIG / "cifar_e8_asr.png", 0.4, 1.4, 5.9, 5.5)
    tbox(s, 6.5, 1.5, 6.4, 5.4, [
        "**Undefended FedAvg:** backdoor success 95 to 98% on CIFAR-10 (99 to 100% on MNIST)",
        "**Krum, Multi-Krum:** success at most 6%, but clean accuracy 32.8% vs 64.7% (Krum)",
        "**Median, trimmed, norm clip, FLTrust:** 68 to 98% success on CIFAR-10",
        "**Adaptive attacker** breaks Multi-Krum (73 to 93%)",
        "[[MNIST does not transfer:]] median and trimmed mean stop it there",
    ], size=20, bullet=True, after=13)

    # ------------------------------------------------------------------ 24 E6
    s = D.slide("7  How it compares: privacy vs robustness (E6)", "Every step of privacy is paid in robustness",
                "Privacy versus robustness, measured. Robust rules run across SecAgg groups of size g. If a "
                "fraction f of clients is malicious, a group is poisoned with probability one minus one minus f "
                "to the g. The measured poisoned-group fraction matches within 2 points everywhere. For Krum at "
                "f equals 0.2, attack success is 8 percent at g equals 2, 84 at g equals 5 and 96 at g equals 10. "
                "Every step of privacy, a larger g, is paid in robustness.", 25)
    pic(s, FIG / "cifar_e6_group_size.png", 0.4, 1.4, 6.8, 5.5)
    stat(s, 7.4, 1.45, 5.45, 1.5, "1 - (1 - f)^g", "probability that a SecAgg group is poisoned", color=RED, fill=LIGHTRED, bigsize=34)
    tbox(s, 7.4, 3.1, 5.45, 3.8, [
        "**Measured = predicted** within 2 points (f = 0.2, g = 5: 0.68 vs 0.67)",
        "**Krum, f = 0.2:** success 8% (g = 2), 84% (g = 5), 96% (g = 10)",
        "**Median, trimmed** already fail at g = 1 on CIFAR-10 (72%, 87%)",
    ], size=20, bullet=True, after=13)

    # ------------------------------------------------------------------ 25 E9
    s = D.slide("7  How it compares: differential privacy (E9)", "What the server sees: inversion, DP and its cost",
                "Differential privacy and what the server can see. A plain update inverts back to the digit, 33.7 "
                "dB. A distributed-DP share destroys it, 10.2 dB. Caveat: even the SecAgg sum of 20 single-image "
                "updates inverts, 29.3 dB, so SecAgg hides who contributed, not what. DP cost depends on the "
                "cohort: with 100 clients per round MNIST keeps 96.7 percent at epsilon 5.7; with 20, the same "
                "noise leaves 53. Membership inference was a negative result: AUC around 0.5 with and without DP.", 25)
    pic(s, FIG / "e9_inversion.png", 0.4, 1.4, 6.5, 3.95)
    table(s, 7.1, 1.5, [3.5, 1.2, 1.1], [
        ["What the server sees", "PSNR", "SSIM"],
        ["One client's update, 1 image", "33.7 dB", "0.93"],
        ["Clipped + noise (10^-2)", "16.7 dB", "0.61"],
        ["Distributed-DP share (sigma 1, K 14)", "10.2 dB", "0.01"],
        ["SecAgg sum of 20 updates", "29.3 dB", "0.86"],
    ], size=16, rowh=0.6)
    tbox(s, 7.1, 4.6, 5.8, 0.6, [{"text": "Higher PSNR means a more recognisable reconstruction.", "size": 15, "color": GRAY}])
    tbox(s, 0.5, 5.5, 12.3, 1.5, [
        "**DP cost depends on the cohort:** 100 clients per round keeps MNIST at 96.7% (epsilon 5.7); 20 per round, same noise: 53%",
        "**SecAgg hides who, not what;** the worst-case protection is DP. Membership inference: AUC about 0.5 with and without DP",
    ], size=18, bullet=True, after=6)

    # ------------------------------------------------------------------ 26 ext 1
    s = D.slide("7  How it compares: extensions", "Async FedBuff and federated LoRA",
                "Extensions. Asynchronous FedBuff, deployed with stragglers, reaches 97 percent in 14 seconds "
                "against 36 for synchronous. Federated LoRA on Qwen2.5 1.5B: FFA-LoRA uploads 165 megabytes a "
                "round against 24.7 gigabytes for full fine-tuning, 150 times less; all rules beat the base "
                "perplexity by 4 to 5 percent, so bytes decide.", 14, skip=2)
    pic(s, FIG / "e11_deploy.png", 0.45, 1.4, 6.0, 3.7)
    tbox(s, 0.5, 5.25, 6.0, 1.7, [
        "**E11 FedBuff, deployed:** 97% in 14 s vs 36 s for sync; 98% in 23 s vs 63 s",
        "**Emulation with faults:** 10x faster than sync to the same accuracy",
    ], size=19, bullet=True, after=8)
    pic(s, FIG / "e10hv_comm.png", 6.8, 1.4, 6.1, 2.2)
    tbox(s, 6.8, 3.8, 6.1, 3.1, [
        "**E10 FedLoRA (Qwen2.5-1.5B):** FFA-LoRA uploads 165 MB per round, full fine-tuning 24.7 GB: 150x less (naive LoRA 84x)",
        "All rules end 4 to 5% below base perplexity, within 0.05: bytes decide",
        "Deployed adapter is bit-identical to emulation",
    ], size=19, bullet=True, after=8)

    # ------------------------------------------------------------------ 27 ext 2
    s = D.slide("7  How it compares: extensions", "Update compression and gossip learning",
                "Compression: 4-bit QSGD gives 6.3 times less uplink with no loss; scaled sign with error "
                "feedback reaches the target with 22 times fewer bytes. Gossip: an exponential graph matches the "
                "complete graph with 17 times fewer messages; SWIM detects crashes in the timeout plus about 2 "
                "seconds regardless of group size.", 10, skip=1)
    pic(s, FIG / "e13_compression.png", 0.45, 1.4, 7.4, 2.65)
    pic(s, FIG / "e14_acc_vs_msgs.png", 0.45, 4.25, 7.4, 2.15)
    tbox(s, 8.1, 1.45, 4.85, 5.4, [
        "**Compression (CIFAR-10):** 4-bit QSGD 6.3x fewer bytes, no loss; scaled sign + EF reaches the target with 22x fewer",
        "**Error feedback** helps biased compressors, hurts unbiased ones",
        "**Gossip:** exponential graph matches complete (66.2 vs 66.0%) with 17x fewer messages",
        "**SWIM:** detection about timeout + 2 s, independent of group size",
    ], size=18, bullet=True, after=12)

    # ------------------------------------------------------------------ 28 trade-offs
    s = D.slide("7  How it compares: summary", "Every mechanism buys something and costs something",
                "Trade-offs summary. Every mechanism buys something and costs something. Raft gives failover at "
                "the cost of an election. SecAgg-plus gives logarithmic cost for aborts above 10 percent dropout. "
                "Grouping gives privacy with robustness paid. Krum stops backdoors for clean accuracy. DP needs "
                "big cohorts. FedBuff is plain mode only. LoRA saves bytes but the rule ranking is insignificant.", 20)
    table(s, 0.5, 1.4, [2.7, 4.7, 4.9], [
        ["Mechanism", "What it buys", "What it costs"],
        ["Raft coordinator", "No lost round: 80 of 80 failovers", "1.1 to 1.7 s election; no pre-vote (7 of 23 needless)"],
        ["SecAgg+ vs SecAgg", "Per-client cost slope 0.20 vs 1.04", "Aborts above about 10% dropout"],
        ["Grouped robust rule", "Privacy and robustness together", "P(poisoned group) = 1 - (1 - f)^g"],
        ["Krum / Multi-Krum", "Stops the CIFAR-10 backdoor (at most 6%)", "Clean accuracy 32.8% vs 64.7%"],
        ["Differential privacy", "Formal epsilon; defeats inversion (10.2 dB)", "Needs big cohorts: 53% (20 per round) vs 96.7% (100)"],
        ["FedBuff (async)", "97% in 14 s vs 36 s", "Plain mode only (no SecAgg)"],
        ["LoRA (FFA)", "150x fewer bytes than full fine-tuning", "Rule ranking within 0.05 perplexity: not significant"],
        ["Top-1% + error feedback", "50x fewer uplink bytes", "-4.8 points on CIFAR-10; plain mode only"],
    ], size=15, rowh=0.58, firstbold=True)

    # ------------------------------------------------------------------ 29 conclusion
    s = D.slide("8  Conclusion", "We made the FL server a distributed system, and we checked it",
                "To conclude. We turned four federated-learning weaknesses into stated guarantees, implemented "
                "them with classic mechanisms, and checked them on every run: 80 of 80 failovers, a 200-round "
                "integration run, 10,000 Raft seeds, and bit-identical emulation and deployment. We quantified "
                "the privacy-robustness trade-off, and we report honestly where results do not transfer.", 20)
    tbox(s, 0.5, 1.5, 7.9, 5.4, [
        "**Four FL weaknesses became stated guarantees,** built from consensus, fencing, secret sharing and robust aggregation, checked by C1 to C10.",
        "**Failover is safe and fast:** bit-identical to the no-fault run in plain mode; SecAgg survives except during key exchange.",
        "**Privacy vs robustness is quantified:** 1 - (1 - f)^g, confirmed within 2 points.",
        "**Honest results:** defenses do not transfer from MNIST; membership inference is at chance; LoRA ranking is not significant.",
    ], size=22, bullet=True, after=16)
    stat(s, 8.7, 1.5, 4.15, 1.5, "80 / 80", "failover runs pass every checker", color=GREEN, fill=LIGHTGREEN, bigsize=36)
    stat(s, 8.7, 3.2, 4.15, 1.5, "200 rounds", "integration run, all checkers green", color=GREEN, fill=LIGHTGREEN, bigsize=36)
    stat(s, 8.7, 4.9, 4.15, 1.5, "10,000 seeds", "Raft fault schedules, no violations", color=GREEN, fill=LIGHTGREEN, bigsize=36)

    # ------------------------------------------------------------------ 30 limits
    s = D.slide("9  Drawbacks and future work", "Honest limitations, and what we would do next",
                "Limitations, honestly. A semi-honest server only, no signatures. Raft without pre-vote, "
                "snapshots or membership changes. A SecAgg key-exchange failover aborts the round. C10 holds only "
                "under identical membership. MNIST is too easy, and membership inference was a negative result. "
                "Future work: pre-vote and snapshots, re-keying on takeover, malicious-secure SecAgg with norm "
                "proofs, and discrete Gaussian DP.", 20)
    tbox(s, 0.5, 1.4, 7.5, 0.5, [{"text": "Limitations", "size": 24, "bold": True, "color": RED}])
    tbox(s, 0.5, 2.0, 7.5, 4.9, [
        "**Semi-honest server only:** no signatures or consistency round",
        "**Raft scope:** no pre-vote, snapshots or membership changes",
        "**SecAgg key-exchange failover aborts the round** (no re-keying)",
        "**C10 only under identical membership;** fails across runs with timing faults",
        "**MNIST too easy;** CIFAR-10 and FEMNIST are the real tests",
        "**Membership inference:** chance level (AUC about 0.5), with and without DP",
    ], size=20, bullet=True, after=11)
    rect(s, 8.3, 1.4, 4.55, 5.45, fill=LIGHT)
    tbox(s, 8.5, 1.5, 4.2, 0.5, [{"text": "Future work", "size": 24, "bold": True, "color": ACCENT}])
    tbox(s, 8.5, 2.1, 4.2, 4.7, [
        "Pre-vote, snapshots, membership changes",
        "Re-key on takeover during key exchange",
        "Malicious-secure SecAgg and norm proofs (RoFL)",
        "Discrete Gaussian DP for exact accounting",
        "Larger models than our small CNNs and short LLM runs",
    ], size=20, bullet=True, after=11)

    # ------------------------------------------------------------------ 31 references
    s = D.slide("10  References", "References",
                "References are on the slide; the full BibTeX is in report slash refs dot bib. We will leave this "
                "up during questions. Backup slides follow the Q and A: deployment map, client pipeline, SecAgg "
                "key exchange, failover close, gossip topologies, SWIM, the E8 table, the E7 abort table, and a "
                "slide of null results.", 4)
    left = [
        "McMahan, Moore, Ramage, Hampson, Agüera y Arcas. Communication-Efficient Learning of Deep Networks from Decentralized Data. AISTATS 2017.",
        "Ongaro, Ousterhout. In Search of an Understandable Consensus Algorithm. USENIX ATC 2014.",
        "Bonawitz et al. Practical Secure Aggregation for Privacy-Preserving Machine Learning. CCS 2017.",
        "Bell, Bonawitz, Gascón, Lepoint, Raykova. Secure Single-Server Aggregation with (Poly)Logarithmic Overhead. CCS 2020.",
        "Blanchard, El Mhamdi, Guerraoui, Stainer. Machine Learning with Adversaries: Byzantine Tolerant Gradient Descent. NIPS 2017.",
        "Yin, Chen, Ramchandran, Bartlett. Byzantine-Robust Distributed Learning: Towards Optimal Statistical Rates. ICML 2018.",
        "Cao, Fang, Liu, Gong. FLTrust: Byzantine-robust Federated Learning via Trust Bootstrapping. NDSS 2021.",
        "Baruch, Baruch, Goldberg. A Little Is Enough: Circumventing Defenses for Distributed Learning. NeurIPS 2019.",
        "Bagdasaryan, Veit, Hua, Estrin, Shmatikov. How To Backdoor Federated Learning. AISTATS 2020.",
        "McMahan, Ramage, Talwar, Zhang. Learning Differentially Private Recurrent Language Models. ICLR 2018.",
    ]
    right = [
        "Mironov. Rényi Differential Privacy. IEEE CSF 2017.",
        "Zhu, Liu, Han. Deep Leakage from Gradients. NeurIPS 2019.",
        "Shokri, Stronati, Song, Shmatikov. Membership Inference Attacks Against Machine Learning Models. IEEE S&P 2017.",
        "Li, Sahu, Zaheer, Sanjabi, Talwalkar, Smith. Federated Optimization in Heterogeneous Networks. MLSys 2020.",
        "Nguyen et al. Federated Learning with Buffered Asynchronous Aggregation. AISTATS 2022.",
        "Lian, Zhang, Zhang, Hsieh, Zhang, Liu. Can Decentralized Algorithms Outperform Centralized Algorithms? A Case Study for Decentralized Parallel Stochastic Gradient Descent. NeurIPS 2017.",
        "Koloskova, Stich, Jaggi. Decentralized Stochastic Optimization and Gossip Algorithms with Compressed Communication. ICML 2019.",
        "Das, Gupta, Motivala. SWIM: Scalable Weakly-consistent Infection-style Process Group Membership Protocol. DSN 2002.",
        "Hu, Shen, Wallis, Allen-Zhu, Li, Wang, Wang, Chen. LoRA: Low-Rank Adaptation of Large Language Models. ICLR 2022.",
    ]
    tbox(s, 0.5, 1.35, 6.1, 5.65, left, size=13, after=4)
    tbox(s, 6.85, 1.35, 6.0, 5.65, right, size=13, after=4)

    # ------------------------------------------------------------------ 32 thank you
    hero(D, "Thank you. Questions?",
         [{"text": "Siddarth Gottumukkula (2023102040)  |  Shlok Sand (2023111017)", "size": 22}],
         [{"text": "All run metrics:  W&B project  {{iamsid44-iiit-hyderabad/dfl-final}}", "size": 26, "after": 12},
          {"text": "Raw run archives:  Hugging Face dataset  {{siddarthg44/dfl-results}}", "size": 26, "after": 12},
          {"text": "Report, docs, figures and the demo runbook are in the repository.  Backup slides follow.", "size": 20, "color": GRAY}],
         "Thank you. Every run's metrics are in the W and B project, and the raw run archives are in the "
         "Hugging Face dataset, with the names on the slide. The report and the per-experiment documentation "
         "are in the repository. We are happy to take questions, and we have backup slides ready for "
         "deployment, SecAgg key exchange, SWIM and the null results.",
         4, big=54)

    # ------------------------------------------------------------------ backup divider
    hero(D, "Backup slides",
         [{"text": "Use only if asked", "size": 22}],
         [{"text": "Deployment map  |  client pipeline  |  SecAgg key exchange  |  failover close  |  gossip topologies  |  SWIM  |  E8 table  |  E7 aborts  |  null results",
           "size": 18, "color": GRAY}],
         "Backup section. These slides are not part of the ten-minute talk. Jump here from the question: "
         "deployment tiers, the client update pipeline, the SecAgg key-exchange band, the end of the failover "
         "sequence, gossip topologies, SWIM, the full E8 table, the SecAgg abort-rate table, or the slide of "
         "results that were negative or null.", None, backup=True, big=54)

    # ------------------------------------------------------------------ B1 deployment
    s = D.slide("Backup", "Deployment tiers: the same agents run everywhere",
                "Deployment tiers. The same plan, node agents and chaos proxies run on a SLURM CPU cluster, on a "
                "GPU server for emulation sweeps and FedLoRA, on two GPU laptops over a LAN, or on a single "
                "laptop on loopback. Every cross-node link on the cluster passes the dialing node's chaos proxy, "
                "and results are collected and merged for the post-run checkers.", None, backup=True)
    pic(s, crops["deployment_map"], 0.3, 1.35, 10.5, 5.6)
    tbox(s, 10.9, 1.5, 2.15, 5.4, [
        "**A  SLURM CPU cluster:** 3 to 5 nodes, agents and chaos proxies, no root",
        "**B  GPU server:** emulation sweeps, FedLoRA lanes",
        "**C  Two GPU laptops** on a LAN",
        "**D  One laptop,** loopback fallback",
    ], size=16, bullet=True, after=10)

    # ------------------------------------------------------------------ B2 client pipeline
    s = D.slide("Backup", "One client's update path, in a fixed order",
                "One client's update path: train, clip, weight, add a distributed-DP noise share, quantize, mask, "
                "upload. Weighting comes after clipping, so a weight of at most one only shrinks a client's "
                "influence and the DP sensitivity stays at C. All randomness is derived from one root seed keyed "
                "by client and round, never by arrival order.", None, backup=True)
    pic(s, crops["client_pipeline"], 0.3, 1.35, 10.5, 5.6)
    tbox(s, 10.9, 1.5, 2.15, 5.4, [
        "**Order:** train, clip, weight, noise, quantize, mask, upload",
        "**Weight after clip:** keeps DP sensitivity at C",
        "**Seeded** by (client, round), never by arrival order",
    ], size=18, bullet=True, after=12)

    # ------------------------------------------------------------------ B3 secagg keys
    s = D.slide("Backup", "SecAgg+ key exchange: Raft before delivery",
                "The key-exchange band of the SecAgg sequence. Clients advertise two key pairs and the leader "
                "sends a roster; in SecAgg-plus the roster is only the k Harary-graph neighbours. Clients "
                "Shamir-split their secrets and seal shares for each peer; the leader relays ciphertexts it "
                "cannot read, and delivers them only after KeysCommitted is committed in Raft.", None, backup=True)
    band(s, "secagg_keys", 0.3, 1.35, 12.7, maxh=4.7)
    tbox(s, 0.5, 6.1, 12.3, 0.9, [
        "**Round 1:** Shamir shares sealed per peer (AES-GCM); leader proposes KeysCommitted and delivers ShareBundle only after it commits. "
        "**SecAgg+:** the roster is only the k Harary-graph neighbours."], size=17)

    # ------------------------------------------------------------------ B4 failover find leader + close
    s = D.slide("Backup", "Failover: clients re-join the new leader",
                "Between the election and the resumed round: the client's heartbeat stream dies, or after two "
                "missed heartbeats it cancels the stream; it sends Join, a follower answers NOT_LEADER with a "
                "hint, the client joins the new leader, and the leader waits up to twice the dead-after time "
                "for the previous round's contributors before it resumes. That wait is why a crash between "
                "rounds costs about 6 seconds.", None, backup=True)
    band(s, "failover_find", 0.3, 1.35, 12.7, maxh=4.75)
    tbox(s, 0.5, 6.15, 12.3, 0.8, [
        "**Crash mid-round:** next commit in about 2 s.  **Between rounds:** about 6 s (the new leader waits for clients)."], size=17)

    s = D.slide("Backup", "Failover close: deterministic aggregate, commit",
                "The end of the failover sequence. A re-offered update from the dead leader's term gets "
                "DUPLICATE. At the logged deadline the new leader snapshots the accepted set, sums in fixed "
                "point sorted by client id, and commits. The final model is bit-identical to the no-fault run in "
                "30 of 30 plain and 30 of 40 SecAgg fault runs; the 10 exceptions are SecAgg kills during key "
                "exchange, which abort and reopen the round.", None, backup=True)
    stack(s, ["failover_close", "failover_note"], 0.3, 1.35, 12.7, 5.6)

    # ------------------------------------------------------------------ B5 gossip
    s = D.slide("Backup", "Gossip topologies: the spectral gap sets consensus speed",
                "Gossip learning without a coordinator. The spectral gap of the mixing matrix predicts consensus: "
                "the ring's gap collapses as n grows, while random-regular and exponential graphs lose it slowly. "
                "The exponential graph is the sweet spot: it matches the complete graph's accuracy with 17 times "
                "fewer messages per node.", None, backup=True)
    pic(s, crops["gossip_topologies"], 0.5, 1.4, 12.3, 4.7)
    tbox(s, 0.5, 6.2, 12.3, 0.8, [
        "**Exponential graph = sweet spot:** 66.2 vs 66.0% for complete at n = 256, with 17x fewer messages (4,500 vs 76,500 per node)"],
         size=18)

    # ------------------------------------------------------------------ B6 swim
    s = D.slide("Backup", "SWIM: ping, indirect ping, suspect, then dead unless refuted",
                "SWIM failure detection. A member pings its next target; with no ack it asks three helpers to ping "
                "indirectly; with still no ack the target is marked suspect and the suspicion is gossiped. If the "
                "target refutes with a higher incarnation, suspicion clears; otherwise it is confirmed dead. "
                "Detection time is the suspicion timeout plus about 2 seconds, independent of group size.", None, backup=True)
    band(s, "swim_top", 0.3, 1.35, 9.3, maxh=5.6)
    tbox(s, 9.9, 1.55, 3.1, 5.3, [
        "**Detection:** 4.5 to 5.3 s (3 s timeout), 7.5 to 8.2 s (6 s)",
        "**Independent of group size;** 2 messages per second per member",
        "**False deaths:** none up to 1% loss; SWIM breaks down at 20% loss and above",
    ], size=17, bullet=True, after=11)

    # ------------------------------------------------------------------ B7 E8 table
    s = D.slide("Backup", "E8: backdoor success by defense, MNIST / CIFAR-10",
                "The full E8 table: backdoor attack success on MNIST and CIFAR-10, three seeds. Read it row by "
                "row: undefended FedAvg is broken everywhere; Krum and Multi-Krum hold on CIFAR-10 at 10 to 30 "
                "percent plain backdoor; the adaptive attacker breaks Multi-Krum; median and trimmed mean hold "
                "on MNIST but not CIFAR-10. Krum's clean accuracy is 91.0 against 98.7 on MNIST and 32.8 against "
                "64.7 on CIFAR-10.", None, backup=True)
    table(s, 0.5, 1.45, [2.0, 1.5, 1.5, 1.5, 1.5, 1.6, 1.5, 1.2], [
        ["Attackers", "FedAvg", "median", "trimmed", "Krum", "Multi-Krum", "norm clip", "FLTrust"],
        ["backdoor 10%", "99 / 95%", "0.4 / 70%", "0.4 / 75%", "1.1 / 0.5%", "0.3 / 3%", "42 / 89%", "1.3 / 87%"],
        ["backdoor 20%", "100 / 98%", "1.4 / 94%", "2.0 / 95%", "0.9 / 6%", "0.3 / 4%", "99 / 96%", "36 / 95%"],
        ["backdoor 30%", "100 / 98%", "16 / 97%", "43 / 97%", "1.3 / 6%", "0.3 / 3%", "100 / 98%", "83 / 97%"],
        ["adaptive 10%", "37 / 88%", "0.4 / 68%", "0.4 / 72%", "0.9 / 3%", "43 / 73%", "40 / 89%", "1.4 / 86%"],
        ["adaptive 20%", "98 / 95%", "1.5 / 93%", "1.7 / 94%", "1.1 / 18%", "100 / 93%", "99 / 96%", "36 / 95%"],
    ], size=15, rowh=0.7, firstbold=True)
    tbox(s, 0.5, 5.85, 12.3, 1.1, [
        "Cells are backdoor success on MNIST / CIFAR-10 (3 seeds, 378 runs per dataset)",
        "Krum clean accuracy with no attacker: 91.0 vs 98.7% (MNIST), 32.8 vs 64.7% (CIFAR-10)",
    ], size=17, bullet=True, after=5)

    # ------------------------------------------------------------------ B8 E7 aborts
    s = D.slide("Backup", "E7: SecAgg+ abort rate and server cost",
                "The SecAgg-plus abort table. At 10 percent dropout nothing aborts. At 20 percent up to 20 percent "
                "of rounds abort at large n, and at 30 percent almost all do, because with n neighbourhoods the "
                "worst one falls below the threshold. Classic SecAgg never aborted in our runs. Server cost: "
                "classic 3.2 seconds at n equals 200; SecAgg-plus 0.055 seconds there and 0.30 at n equals 1000.", None, backup=True)
    table(s, 0.5, 1.45, [2.4, 2.0, 1.9, 1.9, 1.9, 2.2], [
        ["Abort rate per round", "n = 50 (k = 12)", "100 (14)", "200 (16)", "500 (18)", "1000 (20)"],
        ["10% dropout", "0%", "0%", "0%", "0%", "0%"],
        ["20% dropout", "0%", "8%", "10%", "20%", "20%"],
        ["30% dropout", "50%", "64%", "82%", "98%", "100%"],
    ], size=17, rowh=0.62, firstbold=True)
    tbox(s, 0.5, 4.2, 12.3, 2.7, [
        "**Why:** the average neighbourhood keeps 0.7k > t survivors at 30% dropout, but the worst of n neighbourhoods falls below t almost surely as n grows",
        "**Classic SecAgg** did not abort in any run (n up to 200 at 20% dropout, up to 40 at 30%)",
        "**Server (no dropout):** classic 3.2 s at n = 200; SecAgg+ 0.055 s at n = 200, 0.30 s at n = 1000; plain 0.03 s at n = 1000",
        "**Per-client traffic** at n = 1000: 9.9 kB for SecAgg+, about 2.5% on top of the masked vector",
    ], size=18, bullet=True, after=9)

    # ------------------------------------------------------------------ B9 null results
    s = D.slide("Backup", "Expected vs found: the negative and null results",
                "We report where expectations failed. Weighting and FedProx made no difference beyond the seed "
                "spread. The claimed 10 to 100 times fewer rounds was not reproduced on MNIST, but is about 4 "
                "times on CIFAR-10. Membership inference stayed at chance with and without DP. The four LoRA "
                "rules are within 0.05 perplexity. And C10 fails across runs with timing faults, though each run "
                "passes on its own.", None, backup=True)
    table(s, 0.5, 1.45, [5.0, 7.3], [
        ["Expected", "Found"],
        ["E2: weighting and FedProx close the gap", "No change beyond the seed spread (MNIST and CIFAR-10)"],
        ["E3: 10 to 100x fewer rounds from local epochs", "Not on MNIST; about 4x on CIFAR-10 IID (127 to 32 rounds)"],
        ["E9: membership-inference AUC above 0.5 without DP", "AUC 0.44 to 0.52 (threshold), 0.47 to 0.51 (shadow): chance, with and without DP"],
        ["E10: FFA and FLoRA beat naive LoRA", "All rules within 0.05 perplexity: ranking not significant"],
        ["WS0: same seed, same model under chaos (C10)", "C10 fails in 4 of 4 run pairs: timing faults change membership; each run passes C1 to C9"],
        ["E14: stale mixing hurts after a crash", "Real but small: 0.35 points"],
    ], size=16, rowh=0.74, firstbold=True)

    # ------------------------------------------------------------------ finalize
    # skip order into the first slide's notes
    order = [D.skip_rank[k] for k in sorted(D.skip_rank)]
    skip_txt = ("[SKIP ORDER if running over: slides " + ", ".join(str(n) for n in order) +
                " (each marked [optional] in its own notes).]")
    ns = prs.slides[0].notes_slide.notes_text_frame
    ns.text = ns.text.replace("SKIP_ORDER_PLACEHOLDER", skip_txt)
    D.notes_words[0] = (1, len(ns.text.split("\n", 1)[1].split()))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    prs.save(OUT)

    # report
    print(f"saved {OUT}  ({len(prs.slides)} slides)")
    print(f"main-slide time: {D.mmss(D.main_secs)} ({D.main_secs} s) over {len(D.timed)} slides")
    cum = 0
    for no, title, secs, skip in D.timed:
        cum += secs
        print(f"  {no:2d}  {D.mmss(secs):>4}  cum {D.mmss(cum):>5}  {'[opt #%d]' % skip if skip else '':9s} {title}")
    bad = [(n, w) for n, w in D.notes_words if not 40 <= w <= 120]
    print("notes outside 40-120 words:", bad or "none")
    assert D.main_secs == 600, D.main_secs


if __name__ == "__main__":
    build()
