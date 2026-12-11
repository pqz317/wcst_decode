"""
Re-create the hand-stitched Inkscape "main_alternate" figures in
/data/patrick_res/figures/wcst_paper/combined_figures, one per decoded variable:

  choice      -> choice_main_alternate.svg      "Selected stimulus features"
  reward      -> reward_main_alternate.svg      "Reward"
  preference  -> preference_main_alternate.svg  "Preference"
  confidence  -> confidence_main_alternate.svg  "Confidence"

All four share one layout, built from the individual matplotlib SVGs in
/data/patrick_res/figures/wcst_paper ({v} = choice / reward / pref / conf):
  a  single_unit_psths_filter_drift/<example unit>.svg       (generate_single_unit_psths_for_variables.py)
       choice: ITC BL 2019070200 SQUARE    reward: ACC SA 2018100805 ESCHER
       pref:   LPFC SA 2018080611 GREEN    conf:   ITC SA 2018092514 YELLOW
  b  decoding_updated/both_None_{v}_accs.svg                 (generate_decoding_plots.py)
  c  decoding_updated/both_None_{v}_cross_time_no_diag_accs_alpha_0.01.svg
  d  decoding_combined_region_updated/{v}_accs.svg            (generate_combined_region_decoding_plots.py)
  e  decoding_updated/both_{region}_{v}_cross_time_no_diag_accs_alpha_0.01.svg, 3x2 grid:
       AMY  ACC  /  DSTR  ITC  /  HC  LPFC
     + the colorbar (axes_4) of the ITC figure, detached and placed to the right of the grid
       (all regions of a variable share the same color scale).

The originals were aligned by hand, so their offsets differ slightly between variables. Here the
same rules are applied to every variable (positions in page mm, offsets taken from the choice figure):
  a, b, d  the two time columns (aligned to stimuli appear / to feedback) are shifted independently so
           the t=0 dotted lines (stimuli appear, feedback) sit at the same page x in a, b and d. The
           x scales of a, b, d differ slightly, so the -0.5 s / -0.8 s lines can be off by up to ~1 mm.
  a  significance bars removed; legend placed at a fixed offset from the top-right of the left PSTH.
  b  both x axes and the figure background removed (b shares a's time axis); legend at a fixed
     offset from the top-right of the left axes.
  c  feedback heatmap shifted +8.18pt; same scale and position for every variable.
  d  legend detached and placed at a fixed offset to the right of the panel.
  e  regular grid; per-region colorbars removed; one colorbar centered next to the grid
     (bar stretched, same font size).
  text: title (in the variable's color), panel letters, rotated trial-event labels above a (placed
        from a's dotted lines), region names above e (bold, in a box as wide as the left heatmap, in the region's panel d color).

The panel a raster is kept as vector (each output is ~4MB).
Note: plot_psth_both_events draws the raster from an unseeded beh.sample(500), so a re-run of
generate_single_unit_psths_for_variables.py gives a different set of raster trials than the original.

Usage:
  python scripts/figure_generation/compose_main_alternate.py [choice reward preference confidence]
      [--src-root /data/patrick_res/figures/wcst_paper]
      [--out-dir /data/patrick_res/figures/wcst_paper/combined_figures_regen]
Writes {variable}_main_alternate.svg (+ _sources.txt), and .png (300 dpi) / .pdf if inkscape or
cairosvg is available. With no variables given, all four are made.
"""
import argparse
import glob
import os
import re
import shutil
import subprocess
import xml.etree.ElementTree as ET

import numpy as np

SVG_NS = "http://www.w3.org/2000/svg"
XLINK_NS = "http://www.w3.org/1999/xlink"
ET.register_namespace("", SVG_NS)
ET.register_namespace("xlink", XLINK_NS)
SVG = f"{{{SVG_NS}}}"
XHREF = f"{{{XLINK_NS}}}href"

PAGE_W_MM, PAGE_H_MM = 750, 500
PT = 0.35277778  # mm per pt: matplotlib figures are placed at their native size unless noted

CROSS = "cross_time_no_diag_accs_alpha_0.01.svg"
# --individual-scales: panel e uses the per-region color scale versions (generate_decoding_plots.py
# --individual_scales), keeps each region's own colorbar, and the page is widened to make room
CROSS_INDIVIDUAL = "cross_time_no_diag_accs_alpha_0.01_individual_scale.svg"

# ---------------------------------------------------------------------------
# Per-variable inputs
# ---------------------------------------------------------------------------
VARIABLES = {
    "choice": dict(short="choice", title="Selected stimulus features", color="#ff7f0e",
                   psth="choice_inferior_temporal_cortex_ITC_BL_2019070200_SQUARE.svg"),
    "reward": dict(short="reward", title="Reward", color="#2ca02c",
                   psth="reward_anterior_cingulate_gyrus_ACgG_SA_2018100805_ESCHER.svg"),
    "preference": dict(short="pref", title="Preference", color="#1f77b4",
                       psth="pref_lateral_prefrontal_cortex_lat_PFC_SA_2018080611_GREEN.svg"),
    "confidence": dict(short="conf", title="Confidence", color="#d62728",
                       psth="conf_inferior_temporal_cortex_ITC_SA_2018092514_YELLOW.svg"),
}

# panel e: (key, region label, region name in file names), row-major over the 3x2 grid
REGIONS = [
    ("AMY", "amygdala_Amy"), ("ACC", "anterior_cingulate_gyrus_ACgG"),
    ("DSTR", "basal_ganglia_BG"), ("ITC", "inferior_temporal_cortex_ITC"),
    ("HC", "medial_pallium_MPal"), ("LPFC", "lateral_prefrontal_cortex_lat_PFC"),
]
COLORBAR_REGION = "ITC"


def sources(var, individual_scales=False):
    v = VARIABLES[var]["short"]
    src = {
        "a": f"single_unit_psths_filter_drift/{VARIABLES[var]['psth']}",
        "b": f"decoding_updated/both_None_{v}_accs.svg",
        "c": f"decoding_updated/both_None_{v}_{CROSS}",
        "d": f"decoding_combined_region_updated/{v}_accs.svg",
    }
    e_cross = CROSS_INDIVIDUAL if individual_scales else CROSS
    for label, region in REGIONS:
        src["e" + label] = f"decoding_updated/both_{region}_{v}_{e_cross}"
    return src


# ---------------------------------------------------------------------------
# Layout (page mm unless noted; "fig pt" = coordinates inside a matplotlib figure)
# ---------------------------------------------------------------------------
# page x of the t=0 dotted line of the two time columns of panels a, b, d
X_STIM0 = 12.599702 + PT * 174.68264           # stimuli appear
X_FB0 = 12.599702 + PT * (477.51 + 24)         # feedback
# figure origins (page position of the figure's top-left corner)
ORIGIN = {"a": (12.599702, 55.836195), "b": (21.475087, 206.9169),
          "c": (23.002166, 267.64125), "d": (23.020482, 406.8955)}
COLUMNS = {  # axes in each time column: (target x of the t=0 line, axes ids; first one is measured)
    "a": [(X_STIM0, ["axes_1", "axes_3"]), (X_FB0, ["axes_2", "axes_4"])],
    "b": [(X_STIM0, ["axes_1"]), (X_FB0, ["axes_2"])],
    "d": [(X_STIM0, ["axes_1"]), (X_FB0, ["axes_2"])],
}
A_LEGEND_OFFSET = (-30.4, -13.44)  # fig pt, legend top-left rel. to top-right corner of a's left PSTH
B_LEGEND_OFFSET = (27.46, 4.96)    # fig pt, legend top-right rel. to top-right corner of b's left axes
D_LEGEND_OFFSET = (1.65, -7.03)    # mm, legend top-left rel. to top-right corner of d's right axes
C_SCALE, C_FB_SHIFT = 0.32341218, 8.1809945
E_SCALE = 0.30531919
E_COLS = (282.5, 487.0)            # page x of the figure origin of each grid column
E_ROWS = (47.3, 194.8, 342.3)      # page y of the figure origin of each grid row
# --individual-scales: each region keeps its colorbar (right edge of its "Accuracy" label at ~756 fig pt
# vs ~662 fig pt for the heatmaps alone), so the second column moves right by the colorbar's width and
# the page widens by the same amount, keeping the original gaps between columns and at the right edge
E_COLS_INDIVIDUAL = (282.5, 517.6)
PAGE_W_MM_INDIVIDUAL = 768
# region labels: a box as wide as the left (stimulus x stimulus) heatmap of each region, filled with the
# region's line color in panel d (read from d's legend), with the name bold and centered in it.
# REGION_LABEL_BOXED = False: plain dark text centered over the left heatmap instead.
REGION_LABEL_BOXED = True
REGION_LABEL_FONT = 8.46667        # mm
REGION_LABEL_BOTTOM = -2.1         # mm, bottom of the box rel. to the figure origin (heatmaps start at +2.8)
REGION_LABEL_HEIGHT = 10.0         # mm
REGION_LABEL_RADIUS = 0.8          # mm, box corner radius
# text is white, or black when white would have less than this WCAG contrast ratio with the box
# (ITC #46f884 and HC #e1dd37 ~1.4 -> black; DSTR #3e9bfe 2.9, LPFC #f05b12 3.4 -> white)
REGION_LABEL_MIN_WHITE_CONTRAST = 2.0
_DEJAVU_CAP = 0.729               # cap height of DejaVu Sans (what "Sans" resolves to), in em
# colorbar: placed in the coordinate system of `scale` (fig pt), relative to the middle-right cell
E_COLORBAR = dict(scale=0.37123902, offset=(423.0774 - 487.06095, 173.46528 - 197.06388),
                  bar_rect=(749.2452, 9.07899, 20.27091, 405.41827))
EVENT_LABELS = [["cross fixation", "stimuli appear"], ["stimulus selection", "feedback"]]
EVENT_LABEL_DX, EVENT_LABEL_Y = -3.8, 56.9  # baseline start rel. to the dotted line; rotated -30deg

_SANS = ("font-style:normal;font-variant:normal;font-stretch:normal;text-align:start;writing-mode:lr-tb;"
         "direction:ltr;text-anchor:start;stroke:none;stroke-linecap:butt;stroke-linejoin:round;")
_REGION_LABEL_STYLE = _SANS + f"font-size:{REGION_LABEL_FONT}px;font-family:Sans;fill-opacity:1;fill:{{}}"
_EVENT_LABEL_STYLE = _SANS + "font-weight:normal;font-size:5.99722px;font-family:sans-serif;fill:#000000;fill-opacity:1"
_LETTER_STYLE = _SANS + "font-weight:bold;font-size:8.46667px;font-family:Sans;fill:{}"
LETTERS = [("a", 11.641671, 30.652391), ("b", 11.286136, 207.18105), ("c", 11.542447, 269.61859),
           ("d", 11.807027, 403.24976), ("e", 272.1434, 30.123207)]
TITLE_XY = (9.9019737, 17.661144)

# Drawing order (later = on top), as in the Inkscape files.
Z_ORDER = ["b", "a", "text:event_labels", "d", "text:letters", "c",
           "eAMY", "eDSTR", "eITC", "eHC", "eLPFC", "d:legend", "eACC", "eITC:colorbar",
           "text:region_labels"]


# ---------------------------------------------------------------------------
# svg helpers
# ---------------------------------------------------------------------------
def find_by_id(root, id_):
    for e in root.iter():
        if e.get("id") == id_:
            return e
    raise KeyError(f"id {id_!r} not found")


def parent_map(root):
    return {c: p for p in root.iter() for c in p}


def prepend_transform(e, tf):
    old = e.get("transform")
    e.set("transform", f"{tf} {old}" if old else tf)


def resolve_src(src_root, pattern):
    hits = sorted(glob.glob(os.path.join(src_root, pattern)))
    if not hits:
        raise FileNotFoundError(f"no source figure matching {os.path.join(src_root, pattern)}")
    if len(hits) > 1:
        raise RuntimeError(f"multiple source figures match {pattern}: {hits}")
    return hits[0]


def prefix_ids(root, prefix):
    """Make every id unique to this panel and rewrite #id / url(#id) references."""
    ids = {e.get("id") for e in root.iter() if e.get("id")}
    for e in root.iter():
        if e.get("id"):
            e.set("id", prefix + e.get("id"))
        for att, val in list(e.attrib.items()):
            if att in (XHREF, "href") and val.startswith("#") and val[1:] in ids:
                e.set(att, "#" + prefix + val[1:])
            elif "url(#" in val:
                e.set(att, re.sub(r"url\(#([^)]+)\)",
                                  lambda m: f"url(#{prefix + m.group(1)})" if m.group(1) in ids else m.group(0), val))


def path_points(d):
    """Points of a matplotlib path (absolute M/L/Q/C commands, so every number pair is a point)."""
    nums = [float(v) for v in re.findall(r"-?(?:\d+\.?\d*|\.\d+)(?:e[-+]?\d+)?", d)]
    return np.array(nums).reshape(-1, 2)


def bbox(e):
    """(x0, y0, x1, y1) of the first path in e: the background patch of an axes / frame of a legend."""
    pts = path_points(e.find(f".//{SVG}path").get("d"))
    return pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max()


def event_lines(ax):
    """x of the dotted vertical trial-event lines (axvline) of an axes, sorted."""
    xs = []
    for g in ax:
        if not (g.get("id") or "").startswith("line2d_"):
            continue
        p = g.find(f"{SVG}path")
        if p is None or "dasharray" not in (p.get("style") or ""):
            continue
        pts = path_points(p.get("d"))
        if len(pts) == 2 and abs(pts[0, 0] - pts[1, 0]) < 1e-6:
            xs.append(pts[0, 0])
    if not xs:
        raise ValueError(f"no event lines found in {ax.get('id')}")
    return sorted(set(xs))


def remove_sig_bars(root, axes_ids):
    """Significance bars drawn by plot_psth_both_events: solid black 2-point horizontal line2d."""
    pm = parent_map(root)
    n = 0
    for ax_id in axes_ids:
        ax = find_by_id(root, ax_id)
        for g in list(ax):
            if not (g.get("id") or "").startswith("line2d_"):
                continue
            paths = g.findall(f"{SVG}path")
            if len(paths) != 1:
                continue
            style = (paths[0].get("style") or "").replace(" ", "")
            pts = path_points(paths[0].get("d", ""))
            if ("stroke:#000000" in style and "dasharray" not in style and len(pts) == 2
                    and abs(pts[0, 1] - pts[1, 1]) < 1e-6):
                pm[g].remove(g)
                n += 1
    return n


def repair_legend_handles(legend):
    """matplotlib writes no path data for a legend handle that falls outside the figure (happens when
    a loc='best' legend sticks out of the figure, e.g. decoding_combined_region_updated/reward_accs.svg).
    Once the legend is moved onto the page, redraw such a handle from a complete one: same x, and the
    same offset from its label as the complete handle has from its own label."""
    kids = list(legend)

    def label_y(i):  # baseline y of the text following the handle at kids[i]
        for k in kids[i + 1:]:
            if (k.get("id") or "").startswith("text_"):
                tf = k.find(f"{SVG}g").get("transform")
                return float(re.match(r"translate\(\s*[-\d.e]+[ ,]+([-\d.e]+)", tf).group(1))
        raise ValueError("legend handle without label")

    handles = [(i, k.find(f"{SVG}path")) for i, k in enumerate(kids) if (k.get("id") or "").startswith("line2d_")]
    ref = next(((i, p) for i, p in handles if p is not None and p.get("d")), None)
    if ref is None:
        return 0
    ref_pts = path_points(ref[1].get("d"))
    dy = ref_pts[0, 1] - label_y(ref[0])
    n = 0
    for i, p in handles:
        if p is not None and not p.get("d"):
            y = label_y(i) + dy
            p.set("d", "M " + " L ".join(f"{x} {y}" for x in ref_pts[:, 0]))
            n += 1
    return n


def stretch_colorbar(cax, bar_rect):
    """Stretch the colorbar bar to bar_rect (x, y, w, h) keeping tick/label font sizes."""
    rect = path_points(find_by_id(cax, "patch_4").find(f"{SVG}path").get("d"))
    x0, y0 = rect[:, 0].min(), rect[:, 1].min()
    w, h = rect[:, 0].max() - x0, rect[:, 1].max() - y0
    X0, Y0, W, H = bar_rect
    kx, ky = W / w, H / h
    affine = f"matrix({kx},0,0,{ky},{X0 - kx * x0},{Y0 - ky * y0})"
    dx_right = (X0 + W) - (x0 + w)
    for child in cax:
        cid = child.get("id") or ""
        if cid.startswith("matplotlib.axis_"):
            for sub in child:
                sid = sub.get("id") or ""
                if sid.startswith("ytick_"):
                    y_tick = float(sub.find(f".//{SVG}use").get("y"))
                    prepend_transform(sub, f"translate({dx_right},{(Y0 + ky * (y_tick - y0)) - y_tick})")
                elif sid.startswith("text_"):  # colorbar label, keep it centered on the bar
                    yc = y0 + h / 2
                    prepend_transform(sub, f"translate({dx_right},{(Y0 + ky * (yc - y0)) - yc})")
        else:  # background patch, image, outline, LineCollection
            prepend_transform(child, affine)


def hoist_defs(root):
    """Detach every <defs> (incl. matplotlib's per-text glyph defs) and return their children.
    matplotlib defines each glyph once, inside the first text that uses it, so this must happen
    before any element is removed."""
    pm = parent_map(root)
    out = []
    for d in [e for e in root.iter(f"{SVG}defs")]:
        out.extend(list(d))
        pm[d].remove(d)
    return out


def matrix(scale, x, y):
    return f"matrix({scale:.8f},0,0,{scale:.8f},{x:.6f},{y:.6f})"


def translate(dx, dy=0.0):
    return f"translate({dx:.6f},{dy:.6f})"


def make_text(text, x, y, style, transform=None):
    t = ET.Element(f"{SVG}text", {"x": f"{x:.6f}", "y": f"{y:.6f}", "style": style,
                                  "{http://www.w3.org/XML/1998/namespace}space": "preserve"})
    if transform:
        t.set("transform", transform)
    t.text = text
    return t


def legend_colors(path):
    """{label: color} of the line handles of a matplotlib legend, e.g. the region colors of panel d."""
    raw = open(path).read()
    raw = raw[raw.index('id="legend_1"'):]
    pairs = re.findall(r'<g id="line2d_\d+">.*?stroke: (#[0-9a-fA-F]{6}).*?<g id="text_\d+">\s*<!-- (.*?) -->',
                       raw, re.S)
    return {label: color for color, label in pairs}


def relative_luminance(color):
    """WCAG relative luminance of a #rrggbb color."""
    def lin(c):
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
    r, g, b = (lin(int(color[i:i + 2], 16) / 255) for i in (1, 3, 5))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def label_text_color(background):
    white_contrast = 1.05 / (relative_luminance(background) + 0.05)
    return "#ffffff" if white_contrast >= REGION_LABEL_MIN_WHITE_CONTRAST else "#000000"


def region_label(label, x0, x1, y_bottom, color):
    """Region name in a box spanning page x0..x1 (mm) with its bottom edge at y_bottom."""
    g = ET.Element(f"{SVG}g")
    cap = REGION_LABEL_FONT * _DEJAVU_CAP
    xc, yc = (x0 + x1) / 2, y_bottom - REGION_LABEL_HEIGHT / 2  # box center
    if not REGION_LABEL_BOXED:
        g.append(make_text(label, xc, y_bottom, _REGION_LABEL_STYLE.format("#010101") + ";text-anchor:middle"))
        return g
    ET.SubElement(g, f"{SVG}rect", {"x": f"{x0:.4f}", "y": f"{y_bottom - REGION_LABEL_HEIGHT:.4f}",
                                    "width": f"{x1 - x0:.4f}", "height": f"{REGION_LABEL_HEIGHT:.4f}",
                                    "rx": str(REGION_LABEL_RADIUS), "style": f"fill:{color};stroke:none"})
    # capital letters only, so the cap height centered on the box centers the text vertically
    g.append(make_text(label, xc, yc + cap / 2, _REGION_LABEL_STYLE.format(label_text_color(color))
                       + ";text-anchor:middle;font-weight:bold"))
    return g


# ---------------------------------------------------------------------------
# panels
# ---------------------------------------------------------------------------
class Panel:
    """One matplotlib figure: the figure group, pieces detached from it, and its defs."""

    def __init__(self, key, path):
        self.key, self.path = key, path
        self.root = ET.parse(path).getroot()
        self.defs = hoist_defs(self.root)
        self.fig = find_by_id(self.root, "figure_1")
        self.pieces = {}
        self.notes = []

    def el(self, id_):
        return find_by_id(self.fig, id_)

    def remove(self, *ids):
        pm = parent_map(self.fig)
        for id_ in ids:
            e = self.el(id_)
            pm[e].remove(e)

    def detach(self, id_, name, transform):
        """Pull an element out of the figure and place it on the page on its own."""
        e = self.el(id_)
        parent_map(self.fig)[e].remove(e)
        e.set("transform", transform)  # page-level transform, replaces the parents' transforms
        self.pieces[name] = e
        return e

    def align_columns(self, columns, origin_x, scale=PT):
        """Shift each time column so its t=0 event line lands at the target page x.
        Returns {first axes id: shift in fig pt}."""
        shifts = {}
        for target_x, axes_ids in columns:
            x0 = event_lines(self.el(axes_ids[0]))[-1]
            dx = (target_x - origin_x) / scale - x0
            for a in axes_ids:
                self.el(a).set("transform", translate(dx))
            shifts[axes_ids[0]] = dx
        return shifts

    def finish(self, transform):
        self.fig.set("transform", transform)
        # one wrapper so prefixing covers figure, detached pieces and defs together
        holder = ET.Element(f"{SVG}g")
        holder.extend([self.fig] + list(self.pieces.values()) + self.defs)
        prefix_ids(holder, self.key + "_")
        return self


def panel_a(path):
    p = Panel("a", path)
    ox, oy = ORIGIN["a"]
    n = remove_sig_bars(p.fig, ["axes_1", "axes_2"])
    shifts = p.align_columns(COLUMNS["a"], ox)
    # legend: top-left at a fixed offset from the top-right corner of the (shifted) left PSTH
    _, ay0, ax1, _ = bbox(p.el("axes_1"))
    lx0, ly0, _, _ = bbox(p.el("legend_1"))
    p.el("legend_1").set("transform", translate(ax1 + shifts["axes_1"] + A_LEGEND_OFFSET[0] - lx0,
                                                ay0 + A_LEGEND_OFFSET[1] - ly0))
    # page x of the event lines, for the labels above the panel
    p.event_x = [[ox + PT * (x + shifts[axes_ids[0]]) for x in event_lines(p.el(axes_ids[0]))]
                 for _, axes_ids in COLUMNS["a"]]
    p.notes.append(f"removed {n} significance bars")
    return p.finish(matrix(PT, ox, oy))


def panel_b(path):
    p = Panel("b", path)
    ox, oy = ORIGIN["b"]
    p.remove("patch_1", "matplotlib.axis_1", "matplotlib.axis_3")
    p.align_columns(COLUMNS["b"], ox)
    # legend lives in axes_1 and moves with it: top-right at a fixed offset from axes_1's top-right
    _, ay0, ax1, _ = bbox(p.el("axes_1"))
    _, ly0, lx1, _ = bbox(p.el("legend_1"))
    p.el("legend_1").set("transform", translate(ax1 + B_LEGEND_OFFSET[0] - lx1, ay0 + B_LEGEND_OFFSET[1] - ly0))
    return p.finish(matrix(PT, ox, oy))


def panel_c(path):
    p = Panel("c", path)
    p.el("axes_2").set("transform", translate(C_FB_SHIFT))
    return p.finish(matrix(C_SCALE, *ORIGIN["c"]))


def panel_d(path):
    p = Panel("d", path)
    ox, oy = ORIGIN["d"]
    shifts = p.align_columns(COLUMNS["d"], ox)
    # legend: detached, top-left at a fixed page offset from the top-right corner of the right axes
    _, ay0, ax1, _ = bbox(p.el("axes_2"))
    lx0, ly0, _, _ = bbox(p.el("legend_1"))
    px = ox + PT * (ax1 + shifts["axes_2"]) + D_LEGEND_OFFSET[0]
    py = oy + PT * ay0 + D_LEGEND_OFFSET[1]
    legend = p.detach("legend_1", "legend", matrix(PT, px - PT * lx0, py - PT * ly0))
    n = repair_legend_handles(legend)
    if n:
        p.notes.append(f"redrew {n} legend handle(s) clipped in the source")
    return p.finish(matrix(PT, ox, oy))


def panel_e(key, path, row, col, with_colorbar, own_colorbar=False):
    """own_colorbar: keep the figure's colorbar where matplotlib put it (individual color scales)."""
    p = Panel(key, path)
    x, y = (E_COLS_INDIVIDUAL if own_colorbar else E_COLS)[col], E_ROWS[row]
    # page x extent of the left (stimulus x stimulus) heatmap, for the region label above it
    cells = np.concatenate([path_points(e.get("d")) for e in p.el("QuadMesh_1").iter(f"{SVG}path")])
    p.label_span = (x + E_SCALE * cells[:, 0].min(), x + E_SCALE * cells[:, 0].max())
    if own_colorbar:
        return p.finish(matrix(E_SCALE, x, y))
    if with_colorbar:
        # colorbar from an untouched copy (axes_4 is removed from the panel itself)
        fresh = ET.parse(path).getroot()
        hoist_defs(fresh)  # its glyphs/clip paths are already in p.defs
        cax = find_by_id(fresh, "axes_4")
        stretch_colorbar(cax, E_COLORBAR["bar_rect"])
        dx, dy = E_COLORBAR["offset"]
        cax.set("transform", matrix(E_COLORBAR["scale"], x + dx, y + dy))
        p.pieces["colorbar"] = cax
    p.remove("axes_4")
    return p.finish(matrix(E_SCALE, x, y))


# ---------------------------------------------------------------------------
def compose(var, src_root, individual_scales=False):
    src = {k: resolve_src(src_root, v) for k, v in sources(var, individual_scales).items()}
    panels = {"a": panel_a(src["a"]), "b": panel_b(src["b"]), "c": panel_c(src["c"]), "d": panel_d(src["d"])}
    for i, (label, _) in enumerate(REGIONS):
        panels["e" + label] = panel_e("e" + label, src["e" + label], i // 2, i % 2, label == COLORBAR_REGION,
                                      own_colorbar=individual_scales)
    page_w = PAGE_W_MM_INDIVIDUAL if individual_scales else PAGE_W_MM

    colors = legend_colors(src["d"])
    texts = {
        "region_labels": [region_label(label, *panels["e" + label].label_span, E_ROWS[i // 2] + REGION_LABEL_BOTTOM,
                                       colors[label]) for i, (label, _) in enumerate(REGIONS)],
        "event_labels": [make_text(name, 0, 0, _EVENT_LABEL_STYLE,
                                   f"translate({x + EVENT_LABEL_DX:.6f},{EVENT_LABEL_Y:.6f}) rotate(-30)")
                         for names, xs in zip(EVENT_LABELS, panels["a"].event_x) for name, x in zip(names, xs)],
        "letters": [make_text(VARIABLES[var]["title"], *TITLE_XY, _LETTER_STYLE.format(VARIABLES[var]["color"]))]
                   + [make_text(t, x, y, _LETTER_STYLE.format("#030303")) for t, x, y in LETTERS],
    }

    svg = ET.Element(f"{SVG}svg", {"width": f"{page_w}mm", "height": f"{PAGE_H_MM}mm",
                                   "viewBox": f"0 0 {page_w} {PAGE_H_MM}", "version": "1.1"})
    defs = ET.SubElement(svg, f"{SVG}defs")
    ET.SubElement(defs, f"{SVG}style", {"type": "text/css"}).text = "*{stroke-linejoin: round; stroke-linecap: butt}"
    for p in panels.values():
        defs.extend(p.defs)
    layer = ET.SubElement(svg, f"{SVG}g", {"id": "layer1"})
    for item in Z_ORDER:
        if item == f"e{COLORBAR_REGION}:colorbar" and individual_scales:
            continue  # each region's colorbar stays inside its own figure
        if item.startswith("text:"):
            layer.extend(texts[item[5:]])
        elif ":" in item:
            key, piece = item.split(":")
            layer.append(panels[key].pieces[piece])
        else:
            layer.append(panels[item].fig)
    return svg, panels


def export(svg_path, out_base, page_w=PAGE_W_MM):
    inkscape = shutil.which("inkscape")
    if inkscape:
        for ext, extra in (("png", ["--export-dpi=300", "--export-background=white"]), ("pdf", [])):
            subprocess.run([inkscape, svg_path, f"--export-filename={out_base}.{ext}", *extra], check=True)
        return "inkscape"
    try:
        import cairosvg
    except ImportError:
        return None
    cairosvg.svg2png(url=svg_path, write_to=f"{out_base}.png", dpi=300,
                     output_width=round(page_w / 25.4 * 300), output_height=round(PAGE_H_MM / 25.4 * 300),
                     background_color="white")
    cairosvg.svg2pdf(url=svg_path, write_to=f"{out_base}.pdf")
    return "cairosvg"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("variables", nargs="*", metavar="variable",
                        help=f"variables to compose, any of {', '.join(VARIABLES)} (default: all)")
    parser.add_argument("--src-root", default="/data/patrick_res/figures/wcst_paper")
    parser.add_argument("--out-dir", default="/data/patrick_res/figures/wcst_paper/combined_figures_regen")
    parser.add_argument("--no-export", action="store_true", help="only write the svg")
    parser.add_argument("--individual-scales", action="store_true",
                        help="panel e from the *_individual_scale cross decoding plots, each region with its own "
                             "colorbar (wider page); writes {variable}_main_alternate_individual_scale.*")
    args = parser.parse_args()
    unknown = set(args.variables) - set(VARIABLES)
    if unknown:
        parser.error(f"unknown variable(s) {sorted(unknown)}; choose from {list(VARIABLES)}")

    os.makedirs(args.out_dir, exist_ok=True)
    for var in args.variables or list(VARIABLES):
        print(f"== {var}")
        svg, panels = compose(var, args.src_root, args.individual_scales)
        for key, p in panels.items():
            print(f"  [{key:>5}] {os.path.relpath(p.path, args.src_root)}" + "".join(f"  ({n})" for n in p.notes))
        suffix = "_individual_scale" if args.individual_scales else ""
        out_base = os.path.join(args.out_dir, f"{var}_main_alternate{suffix}")
        with open(out_base + "_sources.txt", "w") as f:
            f.write(f"src_root: {os.path.abspath(args.src_root)}\n")
            for key, p in panels.items():
                f.write(f"{key}: {os.path.relpath(p.path, args.src_root)}\n")
        ET.ElementTree(svg).write(out_base + ".svg", encoding="utf-8", xml_declaration=True)
        print(f"  wrote {out_base}.svg ({os.path.getsize(out_base + '.svg') / 1e6:.1f} MB)")
        if not args.no_export:
            how = export(out_base + ".svg", out_base,
                         PAGE_W_MM_INDIVIDUAL if args.individual_scales else PAGE_W_MM)
            print(f"  exported png/pdf with {how}" if how else
                  "  no inkscape or cairosvg found; skipped png/pdf export")


if __name__ == "__main__":
    main()
