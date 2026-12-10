"""Paper-style architecture diagrams (Transformer-figure style) for our models. Vector PDF/SVG + PNG."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, Rectangle
plt.rcParams.update({"font.family": "DejaVu Serif", "pdf.fonttype": 42, "svg.fonttype": "none"})
C = dict(inp="#F8D8C0", enc="#D9C8E8", lin="#C9DDF2", tree="#FBEFB5", mem="#CFE8CF", mix="#F4C7D6", out="#FFFFFF", gate="#E6E6E6")
EDGE = "#333333"

class Fig:
    def __init__(s, w=7.2, h=8.6, W=10, Hh=12):
        s.f, s.a = plt.subplots(figsize=(w, h)); s.a.set_xlim(0, W); s.a.set_ylim(0, Hh); s.a.axis("off")
    def box(s, x, y, w, h, t, c, fs=8.2, style="round", dash=False, bold=False):
        p = FancyBboxPatch((x - w/2, y - h/2), w, h, boxstyle="round,pad=0.02,rounding_size=0.18" if style == "round" else "square,pad=0.02",
                           fc=c, ec=EDGE, lw=1.0, ls="--" if dash else "-", zorder=2); s.a.add_patch(p)
        s.a.text(x, y, t, ha="center", va="center", fontsize=fs, zorder=3, fontweight="bold" if bold else "normal", linespacing=1.15)
        return (x, y, w, h)
    def group(s, x, y, w, h, label=None):
        s.a.add_patch(FancyBboxPatch((x - w/2, y - h/2), w, h, boxstyle="round,pad=0.02,rounding_size=0.25", fc="none", ec="#777777", lw=1.0, ls="-", zorder=1))
        if label: s.a.text(x + w/2 + 0.12, y, label, fontsize=8.2, ha="left", va="center", rotation=0)
    def plus(s, x, y, sym="+"):
        s.a.add_patch(Circle((x, y), 0.26, fc="white", ec=EDGE, lw=1.0, zorder=3)); s.a.text(x, y - 0.02, sym, ha="center", va="center", fontsize=11, zorder=4)
    def arr(s, x1, y1, x2, y2, ls="-"):
        s.a.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color=EDGE, lw=1.0, shrinkA=0, shrinkB=0, ls=ls), zorder=1)
    def line(s, xs, ys):
        s.a.plot(xs, ys, color=EDGE, lw=1.0, zorder=1)
    def note(s, x, y, t, fs=7.6, ha="center", style="italic"):
        s.a.text(x, y, t, fontsize=fs, ha=ha, va="center", style=style, color="#222222")
    def title(s, t):
        s.a.text(5, 11.75, t, fontsize=11, ha="center", va="center", fontweight="bold")
    def save(s, name):
        s.f.tight_layout(pad=0.4)
        for e in ("pdf", "svg", "png"): s.f.savefig(f"{name}.{e}", dpi=300 if e == "png" else None, bbox_inches="tight")
        plt.close(s.f)

def up(F, x, y1, y2): F.arr(x, y1, x, y2)

# ---------------- FSF-0
def fsf0():
    F = Fig(); F.title("FSF-0")
    F.box(2.6, 0.7, 3.4, 0.9, "Temperature history\ny(t0−L … t0−1)", C["inp"])
    F.box(7.4, 0.7, 3.4, 0.9, "Time path of the day\n(t0 … t0+95)", C["inp"])
    F.box(2.6, 2.6, 3.4, 1.0, "State summary z(t0)\nlast value, recent means,\nrecent driver means", C["enc"])
    F.box(7.4, 2.6, 3.4, 1.0, "Iterated integrals Sʷ\n(Chen–Fliess signature,\nwords |w| ≤ M)", C["enc"])
    up(F, 2.6, 1.15, 2.1); up(F, 7.4, 1.15, 2.1)
    F.box(5, 4.7, 5.6, 0.9, "Products  zⱼ · Sʷ(t0−1 → t0+h)", C["mix"])
    F.line([2.6, 2.6, 4.0], [3.1, 4.7, 4.7]); F.arr(2.6, 4.7, 2.2, 4.7); F.arr(7.4, 3.1, 7.4, 4.25); F.arr(7.4, 4.25, 7.8, 4.25)
    F.box(5, 6.4, 5.6, 0.9, "Linear map (ridge), one weight vector\nshared by all 96 steps", C["lin"]); up(F, 5, 5.15, 5.95)
    F.box(8.6, 6.4, 1.9, 0.9, "Daily\nFourier(t0+h)", C["enc"]); F.plus(5, 7.9)
    F.arr(5, 6.85, 5, 7.62); F.line([8.6, 8.6], [6.85, 7.9]); F.arr(8.6, 7.9, 5.26, 7.9)
    F.box(5, 9.1, 3.4, 0.7, "+ last reading y(t0−1)", C["mix"]); F.arr(5, 8.16, 5, 8.75)
    F.box(5, 10.5, 4.2, 0.8, "Forecast  y(t0 … t0+95)\n96 steps of 15 min", C["out"]); F.arr(5, 9.45, 5, 10.1)
    F.note(5, 11.2, "no training run; closed form; seconds on a CPU"); F.save("fig_FSF-0")

# ---------------- FSF-Obs / FSF-GB
def fsfobs():
    F = Fig(); F.title("FSF-Obs / FSF-GB  (physics backbone + learned observer)")
    F.box(5, 0.7, 4.4, 0.9, "Past data at midnight\n(temperature, drivers, calendar)", C["inp"])
    F.group(5, 2.9, 4.8, 2.4); F.a.text(0.35, 2.9, "FSF-0", fontsize=9, rotation=90, va="center", fontweight="bold")
    F.box(5, 2.9, 4.0, 1.3, "Chen–Fliess signature model\n(ridge, 96 steps)", C["lin"]); up(F, 5, 1.15, 1.7)
    F.box(5, 4.9, 3.4, 0.7, "FSF-0 forecast  ŷ₀(h)", C["enc"]); up(F, 5, 3.55, 4.55)
    F.box(1.9, 7.0, 3.2, 1.9, "Observer inputs\nŷ₀ and state z\nFSF-0 error yesterday\nsame time of day\ntarget, drivers yesterday\nhorizon, time of day, calendar", C["inp"], fs=7.6)
    F.box(6.2, 7.0, 3.2, 1.2, "Gradient-boosted trees\npredict FSF-0 error\nat each horizon", C["tree"])
    F.arr(3.5, 7.0, 4.6, 7.0); F.line([5, 5], [5.25, 5.7]); F.line([5, 7.2], [5.7, 5.7]); F.arr(7.2, 5.7, 7.2, 6.38)
    F.box(8.6, 8.7, 1.6, 0.6, "× shrink", C["gate"]); F.arr(6.9, 7.6, 8.2, 8.5)
    F.plus(5, 8.7); F.arr(8.0, 8.7, 5.26, 8.7); F.line([1.1, 1.1], [5.25, 8.7]); F.arr(1.1, 8.7, 4.74, 8.7); F.line([1.1, 5], [5.25, 5.25]) if False else None
    F.box(5, 10.3, 4.2, 0.8, "Forecast = FSF-0 + shrink · observer\n96 steps", C["out"]); F.arr(5, 8.96, 5, 9.9)
    F.note(5, 11.25, "FSF-Obs: observer on the error;  FSF-GB: trees on the residual", fs=7.4); F.save("fig_FSF-Obs_GB")

# ---------------- PPR
def ppr():
    F = Fig(); F.title("PPR  (physics-prior multi-horizon ridge)")
    xs = [1.4, 3.8, 6.2, 8.6]
    for x, t in zip(xs, ["Hourly look-back\n(relative to\nlast value)", "FSF-0\ntrajectory\n(relative to last)", "Last-hour /\nlast-day\ndriver means", "Calendar\nat issue"]):
        F.box(x, 1.0, 2.1, 1.3, t, C["inp"], fs=7.8)
    F.box(5, 3.2, 8.4, 0.8, "Concatenate  (standardised)", C["enc"])
    for x in xs: up(F, x, 1.65, 2.8)
    F.box(5, 5.0, 6.2, 1.0, "Multi-output ridge: 96 weight vectors,\none closed-form solve", C["lin"]); up(F, 5, 3.6, 4.5)
    F.box(8.7, 6.9, 2.4, 1.0, "optional: LightGBM\non the residual\n(PPR+GB)", C["tree"], fs=7.6, dash=True)
    F.plus(5, 7.0); F.arr(5, 5.5, 5, 6.74); F.arr(7.5, 6.9, 5.26, 7.0, ls="--")
    F.box(5, 8.4, 3.6, 0.7, "+ last reading y(t0−1)", C["mix"]); F.arr(5, 7.26, 5, 8.05)
    F.box(5, 9.9, 4.2, 0.8, "Forecast  (96 steps)", C["out"]); F.arr(5, 8.75, 5, 9.5)
    F.note(5, 11.1, "variant, ridge strength, shrink chosen on validation days", fs=7.4); F.save("fig_PPR")

# ---------------- SigMem
def sigmem():
    F = Fig(); F.title("SigMem  (signature memory forecaster)")
    F.box(5, 0.7, 4.4, 0.9, "Look-back window\n(+ day of week of forecast day)", C["inp"])
    F.box(5, 2.4, 4.6, 1.0, "Remove level and scale\n(window → shape)", C["enc"]); up(F, 5, 1.15, 1.9)
    F.box(5, 4.1, 4.6, 1.0, "Multi-scale signature key\n(time, value path)", C["enc"]); up(F, 5, 2.9, 3.6)
    F.box(1.7, 6.6, 3.2, 1.7, "Memory\nreal futures of past windows\n(same time of day,\ngaps dropped)", C["mem"], fs=7.6)
    F.box(5.2, 6.6, 2.4, 1.2, "k nearest\nkeys\n(distance bins)", C["mem"], fs=7.8)
    F.box(8.3, 6.6, 2.6, 1.2, "Direct forecast\nclosed-form ridge", C["lin"], fs=7.8)
    F.line([5, 5], [4.6, 5.3]); F.line([1.7, 8.3], [5.3, 5.3]); F.arr(5.2, 5.3, 5.2, 6.0); F.arr(8.3, 5.3, 8.3, 6.0); F.arr(1.7, 5.3, 1.7, 5.75) if False else None
    F.arr(3.3, 6.6, 4.0, 6.6)
    F.box(4.1, 8.4, 3.4, 0.8, "Analog forecast\n(matched futures, rescaled)", C["mem"], fs=7.6); F.arr(5.2, 7.2, 4.6, 8.0)
    F.box(6.9, 9.5, 5.0, 0.8, "Confidence gate (per step, per match-distance bin)", C["gate"], fs=7.6)
    F.arr(4.1, 8.8, 5.4, 9.15); F.line([8.3, 8.3], [7.2, 9.5]); F.arr(8.3, 9.5, 9.4, 9.5) if False else None; F.arr(8.3, 7.2, 8.3, 9.1)
    F.box(5, 11.0, 4.6, 0.8, "Forecast (96 steps) + 10–90 % range", C["out"]); F.arr(6.9, 9.9, 5.6, 10.6)
    F.save("fig_SigMem")

# ---------------- LS-FSF
def lsfsf():
    F = Fig(); F.title("LS-FSF  (level–shape Fliess-signature forecaster)")
    F.box(5, 0.7, 4.6, 0.9, "Past data at midnight", C["inp"])
    F.group(2.6, 3.95, 4.6, 4.9); F.group(7.5, 3.95, 4.0, 4.9)
    F.box(2.6, 2.4, 3.8, 1.2, "Chen–Fliess expansion\n(FSF-0 design)", C["lin"]); F.box(2.6, 4.2, 3.8, 0.9, "Remove daily mean", C["enc"]); up(F, 2.6, 3.0, 3.75)
    F.box(2.6, 5.4, 3.0, 0.5, "shape  s(h), zero-mean", C["mix"], fs=7.6); up(F, 2.6, 4.65, 5.15)
    F.box(7.5, 2.4, 3.4, 1.2, "Level context\nhourly look-back, state z,\ndriver levels, calendar", C["enc"], fs=7.6)
    F.box(7.5, 4.2, 3.4, 0.9, "Ridge", C["lin"]); up(F, 7.5, 3.0, 3.75)
    F.box(7.5, 5.4, 3.0, 0.5, "level change  L̂", C["mix"], fs=7.6); up(F, 7.5, 4.65, 5.15)
    F.line([5, 5], [1.15, 1.4]); F.line([2.6, 7.5], [1.4, 1.4]); F.arr(2.6, 1.4, 2.6, 1.8); F.arr(7.5, 1.4, 7.5, 1.8)
    F.a.text(2.6, 6.1, "shape head", fontsize=8.2, ha="center", fontweight="bold"); F.a.text(7.5, 6.1, "level head", fontsize=8.2, ha="center", fontweight="bold")
    F.plus(5, 7.8); F.line([2.6, 2.6], [5.65, 7.8]); F.arr(2.6, 7.8, 4.74, 7.8); F.line([7.5, 7.5], [5.65, 7.8]); F.arr(7.5, 7.8, 5.26, 7.8)
    F.box(5, 9.2, 3.4, 0.7, "+ last reading y(t0−1)", C["mix"]); F.arr(5, 8.06, 5, 8.85)
    F.box(5, 10.6, 4.2, 0.8, "y(t0+h) = y(t0−1) + L̂ + s(h)", C["out"]); F.arr(5, 9.55, 5, 10.2)
    F.save("fig_LS-FSF")

# ---------------- FSF-Cell
def cell():
    F = Fig(); F.title("FSF-Cell")
    F.box(5, 0.6, 4.6, 0.8, "Past data at midnight", C["inp"])
    F.group(1.9, 4.4, 3.4, 5.4)
    F.box(1.9, 2.4, 2.9, 1.0, "Chen–Fliess expansion\n(FSF-0)", C["lin"], fs=7.6); F.box(1.9, 4.0, 2.9, 0.7, "zero-mean over the day", C["enc"], fs=7.6)
    up(F, 1.9, 2.9, 3.65); F.box(1.9, 5.3, 2.9, 0.6, "shape  s(h)    FSF level", C["mix"], fs=7.4); up(F, 1.9, 4.35, 5.0)
    F.a.text(1.9, 7.35, "shape head", fontsize=8, ha="center")
    F.group(6.9, 4.4, 5.8, 5.4)
    F.box(6.9, 2.1, 5.4, 1.5, "• hourly look-back (relative)   • state z, calendar\n• analog level (similar past days)\n• observer: yesterday’s FSF level error\n• hinge features max(0, x−q)", C["enc"], fs=7.2)
    F.box(6.9, 4.0, 5.4, 0.8, "One weighted ridge  (recency weights 0.5^(age/half-life))", C["lin"], fs=7.4); up(F, 6.9, 2.85, 3.6)
    F.box(6.9, 5.3, 3.0, 0.6, "level head  L̂", C["mix"], fs=7.6); up(F, 6.9, 4.4, 5.0)
    F.a.text(6.9, 7.35, "level head", fontsize=8, ha="center")
    F.line([5, 5], [1.0, 1.1]); F.line([1.9, 6.9], [1.1, 1.1]); F.arr(1.9, 1.1, 1.9, 1.9); F.arr(6.9, 1.1, 6.9, 1.35)
    F.box(5, 8.4, 5.2, 0.8, "level = λ·(last + L̂) + (1−λ)·FSF level", C["mix"], fs=7.6)
    F.line([6.9, 6.9], [5.6, 8.0]) if False else None; F.arr(6.9, 5.6, 6.4, 8.0); F.arr(2.4, 5.6, 3.8, 8.0)
    F.plus(5, 9.6); F.arr(5, 8.8, 5, 9.34); F.line([0.8, 0.8], [5.6, 9.6]) if False else None
    F.box(5, 10.7, 4.2, 0.7, "Forecast  y(t0+h) = level + s(h)", C["out"]); F.arr(5, 9.86, 5, 10.35)
    F.save("fig_FSF-Cell")

# ---------------- RA-FSF
def rafsf():
    F = Fig(w=7.4, h=9.2, Hh=13); F.title("RA-FSF  (relative-adaptive FSF)"); F.a.set_ylim(0, 12.6)
    F.box(5, 0.6, 5.2, 0.8, "Past data at midnight  (temperature, drivers, calendar)", C["inp"], fs=7.8)
    F.group(2.1, 4.1, 3.7, 4.9)
    F.box(2.1, 2.1, 3.2, 0.9, "State summary z\n+ signature Sʷ", C["enc"], fs=7.6); F.box(2.1, 3.6, 3.2, 0.9, "Ridge (shared\nby 96 steps)", C["lin"], fs=7.6); up(F, 2.1, 2.55, 3.15)
    F.box(2.1, 5.0, 3.2, 0.6, "base level + base shape", C["mix"], fs=7.4); up(F, 2.1, 4.05, 4.7)
    F.a.text(2.1, 6.75, "A  FSF base", fontsize=8.2, ha="center", fontweight="bold")
    F.group(7.2, 4.1, 5.1, 4.9)
    F.box(7.2, 2.1, 4.7, 0.9, "Relative features X\nlook-back, raw 15 min, drivers, calendar", C["enc"], fs=7.2)
    F.box(7.2, 3.6, 4.7, 0.9, "Weighted ridge, recency weights\n(learns level change and base-shape error)", C["lin"], fs=7.2); up(F, 7.2, 2.55, 3.15)
    F.box(7.2, 5.0, 3.9, 0.6, "level change  +  shape fix", C["mix"], fs=7.4); up(F, 7.2, 4.05, 4.7)
    F.a.text(7.2, 6.75, "B  learned corrections", fontsize=8.2, ha="center", fontweight="bold")
    F.line([5, 5], [1.0, 1.15]); F.line([2.1, 7.2], [1.15, 1.15]); F.arr(2.1, 1.15, 2.1, 1.65); F.arr(7.2, 1.15, 7.2, 1.65)
    F.box(5, 8.1, 5.8, 0.9, "Blend  λ·(last + level change) + (1−λ)·base level\n+ base shape + μ·shape fix", C["mix"], fs=7.4)
    F.arr(2.1, 5.3, 3.2, 7.65); F.arr(7.2, 5.3, 6.8, 7.65)
    F.box(5, 9.6, 4.6, 0.7, "Anchor: gap to last reading × e^(−h/τ)", C["gate"], fs=7.6); F.arr(5, 8.55, 5, 9.25)
    F.box(5, 10.9, 4.2, 0.7, "Forecast (96 steps)", C["out"]); F.arr(5, 9.95, 5, 10.55)
    F.box(9.0, 9.6, 1.9, 1.3, "Validation\ngate\n(≥1 % on ≥55 %\nof weeks)", C["tree"], fs=6.8, dash=True); F.arr(8.05, 9.6, 7.3, 9.6, ls="--")
    F.save("fig_RA-FSF")


# ======== v2 layouts (clean routing) ========
def fsf0():
    F = Fig(); F.title("FSF-0")
    F.box(2.6, 0.7, 3.4, 0.9, "Temperature history\ny(t0\u2212L \u2026 t0\u22121)", C["inp"])
    F.box(7.4, 0.7, 3.4, 0.9, "Time path of the day\n(t0 \u2026 t0+95)", C["inp"])
    F.box(2.6, 2.6, 3.4, 1.1, "State summary z(t0)\nlast value, recent means,\nrecent driver means", C["enc"])
    F.box(7.4, 2.6, 3.4, 1.1, "Iterated integrals S\u02b7\n(Chen\u2013Fliess signature,\nwords |w| \u2264 M)", C["enc"])
    up(F, 2.6, 1.15, 2.05); up(F, 7.4, 1.15, 2.05)
    F.box(5, 4.7, 6.2, 0.9, "Products  z\u2c7c \u00b7 S\u02b7(t0\u22121 \u2192 t0+h)", C["mix"])
    up(F, 2.6, 3.15, 4.25); up(F, 7.4, 3.15, 4.25)
    F.box(4.3, 6.4, 5.0, 0.9, "Linear map (ridge): one weight vector\nshared by all 96 steps", C["lin"]); up(F, 4.3, 5.15, 5.95)
    F.box(8.6, 6.4, 1.8, 0.9, "Daily\nFourier(t0+h)", C["enc"])
    F.plus(5, 7.9); F.arr(4.3, 6.85, 4.9, 7.7); F.arr(8.6, 6.85, 5.2, 7.85)
    F.box(5, 9.1, 3.6, 0.7, "+ last reading y(t0\u22121)", C["mix"]); F.arr(5, 8.16, 5, 8.75)
    F.box(5, 10.4, 4.4, 0.8, "Forecast  y(t0 \u2026 t0+95)\n96 steps of 15 min", C["out"]); F.arr(5, 9.45, 5, 10.0)
    F.note(5, 11.25, "closed form; no training run; seconds on a CPU"); F.save("fig_FSF-0")

def fsfobs():
    F = Fig(); F.title("FSF-Obs / FSF-GB  (physics backbone + learned observer)")
    F.box(5, 0.7, 4.4, 0.9, "Past data at midnight\n(temperature, drivers, calendar)", C["inp"])
    F.group(5, 2.9, 4.6, 2.1, "FSF-0"); up(F, 5, 1.15, 1.85)
    F.box(5, 2.9, 3.8, 1.2, "Chen\u2013Fliess signature model\n(ridge, 96 steps)", C["lin"])
    F.box(5, 4.9, 3.4, 0.7, "FSF-0 forecast  \u0177\u2080(h)", C["enc"]); up(F, 5, 3.95, 4.55)
    F.line([5, 5], [5.25, 5.7]); F.line([2.2, 7.0], [5.7, 5.7])
    F.box(2.2, 7.0, 3.0, 2.0, "Observer inputs\n\u0177\u2080 and state z\nFSF-0 error yesterday\nsame time of day\ntarget, drivers yesterday\nhorizon, calendar", C["inp"], fs=7.4)
    F.box(7.0, 7.0, 3.0, 1.2, "Gradient-boosted trees\npredict FSF-0 error\nat each horizon", C["tree"])
    F.arr(2.2, 5.7, 2.2, 6.0); F.arr(7.0, 5.7, 7.0, 6.4); F.arr(3.7, 7.0, 5.5, 7.0)
    F.box(7.0, 8.7, 1.8, 0.6, "\u00d7 shrink", C["gate"]); F.arr(7.0, 7.6, 7.0, 8.4)
    F.plus(5, 9.6); F.arr(7.0, 9.0, 5.2, 9.45)
    F.line([3.3, 0.35], [4.9, 4.9]); F.line([0.35, 0.35], [4.9, 9.6]); F.arr(0.35, 9.6, 4.74, 9.6)
    F.box(5, 10.65, 4.4, 0.8, "FSF-0 + shrink \u00b7 observer\n96 steps", C["out"]); F.arr(5, 9.86, 5, 10.25)
    F.note(5, 11.35, "FSF-Obs: observer on the error;  FSF-GB: trees on the residual", fs=7.2); F.save("fig_FSF-Obs_GB")

def sigmem():
    F = Fig(); F.title("SigMem  (signature memory forecaster)")
    F.box(5, 0.7, 4.4, 0.9, "Look-back window\n(+ day of week of forecast day)", C["inp"])
    F.box(5, 2.3, 4.6, 1.0, "Remove level and scale\n(window \u2192 shape)", C["enc"]); up(F, 5, 1.15, 1.8)
    F.box(5, 3.9, 4.6, 1.0, "Multi-scale signature key\n(time, value path)", C["enc"]); up(F, 5, 2.8, 3.4)
    F.line([5, 5], [4.4, 4.95]); F.line([5, 8.4], [4.95, 4.95])
    F.box(1.7, 6.3, 2.8, 1.5, "Memory: real futures\nof past windows\n(same time of day,\ngaps dropped)", C["mem"], fs=7.4)
    F.box(5, 6.3, 2.2, 1.2, "k nearest keys\n(match-distance\nbins)", C["mem"], fs=7.6)
    F.box(8.4, 6.3, 2.6, 1.2, "Direct forecast\nclosed-form ridge", C["lin"], fs=7.8)
    F.arr(5, 4.95, 5, 5.7); F.arr(8.4, 4.95, 8.4, 5.7); F.arr(3.1, 6.3, 3.9, 6.3)
    F.box(5, 8.0, 3.6, 0.8, "Analog forecast\n(matched futures, rescaled)", C["mem"], fs=7.6); up(F, 5, 6.9, 7.6)
    F.box(6.7, 9.5, 5.2, 0.8, "Confidence gate (per step, per match-distance bin)", C["gate"], fs=7.4)
    up(F, 5, 8.4, 9.1); up(F, 8.4, 6.9, 9.1)
    F.box(5, 10.9, 4.6, 0.8, "Forecast (96 steps) + 10\u201390 % range", C["out"]); up(F, 5, 9.9, 10.5)
    F.save("fig_SigMem")

def cell():
    F = Fig(); F.title("FSF-Cell")
    F.box(5, 0.5, 4.2, 0.7, "Past data at midnight", C["inp"])
    F.group(1.9, 3.7, 3.5, 4.8); F.group(7.0, 3.7, 5.6, 4.8)
    F.a.text(1.9, 5.8, "shape head", fontsize=8.2, ha="center", fontweight="bold"); F.a.text(8.6, 5.8, "level head", fontsize=8.2, ha="center", fontweight="bold")
    F.box(1.9, 2.0, 2.9, 1.0, "Chen\u2013Fliess expansion\n(FSF-0)", C["lin"], fs=7.6)
    F.box(1.9, 3.5, 2.9, 0.7, "zero-mean over the day", C["enc"], fs=7.6); up(F, 1.9, 2.5, 3.15)
    F.box(1.9, 4.9, 2.9, 0.7, "shape s(h)  |  FSF level", C["mix"], fs=7.4); up(F, 1.9, 3.85, 4.55)
    F.box(7.0, 2.1, 5.2, 1.4, "\u2022 hourly look-back (relative)   \u2022 state z, calendar\n\u2022 analog level (similar past days)\n\u2022 observer: yesterday\u2019s FSF level error\n\u2022 hinge features max(0, x\u2212q)", C["enc"], fs=7.2)
    F.box(7.0, 3.6, 5.2, 0.7, "One weighted ridge (recency weights 0.5^(age/half-life))", C["lin"], fs=7.3); up(F, 7.0, 2.8, 3.25)
    F.box(7.0, 4.9, 3.0, 0.7, "level change  L\u0302", C["mix"], fs=7.6); up(F, 7.0, 3.95, 4.55)
    F.line([5, 5], [0.85, 1.05]); F.line([1.9, 7.0], [1.05, 1.05]); F.arr(1.9, 1.05, 1.9, 1.5); F.arr(7.0, 1.05, 7.0, 1.4)
    F.box(5, 7.4, 5.6, 0.8, "level = \u03bb\u00b7(last + L\u0302) + (1\u2212\u03bb)\u00b7FSF level", C["mix"], fs=7.6)
    F.arr(2.6, 5.25, 3.4, 7.0); F.arr(7.0, 5.25, 6.6, 7.0)
    F.plus(5, 8.7); F.arr(5, 7.8, 5, 8.44)
    F.line([1.3, 1.3], [5.25, 8.7]); F.arr(1.3, 8.7, 4.74, 8.7)
    F.box(5, 10.0, 4.4, 0.7, "Forecast  y(t0+h) = level + s(h)", C["out"]); F.arr(5, 8.96, 5, 9.65)
    F.save("fig_FSF-Cell")

def rafsf():
    F = Fig(w=7.4, h=9.2, Hh=13); F.title("RA-FSF  (relative-adaptive FSF)"); F.a.set_ylim(0, 12.6)
    F.box(5, 0.6, 5.2, 0.8, "Past data at midnight  (temperature, drivers, calendar)", C["inp"], fs=7.8)
    F.group(2.1, 3.95, 3.7, 5.2); F.group(7.2, 3.95, 5.1, 5.2)
    F.a.text(2.1, 6.2, "A  FSF base", fontsize=8.2, ha="center", fontweight="bold"); F.a.text(7.2, 6.2, "B  learned corrections", fontsize=8.2, ha="center", fontweight="bold")
    F.box(2.1, 2.1, 3.2, 0.9, "State summary z\n+ signature S\u02b7", C["enc"], fs=7.6); F.box(2.1, 3.6, 3.2, 0.9, "Ridge (shared\nby 96 steps)", C["lin"], fs=7.6); up(F, 2.1, 2.55, 3.15)
    F.box(2.1, 5.0, 3.2, 0.6, "base level + base shape", C["mix"], fs=7.4); up(F, 2.1, 4.05, 4.7)
    F.box(7.2, 2.1, 4.7, 0.9, "Relative features X\nlook-back, raw 15 min, drivers, calendar", C["enc"], fs=7.2)
    F.box(7.2, 3.6, 4.7, 0.9, "Weighted ridge, recency weights\n(learns level change and base-shape error)", C["lin"], fs=7.2); up(F, 7.2, 2.55, 3.15)
    F.box(7.2, 5.0, 3.9, 0.6, "level change  +  shape fix", C["mix"], fs=7.4); up(F, 7.2, 4.05, 4.7)
    F.line([5, 5], [1.0, 1.15]); F.line([2.1, 7.2], [1.15, 1.15]); F.arr(2.1, 1.15, 2.1, 1.65); F.arr(7.2, 1.15, 7.2, 1.65)
    F.box(5, 8.0, 5.8, 0.9, "Blend  \u03bb\u00b7(last + level change) + (1\u2212\u03bb)\u00b7base level\n+ base shape + \u03bc\u00b7shape fix", C["mix"], fs=7.4)
    F.arr(2.1, 5.3, 3.2, 7.55); F.arr(7.2, 5.3, 6.8, 7.55)
    F.box(5, 9.5, 4.6, 0.7, "Anchor: gap to last reading \u00d7 e^(\u2212h/\u03c4)", C["gate"], fs=7.6); F.arr(5, 8.45, 5, 9.15)
    F.box(5, 10.8, 4.2, 0.7, "Forecast (96 steps)", C["out"]); F.arr(5, 9.85, 5, 10.45)
    F.box(9.0, 9.5, 1.9, 1.3, "Validation\ngate\n(\u22651 % on \u226555 %\nof weeks)", C["tree"], fs=6.8, dash=True); F.arr(8.05, 9.5, 7.3, 9.5, ls="--")
    F.save("fig_RA-FSF")

if __name__ == "__main__":
    for f in (fsf0, fsfobs, ppr, sigmem, lsfsf, cell, rafsf): f()
    print("done")
