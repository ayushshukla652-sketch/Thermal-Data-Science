"""RSMix-family architecture diagrams (same style as make_arch_figs.py). Vector PDF/SVG + PNG."""
import matplotlib
matplotlib.use("Agg")
from make_arch_figs import Fig, C, up


def title(F, t, W):
    F.a.text(W / 2, 11.75, t, fontsize=11, ha="center", va="center", fontweight="bold")


def rsmix_fig(name, ttl, experts, wtxt, notes=None):
    W = 12
    F = Fig(w=8.8, h=8.8, W=W)
    title(F, ttl, W)
    cx = W / 2
    F.box(cx - 2.2, 0.6, 4.2, 0.8, "History window y (L steps)\n(look-back 1 ... 7 days)", C["inp"], fs=7.8)
    F.box(cx + 3.0, 0.6, 3.4, 0.8, "Drivers x, fx\n(past only)", C["inp"], fs=7.8)
    F.box(cx - 2.2, 2.0, 4.6, 0.7, "Instance normalisation (RevIN)", C["enc"], fs=7.8)
    F.arr(cx - 2.2, 1.0, cx - 2.2, 1.65)
    n = len(experts)
    xs = [1.5 + i * (W - 3.0) / (n - 1) for i in range(n)]
    bw = min(2.5, (W - 3.0) / (n - 1) - 0.3)
    F.line([cx - 2.2, cx - 2.2], [2.35, 2.95])
    F.line([xs[0], xs[-1]], [2.95, 2.95])
    for x, (t, c) in zip(xs, experts):
        F.box(x, 4.2, bw, 1.8, t, C[c], fs=7.2)
        F.arr(x, 2.95, x, 3.3)
    F.box(cx, 6.2, 9.8, 0.8, wtxt, C["mix"], fs=7.6)
    for x in xs:
        F.arr(x, 5.1, x, 5.8)
    F.plus(cx, 7.4, "Σ")
    F.arr(cx, 6.6, cx, 7.14)
    F.box(cx, 8.7, 6.6, 0.9, "Median forecast + quantile head\nP10 / P50 / P90 (non-crossing, pinball loss)", C["lin"], fs=7.6)
    F.arr(cx, 7.66, cx, 8.25)
    F.box(cx + 4.3, 7.4, 2.3, 0.8, "Spread head\n(MLP on summary)", C["enc"], fs=7.2)
    F.arr(cx + 4.3, 7.8, cx + 2.4, 8.5)
    F.box(cx, 10.0, 6.6, 0.7, "Inverse RevIN: forecast (96 steps) + bands", C["out"], fs=7.8)
    F.arr(cx, 9.15, cx, 9.65)
    F.note(cx + 3.0, 1.45, "drivers enter the PRS expert", fs=6.8)
    if notes:
        F.note(cx, 11.3, notes, fs=7.2)
    F.save(name)


def family():
    lin = ("Linear experts\nlook-backs 1, 2, 4, 7 d,\neach with its own\ninstance norm", "mix")
    sn = ("Seasonal-naive\n(repeat yesterday,\nno parameters)", "gate")
    prs = ("PRS physics expert\n(relaxation spectrum,\nsee PRS panel)", "lin")
    prs_g = ("PRS physics expert\nwith soft guard\n4 sd * tanh(. / 4 sd)", "lin")
    rsmix_fig("fig_RSMix-uniform", "RSMix-uniform", [lin, sn, prs],
              "Equal weights 1/K over the experts (no learned router)",
              "main RSMix model; the learned-router version is the ablation RSMix")
    rsmix_fig("fig_RSMix-H", "RSMix-H  (horizon-weighted, guarded)", [lin, sn, prs_g],
              "One learned weight per expert and forecast step: softmax over experts, shared by all windows",
              "physics can lead the first hours, patterns later")
    rsmix_fig("fig_RSMix-F", "RSMix-F  (with Fourier expert)",
              [lin, sn, prs, ("Fourier expert\n(closed-form harmonic\nfit, daily + weekly)", "enc")],
              "Equal weights 1/K over the experts")
    rsmix_fig("fig_RSMix-CPL", "RSMix-CPL  (changepoint-posterior level)",
              [lin, sn, prs_g, ("Level expert\none-change posterior\nover run length;\nflat forecast at level", "mem")],
              "w(e,h) = softmax_e( hw[e,h] + cw[e,h] * p_recent ),  p_recent = P(change in last 96 steps or fewer)",
              "after a detected level change, weight can shift to the level expert")


def prs():
    F = Fig(w=7.4, h=8.8)
    F.title("PRS  (passive relaxation-spectrum expert)")
    F.box(2.6, 0.7, 3.8, 0.9, "History window y\n(normalised)", C["inp"])
    F.box(7.4, 0.7, 3.8, 0.9, "Drivers u(t) and\nfuture steps v (past only)", C["inp"])
    F.box(5, 2.5, 8.2, 0.9, "Hyper-network (small MLP on window summary and driver means)", C["enc"], fs=7.6)
    F.arr(2.6, 1.15, 3.3, 2.05)
    F.arr(7.4, 1.15, 6.7, 2.05)
    xs = [1.4, 3.3, 5.2, 7.1, 8.9]
    labels = ["spectrum pi\n(simplex)", "equilibrium\ne", "driver gains\nbeta", "seasonal\ngain gamma", "rates lambda\n(fixed grid)"]
    for x, t in zip(xs, labels):
        F.box(x, 4.2, 1.7, 0.9, t, C["mix"], fs=7.2)
        F.arr(x, 2.95, x, 3.75)
    F.box(5, 6.1, 8.8, 1.1, "R(h) = sum_g pi_g exp(-lambda_g h)   (positive mixture of decaying exponentials)\nG(h) = 1 - R(h) step response;   S(h) = sum_g rho_g exp(-lambda_g h)", C["lin"], fs=7.2)
    for x in xs:
        F.arr(x, 4.65, x, 5.55)
    F.box(5, 7.8, 8.8, 0.9, "y(t+h) = e + R(h) (y_t - e) + sum_tau G(h-tau+1) v(tau) + gamma S(h) cycle[h mod P]", C["mix"], fs=7.2)
    F.arr(5, 6.65, 5, 7.35)
    F.box(5, 9.3, 5.4, 0.7, "Physics forecast (stable, no overshoot)", C["out"])
    F.arr(5, 8.25, 5, 8.95)
    F.note(5, 10.5, "completely monotone relaxation (Bernstein): passive system, superposition in the drivers", fs=7.0)
    F.save("fig_PRS-only")


if __name__ == "__main__":
    family()
    prs()
    print("done")
