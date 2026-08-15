"""Generate the four Option-B designed factor+sparse PDE operator benchmarks.

Design (following the four-test-case document): every branch input is
factor(low-rank, low-wavenumber Fourier modes) + sparse localized bumps that
strongly influence the PDE response, plus (case 1) redundant channels.
No tanh on the factor part, so the branch covariance stays genuinely low-rank.

Cases (all on [0,1]^2, 64x64, periodic unless stated, 100 samples, 60/10/20/10):
  1 dar_hotspot : reaction-diffusion-advection, hot spots boost local reaction
                  branch = [a, logkap, rho, r1, r2] fields + scalars b1,b2
  2 nse_sv      : NSE, stream function = low-mode factors + sparse vortices
                  branch = [u0, v0] + nu ; target terminal u
  3 darcy_inc   : -div(a grad u) = 1, Dirichlet; log a = KL(8 modes) + inclusions
                  branch = [log a] ; target u
  4 wave_sc     : wave eq, slowness^2 = smooth factors + sparse scatterers
                  branch = [m] ; target time-integrated u^2 from a fixed pulse

Each sample stores init_value (stacked branch fields), last_value (target),
scalars, sparse_mask (ground truth, never in branch), nx, ny, pde_name.
Branch/output spectra are computed and written to results/optionB/diagnostics.json
BEFORE any training (pre-registration record).
"""

import json
import math
import os

import numpy as np

N = 64
NSAMP = 100
SPLITS = [("train", 60), ("tune", 10), ("calib", 20), ("test", 10)]
OUTROOT = ".."
DIAG_PATH = "results/optionB/diagnostics.json"

xs = (np.arange(N) + 0.5) / N
XX, YY = np.meshgrid(xs, xs, indexing="ij")


def factor_basis(r0=6):
    """Low-wavenumber separable Fourier modes, unit max amplitude."""
    modes = [(1, 0, 0, 0), (0, 1, 0, 0), (1, 1, 0, 0),
             (1, 0, 1, 0), (0, 1, 0, 1), (1, 1, 1, 1),
             (2, 0, 0, 0), (0, 2, 0, 0)][:r0]
    basis = []
    for kx, ky, px, py in modes:
        fx = np.cos(2 * np.pi * kx * XX + px * np.pi / 2) if kx else 1.0
        fy = np.cos(2 * np.pi * ky * YY + py * np.pi / 2) if ky else 1.0
        b = fx * fy if not np.isscalar(fx * fy) else np.full((N, N), fx * fy)
        basis.append(b / np.max(np.abs(b)))
    return np.stack(basis)  # (r0, N, N)


def gauss_bump(c, sig):
    d2 = (XX - c[0]) ** 2 + (YY - c[1]) ** 2
    return np.exp(-d2 / (2 * sig ** 2))


def disk(c, r):
    return (((XX - c[0]) ** 2 + (YY - c[1]) ** 2) <= r ** 2).astype(np.float64)


def fixed_sites(rng, n_sites=10):
    """Jittered-grid fixed site locations shared by all samples of a dataset."""
    gx = np.linspace(0.2, 0.8, 4)
    pts = np.array([(a, b) for a in gx for b in gx])
    pts = pts[rng.permutation(len(pts))[:n_sites]]
    return pts + rng.uniform(-0.04, 0.04, size=pts.shape)


def texture(rng, rank=25, scale=0.3):
    """Moderate-rank smooth random texture (nuisance, PDE-irrelevant)."""
    t = np.zeros((N, N))
    for _ in range(rank):
        kx_, ky_ = rng.integers(1, 7, size=2)
        ph1, ph2 = rng.uniform(0, 2 * np.pi, size=2)
        t += rng.normal() * np.cos(2 * np.pi * kx_ * XX + ph1)             * np.cos(2 * np.pi * ky_ * YY + ph2)
    return scale * t / max(np.abs(t).max(), 1e-9)


def spectrum_stats(M):
    """M: (n, d) rows = samples. Returns erank, PR, k90/95/99 of covariance."""
    Mc = M - M.mean(0, keepdims=True)
    G = Mc @ Mc.T / M.shape[1]
    lam = np.maximum(np.linalg.eigvalsh(G), 0)[::-1]
    lam = lam[lam > 1e-12 * lam[0]] if lam[0] > 0 else lam
    p = lam / lam.sum()
    erank = float(np.exp(-(p * np.log(p + 1e-300)).sum()))
    pr = float(lam.sum() ** 2 / (lam ** 2).sum())
    cum = np.cumsum(p)
    ks = {f"k{q}": int(np.searchsorted(cum, q / 100) + 1) for q in (90, 95, 99)}
    return dict(erank=round(erank, 2), pr=round(pr, 2), **ks)


# ---------------------------------------------------------------- case 1: DAR
def gen_dar_hotspot(rng):
    r0 = 8
    PHI = factor_basis(r0)
    Cmix = rng.normal(size=(2, r0)) / math.sqrt(r0)  # redundant channel mixing
    sites = fixed_sites(rng)
    dt, steps = 5.0e-4, 400  # T = 0.2
    dx = 1.0 / N
    recs = []
    for i in range(NSAMP):
        f = rng.uniform(-1, 1, r0)
        F = np.tensordot(f, PHI, axes=1) / math.sqrt(r0)
        K = rng.integers(3, 7)
        centers = sites[rng.permutation(len(sites))[:K]]
        a = 0.5 + 0.3 * F
        logk = math.log(0.02) + 0.7 * F
        rho = 0.5 + 0.3 * F
        mask = np.zeros((N, N))
        for c in centers:
            s_ = rng.choice([-1, 1])
            a += s_ * rng.uniform(0.1, 0.2) * gauss_bump(c, 0.03)
            logk += s_ * rng.uniform(0.3, 0.5) * gauss_bump(c, 0.03)
            d = disk(c, 0.075)
            rho += rng.uniform(4, 6) * d
            mask = np.maximum(mask, d)
        kap = np.clip(np.exp(logk), 0.005, 0.06)
        rho = np.clip(rho, 0.5, 10.0)
        b = np.array([0.1 + 0.05 * f[0], -0.05 + 0.05 * f[1]])
        assert dt < dx * dx / (4 * kap.max()), "diffusion CFL"
        assert abs(b).max() * dt / dx < 0.1, "advection CFL"
        r1 = np.tensordot(Cmix[0] * f, PHI, axes=1) + 0.02 * rng.normal(size=(N, N))
        r2 = np.tensordot(Cmix[1] * f, PHI, axes=1) + 0.02 * rng.normal(size=(N, N))
        s = np.clip(a, 0.05, 0.95)
        s0 = s.copy()
        for _ in range(steps):
            l_ = (np.roll(kap * (np.roll(s, -1, 0) - s), 0, 0)
                  - kap * (s - np.roll(s, 1, 0))) / dx ** 2
            l2 = (kap * (np.roll(s, -1, 1) - s)
                  - kap * (s - np.roll(s, 1, 1))) / dx ** 2
            sx = (s - np.roll(s, 1, 0)) / dx if b[0] >= 0 else (np.roll(s, -1, 0) - s) / dx
            sy = (s - np.roll(s, 1, 1)) / dx if b[1] >= 0 else (np.roll(s, -1, 1) - s) / dx
            s = s + dt * (l_ + l2 - b[0] * sx - b[1] * sy + rho * s * (1 - s))
            s = np.clip(s, -0.2, 1.2)
        branch = np.concatenate([a.ravel(), logk.ravel(), rho.ravel(),
                                 r1.ravel(), r2.ravel()]).astype(np.float32)
        recs.append(dict(init_value=branch,
                         last_value=(s - s0).astype(np.float32).ravel(),
                         b1=b[0], b2=b[1], sparse_mask=mask.astype(np.float32).ravel()))
    return recs, "dar_hotspot"


# ---------------------------------------------------------------- case 2: NSE
def _nse_ops():
    klin = 2 * np.pi * np.fft.fftfreq(N, d=1.0 / N)
    kx, ky = np.meshgrid(klin, klin, indexing="ij")
    k2 = kx ** 2 + ky ** 2
    k2inv = np.where(k2 > 0, 1.0 / np.maximum(k2, 1e-12), 0.0)
    kmax = np.abs(klin).max()
    dealias = (np.abs(kx) < 2 / 3 * kmax) & (np.abs(ky) < 2 / 3 * kmax)
    return kx, ky, k2, k2inv, dealias


def gen_nse_sv(rng):
    r0 = 6
    PHI = factor_basis(r0)
    sites = fixed_sites(rng)
    kx, ky, k2, k2inv, dealias = _nse_ops()
    dt, steps = 5.0e-4, 200  # T = 0.1
    recs = []

    def dx_(fh):
        return np.real(np.fft.ifft2(1j * kx * fh))

    def dy_(fh):
        return np.real(np.fft.ifft2(1j * ky * fh))

    for i in range(NSAMP):
        f = rng.uniform(-1, 1, r0)
        psi = 0.15 * np.tensordot(f, PHI, axes=1)
        K = rng.integers(3, 7)
        centers = sites[rng.permutation(len(sites))[:K]]
        mask = np.zeros((N, N))
        for c in centers:
            amp = rng.choice([-1, 1]) * rng.uniform(0.10, 0.16)
            psi = psi + amp * gauss_bump(c, 0.04)
            mask = np.maximum(mask, disk(c, 0.06))
        ph = np.fft.fft2(psi)
        u = dy_(ph)
        v = -dx_(ph)
        nu = rng.uniform(0.01, 0.05)
        assert np.abs(u).max() * dt * N < 0.5 and np.abs(v).max() * dt * N < 0.5, "CFL"
        u0, v0 = u.copy(), v.copy()
        for _ in range(steps):
            uh, vh = np.fft.fft2(u), np.fft.fft2(v)
            adv_u = u * dx_(uh) + v * dy_(uh)
            adv_v = u * dx_(vh) + v * dy_(vh)
            u = u - dt * np.real(np.fft.ifft2(np.fft.fft2(adv_u) * dealias))
            v = v - dt * np.real(np.fft.ifft2(np.fft.fft2(adv_v) * dealias))
            div_h = 1j * kx * np.fft.fft2(u) + 1j * ky * np.fft.fft2(v)
            p_h = -div_h * k2inv
            u = u - np.real(np.fft.ifft2(1j * kx * p_h))
            v = v - np.real(np.fft.ifft2(1j * ky * p_h))
            u = np.real(np.fft.ifft2(np.fft.fft2(u) / (1 + dt * nu * k2)))
            v = np.real(np.fft.ifft2(np.fft.fft2(v) / (1 + dt * nu * k2)))
        branch = np.concatenate([u0.ravel(), v0.ravel()]).astype(np.float32)
        recs.append(dict(init_value=branch, last_value=u.astype(np.float32).ravel(),
                         coefficient=nu, sparse_mask=mask.astype(np.float32).ravel()))
    return recs, "nse_sparse_vortex"


# --------------------------------------------------------------- case 3: Darcy
def gen_darcy_inc(rng):
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla
    r0 = 8
    PHI = factor_basis(r0)
    lam = np.exp(-0.5 * np.arange(r0))  # decaying KL weights
    sites = fixed_sites(rng)
    recs = []
    n_in = N - 2
    for i in range(NSAMP):
        f = rng.normal(size=r0)
        g = np.tensordot(f * np.sqrt(lam), PHI, axes=1) * 0.8
        K = rng.integers(3, 7)
        centers = sites[rng.permutation(len(sites))[:K]]
        mask = np.zeros((N, N))
        for c in centers:
            g += rng.choice([-1, 1]) * rng.uniform(1.2, 1.8) * disk(c, 0.045)
            mask = np.maximum(mask, disk(c, 0.045))
        g = np.clip(g, -3, 3)
        a = np.exp(g)
        # 5-point FD, harmonic-mean transmissibility, Dirichlet u=0
        def hmean(a1, a2):
            return 2 * a1 * a2 / (a1 + a2)
        aE = hmean(a[1:-1, 1:-1], a[2:, 1:-1])
        aW = hmean(a[1:-1, 1:-1], a[:-2, 1:-1])
        aN_ = hmean(a[1:-1, 1:-1], a[1:-1, 2:])
        aS = hmean(a[1:-1, 1:-1], a[1:-1, :-2])
        h2 = (1.0 / N) ** 2
        diag = (aE + aW + aN_ + aS).ravel() / h2
        idx = np.arange(n_in * n_in).reshape(n_in, n_in)
        rows, cols, vals = [list(np.arange(n_in * n_in))], [list(np.arange(n_in * n_in))], [list(diag)]
        for (sh, coef) in [((1, 0), aE), ((-1, 0), aW), ((0, 1), aN_), ((0, -1), aS)]:
            src = idx[max(0, -sh[0]):n_in - max(0, sh[0]), max(0, -sh[1]):n_in - max(0, sh[1])]
            dst = idx[max(0, sh[0]):n_in - max(0, -sh[0]), max(0, sh[1]):n_in - max(0, -sh[1])]
            cf = coef[max(0, -sh[0]):n_in - max(0, sh[0]), max(0, -sh[1]):n_in - max(0, sh[1])]
            rows.append(list(src.ravel())); cols.append(list(dst.ravel()))
            vals.append(list(-cf.ravel() / h2))
        A = sp.csr_matrix((np.concatenate(vals),
                           (np.concatenate(rows), np.concatenate(cols))),
                          shape=(n_in * n_in, n_in * n_in))
        u_in = spla.spsolve(A, np.ones(n_in * n_in))
        u = np.zeros((N, N)); u[1:-1, 1:-1] = u_in.reshape(n_in, n_in)
        recs.append(dict(init_value=g.astype(np.float32).ravel(),
                         last_value=u.astype(np.float32).ravel(),
                         sparse_mask=mask.astype(np.float32).ravel()))
    return recs, "darcy_inclusion"


# ---------------------------------------------------------------- case 4: wave
def gen_wave_sc(rng):
    r0 = 6
    PHI = factor_basis(r0)
    dt, steps = 4.0e-3, 100  # T = 0.4
    dx = 1.0 / N
    pulse = np.exp(-((XX - 0.5) ** 2 + (YY - 0.5) ** 2) / (2 * 0.05 ** 2))
    sites = fixed_sites(rng)
    recs = []
    for i in range(NSAMP):
        f = rng.uniform(-1, 1, r0)
        m = 1.0 + 0.35 * np.tensordot(f, PHI, axes=1) / math.sqrt(r0)
        K = rng.integers(3, 7)
        centers = sites[rng.permutation(len(sites))[:K]]
        mask = np.zeros((N, N))
        for c in centers:
            m += rng.uniform(0.35, 0.6) * disk(c, 0.05)
            mask = np.maximum(mask, disk(c, 0.05))
        c2 = 1.0 / m
        cmax = math.sqrt(c2.max())
        assert cmax * dt / dx < 1 / math.sqrt(2), "wave CFL"
        u, up = pulse.copy(), pulse.copy()  # u_t(0)=0 -> u^{-1}=u^{0}
        energy = np.zeros((N, N))
        for _ in range(steps):
            lap = (np.roll(u, 1, 0) + np.roll(u, -1, 0) + np.roll(u, 1, 1)
                   + np.roll(u, -1, 1) - 4 * u) / dx ** 2
            un = 2 * u - up + dt ** 2 * c2 * lap
            up, u = u, un
            energy += dt * u ** 2
        recs.append(dict(init_value=m.astype(np.float32).ravel(),
                         last_value=energy.astype(np.float32).ravel(),
                         terminal_u=u.astype(np.float32).ravel(),
                         sparse_mask=mask.astype(np.float32).ravel()))
    return recs, "wave_scatterer"


def save_case(recs, name, outdir):
    os.makedirs(outdir, exist_ok=True)
    i = 0
    for split, cnt in SPLITS:
        sd = os.path.join(outdir, split)
        os.makedirs(sd, exist_ok=True)
        for j in range(cnt):
            r = recs[i]
            np.savez(os.path.join(sd, f"{name}_{split}_{j:03d}.npz"),
                     nx=np.int64(N), ny=np.int64(N), pde_name=name, **r)
            i += 1
    branch = np.stack([r["init_value"] for r in recs])
    out = np.stack([r["last_value"] for r in recs])
    d = {"branch_dim": int(branch.shape[1]),
         "branch": spectrum_stats(branch), "output": spectrum_stats(out)}
    print(f"[{name}] p={d['branch_dim']} branch={d['branch']} output={d['output']}",
          flush=True)
    return d


if __name__ == "__main__":
    os.makedirs(os.path.dirname(DIAG_PATH), exist_ok=True)
    diags = {"declared_prediction":
             "All four cases are designed factor+sparse branches; "
             "full FAST is predicted to beat plain and PCA on each "
             "(declared before any training).",
             "cases": {}}
    for gen, seed, outdir in [
            (gen_dar_hotspot, 11, f"{OUTROOT}/optB_dar_hotspot_60_10_20_10"),
            (gen_nse_sv, 22, f"{OUTROOT}/optB_nse_sv_60_10_20_10"),
            (gen_darcy_inc, 33, f"{OUTROOT}/optB_darcy_inc_60_10_20_10"),
            (gen_wave_sc, 44, f"{OUTROOT}/optB_wave_sc_60_10_20_10")]:
        rng = np.random.default_rng(seed)
        recs, name = gen(rng)
        diags["cases"][name] = save_case(recs, name, outdir)
        diags["cases"][name]["dir"] = outdir
    json.dump(diags, open(DIAG_PATH, "w"), indent=2)
    print("diagnostics ->", DIAG_PATH, flush=True)
