"""Monte Carlo light transport in layered, laterally infinite tissue (NumPy only)."""
import numpy as np


def fresnel(n1, n2, c1):
    """Unpolarised reflectance and transmitted cosine for incidence cosine c1."""
    s2 = n1 / n2 * np.sqrt(np.clip(1 - c1**2, 0, None))
    c2 = np.sqrt(np.clip(1 - s2**2, 0, None))
    rs = ((n1 * c1 - n2 * c2) / np.maximum(n1 * c1 + n2 * c2, 1e-300))**2
    rp = ((n1 * c2 - n2 * c1) / np.maximum(n1 * c2 + n2 * c1, 1e-300))**2
    return np.where(s2 >= 1, 1.0, 0.5 * (rs + rp)), c2


def simulate(layers, n_above=1.0, n_below=1.0, photons=100_000, seed=0,
             r_edges=None, w_min=1e-2):
    """Normally incident pencil beam on a stack of layers.

    layers: list of dicts with mua, mus (1/length), g, n, d (length; the last may be inf)
    Returns a dict: specular, diffuse reflectance Rd, transmittance T, absorbed fraction
    per layer A (they sum to 1), and Rr, the reflectance per unit area in the rings
    r_edges, for spatially resolved measurements.
    """
    rng = np.random.default_rng(seed)
    mua, mus, g, n, d = (np.array([float(l[k]) for l in layers]) for k in ("mua", "mus", "g", "n", "d"))
    mut, top = mua + mus, np.concatenate([[0], np.cumsum(d)])
    nn = np.concatenate([[n_above], n, [n_below]])
    rsp = ((n_above - n[0]) / (n_above + n[0]))**2
    A, Rd, T = np.zeros(len(n)), 0.0, 0.0
    Rr = None if r_edges is None else np.zeros(len(r_edges) - 1)
    N = photons
    x, y, z = np.zeros(N), np.zeros(N), np.zeros(N)
    ux, uy, uz = np.zeros(N), np.zeros(N), np.ones(N)
    w, lay = np.full(N, 1 - rsp), np.zeros(N, int)
    s = -np.log(1 - rng.random(N))                      # remaining optical path to the next event
    while len(w):
        up = uz < 0
        zb = np.where(up, top[lay], top[lay + 1])
        with np.errstate(divide="ignore", invalid="ignore"):
            db = np.where(np.abs(uz) > 1e-12, (zb - z) / uz, np.inf)
            step = np.where(mut[lay] > 0, s / mut[lay], np.inf)
        hit = db <= step
        l = np.where(hit, db, step)
        x, y = x + l * ux, y + l * uy
        z = np.where(hit, zb, z + l * uz)
        s = np.where(hit, s - np.where(hit, db, 0) * mut[lay], s)
        alive = np.ones(len(w), bool)

        i = np.flatnonzero(hit)
        if len(i):
            nxt = lay[i] + np.where(up[i], -1, 1)
            n1, n2 = nn[lay[i] + 1], nn[nxt + 1]
            R, c2 = fresnel(n1, n2, np.abs(uz[i]))
            refl = rng.random(len(i)) < R
            uz[i[refl]] *= -1
            j, m = i[~refl], nxt[~refl]
            ratio = (n1 / n2)[~refl]
            ux[j] *= ratio; uy[j] *= ratio
            uz[j] = np.sign(uz[j]) * c2[~refl]
            out_top, out_bot = m < 0, m >= len(n)
            Rd += w[j[out_top]].sum(); T += w[j[out_bot]].sum()
            if Rr is not None and out_top.any():
                k = j[out_top]
                Rr += np.histogram(np.hypot(x[k], y[k]), bins=r_edges, weights=w[k])[0]
            alive[j[out_top | out_bot]] = False
            inside = ~(out_top | out_bot)
            lay[j[inside]] = m[inside]

        i = np.flatnonzero(~hit)
        if len(i):
            L = lay[i]
            dw = w[i] * mua[L] / mut[L]
            np.add.at(A, L, dw)
            w[i] -= dw
            gi, u = g[L], rng.random(len(i))
            with np.errstate(divide="ignore", invalid="ignore"):
                f = (1 - gi**2) / (1 - gi + 2 * gi * u)
                ct = np.where(np.abs(gi) > 1e-6, (1 + gi**2 - f**2) / (2 * gi), 2 * u - 1)
            ct = np.clip(ct, -1, 1)
            st, ph = np.sqrt(1 - ct**2), 2 * np.pi * rng.random(len(i))
            cp, sp = np.cos(ph), np.sin(ph)
            a, b, c = ux[i], uy[i], uz[i]
            q = np.sqrt(np.clip(1 - c**2, 0, None))
            v = q < 1e-6
            qs = np.where(v, 1, q)
            ux[i] = np.where(v, st * cp, st * (a * c * cp - b * sp) / qs + a * ct)
            uy[i] = np.where(v, st * sp, st * (b * c * cp + a * sp) / qs + b * ct)
            uz[i] = np.where(v, np.sign(c) * ct, -st * cp * q + c * ct)
            s[i] = -np.log(1 - rng.random(len(i)))
            low = i[w[i] < w_min]                          # Russian roulette keeps the energy balance
            keep = rng.random(len(low)) < 0.1
            w[low[keep]] *= 10
            alive[low[~keep]] = False
        if not alive.all():
            x, y, z, ux, uy, uz, w, lay, s = (v[alive] for v in (x, y, z, ux, uy, uz, w, lay, s))
    out = dict(specular=rsp, Rd=Rd / N, T=T / N, A=A / N)
    if Rr is not None:
        r = np.asarray(r_edges, float)
        out["Rr"] = Rr / N / (np.pi * np.diff(r**2))
    return out


def melanin_mua(wavelength_nm, volume_fraction):
    """Epidermis absorption (1/mm): melanosomes 6.6e11*nm^-3.33 1/cm plus bloodless skin."""
    lam = np.asarray(wavelength_nm, float)
    base = 0.244 + 85.3 * np.exp(-(lam - 154) / 66.2)
    return (volume_fraction * 6.6e11 * lam**-3.33 + (1 - volume_fraction) * base) / 10


def skin_musp(wavelength_nm, a=46.0, b=1.421):
    """Reduced scattering (1/mm): a*(nm/500)^-b, a in 1/cm (average skin)."""
    return a * (np.asarray(wavelength_nm, float) / 500)**-b / 10
