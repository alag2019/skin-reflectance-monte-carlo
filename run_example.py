"""Diffuse reflectance spectrum of two-layer skin for four melanin levels."""
import csv
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from skinmc import melanin_mua, simulate, skin_musp

WL, MEL = np.arange(450, 851, 100), (0.02, 0.10, 0.20, 0.40)
MUA_DERMIS = 0.05            # 1/mm, wavelength independent here: replace by your own blood spectrum


def one(job):
    lam, m = job
    mus = float(skin_musp(lam)) / (1 - 0.9)
    skin = [dict(mua=float(melanin_mua(lam, m)), mus=mus, g=0.9, n=1.4, d=0.06),
            dict(mua=MUA_DERMIS, mus=mus, g=0.9, n=1.4, d=np.inf)]
    r = simulate(skin, photons=10_000, seed=1)
    return r["specular"] + r["Rd"]


if __name__ == "__main__":
    jobs = [(w, m) for m in MEL for w in WL]
    with ProcessPoolExecutor(max_workers=4) as ex:
        R = np.array(list(ex.map(one, jobs))).reshape(len(MEL), len(WL))
    with open("reflectance.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["wavelength_nm"] + [f"melanin_{m:.2f}" for m in MEL])
        w.writerows([int(l)] + [f"{v:.4f}" for v in R[:, i]] for i, l in enumerate(WL))
    print("total reflectance (rows: melanosome volume fraction)\n nm  " + " ".join(f"{l:6d}" for l in WL))
    for m, row in zip(MEL, R):
        print(f"{m:4.2f} " + " ".join(f"{v:6.3f}" for v in row))
    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        for m, row in zip(MEL, R):
            plt.plot(WL, row, "o-", label=f"melanosomes {100*m:.0f} %")
        plt.xlabel("wavelength (nm)"); plt.ylabel("reflectance"); plt.legend(); plt.grid(); plt.savefig("example.png", dpi=150)
    except ImportError:
        print("matplotlib not installed: numbers are in reflectance.csv")
