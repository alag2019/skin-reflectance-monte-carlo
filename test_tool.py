"""Checks against published values and exact limits."""
import numpy as np
from skinmc import simulate

# Slab, matched index, albedo 0.9, g = 0.75, optical thickness 2 (van de Hulst 1980)
r = simulate([dict(mua=1, mus=9, g=0.75, n=1, d=0.2)], photons=200_000)
assert abs(r["Rd"] - 0.09739) < 0.002 and abs(r["T"] - 0.66096) < 0.003, r
assert abs(r["specular"] + r["Rd"] + r["T"] + r["A"].sum() - 1) < 0.002, "energy"
# Semi-infinite, isotropic scattering, albedo 0.9, n = 1.5: total reflectance 0.2600 (Giovanelli 1955)
r = simulate([dict(mua=1, mus=9, g=0.0, n=1.5, d=np.inf)], photons=100_000)
assert abs(r["specular"] + r["Rd"] - 0.2600) < 0.005, r
# Pure absorber: Beer-Lambert through two layers
r = simulate([dict(mua=1, mus=0, g=0, n=1, d=0.5), dict(mua=2, mus=0, g=0, n=1, d=0.3)], photons=20_000)
assert abs(r["T"] - np.exp(-1.1)) < 0.012 and r["Rd"] == 0, r
# Splitting a layer in two must not matter; rings add up to Rd
e = np.linspace(0, 50, 101)
L = dict(mua=0.5, mus=10, g=0.8, n=1.4, d=0.4)
a = simulate([L], photons=100_000, r_edges=e)
b = simulate([dict(L, d=0.1), dict(L, d=0.3)], photons=100_000, seed=1)
assert abs(a["Rd"] - b["Rd"]) < 0.006 and abs(a["T"] - b["T"]) < 0.006, (a, b)
assert abs((a["Rr"] * np.pi * np.diff(e**2)).sum() - a["Rd"]) < 1e-9
print("PASS skin-reflectance-monte-carlo")
