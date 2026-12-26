# Monte Carlo reflectance of layered skin

Predict the diffuse reflectance of layered tissue, for example skin with different melanin content.

## Background

Skin scatters light many times before it returns. The Monte Carlo method follows many photon packets through random scattering, absorption and internal reflection. The results serve as training data or as a check of simpler formulas.

## Requirements

- Python 3.9 or newer with NumPy (tested with Python 3.12.10). matplotlib is optional and only draws the figure. No MATLAB.

## How to run

Open a terminal in this folder and type:

```
python test_tool.py
python run_example.py
```

`python run_example.py` writes `reflectance.csv` for four melanin levels, and a figure if matplotlib is installed.

## Files

| File | Content |
|---|---|
| `reflectance.csv` | table made by the example |
| `run_example.py` | example |
| `skinmc.py` | Monte Carlo light transport in layered, laterally infinite tissue (NumPy only). |
| `test_tool.py` | automatic checks |

## Functions: inputs and outputs

```text
fresnel(n1, n2, c1)
    Unpolarised reflectance and transmitted cosine for incidence cosine c1.

simulate(layers, n_above=1.0, n_below=1.0, photons=100000, seed=0, r_edges=None, w_min=0.01)
    Normally incident pencil beam on a stack of layers.
    
    layers: list of dicts with mua, mus (1/length), g, n, d (length; the last may be inf)
    Returns a dict: specular, diffuse reflectance Rd, transmittance T, absorbed fraction
    per layer A (they sum to 1), and Rr, the reflectance per unit area in the rings
    r_edges, for spatially resolved measurements.

melanin_mua(wavelength_nm, volume_fraction)
    Epidermis absorption (1/mm): melanosomes 6.6e11*nm^-3.33 1/cm plus bloodless skin.

skin_musp(wavelength_nm, a=46.0, b=1.421)
    Reduced scattering (1/mm): a*(nm/500)^-b, a in 1/cm (average skin).
```

## Checks

Published reference values of van de Hulst (1980) and Giovanelli (1955); Beer-Lambert law; energy balance; layer splitting.

## Limits

Flat, sideways-infinite layers and a perpendicular pencil beam. The dermis absorption is one constant: replace it with a blood spectrum before comparing with measurements. Random noise falls with the square root of the photon number.

## Origin

- Author: G. Alagappan
- Original codes: 2026-02-24 to 2026-10-08
- Rewritten, documented and tested as a stand-alone tool in December 2026.

## Authors and dates

Author: G. Alagappan. Original codes 2026-02-24 to 2026-10-08; rewritten or packaged in December 2026.

## Please cite

No paper was found that describes exactly this code. If you use it, please cite this repository and, where it fits, the related work:

- Z. Y. Xu, S. A. Low, R. Anjana, M. Olivo, and G. Alagappan, "In-silico models of Skin – A Review", Nature Computational Science (to be submitted).

## Licence

No licence has been chosen yet. Please ask the author before you reuse or redistribute this code.
