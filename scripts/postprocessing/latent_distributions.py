"""
Sample of the latent value distributions from the main HCM, for the value
distributions figure (Fig. 3).

Takes N_DRAWS evenly spaced posterior draws of every respondent's latent
values and centres them on the pooled (both-country) mean in each draw,
exactly as the model does (theta multiplies eta_i - mean(eta)). Pooling
draws rather than per-respondent posterior means keeps the real spread of
values (posterior means are shrunk towards the centre).

Note: scalar invariance fails across countries
(scripts/analysis/measurement_invariance.R), so the figure describes each
country's own distribution and where predictions are evaluated; it is not a
test of cross-country differences in value levels.

Output: output/data/latent_values_sample.csv
        columns dim (lreco / galtan / ecol), country, value
"""
import numpy as np
import pandas as pd
import xarray as xr

try:
    idata_path     = snakemake.input.idata
    hcm_input_path = snakemake.input.hcm_input
    out_csv        = snakemake.output[0]
except NameError:
    idata_path     = "output/data/inference_main_hybrid_choice.nc"
    hcm_input_path = "data/hcm_input.csv"
    out_csv        = "output/data/latent_values_sample.csv"

N_DRAWS = 100
LATENTS = {"lreco": "lreco_latent", "galtan": "galtan_latent", "ecol": "socio_ecol_latent"}

post = xr.open_dataset(idata_path, group="posterior")[list(LATENTS.values())]
post = post.stack(sample=("chain", "draw"))
idx = np.linspace(0, post.sizes["sample"] - 1, N_DRAWS).round().astype(int)
post = post.isel(sample=idx).load()

country = (pd.read_csv(hcm_input_path, usecols=["id", "country"])
           .drop_duplicates("id").set_index("id")["country"]
           .loc[post["individual"].values].values)

frames = []
for dim, var in LATENTS.items():
    z = post[var] - post[var].mean("individual")          # (individual, sample)
    vals = z.transpose("individual", "sample").values
    frames.append(pd.DataFrame({
        "dim":     dim,
        "country": np.repeat(country, vals.shape[1]),
        "value":   vals.ravel().round(4),
    }))
out = pd.concat(frames, ignore_index=True)
out.to_csv(out_csv, index=False)
print(f"Saved {len(out):,} rows to {out_csv}")
