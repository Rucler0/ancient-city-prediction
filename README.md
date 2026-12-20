# Where are the lost cities? Predicting ancient settlement locations in the Aegean

**Work in progress.** This project models *where Greek and Roman people chose to
build their towns* and uses that model to point at places where undiscovered or
unlocated ancient settlements are likely to be.

![Greek and Roman settlements in the study area](reports/figures/01_settlements_map.png)

## Study design

| Choice | Value | Why |
|---|---|---|
| Period | Archaic to Late Antique (about 750 BC to AD 640) | One coherent settlement logic. A Hittite or Neolithic site follows different rules. |
| Region | Greece and western Anatolia (Turkey west of 31° E) | Densely documented pilot area. Can be extended later. |
| Places | Settlements with a known location | Pleiades has no "city" flag, so every settlement is kept and the larger towns of the Barrington Atlas (`dare:major=1`) are flagged as `is_major`. |

Current data: **2,253 settlements**, of which **302 major cities**, over 320,717 km².
The model's target is the 302 major cities. All settlements serve as a
second, larger target for comparison.

## Plan

1. **Sites**: clean the Pleiades gazetteer (done, `src/sites.py`).
2. **Landscape layers** on a 1 km grid (done, `src/landscape.py`).
   Soils and springs may be added later.
3. **Exploration**: where did ancient towns actually sit, and how did that change over time?
4. **Model**: presence-background modelling with spatial block cross-validation (done, `src/model.py`),
   corrected for survey bias (done, `src/bias.py`).
5. **Lost places**: rank candidate locations for settlements that ancient texts and road itineraries mention but whose site is unknown.
6. **Map**: an interactive map of the results.

## Known traps (and how the project handles them)

- **Roads are circular evidence.** Modern maps of ancient roads were partly drawn by joining known cities, so "cities lie on roads" is partly true by construction. Every model is fitted with and without road features.
- **Survey bias.** Known sites cluster where archaeologists have worked (the Aegean coast, Attica, Crete), not only where people lived. Background points are sampled with the same bias (target-group background) so the model learns settlement choice, not research effort.
- **Spatial leakage.** Neighbouring cells look alike. Test sites are held out in whole geographic blocks, never as random points.
- **The coast has moved.** Miletus and Ephesus were harbour towns; today Miletus sits 6.6 km inland. Present-day distance to the sea is wrong for delta plains, so those areas will be flagged before the results are read.

## The 1 km grid

The study area is cut into **320,934 cells of 1 km x 1 km** in an equal-area
projection centred on the Aegean. Layers are computed on a 200 m raster and
summarised per cell (each cell is exactly 5 x 5 raster pixels):

| Feature | Meaning | Source |
|---|---|---|
| `elevation`, `elevation_range` | Mean height and relief inside the cell | Copernicus DEM GLO-90 |
| `slope`, `flat_share` | Mean slope; share of land flatter than 5° (easy farmland) | derived |
| `prominence` | Height above the surrounding 2.5 km disc (a natural acropolis) | derived |
| `dist_sea_km` | Distance to today's coastline | Natural Earth |
| `dist_stream_km`, `dist_river_km`, `dist_big_river_km` | Distance to any stream, a permanent river (≥ 1 m³/s) and a big river (≥ 10 m³/s) | HydroRIVERS |
| `dist_road_km`, `dist_main_road_km` | Distance to any Roman road and to a main road | Itiner-e |
| `n_cities`, `n_settlements` | How many known sites fall in the cell (the target) | Pleiades |

![Landscape layers](reports/figures/02_landscape_layers.png)

### First look: cities chose low, flat land near the sea, and sit on roads

![Cities compared with all land](reports/figures/03_cities_vs_land.png)

| Median | All land | Cells with a major city |
|---|---|---|
| Elevation | 462 m | 124 m |
| Slope | 6.9° | 3.9° |
| Share of flat land in the cell | 32% | 72% |
| Distance to the sea | 34.7 km | 9.8 km |
| Distance to any stream | 0.8 km | 0.4 km |
| Within 1 km of a Roman road | 24% of cells | **85% of cells** |

The road figure is the circularity trap in action: it is far too strong to be
only a choice made by ancient people. Many roads were drawn on the map
*because* they join known cities. The model will be compared with and without
road features.

## Model

**Set-up.** We only know where cities *are*. An empty cell is not proof of
absence: it may hold a city nobody has found. So the model compares the 302
city cells with 20,000 random land cells (the *background*), as in species
distribution modelling. Its output is a relative **suitability** score.

**Validation.** The map is cut into 100 km squares. Each fold holds out whole
squares, so the model is always scored on a region it has never seen
(5 folds, repeated with 3 seeds). Two scores:

- **AUC**: how often a held-out city cell outranks a held-out background cell. 0.5 is a random guess.
- **Top-10% capture**: the share of held-out cities inside the 10% of held-out land the model rates highest. A random guess captures 10%.

![Model results](reports/figures/04_model_results.png)

| Model | Features | AUC (block CV) | Cities in top 10% of land |
|---|---|---|---|
| Logistic regression | landscape | 0.71 ± 0.06 | 36% |
| **LightGBM** | **landscape** | **0.74 ± 0.05** | **43%** |
| Logistic regression | landscape + roads | 0.85 ± 0.02 | 55% |
| LightGBM | landscape + roads | 0.88 ± 0.03 | 67% |

The landscape model finds **4.3 times more cities than chance** in its top
10% of land, in regions it was not trained on. As an outside check, the
1,951 smaller settlements, which were never used as labels, land in that
top 10% **2.9 times** more often than chance.

### Why the final model leaves out roads

Roads lift the AUC from 0.74 to 0.88, but the gain cannot be trusted.
Itiner-e marks each road section as *Certain* (archaeologically attested)
or *Conjectured*:

| Road sections | Length in study area | Land within 1 km | Cities within 1 km | Lift |
|---|---|---|---|---|
| Conjectured | 37,180 km | 23% | 83% | 3.6x |
| Certain | 1,043 km | 1% | 15% | **14.5x** |

*Lift: how much more often a city sits within 1 km of such a road than an
average piece of land does.*

If roads were a neutral signal, the two kinds would attract cities about
equally. Instead the *attested* roads are the most city-bound of all. The
stretches that have been excavated and dated are mostly city approaches,
because that is where archaeologists dig. Conjectured roads carry the other
bias: they were drawn by joining known cities. Either way, the road layer
partly records *where cities are already known*. A model using it would
mostly rediscover known cities and could not point anywhere new
(`src/road_bias.py`).

### What the model relies on

![Feature importance](reports/figures/05_feature_importance.png)

Shuffling one feature at a time on held-out blocks shows that **elevation**
and **distance to the sea** carry most of the signal. Major cities sit low
and near the coast. Hill prominence adds nothing at this scale: the
acropolis is a feature *inside* a city's territory, not the main reason a
city sits where it does.

### Spatial blocks vs. random folds

Unlike the twin listings in my
[Airbnb project](https://github.com/Rucler0/airbnb-price-analysis), random
folds barely inflate the score here (0.75 vs 0.74). The cities are tens of
kilometres apart, so a random split rarely puts near-copies on both sides.
Block CV is kept anyway: it is the honest test for "predict a region you
have never seen".

### Where it would look

![Suitability map](reports/figures/06_suitability_map.png)

546 cells are in the best 1% of land and lie at least 5 km from any of the
5,726 places Pleiades already locates in the study area. They sit on low
coastal plains in every part of the map: eastern Greece (158 cells), the
south-west coast of Anatolia (125), western Greece (93), the Black Sea coast
around the Bosporus (87) and the Sea of Marmara (83). They are
*hypotheses*, not discoveries. Many will be places where people did live
but which no one has surveyed, and some will be where the coast has
moved since antiquity.

### Correcting for survey bias

Known cities sit where archaeologists have worked. A model trained against
*random* land can score well partly by learning "where people have looked"
(lowland coasts near modern towns). The standard remedy is a
**target-group background** (Phillips et al. 2009): compare cities with
other places that the same research found, here every other located
Pleiades place (villages, sanctuaries, forts, farms). Both sides then carry
the same survey bias.

Three training backgrounds, each scored on the same held-out blocks against
two kinds of comparison cells:

![Survey bias check](reports/figures/07_survey_bias.png)

| Trained against | vs. random land | vs. known non-city places |
|---|---|---|
| Random land (first model) | **0.74** | 0.63 |
| Density of known places (10 km smoothing) | 0.71 | **0.64** |
| Known non-city places (3,581 cells) | 0.62 | 0.63 |

*AUC on held-out 100 km blocks, 5 folds x 3 seeds. Fold-to-fold SD is about 0.04, so differences of 0.01 are noise.*

What this shows:

- **Most of the easy signal is shared with every known site.** Against other known places the AUC falls from 0.74 to about 0.63, whichever background is used. Part of that drop is survey bias, and part is that villages and sanctuaries also sit on good land. The data cannot separate the two.
- **What remains is real but modest.** About 0.63 is what makes a *city* site different from other places people used and archaeologists found: lower, flatter and closer to the sea.
- **The density background is the best compromise.** It matches the best score against known places and loses little against random land, so it is used for the final map.
- **The maps agree on most of the land.** The rank correlation between the random and density maps is 0.84, and between the density and target-group maps it is 0.85.

![Bias-corrected suitability map](reports/figures/08_suitability_bias_corrected.png)

**174 candidate cells** (in 115 squares of 10 km) are in the top 1% of land
under *all three* backgrounds and lie at least 5 km from any known place.
They are the most robust hypotheses: eastern Greece (44 cells),
south-west Anatolia (43), western Greece (33), the Black Sea coast around
the Bosporus (32) and the Sea of Marmara (22).

### Limitations

- 302 cities is a small sample. The held-out AUC varies from 0.67 to 0.87 between folds, depending on which regions are held out.
- Present-day coastline and rivers; no soils, springs or climate yet.

## Responsible use

Illegal digging is a real threat to archaeological heritage in Greece and
Turkey. Published prediction maps are therefore deliberately coarse
(several km), and no exact coordinates of predicted, unexcavated sites are
released.

## Data

- [Pleiades](https://pleiades.stoa.org), gazetteer of ancient places, CC BY 3.0. Snapshot of 2026-12-20.
- [Natural Earth](https://www.naturalearthdata.com) 1:10m country borders, public domain.
- [Copernicus DEM GLO-90](https://spacedata.copernicus.eu/collections/copernicus-digital-elevation-model): produced using Copernicus WorldDEM-90 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018, provided under COPERNICUS by the European Union and ESA; all rights reserved.
- [HydroRIVERS v1.0](https://www.hydrosheds.org/products/hydrorivers), Lehner & Grill (2013), CC BY 4.0.
- [Itiner-e](https://itiner-e.org) static version 2024, de Soto, Pažout, Brughmans et al. (2025), [doi:10.5281/zenodo.17122148](https://doi.org/10.5281/zenodo.17122148), CC BY 4.0.

## Run it

```bash
python -m venv .venv
.venv/Scripts/activate        # Windows; use .venv/bin/activate elsewhere
pip install -r requirements.txt
python src/download_data.py   # about 370 MB
python src/sites.py
python src/landscape.py       # about 30 s
python src/model.py           # about 1 min
python src/road_bias.py
python src/bias.py            # about 2 min
python src/figures.py
pytest
```

## License

Code: MIT. Data belongs to its sources under their own licenses.
