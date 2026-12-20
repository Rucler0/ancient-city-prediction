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
4. **Model**: presence-only modelling (settlements vs. background cells) with logistic regression, MaxEnt and gradient boosting, validated with spatial block cross-validation.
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
python src/figures.py
pytest
```

## License

Code: MIT. Data belongs to its sources under their own licenses.
