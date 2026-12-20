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

Current data: **2,253 settlements**, of which **302 major**, over 320,717 km².

## Plan

1. **Sites**: clean the Pleiades gazetteer (done, `src/sites.py`).
2. **Landscape layers**: elevation, slope, hilltops, rivers and springs, distance to the sea, soils, Roman roads, on a 1 km grid.
3. **Exploration**: where did ancient towns actually sit, and how did that change over time?
4. **Model**: presence-only modelling (settlements vs. background cells) with logistic regression, MaxEnt and gradient boosting, validated with spatial block cross-validation.
5. **Lost places**: rank candidate locations for settlements that ancient texts and road itineraries mention but whose site is unknown.
6. **Map**: an interactive map of the results.

## Known traps (and how the project handles them)

- **Roads are circular evidence.** Modern maps of ancient roads were partly drawn by joining known cities, so "cities lie on roads" is partly true by construction. Every model is fitted with and without road features.
- **Survey bias.** Known sites cluster where archaeologists have worked (the Aegean coast, Attica, Crete), not only where people lived. Background points are sampled with the same bias (target-group background) so the model learns settlement choice, not research effort.
- **Spatial leakage.** Neighbouring cells look alike. Test sites are held out in whole geographic blocks, never as random points.
- **The coast has moved.** Miletus and Ephesus were harbour towns. Present-day distance to the sea is wrong for delta plains; those areas are flagged.

## Responsible use

Illegal digging is a real threat to archaeological heritage in Greece and
Turkey. Published prediction maps are therefore deliberately coarse
(several km), and no exact coordinates of predicted, unexcavated sites are
released.

## Data

- [Pleiades](https://pleiades.stoa.org), gazetteer of ancient places, CC BY 3.0. Snapshot of 2026-12-20.
- [Natural Earth](https://www.naturalearthdata.com) 1:10m country borders, public domain.

## Run it

```bash
python -m venv .venv
.venv/Scripts/activate        # Windows; use .venv/bin/activate elsewhere
pip install -r requirements.txt
python src/download_data.py
python src/sites.py
pytest
```

## License

Code: MIT. Data belongs to its sources under their own licenses.
