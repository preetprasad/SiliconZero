# MVP 0.2 — Semiconductor geometry and hierarchical layout ingestion

## Scope and scientific contracts
Cumulative build from the supplied 0.1.0 ZIP. Existing physics, RL, core, verification, provenance and Gym modules remain unchanged. New geometry uses physical nm and Cartesian x/y (array row zero at lowest y). Shapely 2 is a new required dependency. Layer keys include layer and datatype; explicit semantic mapping assigns name, material and purpose, with conflicting names rejected. Material metadata is descriptive, not a physical process model. Input polygons, raster arrays and mapping output are immutable by contract. A raster carries its originating window and the scenario adapter refuses a mismatched window. Grid and optics sampling constraints still apply.

## GDSII subset
Binary record decoder validates lengths, datatypes, core required fields, closed boundaries, references, units, cycles and expansion limits. Decodes base-16 REAL8 and converts database units to nm. Supports nested SREF/AREF, relative magnification, rotation and x-axis reflection; array endpoint offsets divided by column/row counts and transformed by ancestors only. Rejects unsupported records rather than silently discarding geometry. This is a bounded subset reader, not a replacement for KLayout/gdstk. Limitations: PATH/TEXT/BOX/NODE, properties, optional library metadata, absolute transforms, trailing padding, self-touching/keyhole boundaries, OASIS, PDK validation and tiled full-chip expansion are not supported. Geometry calculations use double precision, not exact rational arithmetic. File read defaults to 32 MB, flatten traversal 100,000 combined visits/polygons and depth 64; raster cap 1 million pixels per window and 4 million across layers. These are resource guards, not security guarantees for hostile inputs.

## Rasterisation
Union polygons per named layer (avoids double-counting), clip to window, then sample centers with boundary-inclusive covers or compute per-pixel intersection area divided by pixel area. Binary threshold defaults to >=0.5. Center inclusion may inflate area if edges lie on centers. Exact area fractions conserve clipped union area to floating-point precision; thresholded binary masks need not. Distinct layers never merge unless explicitly mapped to identical specs. Unmapped layers are errors by default. Ignore option is explicit. No hole-bearing GDS keyhole polygons; overlapping independent polygons union normally.

## Executed experiments
Synthetic fixture is 3 cells (UNIT, PAIR, TOP), 11 flattened polygons, two distinct keys, 1 nm DBU. Window 1280 × 1280 nm. Active vector area 143200 nm²; contact 30000 nm².

| Pixel nm | Active center nm² | Active fractional nm² | Contact center nm² | Contact fractional nm² |
|---:|---:|---:|---:|---:|
| 40 | 184000 | 143200 | 41600 | 30000 |
| 20 | 143200 | 143200 | 36000 | 30000 |
| 10 | 143200 | 143200 | 30000 | 30000 |

At 20 nm pixel pitch, the thresholded active layer was passed to the unchanged F0 process. Exhaustive evaluation of 15 discrete recipes at nominal conditions found best IoU 0.612774 (dose index 4, etch index 2; relative dose 1.6, bias +1 pixel); 194 mismatches. Topology: {'target_components': 6, 'printed_components': 4, 'missing_components': 0, 'split_components': 0, 'merged_components': 2, 'extraneous_components': 0}. A subsequent 25-corner deterministic sweep of that selected recipe passed 0/25 at 0.90 IoU plus component-match acceptance; worst IoU 0.475336. This is neither a new RL training result nor manufacturing yield. Nominal best recipe is selected on the same synthetic layout, not an independent benchmark. The two layers are not physically processed together. Physical layout source SHA-256 and F0 experiment provenance recorded in layout.json.

## Validation
93 tests passed (54 inherited + 39 new parametrized cases); 2 optional modules skipped. Three Gym tests and one gdstk interoperability test remain unexecuted. Both pip attempts returned no matching distribution in this runtime. The independent oracle uses gdstk to write hierarchical GDS and compare flattened bounds; it is implemented but not validated locally. Native reader tests use a synthetic fixture writer plus known REAL8 bytes and analytical expected geometry; these are not independent real-world GDS validation. Legacy 6,000-episode JSON replay is byte-identical to the supplied baseline. SHA-256: e65772e81f83f3d36cf47aa2c91629408a8bcfdc2a75be547e837fb959d320b1. CI configured, not run remotely. No remote repository or website changes.

## Acceptance and next milestone
Core MVP 0.2 functionality complete for the documented subset. Full acceptance remains conditional on Gymnasium and external GDS interoperability checks. MVP 0.3 should add partially coherent imaging (SOCS/Hopkins), explicit pupil/illumination configuration, padding/boundary controls, process corners, convergence tests and independent reference comparison. Before using public production layouts, extend format coverage or add a mature parser adapter and validate against real GDS files.
