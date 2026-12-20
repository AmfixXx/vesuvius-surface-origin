# Evidence and limits

## Curved sheets

[Reproduce with mesh_demo.py](mesh_demo.py). The two transformed tifxyz meshes are public. The vertices stay in their published target coordinates. The renderer and the separate sampler both use the same three maps. Each comparison uses a central 64 × 64 crop of grid cells at one surface sample per mesh interval. The invocation sets the in-plane scale to mesh scale times the level stride. It uses linear patches and one slice at zero offset.

For a supported cell, the independent sampler averages the four XYZ vertices in float64. For each axis it subtracts the source offset, divides by the level stride, and interpolates eight decoded values from the original v2 array. It rounds to the nearest integer, ties to even. The sampler uses the first retained voxel for M7 and the centre of the contributing block for recto-090. This measures correspondence to the chosen grid convention. The actual maximum can occur anywhere in a pooling block.

| Prediction | Level | Valid cells | Published error > 1 | View error > 1 | View error = 1 | Forced zero error > 1 |
|---|---:|---:|---:|---:|---:|---:|
| PHerc. 211 M7 | 2 | 4,093 | 3,188 | 0 | 17 | 0 |
| PHerc. 211 M7 | 3 | 4,093 | 3,309 | 0 | 12 | 0 |
| PHerc. 139 M7 | 2 | 4,096 | 3,788 | 0 | 13 | 0 |
| PHerc. 139 M7 | 3 | 4,096 | 3,629 | 0 | 7 | 0 |
| PHerc. 139 recto-090 | 2 | 4,096 | 0 | 0 | 10 | 3,040 |
| PHerc. 139 recto-090 | 3 | 4,096 | 0 | 0 | 9 | 3,511 |
| **Total** | | **24,570** | **13,914** | **0** | **68** | **6,551** |

The 68 residual differences were each one unit on a 0–255 scale, consistent with the precision difference between the native renderer and the reference. Counting every mismatch, the total changed from 14,116 to 68. Published samples were zero in 987 positions where the reference was positive and positive in 1,362 positions where it was zero. Both counts were zero with the view.

The 211 crop starts at column 118, row 11. The 139 crop starts at column 123, row 136. Each level on PHerc. 211 had three cells with an invalid corner. On PHerc. 139 all 4,096 cells had four valid corners. A -1 vertex sentinel defines gaps. The two formats of each M7 map gave identical rasters before and after the change. The table counts a raster once. See [L2](figures/level-2.png) and [L3](figures/level-3.png). The pictures show predicted surface values, without any ink model.

## Plane test on separate data

[Reproduce with plane_demo.py](plane_demo.py). Development used PHerc. 125, PHerc. 1299 and Paris4. The subsequent fixed test used seven other sample IDs, nine products and 17 URLs. The distinction between reduction rules had already been discussed publicly. The implementation was fixed before testing these fields.

| Sample ID | Errors with published placement | Errors with verified placement | Positions |
|---|---:|---:|---:|
| PHerc0332 | 8,414 | 0 | 22,872 |
| PHerc0268 | 8,316 | 0 | 22,872 |
| PHerc0211 | 7,256 | 0 | 22,872 |
| PHerc1451 | 10,312 | 0 | 22,872 |
| PHercMAN5 | 7,820 | 0 | 22,872 |
| PHerc0257 | 9,506 | 0 | 22,872 |
| PHerc0139 | 7,916 | 0 | 50,684 |
| **Total** | **59,540** | **0** | **187,916** |

- Each URL contributes three planes, normal to X at L1, Z at L2, Y at L3. There is one voxel of interpolation margin on every side. The output is compared at exact sample centres. Here **every unequal value** counts as an error. Forcing zero translation for all products caused 588 errors on the older recto-090 map.
- [Field coordinates and input digests](planes.json) fix one native block per product. The search used native data only, requiring 128 or more zero and nonzero positions each across the three planes. The first eligible fields centred near 18% or 82% of Z, 45% of Y, 53% of X. The fields exclude the decision blocks with an eight-native-voxel guard. Replaying the saved decision evidence found no spatial intersections, including higher levels.
- The independent comparison of v2 data with the native block at each scale covered 8,372,224 stored voxels. All matched the assigned reduction rule. V3 reads were then compared in the renderer with the same numerical references. There were 43,276 nonzero reference samples across the 51 rendered planes. None were lost or added after correction.
- The mean improvement in the fraction of correct positions was 34.48 percentage points, weighting the seven sample IDs equally. A descriptive percentile interval resampling those IDs with replacement 10,000 times was 27.30 to 40.09 points (NumPy default generator, seed 20261220). Variants of a map share samples, meshes and models. The count of rendered positions gives no estimate of the number of independent manuscripts.
- The curved examples reuse two of the seven sample IDs. They demonstrate a different task. They do not enlarge the held-out sample count.

## What was measured

Both renderer paths get the same unaltered chunk URLs through HTTP redirects. Their local metadata and cache identities differ when the rule requires a change. The control explicitly serves the original group document. The verified view serves the same array descriptors and the selected group document. The negative control forces zero on a max-pooled product. The rendering tests used the Windows command line, without a GUI zoom measurement.

The improvement over an expert who already has the right per-store placement is operational. The view handles a read-only remote source without editing a group, downloading a complete volume or selecting a phase by hand. Reapplying the known rule correctly by hand gives the same sampling positions. The tests do not establish an improvement in the quality of the surface predictor, physical registration of different scans, sheet identity, reading of ink, or usage by other people.

The reference computations read only the required data. Empty or conflicting evidence can result in refusal. The sample checks cannot establish uniform reduction at every location or detect every missing block. See [issue 2092](https://github.com/ScrollPrize/villa/issues/2092) for an example of a separate data-completeness issue. Transfer times depend on the network. The local view adds one redirect per data request and can cause a separate reader cache to be populated.

## Live index checks

The December 2026 snapshot held 44 v2 products and 43 sharded derivatives. The fixed selection omitted two products, along with their two derivatives. The builder checked 42 v2 stores and 41 v3 stores. It accepted all 83 selected addresses, including five where the published placement must stay unchanged. These represent 35 catalog IDs. Different IDs can be related, and versions of a product share samples.

The builder compared 393,767,936 coarse values across 419 adjacent-level pairs using 839 sample regions. One probe in PHerc0826 v3 at the first transition was unavailable. The comparison skipped it and used other blocks. There is no assumption that the unavailable block was empty or corrupt. The smallest measured gap between a winning rule with zero mismatches and another candidate was 393 mismatches. The rebuild reproduced all 25 earlier indexed decisions and evidence fields, apart from normalized display IDs.

For each transition the test reads a fine block and the matching volume in the next level. It tests all eight 2×2×2 phases, maximum, floored mean and mean rounded to nearest with ties to even. Positions come from a fixed sequence of eight fractional anchors. Repeated coordinates and absent blocks supply no evidence. Sampling ends after two individually informative regions if the pooled evidence agrees, or after exhausting the candidates. A single block can suffice when the other anchors repeat it. The selected rule must be either phase zero or maximum, with no disagreement across the sampled regions and at least 32 disagreements for every alternative. A single rule must fit the whole pyramid.

A separate connection checked all metadata SHA-256 values and the ETags of sampled objects before each index entry was accepted. In the three-worker run on the test connection this check took 2.56 to 4.27 seconds per store (median 3.25). The full sample and check pass took about 278 seconds. These timings describe that run. They exclude renderer transfers. Source data can still change after verification, or elsewhere in a store. Reopen the view for a new check.

For v3, the builder requests a shard index by suffix, checks CRC32C and bounds, then fetches an exact byte range with If-Match and decodes the inner 64³ vc-delta3d frame. A missing required array document, unsupported codec, mixed reduction, ambiguous phase or pre-existing translation prevents a fresh decision. Consult [sources.tsv](sources.tsv) for the published input keys and [origins.json](origins.json) for all sample coordinates, digests and rule comparisons.
