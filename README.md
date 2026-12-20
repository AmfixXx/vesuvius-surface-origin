# Surface Origin for VC3D

Use existing public surface predictions at the sample positions verified from their data. This tool gives the stock **vc_render_tifxyz** renderer a local URL for a remote OME-Zarr volume. It serves the checked metadata on your computer. The renderer fetches the original chunks directly from the public bucket, including byte ranges inside sharded Zarr v3.

On two public curved meshes, 13,914 of 24,570 supported cells differed by more than one intensity unit from a separately computed reference. With the verified view, **zero** exceeded one unit. There were 68 one-unit differences. The older recto-090 control stayed unchanged.

![Published surface values, verified views, independent references and absolute errors at level 2](figures/level-2.png)

[Level 3 image](figures/level-3.png) · [Measurements and limitations](VALIDATION.md) · [Prior work and licenses](SOURCES.md)

## Open a volume

Use Python 3.10 or later. These commands require no third-party packages, API keys, cloud account or write access to the data. Use the same computer for the renderer and the local view.

```console
python surface_view.py list
python surface_view.py serve PHerc0211-20250821151803-m7-v2
```

The second command verifies the live metadata and sampled object versions. It prints a URL starting with `http://127.0.0.1/` on Windows. Leave it running and paste that URL into the renderer's `--volume` argument. Stop the view with Ctrl+C. To use the sharded copy, select the matching ID ending in `-v3` if your build supports vc-delta3d.

A PowerShell example for an existing copy of the [PHerc. 211 target mesh](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0211/segments/20261028201525-crop1711-lines123-v9/mesh/20261028201525-on-20250821151803-9.362um.tifxyz/meta.json) follows. The mesh contains x.tif, y.tif, z.tif and meta.json. The automated demo below fetches these files for you.

```powershell
$view = Read-Host "Paste the local URL"
$renderer = Read-Host "Path to vc_render_tifxyz.exe"
$mesh = Read-Host "Path to the PHerc. 211 mesh directory"
& $renderer --volume $view --segmentation $mesh --group-idx 2 --scale 0.2 --num-slices 1 --surface-interpolation linear --crop-x 118 --crop-y 11 --crop-width 64 --crop-height 64 --cache-gb 0 --tif-output .\render211
```

Use a new output directory. The mesh must belong to the same scan and working level as the selected prediction. A prediction labelled M7-L2 starts on an already downscaled grid. The view does not register one scan to another or set a missing physical pixel size.

### Reader compatibility

- Tested with [VC3D Windows 728f25b](https://github.com/ScrollPrize/villa/tree/728f25be9a086c530cfaed82836b3da0036dc1db). Keep the executable with its supplied DLLs. The demo uses the command line. It does not automate the desktop application.
- On this Windows version, a colon in the authority breaks the remote cache path ([#2543](https://github.com/ScrollPrize/villa/pull/2543)). The view binds only to 127.0.0.1, exclusively on port 80 by default on Windows, omitting the port from the URL. If occupied, leave other services alone. Use the export option or a client that supports an explicit port with `--port 0`. On other platforms the default port is chosen automatically.
- The example uses `--cache-gb 0` to avoid a known [Windows hang on exit](https://github.com/ScrollPrize/villa/pull/2953) in that build. This can slow large renders. Use a short path for the output and cache on Windows. A successful command should exit with code 0.
- The client must follow HTTP redirects on GET, retain Range and If-Match, and reach the public Vesuvius S3 bucket over HTTPS. This view does not accept credentials or proxy arbitrary URLs. The data are streamed while you work. Reader-side disk caching still applies. If you change the index, reopen the view and use the newly printed URL.

### Inspect without running a server

```console
python surface_view.py check PHerc0139-20250728140407-legacy-v2
python surface_view.py export PHerc0211-20250821151803-m7-v2 comparison
```

The export writes the original and selected root documents plus checksums to a **new** directory. It contains no array data. It never writes to the original store. For max pooling, the two documents are byte-identical. Use the export to review metadata changes. Opening a full volume also requires the array data.

## Why the position changes

For a level with stride *d*, a decimator retaining the first voxel takes its sample at *d i* along each axis. A block covering *d* source voxels has centre *d i + (d − 1)/2*. The tested reader uses that second convention if a level declares only scale. For a first-voxel pyramid, the view supplies explicit zero translation after scale. For a maximum over the block it preserves the original centre convention.

[ElaiWK demonstrated the fix and a local view](https://github.com/ScrollPrize/villa/issues/2841). [daskaersan identified exceptions](https://github.com/ScrollPrize/villa/issues/2841#issuecomment-7455647463). Surface Origin adds remote access for existing v2 and v3 products, automatic selection with data checks, version checks on opening, and reproducible comparisons on real tifxyz surfaces. No cloud edits, replacement chunks, full-volume staging or special VC3D build are needed.

## Coverage and safeguards

The included [index](origins.json) covers 83 of 87 public prediction URLs in the catalog snapshot, across 35 sample IDs. The selected set has 42 v2 stores and 41 matching v3 derivatives. The four PHerc0500P2 URLs were left out. A total of 78 views use the first voxel. The five max-pooled views keep their published metadata. The catalog check sampled all 419 adjacent-level pairs across the 83 stores. The renderer tests used a subset. See [the validation record](VALIDATION.md).

A rebuilt index requires exact agreement with a single supported rule at each adjacent level. Each decision compares actual decoded blocks with eight sampling phases, a block maximum and two rounded mean conventions. Uninformative samples cannot pass on their own. The tool refuses inconsistent scales, unsupported layouts, changed sampled objects and metadata with existing translations. It makes no claim that unobserved data are intact. Only use an index from a trusted source or build your own.

## Reproduce from public data

The following commands use an isolated Python 3.12 environment. The main view command does not require this setup. Use a short working directory with space for the renderer's caches. For the full reproduction keep loopback port 80 free on the tested Windows build. The demos start and stop their own temporary views.

```powershell
py -3.12 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt
& $py -m unittest -v test_surface_view
$renderer = Read-Host "Path to vc_render_tifxyz.exe"
& $py mesh_demo.py --renderer $renderer --out curved --case all --include-v3
& $py plane_demo.py --renderer $renderer --out planes
```

For a shorter example start with `--case 211` and omit `--include-v3` in the mesh demo. For the plane test use `--case PHerc0332-20251211183505-m7` to run a single product. The output directories contain the original or generated test meshes, rendered TIFFs, comparisons, logs and numerical references. Local logs may contain full paths. Review them before sharing.

To regenerate the figures from a complete three-case mesh run, install `requirements-figures.txt` and run `python figures.py curved plots` from the same environment.

The optional index rebuild fetches sampled public blocks and validates them on a new connection. On the test machine the full rebuild transferred about 393 MB of response bodies. It used three network workers. One worker is the default.

```console
python rebuild_index.py rebuilt --jobs 3
python surface_view.py --index rebuilt/origins.json list
```

If any store fails, the builder leaves it out and exits with an error. Read `rebuilt/report.json` before using a partial index. For a single public key from [sources.tsv](sources.tsv), use `python certify.py KEY new-index.json --id example` followed by `python surface_view.py --index new-index.json check example`.

## License

Original code by AmfixXx with AI assistance, [MIT](LICENSE). Public data, catalog extracts and derived figures are attributed separately in [SOURCES.md](SOURCES.md) under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
