# Reconstruction

Reconstruction rebuilds one real object from a scanned or generated mesh plus one photo of it. An
agent writes the object as a `model.py` with the USDCraft SDK, fitting it to the mesh and the
photo, and the result is exported and stored as a record under `data/records/`.

## Inputs

- **Source:** a mesh or scene in USD (`.usd`, `.usda`, `.usdc`, `.usdz`), glTF (`.glb`, `.gltf`),
  OBJ, STL, PLY, OFF or XYZ. Referenced USD layers and glTF assets are included.
- **Photo:** one image of the same object (`--image`). It tells the agent what the object is, how
  it works and what the mesh does not show.
- **Frame:** USD and glTF carry their up axis and units. For other formats pass `--up-axis` and
  `--meters-per-unit`; a mesh without units whose size looks normalized is sized from the photo.

## Running with an API key

```bash
uv run usdcraft reconstruction mesh.glb --image photo.jpg
uv run usdcraft reconstruction-batch rows.csv --concurrency 2
```

| Option | Use |
| --- | --- |
| `--image PATH` | The photo of the object (required) |
| `--up-axis`, `--front-axis` | Source axes, when the file does not declare them (write a negative axis as `--up-axis=-Y`) |
| `--meters-per-unit` | Source unit scale, when the file does not declare it |
| `--prompt`, `--guidance` | What to reconstruct, and your own notes for the agent |
| `--mesh-cleanup` | First remove background and detached clutter from the mesh |
| `--image-observation` | Describe the photo in a separate step before the agent starts |
| `--photo-evidence PATH` | A registered photo package (below) |
| `--max-turns N` | The agent's turn budget (default 80) |
| `--model`, `--reasoning`, `--api-style`, `--timeout` | As for Generation |
| `--label`, `--keep-workspace`, `--json` | As for Generation |

## Running with Codex

`reconstruction-codex` runs the same agent on your Codex account. It first prints a summary and a
fingerprint; run it again with `--confirm-reconstruction <fingerprint>` to start, or pass
`--direct` to start right away.

```bash
uv run usdcraft reconstruction-codex mesh.glb --image photo.jpg --model <model> --reasoning <effort> --direct
uv run usdcraft reconstruction-codex-batch rows.csv --model <model> --reasoning <effort>
```

## Running with GitHub Copilot CLI

`reconstruction-copilot` runs the Author through an authenticated Copilot CLI session. Install and
sign in to the CLI first; on Linux, its required shell commands run with the CLI's OS sandbox, so
the sandbox prerequisites must be available in the environment (`copilot help sandbox` lists them).
Configure the sandbox to grant the checked-out USDCraft source root read-only access through
`sandbox.userPolicy.filesystem.readonlyPaths`; do not grant the checkout read/write access. Remove
credentials from it or explicitly deny their paths before granting read access. The run workspace
is the only project path that needs writes. Each run uses the CLI's minimum 30-credit cap.
The command requires both `--model` and `--reasoning` and does not fall back to Codex or the API.

```bash
uv run usdcraft reconstruction-copilot mesh.glb --image photo.jpg \
  --model <model> --reasoning <effort>
```

As with Codex, the default command prints a summary and fingerprint; confirm it on a later turn or
use `--direct` when the user explicitly requests an immediate run. The first version does not
support `--mesh-cleanup` or `--image-observation`. If the source needs a scale estimate, provide
`--meters-per-unit`; Copilot does not delegate that estimate to Codex. There is no Copilot batch
command yet.

## Reconstruction CSV

Both batch commands read one object per row; paths resolve from the CSV's folder and empty cells
take the defaults.

| Column | Required | Meaning |
| --- | --- | --- |
| `row_id` | yes | Unique row identifier |
| `source_path` | yes | Source mesh, USD scene or point cloud |
| `image_path` | yes | The photo |
| `prompt`, `guidance`, `label` | no | As the options of the same name |
| `mesh_cleanup`, `image_observation` | no | `true` or `false` (default `false`) |
| `photo_evidence` | no | A registered photo package |
| `up_axis`, `front_axis`, `meters_per_unit` | no | Source frame |
| `model`, `reasoning` | no | Per-row model and reasoning effort, both or neither |
| `max_turns`, `api_style` | no | API key runs only |

`--validate-only` checks the CSV without running it. With an API key each row may take up to 32
minutes (`--run-timeout SECONDS`, `0` for no limit).

## Registered photo evidence

A registered photo package (`photo_evidence.json`, schema `usdcraft.photo_evidence.v1`) adds a
calibrated photo, the object's mask and the mesh's pose in that camera. The agent then fits the
object's outline to the photo and can compare its model against it; `usdcraft recon-annotate-photo
photo_evidence.json` draws the outlined photo to pass as `--image`.

## Results

A successful run prints the new `record_id`; the record holds the `model.py`, the source, the photo
and the exported asset, and the viewer overlays the source mesh on the result. A failed run keeps
its working folder under `data/local/`; a run the agent declines stops with `status: blocked`
(exit code 3) and creates no record.

## Source map

- [`prompt.py`](prompt.py): the agent's task.
- [`source.py`](source.py): reading and normalizing the source.
- [`command.py`](command.py), [`provider_command.py`](provider_command.py): the agent-CLI and API
  runs.
- [`persist.py`](persist.py): storing the record.
