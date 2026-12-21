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

## Running with Claude Code

`reconstruction-claude` runs the same Author through the Claude Code CLI, on your Claude Code
sign-in (no API key). It prints the same summary and fingerprint first; confirm with
`--confirm-reconstruction <fingerprint>` or start with `--direct`.

```bash
uv run usdcraft reconstruction-claude mesh.glb --image photo.jpg --model sonnet --reasoning medium --direct
```

- **Prerequisites:** Claude Code installed and signed in for the user that runs USDCraft. The
  executable is `claude` on the `PATH`, or the path in `USDCRAFT_CLAUDE_BIN`.
- **Required options:** `--model` (a Claude Code model name or alias) and `--reasoning` (`low`,
  `medium`, `high`, `xhigh` or `max`). There is no Codex session to inherit them from.
- **Not supported yet:** `--mesh-cleanup`, `--image-observation`, the batch command, and the
  automatic scale estimate. A mesh without units whose size looks normalized fails with a request
  to pass `--meters-per-unit`. None of these fall back to Codex or the API.
- **Confinement:** Codex runs the Author in an OS sandbox. Claude Code runs with permission rules
  instead: its file tools are limited to the run's workspace (the repository's `sdk/` is readable,
  not writable), and its shell runs only `python -m usdcraft.cli ...` commands. Free-form Python,
  other programs, pipes and redirection are refused, and nothing prompts. The `usdcraft` commands
  themselves are trusted, as is the compiled `model.py`.
- **Images:** Claude Code cannot attach images to a headless run, so the task starts with a note
  telling the Author to open the staged image files itself.
- **Record:** stored with `agent_harness` `claude` and `provider` `claude-cli`; the traces are
  `claude_events.jsonl` (the event stream in the Codex event shape, each original event kept under
  `claude_event`), `claude_timeline.jsonl`, `claude_final.json`, `claude_stderr.log` and
  `claude_task.md`. `runtime_report.claude` holds the model that served the run, the turn count,
  the cost the CLI reported and every refused tool call. The viewer lists the record but does not
  yet show a harness label for it.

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
- [`command.py`](command.py), [`provider_command.py`](provider_command.py): the Codex and API runs.
- [`persist.py`](persist.py): storing the record.
