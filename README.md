# Skua

Skua runs image batches against ComfyUI, checks the results, and lets you select images in a browser before export. It stores work in SQLite and keeps images on your filesystem.

![Skua Playground with a prompt and seed settings on the left, four results in the center, and run history on the right](docs/screenshots/playground.png)

*Playground with the local mock server. Each seed produces a repeatable test pattern so you can try the interface without downloading model weights.*

- Expand prompt and parameter combinations from a YAML spec with deterministic seeds.
- Check dimensions, file size, sharpness, near duplicates, and optionally faces and text.
- Mark images as pass, fix, or reject in a keyboard-driven review UI.
- Export approved images with embedded generation metadata and JSON sidecars.

## Try the demo

Install [uv](https://docs.astral.sh/uv/) and run the commands from the repository root. Skua uses Python 3.12. Dependency installation requires internet access. The demo runs on loopback without a GPU or model downloads and writes to `demo-data/`.

```sh
uv sync --locked
uv run --locked pipeline dev mock-comfy --port 8190
```

In another terminal, run the batch and start the review server.

```sh
uv run --locked pipeline --config specs/demo.toml init
uv run --locked pipeline --config specs/demo.toml generate specs/demo.yaml
uv run --locked pipeline --config specs/demo.toml qc auto --batch mock-demo
uv run --locked pipeline --config specs/demo.toml qc review --batch mock-demo --open
```

### Review and export one image

1. In the browser tab that opens, select **qc_auto_pass** in the top-right filter to see the [four images in the review grid](docs/screenshots/grid.png).
2. Click a thumbnail to inspect its prompt, seed, and quality checks. Use **Space** to switch between the grid and the full image.
3. Press **P** to approve an image for export. **F** flags it for a fix and **R** rejects it. To undo an approval, select **qc_pass**, open the approved image, and press **U**.

![Skua review showing a test image beside its generation settings, four passed checks, and the Pass, Fix, Reject, and Undo controls](docs/screenshots/focus.png)

Stop the review server with **Ctrl+C**, then export the approved image.

```sh
uv run --locked pipeline --config specs/demo.toml export --batch mock-demo
```

Look for a WebP and its JSON sidecar under `demo-data/exported/`. The mock creates synthetic textures with seed labels. The checkpoint and LoRA names in `specs/demo.yaml` are placeholders. If you use Skua already, check for `SKUA__` overrides before running the demo. `pipeline --config specs/demo.toml config show --effective` shows the source of each setting.

To try the Playground shown above, keep the mock server running and run
`uv run --locked pipeline --config specs/demo.toml playground --open`.
Enter a prompt under **[B] 내용**, choose the image count under **장수**, and click **생성**.

## Connect to ComfyUI

Create a separate local configuration for your server.

```toml
[comfy]
base_url = "http://127.0.0.1:8188"

[playground]
models = ["your-checkpoint.safetensors"]

[[playground.presets]]
id = "local-sdxl"
label = "Local SDXL"
model = "your-checkpoint.safetensors"
workflow = "sdxl_txt2img"

[train]
comfy_loras_dir = "/path/to/ComfyUI/models/loras"
```

1. Pass the file as `pipeline --config local.toml` to each command. Run `init` to create the local database, then `comfy ping` to check the connection.
2. Copy `specs/demo.yaml`, give the batch a new name, set `model` to an installed SDXL checkpoint, and remove or replace the placeholder LoRA. Start with one image by setting `count: 1` and `expand: random`.
3. Use `comfy render-workflow <spec> --index 0` to inspect the graph before generation. Built-in workflow JSON and node bindings are in [the workflow templates](src/skua/comfy/templates/). Update the matching binding file if your ComfyUI API-format export uses different node IDs.
4. Run generation, automated QC, review, and export on the one-image batch before trying a larger batch.

Run `playground --open` for interactive prompts and generation history. Review and Playground provide local web interfaces with no authentication. Keep both bound to loopback. The basic SDXL workflow uses ComfyUI nodes. The detailer variants require compatible custom nodes and detector weights installed in ComfyUI.

## Optional model-based checks and training

The default face check uses OpenCV YuNet. Set `qc.face.model_path` to a local ONNX file, or Skua fetches the pinned model into the data directory on first use. Set `qc.face.enabled = false` for offline runs. OCR needs `uv sync --locked --extra ocr` and `qc.ocr.enabled = true`.

For dataset curation and optional LoRA training, see `pipeline dataset --help` and `pipeline lora --help`. The training path has its own dependencies, installed with `uv sync --locked --extra train`. Set `train.comfy_loras_dir` to an existing directory before training. See the [third-party sources](THIRD_PARTY.md) for model and tool links.

## Tests

```sh
SKUA_TEST_NO_NET=1 make test
```

This runs linting, type checking, and the non-slow test suite. It uses mock ComfyUI servers on local ephemeral ports. Face-model checks can skip when an optional model is absent from the local cache.

## License

Copyright © 2026 Skua contributors. Skua is licensed under the
[GNU Affero General Public License, version 3 only](LICENSE)
(`AGPL-3.0-only`). The software comes without warranty.

If you run a modified version over a network, prominently offer everyone who
interacts with it remotely free access to the corresponding source for that
version. For example, link to the exact source archive from the review page.
See [third-party sources](THIRD_PARTY.md) for separately licensed tools and models.
