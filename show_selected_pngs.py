import argparse
import base64
from collections import defaultdict
import html
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent
CNN_DIR = REPO_ROOT / (
    "result/2026-12-03_23-27-29 chirp 5 aic rnn pca50 N1000 261117 sw gpu no_active_learning/dataset-new/CNN"
)

SELECTED_NAMES = ['20261024 LTOLi GF real_1_168281468672', '20261028 LFPGr_2_20293587993', '20261024 LTOLi GF real_1_173082365566', '20261029 LFPGr check prev time real_1_18581850061', '20261028 LFPGr_2_20712986071', '20261024 LTOLi GF real_1_171486898085', '20261029 LFPGr check prev time real_1_18576442490', '20261024 LTOLi GF real_1_168281484827', '20261029 LFPGr check prev time real_1_18595644333', '20261029 LFPGr check prev time real_1_18600850854', 'rawAE_1_22551613500', '20261028 LFPGr_2_18718977155', '20261029 LFPGr check prev time real_1_18611808550', '20261028 LFPGr_2_20341559136', '20261028 LFPGr_2_19303546334', 'rawAE_1_19893629600', '20261029 LFPGr check prev time real_1_18572030527', '20261029 LFPGr check prev time real_1_18578238536', '20261029 LFPGr check prev time real_1_18592604603', '20261024 LTOLi GF real_1_5624173046']
CLASS_LABELS = ("Normal", "Gassing", "Cracking", "220kHz", "EMI", "Discard")


def create_gallery(
    cnn_dir=CNN_DIR,
    selected_names=SELECTED_NAMES,
    output_path=None,
    *,
    title="Selected CNN predictions",
    dataset_test=False,
    dataset_test_model=None,
    csv_filename="selected_cnn_labels.csv",
):
    cnn_dir = Path(cnn_dir)
    if output_path is None:
        output_path = REPO_ROOT / "selected_cnn_pngs.html"
    output_path = Path(output_path)
    if not cnn_dir.is_dir():
        raise FileNotFoundError(f"CNN output directory not found: {cnn_dir}")

    images_by_name = defaultdict(list)
    for path in cnn_dir.rglob("*.png"):
        images_by_name[path.stem].append(path)

    if selected_names is None:
        selected_paths = sorted(path for paths in images_by_name.values() for path in paths)
    else:
        selected_paths = []
        for name in selected_names:
            matches = images_by_name.get(name, [])
            if not matches:
                print(f"PNG not found: {name}")
            elif len(matches) > 1:
                print(f"Found {len(matches)} PNGs for {name}; displaying all.")
                selected_paths.extend(matches)
            else:
                selected_paths.append(matches[0])

    if not selected_paths:
        raise FileNotFoundError("None of the selected PNG files were found.")

    cards = []
    for card_index, path in enumerate(selected_paths):
        relative_parts = path.relative_to(cnn_dir).parts
        if dataset_test:
            if dataset_test_model is None:
                model_name = relative_parts[0]
                predicted_class = relative_parts[1] if len(relative_parts) > 2 else ""
                source_folder = "/".join(relative_parts[2:-1])
            else:
                model_name = dataset_test_model
                predicted_class = relative_parts[0]
                source_folder = "/".join(relative_parts[1:-1])
        else:
            model_name = "CNN"
            predicted_class = relative_parts[0]
            source_folder = "/".join(relative_parts[1:-1])
        image_key = path.relative_to(cnn_dir).as_posix()
        image_data = base64.b64encode(path.read_bytes()).decode("ascii")
        radio_options = "".join(
            f'<label class="class-option"><input type="radio" '
            f'name="label-{card_index}" value="{html.escape(label, quote=True)}">'
            f'{html.escape(label)}</label>'
            for label in CLASS_LABELS
        )
        cards.append(
            f'<article class="image-card" data-image="{html.escape(image_key, quote=True)}" '
            f'data-model="{html.escape(model_name, quote=True)}" '
            f'data-predicted="{html.escape(predicted_class, quote=True)}" '
            f'data-folder="{html.escape(source_folder, quote=True)}" '
            f'data-filename="{html.escape(path.stem, quote=True)}">'
            f"<h2>{html.escape(path.stem)}</h2>"
            f"<p>Model: {html.escape(model_name)}"
            f" | Predicted: {html.escape(predicted_class)}"
            f"{' | Folder: ' + html.escape(source_folder) if source_folder else ''}</p>"
            f'<img src="data:image/png;base64,{image_data}" '
            f'alt="{html.escape(path.stem)}">'
            f'<fieldset class="class-label"><legend>Training class</legend>{radio_options}</fieldset>'
            "</article>"
        )

    document = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{html.escape(title)}</title>
  <style>
    body {{ font: 14px sans-serif; margin: 1.5rem; }}
    main {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(420px, 1fr)); gap: 1rem; }}
    article {{ border: 1px solid #ccc; padding: 0.75rem; overflow: hidden; }}
    h2 {{ font-size: 1rem; overflow-wrap: anywhere; }}
    p {{ color: #555; }}
    img {{ display: block; width: 100%; height: auto; }}
    .class-label {{ display: flex; flex-wrap: wrap; gap: 0.35rem 0.75rem; margin-top: 0.75rem; }}
    .class-option {{ align-items: center; display: inline-flex; gap: 0.25rem; }}
    .class-option input {{ margin: 0; }}
    button {{ cursor: pointer; margin: 0.5rem 0 1rem; padding: 0.6rem 1rem; }}
    #save-status {{ margin-left: 0.5rem; }}
  </style>
</head>
<body>
  <h1>{html.escape(title)} ({len(selected_paths)})</h1>
  <button id="save-labels" type="button">Save class labels as CSV</button>
  <span id="save-status" role="status"></span>
  <main>
    {''.join(cards)}
  </main>
  <script>
    const storageKey = "cnn-class-labels-v2:" + location.pathname;
    const status = document.getElementById("save-status");
    const cards = [...document.querySelectorAll(".image-card")];

    function currentLabels() {{
      return Object.fromEntries(cards.map(card => [
        card.dataset.image,
        card.querySelector('input[type="radio"]:checked')?.value || ""
      ]));
    }}

    try {{
      const saved = JSON.parse(localStorage.getItem(storageKey) || "{{}}");
      for (const card of cards) {{
        const selected = [...card.querySelectorAll('input[type="radio"]')]
          .find(input => input.value === saved[card.dataset.image]);
        if (selected) selected.checked = true;
      }}
    }} catch (error) {{
      status.textContent = "Browser storage unavailable; use the CSV button to save labels.";
    }}

    for (const card of cards) {{
      for (const input of card.querySelectorAll('input[type="radio"]')) {{
        input.addEventListener("change", () => {{
        try {{
          localStorage.setItem(storageKey, JSON.stringify(currentLabels()));
        }} catch (error) {{
          status.textContent = "Browser storage unavailable; use the CSV button to save labels.";
        }}
        }});
      }}
    }}

    document.getElementById("save-labels").addEventListener("click", () => {{
      const rows = [["image", "model", "predicted_class", "source_folder", "selected_class"]];
      for (const card of cards) {{
        rows.push([
          card.dataset.image,
          card.dataset.model,
          card.dataset.predicted,
          card.dataset.folder,
          card.querySelector('input[type="radio"]:checked')?.value || ""
        ]);
      }}
      const escapeCsv = value => '"' + String(value).replace(/"/g, '""') + '"';
      const csv = rows.map(row => row.map(escapeCsv).join(",")).join("\\n");
      const blob = new Blob(["\\uFEFF", csv], {{ type: "text/csv;charset=utf-8" }});
      const link = document.createElement("a");
      const downloadUrl = URL.createObjectURL(blob);
      link.href = downloadUrl;
      link.download = {csv_filename!r};
      link.click();
      setTimeout(() => URL.revokeObjectURL(downloadUrl), 1000);
      status.textContent = "Downloaded " + link.download;
    }});
  </script>
</body>
</html>
"""
    output_path = output_path.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(document, encoding="utf-8")
    print(f"Saved gallery with {len(selected_paths)} images: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Build a standalone HTML gallery of selected CNN prediction images."
    )
    parser.add_argument("--cnn-dir", type=Path, default=CNN_DIR)
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "selected_cnn_pngs.html",
        help="Output HTML path (default: selected_cnn_pngs.html in the repository root)",
    )
    parser.add_argument(
        "--names",
        nargs="+",
        default=SELECTED_NAMES,
        help="PNG filename stems to include (without the .png extension)",
    )
    args = parser.parse_args()
    create_gallery(args.cnn_dir, args.names, args.output)


if __name__ == "__main__":
    main()
