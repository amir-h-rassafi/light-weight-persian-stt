"""Experiment runs ledger and README metrics table synchronization."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

START_MARKER = "<!-- METRICS_TABLE_START -->"
END_MARKER = "<!-- METRICS_TABLE_END -->"


@dataclass(frozen=True)
class RunRecord:
    run_id: str
    arch_id: str
    params_m: float
    vocab: str
    approach_anchor: str
    wer_fa: str
    cer_fa: str
    cs_wer: str
    latency_rtf: str
    int8_mb: str
    status: str


def load_runs(jsonl_path: str | Path) -> list[RunRecord]:
    """Load run records from a JSONL ledger file."""
    runs: list[RunRecord] = []
    for raw in Path(jsonl_path).read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        item = json.loads(line)
        runs.append(
            RunRecord(
                run_id=item["run_id"],
                arch_id=item["arch_id"],
                params_m=float(item["params_m"]),
                vocab=str(item["vocab"]),
                approach_anchor=item["approach_anchor"],
                wer_fa=str(item["wer_fa"]),
                cer_fa=str(item["cer_fa"]),
                cs_wer=str(item["cs_wer"]),
                latency_rtf=str(item["latency_rtf"]),
                int8_mb=str(item["int8_mb"]),
                status=item["status"],
            )
        )
    return runs


def render_markdown_table(runs: list[RunRecord]) -> str:
    """Render runs into a compact Markdown table for README.md."""
    header = (
        "| Run | Arch | Params | Vocab | Training Approach | `fa-IR` WER | `fa-IR` CER | "
        "`fa+en` CS-WER | Chunk / RTF | INT8 | Status |\n"
        "| :--- | :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- |"
    )
    rows = [
        (
            f"| `{r.run_id}` | `{r.arch_id}` | {r.params_m:.1f}M | {r.vocab} | "
            f"[approach](docs/training-approach.md#{r.approach_anchor}) | "
            f"{r.wer_fa} | {r.cer_fa} | {r.cs_wer} | {r.latency_rtf} | {r.int8_mb} | {r.status} |"
        )
        for r in runs
    ]
    return "\n".join([header, *rows])


def build_synced_readme(readme_text: str, runs: list[RunRecord]) -> str:
    """Return README content with the metrics table updated between markers."""
    if START_MARKER not in readme_text or END_MARKER not in readme_text:
        raise ValueError(f"README must contain {START_MARKER} and {END_MARKER}")
    before, rest = readme_text.split(START_MARKER, maxsplit=1)
    _, after = rest.split(END_MARKER, maxsplit=1)
    table = render_markdown_table(runs)
    return f"{before}{START_MARKER}\n{table}\n{END_MARKER}{after}"


def sync_readme_table(readme_path: str | Path, jsonl_path: str | Path) -> bool:
    """Update README.md from runs.jsonl. Returns True if file changed."""
    readme = Path(readme_path)
    original = readme.read_text(encoding="utf-8")
    updated = build_synced_readme(original, load_runs(jsonl_path))
    if updated == original:
        return False
    readme.write_text(updated, encoding="utf-8")
    return True


def upsert_run(jsonl_path: str | Path, record: RunRecord) -> None:
    """Insert or replace a RunRecord (matched by run_id) in the JSONL ledger."""
    path = Path(jsonl_path)
    runs = load_runs(path) if path.exists() else []
    replaced = False
    merged: list[RunRecord] = []
    for existing in runs:
        if existing.run_id == record.run_id:
            merged.append(record)
            replaced = True
        else:
            merged.append(existing)
    if not replaced:
        merged.append(record)
    lines = [json.dumps(asdict(r), ensure_ascii=False) for r in merged]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
