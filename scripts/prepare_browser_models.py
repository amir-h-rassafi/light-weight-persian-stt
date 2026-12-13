"""Package sharded ONNX INT8 models, Silero VAD, and onnxruntime-web WASM assets into docs/demo/."""

import argparse
import hashlib
import json
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ONNX_DIR = ROOT / "checkpoints" / "amir_hybrid_onnx"
DEFAULT_VAD_PATH = ROOT / "checkpoints" / "speaker" / "silero_vad.onnx"
DEFAULT_SPEAKER_PATH = DEFAULT_VAD_PATH.with_name("wespeaker_en_voxceleb_resnet34_LM.onnx")
DEFAULT_DEMO_DIR = ROOT / "docs" / "demo"
MAX_CLOUDFLARE_BYTES = 24 * 1024 * 1024


def _sha256_prefix(path: Path, n: int = 12) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()[:n]


def _install_ort_web(ort_dir: Path, version: str = "1.21.0") -> dict[str, int]:
    ort_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        res = subprocess.run(
            ["npm", "pack", f"onnxruntime-web@{version}"],
            cwd=str(tmp_p),
            check=True,
            capture_output=True,
            text=True,
        )
        tgz_name = res.stdout.strip().splitlines()[-1]
        tgz_path = tmp_p / tgz_name
        extracted: dict[str, int] = {}
        wanted = {
            "ort.wasm.min.js",
            "ort-wasm-simd-threaded.mjs",
            "ort-wasm-simd-threaded.wasm",
            "ort-wasm-simd-threaded.jsep.mjs",
            "ort-wasm-simd-threaded.jsep.wasm",
        }
        with tarfile.open(tgz_path, "r:gz") as tf:
            for member in tf.getmembers():
                if not member.isfile():
                    continue
                if not member.name.startswith("package/dist/"):
                    continue
                fname = Path(member.name).name
                if fname not in wanted:
                    continue
                out_f = ort_dir / fname
                with tf.extractfile(member) as src, out_f.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
                sz = out_f.stat().st_size
                if sz >= MAX_CLOUDFLARE_BYTES:
                    raise RuntimeError(f"{out_f} is {sz} bytes (>= 24 MiB cap)")
                extracted[fname] = sz
        if "ort.wasm.min.js" not in extracted or "ort-wasm-simd-threaded.wasm" not in extracted:
            raise RuntimeError(f"Missing expected ORT dist files; found {sorted(extracted)}")
        return extracted


def _shard(model: Path, directory: Path, shard_mb: int) -> dict[str, int]:
    if not 0 < shard_mb * 1024 * 1024 < MAX_CLOUDFLARE_BYTES:
        raise ValueError("Shard size must be between 1 and 23 MiB")
    sizes = {}
    with model.open("rb") as source:
        while chunk := source.read(shard_mb * 1024 * 1024):
            name = f"{model.name}.part{len(sizes)}"
            (directory / name).write_bytes(chunk)
            sizes[name] = len(chunk)
    return sizes


def prepare_speaker_assets(model: Path, demo_dir: Path, shard_mb: int = 20) -> None:
    """Version shards independently so existing ASR caches stay usable."""
    version = _sha256_prefix(model)
    directory = demo_dir / "models" / "speaker" / version
    directory.mkdir(parents=True, exist_ok=True)
    files = _shard(model, directory, shard_mb)
    manifest = {"version": version, "files": files}
    (directory.parent / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def prepare_browser_assets(
    onnx_dir: Path = DEFAULT_ONNX_DIR,
    vad_path: Path = DEFAULT_VAD_PATH,
    demo_dir: Path = DEFAULT_DEMO_DIR,
    *,
    shard_mb: int = 20,
    ort_version: str = "1.21.0",
) -> dict[str, object]:
    """Copy & shard INT8 ONNX bundle + Silero VAD + ORT WASM into `docs/demo/`."""
    model_out = demo_dir / "models" / "amir-v1"
    if model_out.exists():
        shutil.rmtree(model_out)
    model_out.mkdir(parents=True, exist_ok=True)

    direct_files = (
        "pre_encode.onnx",
        "decoder_step.int8.onnx",
        "joint_step.onnx",
        "mel_fb.bin",
        "mel_window.bin",
        "tokens.json",
        "streaming_config.json",
    )
    file_sizes: dict[str, int] = {}
    for name in direct_files:
        src = onnx_dir / name
        if not src.exists():
            raise FileNotFoundError(f"Missing {src}; run scripts/export_onnx.py first.")
        dst = model_out / name
        shutil.copy2(src, dst)
        sz = dst.stat().st_size
        if sz >= MAX_CLOUDFLARE_BYTES:
            raise RuntimeError(f"{dst} is {sz} bytes (>= 24 MiB cap)")
        file_sizes[name] = sz

    if not vad_path.exists():
        raise FileNotFoundError(f"Missing Silero VAD model at {vad_path}")
    vad_dst = model_out / "silero_vad.onnx"
    shutil.copy2(vad_path, vad_dst)
    file_sizes["silero_vad.onnx"] = vad_dst.stat().st_size

    enc_src = onnx_dir / "encoder_step.int8.onnx"
    if not enc_src.exists():
        raise FileNotFoundError(f"Missing {enc_src}")
    enc_version = _sha256_prefix(enc_src)

    parts = _shard(enc_src, model_out, shard_mb)
    encoder_parts = list(parts)
    file_sizes.update(parts)

    total_bytes = sum(file_sizes.values())
    manifest = {
        "version": enc_version,
        "total_bytes": total_bytes,
        "encoder_bytes": enc_src.stat().st_size,
        "encoder_parts": encoder_parts,
        "files": file_sizes,
    }
    (model_out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    ort_sizes = _install_ort_web(demo_dir / "ort", version=ort_version)
    return {"manifest": manifest, "ort_files": ort_sizes}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--onnx-dir", type=Path, default=DEFAULT_ONNX_DIR)
    parser.add_argument("--vad-path", type=Path, default=DEFAULT_VAD_PATH)
    parser.add_argument("--speaker-path", type=Path, default=DEFAULT_SPEAKER_PATH)
    parser.add_argument("--demo-dir", type=Path, default=DEFAULT_DEMO_DIR)
    parser.add_argument("--shard-mb", type=int, default=20)
    parser.add_argument("--ort-version", default="1.21.0")
    args = parser.parse_args()

    res = prepare_browser_assets(
        args.onnx_dir,
        args.vad_path,
        args.demo_dir,
        shard_mb=args.shard_mb,
        ort_version=args.ort_version,
    )
    if args.speaker_path.is_file():
        prepare_speaker_assets(args.speaker_path, args.demo_dir, args.shard_mb)
    else:
        print(f"Single-speaker build: missing {args.speaker_path}")
    m = res["manifest"]
    print(
        f"Prepared browser models v={m['version']} ({m['total_bytes'] / (1024 * 1024):.2f} MiB, "
        f"{len(m['encoder_parts'])} encoder shards) + ORT {sorted(res['ort_files'].keys())}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
