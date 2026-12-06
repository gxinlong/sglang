"""Build only the pinned SM90 FA3 specialization, without building sgl-kernel."""

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import urllib.request
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCES = (
    (
        "sgl-attn",
        "sgl-project/sgl-attn",
        "141fa063d57c27d77af3aa8adf1b69330dc2bc10",
        "16d797e00e875af6740002a9aba22072510651bf3f9932c6b6f6ea9b44012ef0",
        "sgl-flash-attn-141fa063d57c27d77af3aa8adf1b69330dc2bc10",
    ),
    (
        "cutlass",
        "NVIDIA/cutlass",
        "57e3cfb47a2d9e0d46eb6335c3dc411498efa198",
        "09237099a70f80bff1dc8bb80c843a674bb4fdcb46e43cc6993e711c5ca89bb5",
        "cutlass-57e3cfb47a2d9e0d46eb6335c3dc411498efa198",
    ),
)


def cache_root():
    return (
        Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
        / "sglang/fa3_opt"
    )


@lru_cache(maxsize=None)
def artifact_path(variant="default"):
    if variant not in ("default", "ncu"):
        raise ValueError(f"Unknown FA3 optimization variant: {variant}")
    digest = hashlib.sha256()
    for path in sorted((ROOT / "native").iterdir()):
        if path.is_file():
            digest.update(path.name.encode())
            digest.update(path.read_bytes())
    digest.update((ROOT / "config.json").read_bytes())
    digest.update(Path(__file__).read_bytes())
    digest.update(variant.encode())
    return cache_root() / digest.hexdigest()[:24] / "kernel.so"


def cuda_root(explicit=None):
    if explicit:
        return Path(explicit).resolve()
    roots = [
        Path(sys.prefix)
        / f"lib/python{sys.version_info.major}.{sys.version_info.minor}/site-packages/nvidia/cu13"
    ]
    if os.environ.get("CUDA_HOME"):
        roots.append(Path(os.environ["CUDA_HOME"]))
    nvcc = shutil.which("nvcc")
    if nvcc:
        roots.append(Path(nvcc).resolve().parents[1])
    for root in roots:
        if (root / "bin/nvcc").is_file():
            return root
    raise RuntimeError("nvcc not found; pass --cuda-path to the standalone build")


def dependencies(directory):
    """Use an explicit pinned source checkout, or download hash-verified archives."""
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".fetch.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for name, repo, revision, expected, folder in SOURCES:
            target = directory / folder
            # --deps-dir permits the existing SGLang-pinned checkout offline.
            if target.is_dir():
                continue
            archive = directory / f"{name}-{revision}.tar.gz"
            if not archive.exists():
                temporary = archive.with_suffix(".download")
                url = f"https://codeload.github.com/{repo}/tar.gz/{revision}"
                with urllib.request.urlopen(url, timeout=120) as src, temporary.open(
                    "wb"
                ) as dst:
                    shutil.copyfileobj(src, dst)
                if hashlib.sha256(temporary.read_bytes()).hexdigest() != expected:
                    raise RuntimeError(f"Source archive hash mismatch: {temporary}")
                temporary.replace(archive)
            if hashlib.sha256(archive.read_bytes()).hexdigest() != expected:
                raise RuntimeError(f"Source archive hash mismatch: {archive}")
            with tarfile.open(archive) as src:
                src.extractall(directory, filter="data")
            if not target.is_dir():
                raise RuntimeError(f"Expected pinned source directory: {target}")
    return directory / SOURCES[0][4], directory / SOURCES[1][4]


def build(*, variant="default", deps_dir=None, cuda_path=None, output=None):
    default_path = artifact_path(variant)
    library = Path(output).resolve() if output else default_path
    library.parent.mkdir(parents=True, exist_ok=True)
    with (library.parent / ".build.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if library.exists():
            raise FileExistsError(
                f"Build already exists: {library}; use a fresh --output"
            )
        fa, cutlass = dependencies(
            Path(deps_dir) if deps_dir else cache_root() / "deps"
        )
        cuda = cuda_root(cuda_path)
        stage = library.parent / "source"
        shutil.copytree(fa / "hopper", stage, dirs_exist_ok=True)
        for source in (ROOT / "native").iterdir():
            if source.suffix in {".h", ".hpp", ".cu"}:
                shutil.copy2(source, stage / source.name)
        config = json.loads((ROOT / "config.json").read_text())
        definitions = [
            "FLASHATTENTION_DISABLE_FP8_TWO_LEVEL_ACCUMULATION",
            f"FA3_OPT_DISABLE_SCHEDULER_BARRIER={int(variant == 'ncu')}",
            f"FA3_DENSE_REPACK={int(config['dense_repack'])}",
            f"FA3_PACK_GQA={int(config['pack_gqa'])}",
        ]
        cmd = [
            str(cuda / "bin/nvcc"),
            "-std=c++20",
            "-O3",
            "-DNDEBUG",
            "--shared",
            "-Xcompiler=-fPIC",
            "-gencode=arch=compute_90a,code=sm_90a",
            "--use_fast_math",
            "-lineinfo",
            "--expt-relaxed-constexpr",
            "--expt-extended-lambda",
            "--threads=4",
            "-DCUTE_USE_PACKED_TUPLE=1",
            "-DCUTLASS_ENABLE_TENSOR_CORE_MMA=1",
            "-DCUTLASS_ENABLE_GDC_FOR_SM90",
            "-DCUTE_SM90_EXTENDED_MMA_SHAPES_ENABLED",
            "-DFLASHATTENTION_DISABLE_BACKWARD",
            "-DFLASHATTENTION_DISABLE_DROPOUT",
            "-DFLASHATTENTION_DISABLE_UNEVEN_K",
            "-DFLASHATTENTION_VARLEN_ONLY",
            "-DFLASHATTENTION_DISABLE_SPARSE_MASK",
            "-DFLASHATTENTION_DISABLE_SM8x",
            "-Xptxas=-v,-warn-spills",
            *[f"-D{x}" for x in definitions],
            f"-I{stage}",
            f"-I{cutlass / 'include'}",
            f"-I{cutlass / 'tools/util/include'}",
            str(stage / "launch.cu"),
            str(stage / "flash_prepare_scheduler.cu"),
            f"-L{cuda / 'lib'}",
            "-lcuda",
            "-o",
            str(library.with_suffix(".partial.so")),
        ]
        metadata = dict(
            config=config,
            variant=variant,
            command=cmd,
            compiler=subprocess.check_output(
                [str(cuda / "bin/nvcc"), "--version"], text=True
            ),
            source_files={
                p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in (ROOT / "native").iterdir()
                if p.is_file()
            },
        )
        with (library.parent / "build.log").open("w") as log:
            result = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
        metadata["exit_code"] = result.returncode
        (library.parent / "build.json").write_text(
            json.dumps(metadata, indent=2) + "\n"
        )
        if result.returncode:
            raise RuntimeError(
                f"FA3 standalone build failed; see {library.parent / 'build.log'}"
            )
        library.with_suffix(".partial.so").replace(library)
        metadata["binary_sha256"] = hashlib.sha256(library.read_bytes()).hexdigest()
        (library.parent / "build.json").write_text(
            json.dumps(metadata, indent=2) + "\n"
        )
    return library


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", default="default")
    parser.add_argument("--deps-dir", type=Path)
    parser.add_argument("--cuda-path", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--print-path", action="store_true")
    args = parser.parse_args()
    if args.print_path:
        print(artifact_path(args.variant))
    else:
        print(
            build(
                variant=args.variant,
                deps_dir=args.deps_dir,
                cuda_path=args.cuda_path,
                output=args.output,
            )
        )
