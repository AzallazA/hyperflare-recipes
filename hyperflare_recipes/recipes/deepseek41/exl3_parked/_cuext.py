# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Standalone sm_120a CUDA extension builder and precompiled `.so` loader for `exl3_parked`."""

from __future__ import annotations

import hashlib
import importlib.util
import os
from pathlib import Path
from types import ModuleType

KERNELS_ROOT = Path(__file__).resolve().parent / "kernels"
DEFAULT_BUILD_ROOT = KERNELS_ROOT / "build"


def build_root() -> Path:
    override = os.environ.get("FLARE_EXL3_BUILD_DIR", "").strip()
    return Path(override).expanduser().resolve() if override else DEFAULT_BUILD_ROOT


def source_digest(
    files: list[Path],
    *,
    extra_cflags: tuple[str, ...] = (),
    extra_cuda_cflags: tuple[str, ...] = (),
) -> str:
    h = hashlib.sha256()
    for flag in extra_cflags:
        h.update(b"C:")
        h.update(flag.encode())
    for flag in extra_cuda_cflags:
        h.update(b"CU:")
        h.update(flag.encode())
    for path in sorted(Path(p).resolve() for p in files):
        h.update(path.name.encode())
        h.update(b"\0")
        h.update(path.read_bytes())
        h.update(b"\0")
    return h.hexdigest()[:16]


def _load_prebuilt(module_name: str, so_path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(module_name, str(so_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"unable to create import spec for {so_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build(
    name: str,
    sources: list[Path],
    digest_files: list[Path],
    *,
    extra_cflags: tuple[str, ...] = ("-O3",),
    extra_cuda_cflags: tuple[str, ...] = ("--use_fast_math", "-lineinfo"),
    extra_include_paths: tuple[Path, ...] = (),
    verbose: bool = False,
) -> ModuleType:
    """Load prebuilt `<name>_<digest>.so` if present, otherwise compile for `sm_120a` via torch cpp_extension."""
    tag = source_digest(digest_files, extra_cflags=extra_cflags, extra_cuda_cflags=extra_cuda_cflags)
    mod_name = f"{name}_{tag}"
    out_dir = build_root() / mod_name
    so_path = out_dir / f"{mod_name}.so"
    if so_path.is_file():
        return _load_prebuilt(mod_name, so_path)

    out_dir.mkdir(parents=True, exist_ok=True)
    prev_arch = os.environ.get("TORCH_CUDA_ARCH_LIST")
    if not prev_arch:
        os.environ["TORCH_CUDA_ARCH_LIST"] = "12.0a"
    try:
        from torch.utils.cpp_extension import load

        return load(
            name=mod_name,
            sources=[str(Path(s)) for s in sources],
            extra_include_paths=[str(Path(p)) for p in extra_include_paths] or None,
            extra_cflags=list(extra_cflags),
            extra_cuda_cflags=list(extra_cuda_cflags),
            build_directory=str(out_dir),
            verbose=verbose,
        )
    finally:
        if prev_arch is None:
            os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
