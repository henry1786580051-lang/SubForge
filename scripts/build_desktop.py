#!/usr/bin/env python3
"""Build a desktop bundle for the current platform with PyInstaller."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import os
import platform
import plistlib
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SPEC_FILE = ROOT / "SubForge.spec"
BUILD_DIR = ROOT / "build"
DIST_DIR = ROOT / "dist"
ARTIFACT_DIR = ROOT / "artifacts"
RUNTIME_DIR = BUILD_DIR / "desktop-runtime"
FRONTEND_DIR = ROOT / "frontend"
FRONTEND_OUT_DIR = FRONTEND_DIR / "out"
WHISPER_CPP_WINDOWS_URL = (
    "https://github.com/ggml-org/whisper.cpp/releases/download/v1.9.1/whisper-bin-x64.zip"
)
WHISPER_CPP_WINDOWS_SHA256 = "7d8be46ecd31828e1eb7a2ecdd0d6b314feafd82163038ab6092594b0a063539"
FFMPEG_VERSION = "8.1.2"
FFMPEG_ARCHIVES = {
    ("Darwin", "arm64"): (
        (
            "https://ffmpeg.martin-riedl.de/download/macos/arm64/1783011502_8.1.2/ffmpeg.zip",
            "ef1aa60006c7b77ce170c1608c08d8e4ba1c30c5746f2ac986ded932d0ac2c3c",
        ),
        (
            "https://ffmpeg.martin-riedl.de/download/macos/arm64/1783011502_8.1.2/ffprobe.zip",
            "c39787f4af7a3932502d2d48db6f6feaaa836b48a73ef78c32cc3285df61dfaf",
        ),
    ),
    ("Darwin", "x86_64"): (
        (
            "https://ffmpeg.martin-riedl.de/download/macos/amd64/1783018342_8.1.2/ffmpeg.zip",
            "a52ef43883f44c219766d4b3bdde4e635b35465d0b704c01c3a0566b59775df9",
        ),
        (
            "https://ffmpeg.martin-riedl.de/download/macos/amd64/1783018342_8.1.2/ffprobe.zip",
            "5408ca588c8c72b0dde3afe676d0a7acf25ef97e55ae6eba5c7bede1cda42695",
        ),
    ),
    ("Windows", "x86_64"): (
        (
            "https://github.com/GyanD/codexffmpeg/releases/download/8.1.2/ffmpeg-8.1.2-essentials_build.zip",
            "db580001caa24ac104c8cb856cd113a87b0a443f7bdf47d8c12b1d740584a2ec",
        ),
    ),
}
MANAGED_DIST_OUTPUT_PATTERN = re.compile(r"^SubForge(?: \d+)?(?:\.app)?$")


def _run(cmd: list[str], **kwargs) -> subprocess.CompletedProcess:
    print("+ " + " ".join(cmd))
    kwargs.setdefault("cwd", str(ROOT))
    kwargs.setdefault("check", True)
    return subprocess.run(cmd, **kwargs)


def _npm_command() -> str:
    npm = shutil.which("npm.cmd") if platform.system() == "Windows" else shutil.which("npm")
    if npm:
        return npm
    return "npm.cmd" if platform.system() == "Windows" else "npm"


def _requires_mlx_metallib() -> bool:
    return platform.system() == "Darwin" and platform.machine().lower() in {"arm64", "aarch64"}


def _release_version(value: str) -> str:
    """Normalize VCS development metadata to the user-facing release version."""
    return value.strip().lstrip("v").split(".dev", 1)[0]


def _version() -> str:
    explicit_version = os.environ.get("SUBFORGE_BUILD_VERSION", "").strip()
    if explicit_version:
        return _release_version(explicit_version)

    # Generated version files can remain stale between releases. Prefer the
    # latest version tag reachable from the checked-out commit whenever VCS
    # metadata is available, including normal CI tag builds.
    try:
        result = subprocess.run(
            ["git", "describe", "--tags", "--match", "v[0-9]*", "--abbrev=0"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
        )
        if result.returncode == 0 and result.stdout.strip():
            return _release_version(result.stdout)
    except OSError:
        pass

    version_file = ROOT / "subforge" / "_version.py"
    if version_file.is_file():
        match = re.search(
            r"^__version__\s*=\s*(?:version\s*=\s*)?['\"]([^'\"]+)['\"]",
            version_file.read_text(encoding="utf-8"),
            re.MULTILINE,
        )
        if match:
            return _release_version(match.group(1))
    try:
        import importlib.metadata

        return _release_version(importlib.metadata.version("subforge"))
    except Exception:
        pass
    return "0.0.0-dev"


def ensure_version_file(version: str) -> bytes | None:
    """Inject the build version and return the original file for restoration."""
    version_file = ROOT / "subforge" / "_version.py"
    original = version_file.read_bytes() if version_file.exists() else None
    version_file.write_text(f'__version__ = "{version}"\n', encoding="utf-8")
    print(f"Injected {version_file.relative_to(ROOT)} ({version})")
    return original


def restore_version_file(original: bytes | None) -> None:
    version_file = ROOT / "subforge" / "_version.py"
    if original is None:
        version_file.unlink(missing_ok=True)
    else:
        version_file.write_bytes(original)


def clean() -> None:
    # Evaluation manifests and reports also live under artifacts/. They are
    # durable evidence, not disposable desktop build output.
    for path in [BUILD_DIR, DIST_DIR, FRONTEND_DIR / ".next"]:
        if path.exists():
            print(f"Removing {path.relative_to(ROOT)}")
            shutil.rmtree(path)


def clean_managed_dist_outputs() -> list[Path]:
    """Remove stale SubForge bundles without touching unrelated dist artifacts."""
    if not DIST_DIR.is_dir():
        return []

    removed: list[Path] = []
    for path in DIST_DIR.iterdir():
        if not MANAGED_DIST_OUTPUT_PATTERN.fullmatch(path.name):
            continue
        print(f"Removing stale build output {path}")
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path)
        else:
            path.unlink(missing_ok=True)
        removed.append(path)
    return removed


def discard_standalone_macos_bundle() -> bool:
    """Keep only the user-facing .app after the macOS bundle is verified."""
    if platform.system() != "Darwin":
        return False
    standalone_bundle = DIST_DIR / "SubForge"
    if not standalone_bundle.exists():
        return False
    print(f"Removing intermediate macOS bundle {standalone_bundle}")
    shutil.rmtree(standalone_bundle)
    return True


def build_frontend(version: str, skip: bool = False) -> None:
    """Refresh the static frontend used by packaged desktop builds."""
    if skip:
        print("Skipping frontend build")
    elif (FRONTEND_DIR / "package.json").exists() and (FRONTEND_DIR / "node_modules").is_dir():
        _run(
            [_npm_command(), "run", "build"],
            cwd=str(FRONTEND_DIR),
            env={**os.environ, "NEXT_PUBLIC_APP_VERSION": version},
        )
    elif not skip:
        raise RuntimeError(
            "frontend/node_modules is not installed. Run `cd frontend && npm install`, "
            "or pass --skip-frontend-build to explicitly reuse frontend/out."
        )

    required = [
        FRONTEND_OUT_DIR / "index.html",
        FRONTEND_OUT_DIR / "_next",
    ]
    missing = [str(path.relative_to(ROOT)) for path in required if not path.exists()]
    if missing:
        raise RuntimeError("Missing frontend static export:\n  - " + "\n  - ".join(missing))


def _download_verified_archive(
    url: str,
    destination: Path,
    expected_sha256: str,
    *,
    attempts: int = 4,
    initial_delay: float = 5.0,
) -> Path:
    """Download a pinned archive with retries and verify its digest."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, attempts + 1):
        try:
            if not destination.exists():
                print(f"Downloading {url}")
                _download_file(url, destination)
            digest = hashlib.sha256(destination.read_bytes()).hexdigest()
            if digest != expected_sha256:
                destination.unlink(missing_ok=True)
                raise RuntimeError(
                    f"Archive checksum mismatch for {destination.name}: "
                    f"expected {expected_sha256}, got {digest}"
                )
            return destination
        except Exception as exc:
            destination.unlink(missing_ok=True)
            if attempt == attempts:
                raise
            delay = initial_delay * (2 ** (attempt - 1))
            print(
                f"FFmpeg download attempt {attempt}/{attempts} failed: {exc}. "
                f"Retrying in {delay:g}s..."
            )
            time.sleep(delay)
    raise RuntimeError("FFmpeg archive download retry loop exited unexpectedly")


def _download_file(url: str, destination: Path) -> None:
    request = urllib.request.Request(
        url,
        headers={"User-Agent": f"SubForge/{_version()} FFmpeg-runtime-fetcher"},
    )
    with urllib.request.urlopen(request, timeout=10 * 60) as response:
        with destination.open("wb") as output:
            shutil.copyfileobj(response, output)


def _ffmpeg_platform_key() -> tuple[str, str]:
    system = platform.system()
    machine = platform.machine().lower()
    if machine in {"amd64", "x64"}:
        machine = "x86_64"
    elif machine == "aarch64":
        machine = "arm64"
    key = (system, machine)
    if key not in FFMPEG_ARCHIVES:
        supported = ", ".join(f"{os_name}/{arch}" for os_name, arch in FFMPEG_ARCHIVES)
        raise RuntimeError(
            f"No FFmpeg {FFMPEG_VERSION} runtime for {system}/{machine}; supported: {supported}"
        )
    return key


def _safe_extract_zip(archive: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    destination_root = destination.resolve()
    with zipfile.ZipFile(archive) as zf:
        for member in zf.infolist():
            target = (destination / member.filename).resolve()
            if target != destination_root and destination_root not in target.parents:
                raise RuntimeError(f"Unsafe path in {archive.name}: {member.filename}")
        zf.extractall(destination)


def _find_ffmpeg_executable(directory: Path, name: str) -> Path:
    candidates = [path for path in directory.rglob(name) if path.is_file()]
    if len(candidates) != 1:
        raise RuntimeError(f"Expected one {name} in FFmpeg archive, found {len(candidates)}")
    return candidates[0]


def _validate_ffmpeg_runtime(ffmpeg: Path, ffprobe: Path) -> None:
    for executable in (ffmpeg, ffprobe):
        result = subprocess.run(
            [str(executable), "-version"],
            capture_output=True,
            text=True,
            check=True,
        )
        if f"version {FFMPEG_VERSION}" not in result.stdout.splitlines()[0]:
            raise RuntimeError(
                f"Unexpected {executable.name} version: {result.stdout.splitlines()[0]}"
            )

    encoders = subprocess.run(
        [str(ffmpeg), "-hide_banner", "-encoders"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    if " pcm_s16le " not in encoders:
        raise RuntimeError("Bundled FFmpeg does not include the PCM encoder required by ASR")


def _ffmpeg_runtime_files(ffmpeg: Path, ffprobe: Path) -> list[Path]:
    """Return executables and the shared libraries required by the platform build."""
    files = [ffmpeg, ffprobe]
    if platform.system() == "Windows":
        files.extend(sorted(ffmpeg.parent.glob("*.dll")))
    return files


def prepare_ffmpeg() -> None:
    """Bundle the pinned FFmpeg/ffprobe runtime for the current platform."""
    key = _ffmpeg_platform_key()
    download_dir = BUILD_DIR / "downloads" / f"ffmpeg-{FFMPEG_VERSION}-{key[0]}-{key[1]}"
    extract_dir = BUILD_DIR / "ffmpeg-runtime"
    if extract_dir.exists():
        shutil.rmtree(extract_dir)
    extract_dir.mkdir(parents=True)

    for index, (url, digest) in enumerate(FFMPEG_ARCHIVES[key], start=1):
        archive = _download_verified_archive(
            url,
            download_dir / f"runtime-{index}.zip",
            digest,
        )
        _safe_extract_zip(archive, extract_dir)

    executable_suffix = ".exe" if key[0] == "Windows" else ""
    ffmpeg_path = _find_ffmpeg_executable(extract_dir, f"ffmpeg{executable_suffix}")
    ffprobe_path = _find_ffmpeg_executable(extract_dir, f"ffprobe{executable_suffix}")
    if key[0] != "Windows":
        for executable in (ffmpeg_path, ffprobe_path):
            executable.chmod(executable.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    _validate_ffmpeg_runtime(ffmpeg_path, ffprobe_path)

    runtime_bin = RUNTIME_DIR / "resource" / "bin"
    runtime_bin.mkdir(parents=True, exist_ok=True)
    for src in _ffmpeg_runtime_files(ffmpeg_path, ffprobe_path):
        dst = runtime_bin / src.name
        if dst.exists():
            dst.chmod(dst.stat().st_mode | stat.S_IWUSR)
        shutil.copy2(src, dst)
        if platform.system() != "Windows":
            mode = dst.stat().st_mode
            dst.chmod(
                mode | stat.S_IRUSR | stat.S_IWUSR | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH
            )
        print(f"Bundled {dst.relative_to(ROOT)}")


def prepare_whisper_cpp() -> None:
    """Bundle the official whisper.cpp CLI and DLLs in Windows builds."""
    if platform.system() != "Windows":
        return

    archive = BUILD_DIR / "downloads" / "whisper-bin-x64-v1.9.1.zip"
    archive.parent.mkdir(parents=True, exist_ok=True)
    if not archive.exists():
        print(f"Downloading {WHISPER_CPP_WINDOWS_URL}")
        urllib.request.urlretrieve(WHISPER_CPP_WINDOWS_URL, archive)

    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    if digest != WHISPER_CPP_WINDOWS_SHA256:
        archive.unlink(missing_ok=True)
        raise RuntimeError(
            "whisper.cpp archive checksum mismatch: "
            f"expected {WHISPER_CPP_WINDOWS_SHA256}, got {digest}"
        )

    extract_dir = BUILD_DIR / "whisper-cpp-windows"
    if extract_dir.exists():
        shutil.rmtree(extract_dir)
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(extract_dir)

    runtime_bin = RUNTIME_DIR / "resource" / "bin"
    runtime_bin.mkdir(parents=True, exist_ok=True)
    runtime_files = [
        path
        for path in extract_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in {".exe", ".dll"}
    ]
    cli = next((path for path in runtime_files if path.name.lower() == "whisper-cli.exe"), None)
    if cli is None:
        raise RuntimeError("Official whisper.cpp archive does not contain whisper-cli.exe")
    for source in runtime_files:
        shutil.copy2(source, runtime_bin / source.name)
    print(f"Bundled whisper.cpp runtime: {cli.name} and required DLLs")


def prepare_native_bootloader() -> Path | None:
    """Build the AppKit host against the selected SDK, not a wheel's old SDK."""
    if platform.system() != "Darwin":
        return None
    sdk = _run(["xcrun", "--show-sdk-version"], capture_output=True, text=True).stdout.strip()
    if int(sdk.split(".")[0]) < 26:
        return None
    import PyInstaller

    if PyInstaller.__version__ != "6.20.0":
        raise RuntimeError(
            "Update the pinned native bootloader source for this PyInstaller version"
        )
    cache = BUILD_DIR / "native-bootloader"
    source = cache / "pyinstaller-6.20.0"
    binary = source / "PyInstaller" / "bootloader" / "Darwin-64bit" / "runw"
    stamp = cache / "sdk-build.txt"
    sdk_path = _run(["xcrun", "--show-sdk-path"], capture_output=True, text=True).stdout.strip()
    identity = f"{sdk}\n{sdk_path}\n{platform.machine()}\n{PyInstaller.__version__}\n"
    if binary.exists() and stamp.exists() and stamp.read_text() == identity:
        return binary
    archive = _download_verified_archive(
        "https://files.pythonhosted.org/packages/46/60/d03d52e6690d4e9caf333dcd14550cde634ce6c118b3bc8fa3112c3186fd/pyinstaller-6.20.0.tar.gz",
        cache / "pyinstaller-6.20.0.tar.gz",
        "95c5c7e03d5d61e9dfb8ef259c699cf492bb1041beb6dbe83696608cec07347a",
    )
    if not (source / "bootloader" / "waf").exists():
        with tarfile.open(archive) as tar:
            tar.extractall(cache, filter="data")
    env = os.environ.copy()
    env.update(SDKROOT=sdk_path, MACOSX_DEPLOYMENT_TARGET="11.0")
    _run([sys.executable, "waf", "all", "--no-universal2"], cwd=str(source / "bootloader"), env=env)
    if not binary.exists():
        raise RuntimeError("Native AppKit bootloader build did not produce runw")
    stamp.write_text(identity)
    return binary


def build_pyinstaller(version: str) -> None:
    bootloader = prepare_native_bootloader()
    clean_managed_dist_outputs()
    env = os.environ.copy()
    env["VIDEOCAPTIONER_DESKTOP_RUNTIME_DIR"] = str(RUNTIME_DIR)
    env["SUBFORGE_BUILD_VERSION"] = version
    if bootloader:
        env["SUBFORGE_NATIVE_BOOTLOADER"] = str(bootloader)
    if platform.system() == "Darwin":
        env.setdefault("TORCH_USE_RTLD_GLOBAL", "1")
    _run(
        [
            sys.executable,
            "-m",
            "PyInstaller",
            str(SPEC_FILE),
            "--noconfirm",
            "--distpath",
            str(DIST_DIR),
            "--workpath",
            str(BUILD_DIR / "pyinstaller"),
        ],
        env=env,
    )


def inject_packaged_mlx_runtime() -> None:
    """Copy MLX packages without importing them during PyInstaller analysis."""
    if not _requires_mlx_metallib():
        return

    package_sources: dict[str, Path] = {}
    for package_name in ("mlx", "mlx_whisper", "mlx_audio"):
        spec = importlib.util.find_spec(package_name)
        if spec is None or not spec.submodule_search_locations:
            raise RuntimeError(
                f"Missing {package_name}; install the whisperx extra and transcribe2 group before packaging"
            )
        package_sources[package_name] = Path(next(iter(spec.submodule_search_locations)))

    bundle_roots = [
        DIST_DIR / "SubForge" / "_internal",
        DIST_DIR / "SubForge.app" / "Contents" / "Resources",
    ]
    for root in bundle_roots:
        if not root.exists():
            continue
        for package_name, source in package_sources.items():
            destination = root / package_name
            if destination.exists():
                shutil.rmtree(destination)
            shutil.copytree(
                source,
                destination,
                symlinks=True,
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"),
            )
            if package_name == "mlx_whisper":
                _make_packaged_mlx_numba_optional(destination)
            print(f"Injected {package_name} runtime: {destination.relative_to(ROOT)}")

    app_contents = DIST_DIR / "SubForge.app" / "Contents"
    resources = app_contents / "Resources"
    frameworks = app_contents / "Frameworks"
    if resources.is_dir() and frameworks.is_dir():
        for package_name in package_sources:
            link = frameworks / package_name
            if link.exists() or link.is_symlink():
                if link.is_dir() and not link.is_symlink():
                    shutil.rmtree(link)
                else:
                    link.unlink()
            link.symlink_to(Path("..") / "Resources" / package_name)
            print(f"Linked injected runtime: {link.relative_to(ROOT)}")


def _make_packaged_mlx_numba_optional(package_dir: Path) -> None:
    """Keep injected MLX Whisper importable without the 100+ MB LLVM runtime.

    SubForge requests segment timestamps from MLX Whisper and performs word
    alignment with WhisperX. MLX Whisper imports its optional DTW accelerator
    eagerly, so the frozen copy needs a correct Python fallback even though the
    accelerated function is not used by the production path.
    """
    timing_path = package_dir / "timing.py"
    if not timing_path.is_file():
        raise RuntimeError(f"Missing MLX Whisper timing module: {timing_path}")
    needle = "import mlx.core as mx\nimport numba\n"
    replacement = """import mlx.core as mx
try:
    import numba
except ImportError:
    class _NumbaFallback:
        @staticmethod
        def jit(*_args, **_kwargs):
            return lambda function: function

    numba = _NumbaFallback()
"""
    source = timing_path.read_text(encoding="utf-8")
    if replacement in source:
        return
    if needle not in source:
        raise RuntimeError("Unsupported MLX Whisper timing module; numba import not found")
    timing_path.write_text(source.replace(needle, replacement, 1), encoding="utf-8")


def patch_packaged_torch() -> None:
    """Patch PyInstaller-collected torch for macOS frozen import semantics.

    Some torch wheels successfully execute ``from torch._C import *`` inside a
    frozen app but do not leave the ``_C`` module binding in torch globals. The
    upstream torch module then crashes when it calls ``dir(_C)``. Importing the
    extension module explicitly at that point preserves normal Python behavior.
    """
    candidates = [
        DIST_DIR / "SubForge" / "_internal" / "torch" / "__init__.py",
        DIST_DIR / "SubForge.app" / "Contents" / "Resources" / "torch" / "__init__.py",
        DIST_DIR / "SubForge.app" / "Contents" / "Frameworks" / "torch" / "__init__.py",
    ]
    needle = "for name in dir(_C):\n"
    replacement = "import torch._C as _C\n\nfor name in dir(_C):\n"
    for path in candidates:
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8")
        if replacement in text:
            continue
        if needle not in text:
            continue
        path.write_text(text.replace(needle, replacement, 1), encoding="utf-8")
        print(f"Patched packaged torch import: {path.relative_to(ROOT)}")


def dedupe_packaged_torch_libs() -> None:
    """Replace duplicate top-level torch dylibs with symlinks to torch/lib."""
    bundle_roots = [
        DIST_DIR / "SubForge" / "_internal",
        DIST_DIR / "SubForge.app" / "Contents" / "Frameworks",
    ]
    for root in bundle_roots:
        target = root / "torch" / "lib" / "libtorch_cpu.dylib"
        duplicate = root / "libtorch_cpu.dylib"
        if not target.exists() or not duplicate.exists() or duplicate.is_symlink():
            continue
        if target.stat().st_size != duplicate.stat().st_size:
            continue
        duplicate.unlink()
        duplicate.symlink_to(Path("torch") / "lib" / "libtorch_cpu.dylib")
        print(f"Deduped torch library: {duplicate.relative_to(ROOT)}")


def patch_packaged_mlx_metallib() -> None:
    """Expose MLX's default Metal shader library where the loaded dylib expects it.

    PyInstaller collects ``mlx.metallib`` under ``mlx/lib`` but ``mlx.core`` loads
    the top-level ``libmlx.dylib`` via ``@loader_path/..``. At runtime MLX then
    looks next to that loaded dylib, so the ASR engine fails during import unless
    the metallib is also visible at the bundle root.
    """
    bundle_roots = [
        DIST_DIR / "SubForge" / "_internal",
        DIST_DIR / "SubForge.app" / "Contents" / "Resources",
        DIST_DIR / "SubForge.app" / "Contents" / "Frameworks",
    ]
    for root in bundle_roots:
        source = root / "mlx" / "lib" / "mlx.metallib"
        alias = root / "mlx.metallib"
        if not source.exists():
            continue
        if alias.exists() or alias.is_symlink():
            if alias.is_symlink() and alias.readlink() == Path("mlx") / "lib" / "mlx.metallib":
                continue
            alias.unlink()
        alias.symlink_to(Path("mlx") / "lib" / "mlx.metallib")
        print(f"Linked MLX metallib: {alias.relative_to(ROOT)}")


def resign_macos_app() -> None:
    """Refresh the signature after post-build bundle modifications.

    CI and unsigned developer machines keep using an ad-hoc signature. Local
    release builds may set ``SUBFORGE_CODESIGN_IDENTITY`` to a stable Apple
    signing identity so macOS Keychain can remember access decisions across
    rebuilds.
    """
    if platform.system() != "Darwin":
        return
    app = DIST_DIR / "SubForge.app"
    if not app.exists():
        return
    # Finder continuously attaches FinderInfo to app bundles assembled below
    # Desktop. Stage the bundle outside Finder's watched tree while signing so
    # the attribute cannot race codesign.
    with tempfile.TemporaryDirectory(
        prefix="subforge-codesign-", dir=tempfile.gettempdir()
    ) as temp:
        staged_app = Path(temp) / app.name
        shutil.move(app, staged_app)
        try:
            _run(["xattr", "-cr", str(staged_app)])
            identity = os.environ.get("SUBFORGE_CODESIGN_IDENTITY", "-").strip() or "-"
            _run(
                [
                    "codesign",
                    "--force",
                    "--deep",
                    "--sign",
                    identity,
                    str(staged_app),
                ]
            )
            _run(["codesign", "--verify", "--deep", "--strict", str(staged_app)])
        finally:
            if staged_app.exists():
                shutil.move(staged_app, app)


def _platform_tag() -> str:
    system = platform.system().lower()
    machine = platform.machine().lower().replace("amd64", "x64").replace("x86_64", "x64")
    if system == "darwin":
        system = "macos"
    return f"{system}-{machine}"


def _archive_dir(source: Path, archive: Path) -> None:
    archive.parent.mkdir(parents=True, exist_ok=True)
    if archive.exists():
        archive.unlink()
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for file in sorted(source.rglob("*")):
            if file.is_file():
                zf.write(file, file.relative_to(source.parent))
    print(f"Created {archive.relative_to(ROOT)}")


def _verify_data_root(data_root: Path, label: str) -> None:
    required = [
        data_root / "frontend" / "out" / "index.html",
        data_root / "frontend" / "out" / "_next",
        data_root / "resource" / "assets" / "logo.png",
        data_root
        / "resource"
        / "bin"
        / ("ffmpeg.exe" if platform.system() == "Windows" else "ffmpeg"),
        data_root
        / "resource"
        / "bin"
        / ("ffprobe.exe" if platform.system() == "Windows" else "ffprobe"),
    ]
    # Windows and Apple Silicon builds include this engine. Intel's base build
    # can omit it, but any build that installs it must retain its VAD data.
    if (
        platform.system() == "Windows"
        or _requires_mlx_metallib()
        or importlib.util.find_spec("faster_whisper") is not None
    ):
        required.append(data_root / "faster_whisper" / "assets" / "silero_vad_v6.onnx")
    if platform.system() == "Windows":
        required.extend(
            [
                data_root / "resource" / "bin" / "whisper-cli.exe",
            ]
        )
    if _requires_mlx_metallib():
        required.extend(
            [
                data_root / "mlx.metallib",
                data_root / "mlx" / "lib" / "mlx.metallib",
                data_root / "mlx_whisper" / "__init__.py",
                data_root / "mlx_audio" / "stt" / "models" / "cohere_asr_v2" / "cohere_asr_v2.py",
            ]
        )
    missing = [str(path.relative_to(ROOT)) for path in required if not path.exists()]
    if missing:
        raise RuntimeError(f"Missing bundled resources in {label}:\n  - " + "\n  - ".join(missing))


def _verify_macos_app(app: Path, expected_version: str) -> None:
    exe = app / "Contents" / "MacOS" / "SubForge"
    if not exe.exists():
        raise RuntimeError(f"Executable not found: {exe}")

    candidate_roots = [
        app / "Contents" / "Resources",
        app / "Contents" / "Frameworks",
    ]
    data_root = next(
        (root for root in candidate_roots if (root / "frontend" / "out" / "index.html").exists()),
        None,
    )
    if data_root is None:
        roots = "\n  - ".join(str(root.relative_to(ROOT)) for root in candidate_roots)
        raise RuntimeError(f"Cannot locate packaged frontend in macOS app. Checked:\n  - {roots}")

    _verify_data_root(data_root, str(app.relative_to(ROOT)))
    info_plist = app / "Contents" / "Info.plist"
    with info_plist.open("rb") as file:
        bundle_info = plistlib.load(file)
    actual_version = bundle_info.get("CFBundleShortVersionString")
    if actual_version != expected_version:
        raise RuntimeError(
            f"macOS bundle version mismatch: expected {expected_version}, got {actual_version}"
        )
    print(f"Verified macOS app bundle: {app.relative_to(ROOT)}")


def verify_bundle(version: str) -> None:
    bundle = DIST_DIR / "SubForge"
    if platform.system() == "Windows":
        exe = bundle / "SubForge.exe"
    else:
        exe = bundle / "SubForge"
    if not exe.exists():
        raise RuntimeError(f"Executable not found: {exe}")

    _verify_data_root(bundle / "_internal", str(bundle.relative_to(ROOT)))
    print(f"Verified desktop bundle: {bundle.relative_to(ROOT)}")
    app = DIST_DIR / "SubForge.app"
    if platform.system() == "Darwin" and app.exists():
        _verify_macos_app(app, version)


def archive(version: str) -> None:
    bundle = DIST_DIR / "SubForge"
    tag = _platform_tag()
    flavor = os.environ.get("SUBFORGE_BUILD_FLAVOR", "").strip().lower()
    suffix = f"-{flavor}" if flavor else ""
    _archive_dir(bundle, ARTIFACT_DIR / f"SubForge-{version}-{tag}{suffix}.zip")
    app = DIST_DIR / "SubForge.app"
    if app.exists():
        _archive_dir(app, ARTIFACT_DIR / f"SubForge-{version}-{tag}{suffix}-app.zip")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Remove build, dist, and frontend build cache first",
    )
    parser.add_argument(
        "--no-archive", action="store_true", help="Build and verify without creating zip archives"
    )
    parser.add_argument(
        "--skip-frontend-build",
        action="store_true",
        help="Use the existing frontend/out static export",
    )
    args = parser.parse_args()

    version = _version()
    if args.clean:
        clean()
    original_version_file = ensure_version_file(version)
    try:
        build_frontend(version, skip=args.skip_frontend_build)
        prepare_ffmpeg()
        prepare_whisper_cpp()
        build_pyinstaller(version)
        inject_packaged_mlx_runtime()
        patch_packaged_torch()
        dedupe_packaged_torch_libs()
        patch_packaged_mlx_metallib()
        resign_macos_app()
        verify_bundle(version)
        if not args.no_archive:
            archive(version)
        discard_standalone_macos_bundle()
    finally:
        restore_version_file(original_version_file)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
