"""Resumable, pinned model transfer. Only a verified directory is published."""

from __future__ import annotations

import asyncio
import shutil
import time
import uuid
from pathlib import Path

import httpx

from subforge.core.asr import transcribe2_model as model
from subforge.core.utils.download_progress import DownloadEstimator


async def download(dest: Path, notify, *, transport=None):
    if await asyncio.to_thread(model.ready, dest):
        return
    stage = dest.with_name(f".{dest.name}-{model.REVISION[:12]}.part")
    if stage.is_symlink() or dest.is_symlink():
        raise ValueError("模型目录是符号链接，请先确认模型存储目录")
    stage.mkdir(parents=True, exist_ok=True)
    estimator = DownloadEstimator()
    total = sum(size for size, _ in model.FILES.values())
    last = transferred = 0
    counts = {}
    for name, (size, _) in model.FILES.items():
        p = stage / name
        if p.is_symlink() or p.parent.is_symlink():
            raise ValueError("模型临时文件路径异常")
        counts[name] = min(size, p.stat().st_size) if p.is_file() else 0
    if shutil.disk_usage(stage).free < total - sum(counts.values()):
        raise OSError("模型目录剩余空间不足，请至少预留 4.4 GB")

    def report(force=False, message="正在下载 Transcribe 2…"):
        nonlocal last
        now = time.monotonic()
        if force or now - last >= 0.4:
            last = now
            notify(message, estimator.update(sum(counts.values()), total, transferred, now))

    report(True)
    async with httpx.AsyncClient(
        follow_redirects=True,
        timeout=45,
        transport=transport,
        headers={"Accept-Encoding": "identity"},
    ) as client:
        for name, (size, _) in model.FILES.items():
            path = stage / name
            path.parent.mkdir(parents=True, exist_ok=True)
            if await asyncio.to_thread(model.verified_file, stage, name):
                continue
            if counts[name] >= size:
                path.unlink()
                counts[name] = 0
            url = f"https://huggingface.co/{model.REPO}/resolve/{model.REVISION}/{name}"
            for attempt in range(3):
                offset = counts[name]
                try:
                    headers = {"Range": f"bytes={offset}-"} if offset else {}
                    async with client.stream("GET", url, headers=headers) as response:
                        response.raise_for_status()
                        if response.status_code == 206:
                            if (
                                response.headers.get("Content-Range")
                                != f"bytes {offset}-{size - 1}/{size}"
                            ):
                                raise ValueError("模型下载的断点响应与请求不符")
                        elif response.status_code == 200:
                            counts[name] = offset = 0
                        else:
                            raise ValueError("模型服务器响应异常")
                        with path.open("ab" if offset else "wb") as out:
                            async for block in response.aiter_bytes(512 * 1024):
                                if counts[name] + len(block) > size:
                                    raise ValueError("模型文件超出预期大小")
                                out.write(block)
                                counts[name] += len(block)
                                transferred += len(block)
                                report()
                    if counts[name] != size:
                        raise OSError("下载中断，可继续下载")
                    break
                except (httpx.TransportError, OSError):
                    if attempt == 2:
                        raise
                    report(True, "连接中断，正在重试…")
                    await asyncio.sleep(2**attempt)
            report(True, "正在校验 Transcribe 2 文件…")
            if not await asyncio.to_thread(model.verified_file, stage, name):
                path.unlink(missing_ok=True)
                raise ValueError(f"{name} 校验失败，请重试")
    if not await asyncio.to_thread(model.ready, stage):
        raise ValueError("Transcribe 2 模型不完整")
    backup = None
    if dest.exists():
        backup = dest.with_name(f".{dest.name}-incomplete-{uuid.uuid4().hex}")
        dest.rename(backup)
    try:
        stage.rename(dest)
    except OSError:
        if backup:
            backup.rename(dest)
        raise
