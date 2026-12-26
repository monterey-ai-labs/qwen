#!/usr/bin/env python3.12
"""Fetch and resume pinned benchmark weights. Run from the project root."""

import fcntl
import hashlib
import json
import os
import shutil
import time
from pathlib import Path
from urllib import parse, request

ROOT = Path.cwd() / ".local/qwen"
WEIGHTS, RAM, STATUS = ROOT / "weights", ROOT / "ram", ROOT / "status.json"
LINK, LINK_TO = WEIGHTS / "text_encoder/0.safetensors", "../../ram/0.safetensors"
RESERVE, MARGIN, CHUNK = 3584 * 1024**2, 350 * 1024**2, 4 * 1024**2
SOURCES = [
    (
        "Qwen/Qwen-Image-2.1-Turbo",
        "fc13ba1986fcb905854dc8de2f52eee395f49b5b",
        {
            n: n
            for n in (
                "model_index.json processor/chat_template.jinja processor/processor_config.json "
                "processor/tokenizer.json processor/tokenizer_config.json scheduler/scheduler_config.json "
                "transformer/config.json vae/config.json vae/diffusion_pytorch_model.safetensors"
            ).split()
        },
    ),
    (
        # Shard 2 only contains visual.* and lm_head.*. The text-only loader
        # drops both prefixes and uses the first two shards without an index.
        "mflux-community/qwen-image-2-1-turbo-mflux-q4",
        "84970354375db04f65d3cd23ee7890ca11956e37",
        {
            f"text_encoder/{n}": f"text_encoder/{n}"
            for n in (
                "0.safetensors",
                "1.safetensors",
                "config.json",
            )
        },
    ),
    (
        "abenzerps/Qwen-Image-2.1-Turbo-Quantized",
        "4de83c75b119a35a7f09bd15f824cf4543de45f3",
        {"qwen-image-2.1-turbo-MLX-4bit.safetensors": "transformer/model.safetensors"},
    ),
]
last_status = 0.0


class HTTPSOnly(request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, url):
        if not url.startswith("https://"):
            raise RuntimeError("Refusing non-HTTPS redirect")
        return super().redirect_request(req, fp, code, msg, headers, url)


OPENER = request.build_opener(HTTPSOnly)


def fetch(url, **headers):
    headers |= {"User-Agent": "model-fetch/1.0", "Accept-Encoding": "identity"}
    return OPENER.open(request.Request(url, headers=headers), timeout=60)


def publish(phase, running=True, force=False):
    global last_status
    if not force and time.monotonic() - last_status < 3:
        return
    if os.path.lexists(STATUS):
        if STATUS.is_symlink() or not {"at", "phase", "running"} <= set(
            json.loads(STATUS.read_text())
        ):
            raise RuntimeError(f"Refusing to replace unrecognized {STATUS}")
    temp = ROOT / f"status.{os.getpid()}.{time.time_ns()}.tmp"
    with temp.open("x") as f:
        json.dump({"at": time.time_ns() // 1_000_000, "phase": phase, "running": running}, f)
    os.replace(temp, STATUS)  # Only the script's own status file is ever replaced.
    last_status = time.monotonic()


def valid(path, info):
    size, kind, expected = info
    if path.stat().st_size != size:
        return False
    digest = hashlib.new(kind)
    if kind == "sha1":
        digest.update(f"blob {size}\0".encode())
    with path.open("rb") as f:
        while chunk := f.read(CHUNK):
            digest.update(chunk)
            publish("Verifying weights")
    return digest.hexdigest() == expected


def regular(path):
    if path.is_symlink() or (path.exists() and not path.is_file()):
        raise RuntimeError(f"Refusing symlink or non-regular file: {path}")
    return path.exists()


def destination(name):
    path = WEIGHTS / name
    if path == LINK and path.is_symlink():
        target = RAM / "0.safetensors"
        if os.readlink(path) != LINK_TO or path.resolve() != target.resolve():
            raise RuntimeError(f"Nonstandard symlink: {path}")
        return target
    return path


def anchor(path):
    while not path.exists():
        if path.is_symlink():
            raise RuntimeError(f"Dangling directory symlink (mount its drive): {path}")
        path = path.parent
    return path


def reserve(path):
    # The temporary RAM volume carries one 2 GB shard, never user data.
    if RAM.is_mount() and path.resolve().is_relative_to(RAM.resolve()):
        return 64 << 20
    return RESERVE


def check_space(pending):
    volumes = {}
    for target, part, info in pending:
        base = anchor(target.parent)
        item = volumes.setdefault(base.stat().st_dev, [base, reserve(base) + MARGIN, False])
        item[1] += info[0] - (part.stat().st_size if part.exists() else 0)
        item[2] |= target == RAM / "0.safetensors"
    for base, need, uses_ram in volumes.values():
        free = shutil.disk_usage(base).free
        if free < need:
            hint = f"Free space on the volume containing {base}."
            if uses_ram and not RAM.is_mount():
                hint = f"Mount a fresh empty temporary volume at {RAM}, then rerun."
            raise RuntimeError(f"Need {need / 1024**3:.2f} GiB, have {free / 1024**3:.2f}. {hint}")


def download(url, target, part, info, done, total):
    size = info[0]
    have = part.stat().st_size if part.exists() else 0
    if have < size:
        with fetch(url, **({"Range": f"bytes={have}-"} if have else {})) as response:
            if response.status != (206 if have else 200):
                raise RuntimeError(f"Unexpected HTTP {response.status}; kept {part}")
            if have and response.headers.get("Content-Range") != f"bytes {have}-{size - 1}/{size}":
                raise RuntimeError(f"Bad Content-Range; kept {part}")
            with part.open("ab") as f:
                while chunk := response.read(CHUNK):
                    if have + len(chunk) > size:
                        raise RuntimeError(f"Oversized response for {target}")
                    if shutil.disk_usage(part.parent).free - len(chunk) < reserve(part.parent):
                        raise RuntimeError(f"Disk reserve reached; free space and rerun: {part}")
                    f.write(chunk)
                    have += len(chunk)
                    publish(f"Downloading weights · {100 * (done + have) // total}%")
    if have != size:
        raise RuntimeError(f"Incomplete download; rerun to resume: {part}")
    if not valid(part, info):
        raise RuntimeError(f"Hash mismatch; inspect and move aside manually: {part}")
    if os.path.lexists(target):
        raise RuntimeError(f"Refusing to overwrite: {target}")
    os.rename(part, target)


def run():
    publish("Checking files", force=True)
    files = []
    checksums = json.loads(Path(__file__).with_name("checksums.json").read_text())
    for repo, sha, names in SOURCES:
        for remote, local in names.items():
            spec = checksums[local]
            kind = "sha256" if "sha256" in spec else "sha1"
            info = (spec["size"], kind, spec[kind])
            url = f"https://huggingface.co/{repo}/resolve/{sha}/{parse.quote(remote)}"
            files.append((local, url, info))
    linkable = LINK.parent.resolve() == ROOT.resolve() / "weights/text_encoder"
    if (
        RAM.is_mount()
        and linkable
        and not os.path.lexists(LINK)
        and not os.path.lexists(LINK.with_name(LINK.name + ".part"))
    ):
        LINK.parent.mkdir(parents=True, exist_ok=True)
        LINK.symlink_to(LINK_TO)
    total, done, pending, urls = sum(f[2][0] for f in files), 0, [], {}
    for local, url, info in files:
        target = destination(local)
        part = target.with_name(target.name + ".part")
        if regular(target):
            if not valid(target, info):
                raise RuntimeError(f"Existing file fails verification; left untouched: {target}")
            done += info[0]
            continue
        if regular(part) and part.stat().st_size > info[0]:
            raise RuntimeError(f"Oversized partial file; move aside manually: {part}")
        pending.append((target, part, info))
        urls[target] = url
    check_space(pending)
    done += sum(part.stat().st_size for _, part, _ in pending if part.exists())
    for index, (target, part, info) in enumerate(pending):
        check_space(pending[index:])
        target.parent.mkdir(parents=True, exist_ok=True)
        existing = part.stat().st_size if part.exists() else 0
        publish(f"Downloading weights · {100 * done // total}%")
        download(urls[target], target, part, info, done - existing, total)
        done += info[0] - existing
    publish("Weights ready", running=False, force=True)


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    lock = os.open(ROOT, os.O_RDONLY)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            run()
        except BaseException:
            try:
                publish("Download stopped", running=False, force=True)
            except (OSError, ValueError, RuntimeError, TypeError):
                pass  # Preserve the original error.
            raise
    finally:
        os.close(lock)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        raise SystemExit(f"ERROR: {type(error).__name__}: {error}")
