"""
Makes huggingface_hub continue part-downloaded files instead of starting again.

Since huggingface_hub downloads every attempt to a randomly named temporary file,
a paused or interrupted file normally restarts from zero. That is a sensible
default when several processes may share a folder, but Model Vault only ever runs
one download at a time, so it can safely keep one fixed part-file per file:

    <model>/.cache/huggingface/download/<name hash>.<sha256>.incomplete

Data is only ever appended in order, so the size of the part-file is the point to
continue from. A continued file must match its SHA-256 before it is accepted.

This replaces one private function in huggingface_hub, so the versions are pinned
in the Dockerfile. If that function ever changes shape, install() leaves the
library alone: downloads still work, but interrupted files start again.
"""
import hashlib
import inspect
import re
from pathlib import Path

from huggingface_hub import file_download as fd

SHA256 = re.compile(r"[0-9a-f]{64}")
PART_FILE = re.compile(r"[^.]+\.[0-9a-f]{64}\.incomplete")
EXPECTED_PARAMS = {
    "incomplete_path", "destination_path", "url_to_download", "headers", "expected_size",
    "filename", "force_download", "etag", "xet_file_data", "tqdm_class",
}


def sha256_of(path: Path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(8 * 1024 * 1024):
            h.update(block)
    return h.hexdigest()


def xet_append(f, offset, xet_file_data, headers, expected_size):
    """Stream a Xet-stored file, in order, from `offset` to the end."""
    from hf_xet import XetFileInfo
    from huggingface_hub.utils._xet import (get_xet_session, refresh_xet_connection_info,
                                            xet_headers_without_auth)

    conn = refresh_xet_connection_info(file_data=xet_file_data, headers=headers)
    with get_xet_session().new_download_stream_group(
        endpoint=conn.endpoint,
        token=conn.access_token,
        token_expiry_unix_secs=conn.expiration_unix_epoch,
        token_refresh_url=xet_file_data.refresh_route,
        token_refresh_headers=headers,
        custom_headers=xet_headers_without_auth(headers),
    ) as group:
        info = XetFileInfo(xet_file_data.file_hash, expected_size)
        for chunk in group.download_stream(info, start=offset or None):
            f.write(chunk)


def download(incomplete_path, destination_path, url_to_download, headers, expected_size, filename,
             force_download, etag, xet_file_data, tqdm_class=None):
    """Stand-in for huggingface_hub.file_download._download_to_tmp_and_move."""
    if destination_path.exists() and not force_download:
        return
    part = Path(incomplete_path)
    # Only files identified by a SHA-256 can be checked afterwards. The rest are small text files.
    can_resume = bool(etag and SHA256.fullmatch(etag) and expected_size)
    offset = part.stat().st_size if can_resume and part.exists() else 0
    if offset and offset > expected_size:
        offset = 0

    if expected_size is not None:
        fd._check_disk_space(expected_size - offset, part.parent)
    if offset:
        print(f"Continuing {filename} from {offset / 1e6:,.0f} of {expected_size / 1e6:,.0f} MB", flush=True)

    with part.open("r+b" if offset else "wb") as f:
        f.seek(offset)
        if offset != expected_size:
            if xet_file_data is not None and fd.is_xet_available():
                xet_append(f, offset, xet_file_data, headers, expected_size)
            else:
                fd.http_get(url_to_download, f, resume_size=offset, headers=headers,
                            expected_size=expected_size, tqdm_class=tqdm_class)

    size = part.stat().st_size
    if expected_size is not None and size != expected_size:
        if size > expected_size:
            part.unlink(missing_ok=True)
        raise OSError(f"{filename}: got {size} of {expected_size} bytes")
    if offset and sha256_of(part) != etag:
        part.unlink(missing_ok=True)
        raise OSError(f"{filename}: the continued file failed its checksum and will be downloaded again")
    fd._chmod_and_move(part, destination_path)


def clear_unusable_parts(local_dir):
    """Remove part-files that can't be continued, such as those left by older versions."""
    for p in (Path(local_dir) / ".cache" / "huggingface" / "download").rglob("*.incomplete"):
        if not PART_FILE.fullmatch(p.name):
            p.unlink(missing_ok=True)


def install():
    """Switch on resuming. Returns False if this huggingface_hub version isn't compatible."""
    original = getattr(fd, "_download_to_tmp_and_move", None)
    needed = ("http_get", "is_xet_available", "_check_disk_space", "_chmod_and_move")
    if original is None or set(inspect.signature(original).parameters) != EXPECTED_PARAMS \
            or not all(hasattr(fd, n) for n in needed):
        return False
    fd._download_to_tmp_and_move = download
    return True
