"""Fetch the official XML export of a statute from gesetze-im-internet.de.

Each statute is published as `<slug>/xml.zip` containing a single XML file.
Downloads are cached in `data/laws/raw/<slug>.zip`; the zip can also be placed
there by hand (browser download) when the machine running this has no access
to the site.
"""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import httpx

from .sources import LawSource

USER_AGENT = "contract-checker/0.1 (+local research tool; contact via project repo)"


class DownloadError(RuntimeError):
    pass


def raw_zip_path(source: LawSource, raw_dir: Path) -> Path:
    return raw_dir / f"{source.slug}.zip"


def download_zip(source: LawSource, raw_dir: Path, timeout: float = 60.0) -> Path:
    raw_dir.mkdir(parents=True, exist_ok=True)
    target = raw_zip_path(source, raw_dir)
    try:
        with httpx.Client(
            headers={"User-Agent": USER_AGENT}, follow_redirects=True, timeout=timeout
        ) as client:
            resp = client.get(source.xml_url)
            resp.raise_for_status()
    except httpx.HTTPError as exc:
        raise DownloadError(
            f"Could not download {source.abbrev} from {source.xml_url}: {exc}\n"
            f"If this machine cannot reach gesetze-im-internet.de, download the file in a "
            f"browser and save it as {target}, then re-run with --skip-download."
        ) from exc
    if not zipfile.is_zipfile(io.BytesIO(resp.content)):
        raise DownloadError(f"{source.xml_url} did not return a zip file (slug wrong?)")
    target.write_bytes(resp.content)
    return target


def read_xml_from_zip(zip_path: Path) -> bytes:
    with zipfile.ZipFile(zip_path) as zf:
        names = [n for n in zf.namelist() if n.lower().endswith(".xml")]
        if not names:
            raise DownloadError(f"{zip_path} contains no XML file")
        if len(names) > 1:  # never seen in practice; take the largest to be safe
            names.sort(key=lambda n: zf.getinfo(n).file_size, reverse=True)
        return zf.read(names[0])


def fetch_law_xml(
    source: LawSource, raw_dir: Path, *, skip_download: bool = False, force: bool = False
) -> bytes:
    """Return the XML bytes for `source`, downloading unless cached or disallowed."""
    zip_path = raw_zip_path(source, raw_dir)
    if force or not zip_path.exists():
        if skip_download:
            raise DownloadError(
                f"{zip_path} is missing and downloads are disabled. "
                f"Save {source.xml_url} there first."
            )
        download_zip(source, raw_dir)
    return read_xml_from_zip(zip_path)
