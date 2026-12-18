"""Download one KITTI raw drive (LiDAR, left color camera, GPS/IMU, tracklets, calibration).

Only the needed members are pulled out of the drive archive with HTTP range requests, so the
other three cameras are never downloaded.

    python -m lidar3d.fetch --drive 2011_09_26_drive_0015 --frames 0:250
"""

import argparse
import io
import re
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
import zipfile
from pathlib import Path

from tqdm import tqdm

BASE_URL = "https://s3.eu-central-1.amazonaws.com/avg-kitti/raw_data"
MEMBERS = re.compile(r"/(velodyne_points/data|image_02/data|oxts/data)/(\d{10})\.\w+$|/oxts/dataformat\.txt$")


class HttpRangeFile(io.RawIOBase):
    """Seekable read-only view of a remote file, fetched in chunks with Range requests."""

    def __init__(self, url, chunk=1 << 16):
        self.url, self.chunk, self.position = url, chunk, 0
        request = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(request, timeout=60) as response:
            self.size = int(response.headers["Content-Length"])
        self.buffer, self.buffer_start = b"", 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.position, io.SEEK_END: self.size}[whence]
        self.position = max(0, base + offset)
        return self.position

    def _fetch(self, start, length):
        end = min(start + length, self.size) - 1
        request = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{end}"})
        for attempt in range(5):
            try:
                with urllib.request.urlopen(request, timeout=120) as response:
                    return response.read()
            except OSError:
                if attempt == 4:
                    raise
                time.sleep(2 ** attempt)

    def read(self, size=-1):
        if size is None or size < 0:
            size = self.size - self.position
        size = min(size, self.size - self.position)
        if size <= 0:
            return b""
        offset = self.position - self.buffer_start
        if not (0 <= offset and offset + size <= len(self.buffer)):
            self.buffer = self._fetch(self.position, max(size, self.chunk))
            self.buffer_start, offset = self.position, 0
        data = self.buffer[offset:offset + size]
        self.position += len(data)
        return data


def download(url, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        urllib.request.urlretrieve(url, path)
    return path


def fetch_drive(drive, out_dir, first=0, last=None, workers=8):
    date = drive[:10]
    out_dir = Path(out_dir)
    for name in (f"{date}_calib.zip", f"{drive}/{drive}_tracklets.zip"):
        with zipfile.ZipFile(download(f"{BASE_URL}/{name}", out_dir / "zips" / Path(name).name)) as archive:
            archive.extractall(out_dir)

    url = f"{BASE_URL}/{drive}/{drive}_sync.zip"
    archive = zipfile.ZipFile(HttpRangeFile(url))
    wanted = []
    for info in archive.infolist():
        match = MEMBERS.search(info.filename)
        if not match:
            continue
        index = int(match.group(2)) if match.group(2) else None
        if index is not None and (index < first or (last is not None and index >= last)):
            continue
        if not (out_dir / info.filename).exists():
            wanted.append(info)
    local = threading.local()

    def extract(info):
        if not hasattr(local, "archive"):
            local.archive = zipfile.ZipFile(HttpRangeFile(url))
        target = out_dir / info.filename
        target.parent.mkdir(parents=True, exist_ok=True)
        data = local.archive.read(info.filename)
        target.with_suffix(".part").write_bytes(data)
        target.with_suffix(".part").rename(target)

    with ThreadPoolExecutor(workers) as pool:
        list(tqdm(pool.map(extract, wanted), total=len(wanted), desc=f"fetching {drive}", disable=None))
    return out_dir / date / f"{drive}_sync"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--drive", default="2011_09_26_drive_0015")
    parser.add_argument("--frames", default="0:250", help="first:last frame range (last exclusive)")
    parser.add_argument("--out", default="data/raw")
    args = parser.parse_args(argv)
    first, last = (int(v) if v else None for v in args.frames.split(":"))
    path = fetch_drive(args.drive, args.out, first or 0, last)
    print(f"drive ready in {path}")


if __name__ == "__main__":
    main()
