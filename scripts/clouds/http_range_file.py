"""Read-only, seekable file object over HTTP range requests, so h5py can open a remote netCDF4/HDF5 file and read only
the metadata and chunks it needs (e.g. a crop of a 479 MB ABI full-disk band-2 file). Blocks are cached in memory."""
import io
import time
import urllib.request


class HTTPRangeFile(io.RawIOBase):
    def __init__(self, url, block=1 << 20, max_blocks=4096, tries=5):
        self.url, self.block, self.max_blocks, self.tries = url, block, max_blocks, tries
        req = urllib.request.Request(url, method="HEAD")
        self.size = int(self._open(req).headers["Content-Length"])
        self.pos, self.cache, self.nbytes, self.nreq = 0, {}, 0, 0

    def _open(self, req):
        for i in range(self.tries):
            try:
                return urllib.request.urlopen(req, timeout=120)
            except Exception:  # noqa: BLE001
                if i == self.tries - 1:
                    raise
                time.sleep(3 * (i + 1))

    def _fetch(self, b0, b1):  # blocks b0..b1 inclusive, one request
        lo, hi = b0 * self.block, min((b1 + 1) * self.block, self.size) - 1
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={lo}-{hi}"})
        data = self._open(req).read()
        self.nbytes += len(data)
        self.nreq += 1
        for b in range(b0, b1 + 1):
            self.cache[b] = data[(b - b0) * self.block:(b - b0 + 1) * self.block]
        if len(self.cache) > self.max_blocks:
            for k in list(self.cache)[: len(self.cache) - self.max_blocks]:
                del self.cache[k]

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def readinto(self, buf):
        n = min(len(buf), self.size - self.pos)
        if n <= 0:
            return 0
        b0, b1 = self.pos // self.block, (self.pos + n - 1) // self.block
        need = [b for b in range(b0, b1 + 1) if b not in self.cache]
        if need:  # fetch contiguous runs of missing blocks
            run = [need[0]]
            for b in need[1:] + [None]:
                if b is not None and b == run[-1] + 1:
                    run.append(b)
                else:
                    self._fetch(run[0], run[-1])
                    if b is not None:
                        run = [b]
        data = b"".join(self.cache[b] for b in range(b0, b1 + 1))
        off = self.pos - b0 * self.block
        buf[:n] = data[off:off + n]
        self.pos += n
        return n
