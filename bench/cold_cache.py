"""Targeted Linux page-cache eviction and verification for model files."""

import ctypes
import json
import mmap
import os
from pathlib import Path


def model_files(model):
    lock = json.loads((Path(__file__).resolve().parent.parent / "models.lock.json").read_text())
    entries = lock["models"]["whisper-large-v3-turbo"]["weights"]["files"]
    files = [(model / entry["path"]).resolve(strict=True) for entry in entries]
    if any(not path.is_file() or path.stat().st_size == 0 for path in files):
        raise ValueError("model lock files must be nonempty regular files")
    return files


def ensure_unused(files, proc_root=Path('/proc')):
    identities = {(p.stat().st_dev, p.stat().st_ino): str(p) for p in files}
    for process in proc_root.iterdir():
        if not process.name.isdigit():
            continue
        try:
            for fd in (process / 'fd').iterdir():
                try:
                    stat = fd.stat()
                except FileNotFoundError:
                    continue
                if (stat.st_dev, stat.st_ino) in identities:
                    raise RuntimeError(f"model file open by PID {process.name}: {identities[(stat.st_dev, stat.st_ino)]}")
            for line in (process / 'maps').read_text().splitlines():
                fields = line.split(maxsplit=5)
                major, minor = (int(x, 16) for x in fields[3].split(':'))
                identity = (os.makedev(major, minor), int(fields[4]))
                if identity in identities:
                    raise RuntimeError(f"model file mapped by PID {process.name}: {identities[identity]}")
        except FileNotFoundError:
            continue  # A process or descriptor exited during the scan.
        except PermissionError as error:
            raise RuntimeError(f"cannot inspect process {process.name} for open or mapped model files") from error


def evict(files):
    """Evict locked model files and return per-file mincore evidence; fail if not cold."""
    ensure_unused(files)
    libc = ctypes.CDLL(None, use_errno=True)
    libc.mmap.restype = ctypes.c_void_p
    libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
    libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_ubyte)]
    libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    evidence = []
    for path in files:
        with path.open('rb') as file:
            size = os.fstat(file.fileno()).st_size
            os.posix_fadvise(file.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
            address = libc.mmap(None, size, 0, mmap.MAP_SHARED, file.fileno(), 0)
            if address == ctypes.c_void_p(-1).value:
                raise OSError(ctypes.get_errno(), f"mmap failed for {path}")
            try:
                pages = (size + os.sysconf('SC_PAGE_SIZE') - 1) // os.sysconf('SC_PAGE_SIZE')
                vector = (ctypes.c_ubyte * pages)()
                if libc.mincore(address, size, vector):
                    raise OSError(ctypes.get_errno(), f"mincore failed for {path}")
                resident = sum(value & 1 for value in vector)
                evidence.append({'path': str(path), 'bytes': size, 'pages': pages, 'resident_pages': resident})
                if resident:
                    raise RuntimeError(f"cold cache verification failed for {path}: {resident}/{pages} pages resident")
            finally:
                if libc.munmap(address, size):
                    raise OSError(ctypes.get_errno(), f"munmap failed for {path}")
    return evidence
