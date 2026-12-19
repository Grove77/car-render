"""Framed messages between the main process and the splat worker.

The two processes run different PyTorch versions, so they only share bytes:

    magic "CRV1" | header length (uint32 LE) | JSON header | raw array bytes

The header carries any JSON fields plus ``arrays``: name, dtype and shape of each
array, in the order their bytes follow. NumPy only, no pickle.
"""
from __future__ import annotations

import json
import struct
from typing import BinaryIO, Dict, Optional, Tuple

import numpy as np

MAGIC = b"CRV1"
_MAX_HEADER = 1 << 20


class ProtocolError(RuntimeError):
    pass


def write_msg(stream: BinaryIO, header: dict, arrays: Optional[Dict[str, np.ndarray]] = None) -> None:
    arrays = arrays or {}
    contiguous = {name: np.ascontiguousarray(a) for name, a in arrays.items()}
    header = dict(header)
    header["arrays"] = [
        {"name": name, "dtype": a.dtype.str, "shape": list(a.shape)} for name, a in contiguous.items()
    ]
    blob = json.dumps(header).encode("utf-8")
    stream.write(MAGIC + struct.pack("<I", len(blob)) + blob)
    for a in contiguous.values():
        if a.size:   # a memoryview cannot be cast when a dimension is zero
            stream.write(memoryview(a).cast("B"))
    stream.flush()


def _read_exact(stream: BinaryIO, n: int) -> Optional[bytearray]:
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        k = stream.readinto(view[got:])
        if not k:
            if got == 0:
                return None
            raise ProtocolError("stream closed in the middle of a message")
        got += k
    return buf


def read_msg(stream: BinaryIO) -> Optional[Tuple[dict, Dict[str, np.ndarray]]]:
    """Read one message. Returns None when the stream is cleanly closed."""
    head = _read_exact(stream, 8)
    if head is None:
        return None
    if bytes(head[:4]) != MAGIC:
        raise ProtocolError("bad magic %r: something else wrote to the message stream" % bytes(head[:4]))
    (length,) = struct.unpack("<I", head[4:])
    if length > _MAX_HEADER:
        raise ProtocolError("header too large: %d bytes" % length)
    blob = _read_exact(stream, length)
    if blob is None:
        raise ProtocolError("stream closed before the header")
    header = json.loads(bytes(blob).decode("utf-8"))
    arrays = {}
    for spec in header.get("arrays", []):
        dtype = np.dtype(spec["dtype"])
        count = int(np.prod(spec["shape"], dtype=np.int64))
        raw = _read_exact(stream, count * dtype.itemsize) if count else bytearray()
        if raw is None:
            raise ProtocolError("stream closed before array %r" % spec["name"])
        arrays[spec["name"]] = np.frombuffer(raw, dtype=dtype).reshape(spec["shape"])
    return header, arrays
