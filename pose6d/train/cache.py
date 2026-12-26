"""Reader of the crop cache written by tools/build_cache.py."""
import os
import zlib
from pathlib import Path

import cv2
import numpy as np

from .targets import decode_xyz

ROW = np.dtype([("scene", "u2"), ("im", "u4"), ("gt_idx", "u2"), ("obj", "u1"), ("visib", "f4"), ("box", "f4", 4), ("win", "f4", 3), ("T_co", "f4", (4, 4)),
                ("T_cw", "f4", (4, 4)), ("K", "f4", (3, 3)), ("rgb_off", "u8"), ("rgb_len", "u4"), ("xyz_off", "u8"), ("xyz_len", "u4")])


class Cache:
    """Crops of the given scenes. Files are opened on first use, once per process."""

    def __init__(self, folder, scenes):
        self.folder = Path(folder)
        self.index = np.concatenate([np.load(self.folder / f"{s:06d}.idx.npy") for s in scenes])
        self._files, self._pid = {}, None

    def __len__(self):
        return len(self.index)

    def __getstate__(self):
        return {**self.__dict__, "_files": {}, "_pid": None}

    def _read(self, i, kind):
        if self._pid != os.getpid():
            self._files, self._pid = {}, os.getpid()
        row = self.index[i]
        scene = int(row["scene"])
        if scene not in self._files:
            self._files[scene] = open(self.folder / f"{scene:06d}.bin", "rb")
        f = self._files[scene]
        f.seek(int(row[kind + "_off"]))
        return f.read(int(row[kind + "_len"]))

    def rgb(self, i):
        """The window, uint8 (256, 256, 3) RGB."""
        return cv2.cvtColor(cv2.imdecode(np.frombuffer(self._read(i, "rgb"), np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)

    def xyz(self, i):
        """Normalised object coordinates float32 (128, 128, 3) and the visible mask (128, 128)."""
        return decode_xyz(np.frombuffer(zlib.decompress(self._read(i, "xyz")), np.uint16).reshape(128, 128, 3))
