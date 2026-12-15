"""Gate 3a call list: annotated bat calls of one figshare folder with a known emitter and a known context.

  call_list(annotations_csv, fileinfo_csv, folder) -> list of dict, one per kept Annotations.csv row:
    row (0-based data row index in Annotations.csv), file_id, file_name, emitter, context,
    start, end (1-based inclusive sample indices, as in the CSV), channel, time (FileInfo "Recording time").
  Kept: FileID in `folder` (FileInfo.csv "File folder"), Emitter > 0, Context != 0 (SPEC "Gate 3a contract").

  read_clip(wav_path, start, end) -> (float32 samples in [-1, 1), sample rate from the WAV header)
    The WAV is an untrusted download: read only through scipy.io.wavfile (audio data, nothing executed).

Both CSVs are untrusted downloads: read as CSV text, numeric fields converted with int(), headers checked.
"""
import csv

import numpy as np

from shared_world.meters import BAT_COLUMNS, BAT_UNKNOWN

# defaults: unmeasured
# (none)

# measured
# Header of data/bats/FileInfo.csv, first 6 columns (read 2026-12-12); later columns are voice start/end pairs.
FILEINFO_COLUMNS = ["FileID", "Treatment ID", "File name", "File folder", "Recording channel", "Recording time"]

# choice
# (none)


def call_list(annotations_csv, fileinfo_csv, folder):
    info = {}
    with open(fileinfo_csv, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        if header[:6] != FILEINFO_COLUMNS:
            raise ValueError(f"unexpected FileInfo header: {header[:6]!r}")
        for row in reader:
            if row[3] == folder:
                info[int(row[0])] = {"file_name": row[2], "channel": int(row[4]), "time": row[5]}
    out = []
    with open(annotations_csv, newline="") as f:
        reader = csv.reader(f)
        if next(reader) != BAT_COLUMNS:
            raise ValueError("unexpected Annotations header")
        for i, row in enumerate(reader):
            v = [int(x) for x in row]
            fid, emitter, context = v[0], v[1], v[3]
            if fid in info and emitter > BAT_UNKNOWN and context != BAT_UNKNOWN:
                out.append({"row": i, "file_id": fid, "emitter": emitter, "context": context,
                            "start": v[8], "end": v[9], **info[fid]})
    return out


def read_clip(wav_path, start, end):
    from scipy.io import wavfile
    rate, data = wavfile.read(wav_path, mmap=True)
    if data.ndim != 1:
        raise ValueError(f"{wav_path}: expected mono, got shape {data.shape}")
    if not 1 <= start <= end <= len(data):
        raise ValueError(f"{wav_path}: sample range {start}..{end} outside 1..{len(data)}")
    seg = np.asarray(data[start - 1:end])
    if seg.dtype == np.int16:
        x = seg.astype(np.float32) / 32768.0
    elif seg.dtype == np.float32:
        x = seg.copy()
    else:
        raise ValueError(f"{wav_path}: unsupported sample type {seg.dtype}")
    return x, int(rate)
