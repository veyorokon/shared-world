"""Real-language ladder: download, load and pair monolingual fastText vectors via MUSE dictionaries.

Downloads are untrusted data: they are only parsed as text (utf-8) and numbers; nothing is executed.
Pairing rule (no similarity scoring anywhere): see one_to_one() and build_pairs().
"""
import gzip
import hashlib
import io
import json
import pickle
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

# defaults: unmeasured
VOCAB_SIZE = 100_000      # most frequent words kept per language; settled by: rerun with 200_000 and compare surviving counts and scores

# measured
# (none)

# choice
DIM = 300                 # fixed by the released vectors (cc.<lang>.300)
VEC_URL = "https://dl.fbaipublicfiles.com/fasttext/vectors-crawl/cc.{lang}.300.vec.gz"
DICT_URL = "https://dl.fbaipublicfiles.com/arrival/dictionaries/en-{lang}.txt"
WIKINEWS_URL = "https://dl.fbaipublicfiles.com/fasttext/vectors-english/wiki-news-300d-1M.vec.zip"
LANGS = ["en", "es", "fr", "de", "ru", "fi", "zh", "vi", "ja"]


def parse_vec_lines(lines, n_keep, dim=DIM, header=True):
    """Parse fastText .vec text lines (first line is a 'count dim' header). Keeps the first n_keep
    valid rows (files are frequency-sorted). Drops duplicate words (first occurrence wins) and rows
    with a wrong width, non-finite values or zero norm. Returns (words, float32 array, dropped dict)."""
    it = iter(lines)
    if header:
        head = next(it).split()
        if len(head) != 2 or int(head[1]) != dim:
            raise ValueError(f"unexpected header {head!r}")
    words, rows, seen = [], [], {}
    dropped = {"duplicate": 0, "bad_width": 0, "nonfinite_or_zero": 0}
    for line in it:
        if len(words) >= n_keep:
            break
        parts = line.rstrip("\n").rstrip(" ").rsplit(" ", dim)
        if len(parts) != dim + 1:
            dropped["bad_width"] += 1
            continue
        w = parts[0]
        try:
            v = np.asarray(parts[1:], dtype=np.float32)
        except ValueError:
            dropped["bad_width"] += 1
            continue
        if not np.isfinite(v).all() or not v.any():
            dropped["nonfinite_or_zero"] += 1
            continue
        if w in seen:
            dropped["duplicate"] += 1
            continue
        seen[w] = True
        words.append(w)
        rows.append(v)
    return words, np.vstack(rows), dropped


def _save(outdir, name, words, X, meta):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    np.save(outdir / f"{name}.npy", X)
    (outdir / f"{name}.vocab.txt").write_text("\n".join(words) + "\n", encoding="utf-8")
    (outdir / f"{name}.meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")


def download_vectors(lang, outdir, n_keep=VOCAB_SIZE):
    """Stream cc.<lang>.300.vec.gz and stop after n_keep words (the rest of the file is never fetched)."""
    outdir = Path(outdir)
    if (outdir / f"{lang}.npy").exists():
        return
    url = VEC_URL.format(lang=lang)
    resp = urllib.request.urlopen(url, timeout=120)
    text = io.TextIOWrapper(gzip.GzipFile(fileobj=resp), encoding="utf-8", errors="strict")
    words, X, dropped = parse_vec_lines(text, n_keep)
    resp.close()
    _save(outdir, lang, words, X, {"url": url, "n": len(words), "dropped": dropped,
                                   "last_modified": resp.headers.get("Last-Modified")})


def download_wikinews(outdir, tmpdir, n_keep=VOCAB_SIZE):
    """wiki-news-300d-1M is a zip (needs the whole file); fetched to tmpdir, parsed, then deleted."""
    outdir, tmpdir = Path(outdir), Path(tmpdir)
    if (outdir / "en_wikinews.npy").exists():
        return
    tmpdir.mkdir(parents=True, exist_ok=True)
    zpath = tmpdir / "wiki-news-300d-1M.vec.zip"
    urllib.request.urlretrieve(WIKINEWS_URL, zpath)
    sha = hashlib.sha256(zpath.read_bytes()).hexdigest()
    with zipfile.ZipFile(zpath) as z:
        names = [n for n in z.namelist() if n.endswith(".vec")]
        with z.open(names[0]) as f:
            words, X, dropped = parse_vec_lines(io.TextIOWrapper(f, encoding="utf-8"), n_keep)
    _save(outdir, "en_wikinews", words, X, {"url": WIKINEWS_URL, "n": len(words), "dropped": dropped,
                                            "zip_sha256": sha})
    zpath.unlink()


def download_dictionary(lang, outdir):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    p = outdir / f"en-{lang}.txt"
    if not p.exists():
        urllib.request.urlretrieve(DICT_URL.format(lang=lang), p)
    return p


def load_vectors(vecdir, name):
    vecdir = Path(vecdir)
    words = vecdir.joinpath(f"{name}.vocab.txt").read_text(encoding="utf-8").split("\n")[:-1]
    X = np.load(vecdir / f"{name}.npy")
    assert len(words) == len(X)
    return words, X


def read_dictionary(path):
    """MUSE dictionary: one 'english foreign' pair per line. Lines not splitting into exactly two
    tokens are skipped and counted. Returns (pairs, n_skipped)."""
    pairs, skipped = [], 0
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        t = line.split()
        if len(t) != 2:
            skipped += 1
            continue
        pairs.append((t[0], t[1]))
    return pairs, skipped


def one_to_one(pairs):
    """Declared rule for one-to-many entries, applied to the whole dictionary before any vocabulary
    filtering: keep (e, f) only if e occurs with exactly one distinct f AND f occurs with exactly one
    distinct e. Duplicated identical lines count once. No similarity is consulted."""
    uniq = sorted(dict.fromkeys(pairs))
    en_count, f_count = {}, {}
    for e, f in uniq:
        en_count[e] = en_count.get(e, 0) + 1
        f_count[f] = f_count.get(f, 0) + 1
    return [(e, f) for e, f in uniq if en_count[e] == 1 and f_count[f] == 1]


def build_pairs(pairs, en_words, xx_words):
    """Keep pairs whose both words are in the kept vocabularies (exact string match).
    Returns list of (en_word, xx_word, en_row, xx_row) sorted by English frequency rank."""
    en_idx = {w: i for i, w in enumerate(en_words)}
    xx_idx = {w: i for i, w in enumerate(xx_words)}
    out = [(e, f, en_idx[e], xx_idx[f]) for e, f in pairs if e in en_idx and f in xx_idx]
    out.sort(key=lambda t: t[2])
    return out


def draw(items, n, seed):
    """n items without replacement; deterministic given seed and the item list."""
    if n > len(items):
        raise ValueError(f"cannot draw {n} from {len(items)}")
    rng = np.random.default_rng(seed)
    sel = np.sort(rng.choice(len(items), size=n, replace=False))
    return [items[i] for i in sel]


class _NoGlobalsUnpickler(pickle.Unpickler):
    """HistWords vocabularies are python pickles (untrusted). A list of strings needs no globals, so
    every attempt to resolve a global (the only way a pickle can run code) is refused."""
    def find_class(self, module, name):
        raise pickle.UnpicklingError(f"global {module}.{name} refused")


def safe_load_word_list(fileobj):
    words = _NoGlobalsUnpickler(fileobj, encoding="utf-8").load()
    if not isinstance(words, list) or not all(isinstance(w, str) for w in words):
        raise ValueError("vocabulary pickle is not a list of str")
    return words


def download_zip(url, path):
    if not Path(path).exists():
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, path)


def extract_text_vectors_from_zip(zpath, member, outdir, name, dim, n_keep=VOCAB_SIZE, header=False, meta=None):
    """Header-less GloVe-style text vectors from a zip member (first n_keep rows; files are frequency-sorted)."""
    with zipfile.ZipFile(zpath) as z:
        with z.open(member) as f:
            words, X, dropped = parse_vec_lines(io.TextIOWrapper(f, encoding="utf-8"), n_keep, dim=dim, header=header)
    _save(outdir, name, words, X, dict(meta or {}, member=member, n=len(words), dropped=dropped, dim=dim))


def extract_histwords(zpath, decades, outdir, n_keep=VOCAB_SIZE):
    """HistWords SGNS zip: per decade '<decade>-w.pkl' (vocabulary, parsed with no globals allowed) and
    '<decade>-w.npy' (matrix, loaded with allow_pickle=False). Keeps the first n_keep rows."""
    with zipfile.ZipFile(zpath) as z:
        names = {Path(n).name: n for n in z.namelist()}
        for d in decades:
            with z.open(names[f"{d}-vocab.pkl"]) as f:
                words = safe_load_word_list(f)
            with z.open(names[f"{d}-w.npy"]) as f:
                X = np.load(io.BytesIO(f.read()), allow_pickle=False)
            assert len(words) == len(X), (d, len(words), X.shape)
            keep = []
            seen = {}
            for i, w in enumerate(words):
                if w not in seen and np.isfinite(X[i]).all() and X[i].any():
                    seen[w] = True
                    keep.append(i)
                if len(keep) >= n_keep:
                    break
            _save(outdir, f"hist_{d}", [words[i] for i in keep], X[keep].astype(np.float32),
                  {"zip": str(Path(zpath).name), "decade": d, "n": len(keep), "orig_rows": len(words), "dim": int(X.shape[1])})
