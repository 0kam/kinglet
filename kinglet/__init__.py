# Written with Claude (Anthropic) under the author's direction; see README.md (Tests and demonstration data).
"""Kinglet: kinglet-sized bioacoustic embedding and classification models distilled from Perch 2.0.

    import kinglet
    model = kinglet.load("s", species="JP")        # downloaded on first use; species=None: every class
    result = model.analyze("field_recording.wav")  # result.detections, .embeddings, .group_scores, .starts

Since v0.3 a model is two files: a trunk ONNX mapping 5-s windows at 32 kHz mono to "embedding"
(batch, 1536; a projection into the Perch 2.0 embedding space) and "feature" (batch, d; the trunk
feature), plus a regional head pack (.npz, see kinglet.pack) folding the full 14,795-class Perch vocabulary onto
<region species> + <sound groups such as human_voice / vehicle / geophony> + "other".
Since v0.4 `Kinglet.run` and `embedding_from_feature` return the embedding L2-normalised (unit
length; pass normalize=False for the network's raw output, about 8-12x as long as a Perch 2.0
embedding and varying in length between windows).
Scores are softmax probabilities (an exact pack reads the full 14,795-way softmax, a compact pack
approximates the out-of-pack mass with its "other" row); a group's score is the sum of its member
probabilities. Prebuilt packs ship for Japan; `kinglet build-pack` folds any species list.
Common names: English ships with the package (names_en.csv.gz); other languages come from a separate
CC BY-SA 4.0 file, downloaded on first use (common_names; see NOTICE).
A trunk comes in two forms with the same outputs: the power-input trunk (input "power", the
power spectrogram, which Kinglet computes with numpy's FFT; the faster form for Python) and the
waveform-input trunk (input "waveform" (batch, 160000) float32 in [-1, 1]; preprocessing inside the
graph as a DFT matrix product, for runtimes without numpy). Kinglet accepts either.
v0.2 single-file models (logits in the graph) are not supported by this version.
"""

import csv
import gzip
import hashlib
import http.client
import os
import subprocess
import sys
import tempfile
import urllib.request
import warnings
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

import numpy as np

from .pack import DEAD_BIAS, fold, load_pack, read_species_csv

SR = 32_000
WIN = 5 * SR
N_FFT, HOP = 1024, 320
HANN = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(N_FFT) / N_FFT)  # periodic, as torch.hann_window

BLOCK = 128  # windows decoded and scored at a time by stream(): about 80 MB of audio, whatever the file length
FFMPEG_HINT = {"win32": "winget install Gyan.FFmpeg", "darwin": "brew install ffmpeg"}.get(
    sys.platform, "sudo apt install ffmpeg, or your system's package manager")

TIERS = ("s", "xs", "b")
VOCAB = 14_795  # classes of Perch 2.0
JP_LIST = Path(__file__).with_name("species-jp.csv")  # the 317 bird species of Japan (no names)
MODEL_VERSION = "v0.4.0"
MODEL_URL = f"https://github.com/0kam/kinglet/releases/download/{MODEL_VERSION}"  # fetch() downloads from here
SHA256 = {
    "kinglet-s-v0.4.0.power.onnx": "d37a4251d6fcac6654c7700971184b7b51758544d264aa479b74449f039d9b7e",
    "kinglet-xs-v0.4.0.power.onnx": "034e65f0d25760d4ee3c80b29edc738d0e1722b3a18d67e19496dbf987c8386f",
    "kinglet-b-v0.4.0.power.onnx": "ea2f8a2347c1346ea38c1678a404a007eaf01089315989911bcbcac08a20a345",
    "kinglet-s-v0.4.0.headpack.npz": "d1b7017c5ee8517293b9c47793a6e9f2c775d8af177aed61fb161467f5361d0c",
    "kinglet-xs-v0.4.0.headpack.npz": "52cc4ba828345f35b320494830ab53e938d26a7a253879aaf2a507d4d8c1ae2a",
    "kinglet-b-v0.4.0.headpack.npz": "e2f4ceeca9fda2e203f5a4bc9a94aaa34b13863b9e4f4d1f3968faac9e904b74",
    "kinglet-s-v0.4.0.onnx": "a0baab1201014876e40bde6c9e64d28b880ffa215f0125842ea6066db96a1238",
    "kinglet-xs-v0.4.0.onnx": "343447f39a8f79737a8426e8c48a482f5cfb3c5f60b44f9509638a4e718773b3",
    "kinglet-b-v0.4.0.onnx": "47a80ad1800bf77b343612e07c86d92e50d6551e5211d620515f06ec8cdbfdf3",
}
# Common names in other languages than English: a separate file under CC BY-SA 4.0 (built by
# names/build_names.py from BirdNET+ Taxonomy), not part of the package; downloaded on first use.
NAMES_FILE = "kinglet-names-v1.csv.gz"
NAMES_URL = "https://github.com/0kam/kinglet/releases/download/names-v1"
SHA256[NAMES_FILE] = "c5f0741b336a725da107ba9b79b801e7ec11436dec468f841551ec4f7374a6e2"

__version__ = "0.5.0"


def cache_dir() -> Path:
    """Folder of the downloaded files: $KINGLET_CACHE if set, else kinglet/ in the user's cache folder."""
    if os.environ.get("KINGLET_CACHE"):
        return Path(os.environ["KINGLET_CACHE"])
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local"
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Caches"
    else:
        base = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
    return Path(base) / "kinglet"


def fetch(name: str) -> Path:
    """Local path of a released file (a key of SHA256), downloaded into cache_dir() on first use."""
    return _download(f"{MODEL_URL}/{name}", cache_dir() / name, SHA256[name])


class DownloadError(RuntimeError):
    """A file could not be downloaded into the cache; the message says what to do."""


def _download(url: str, path: Path, sha256: str) -> Path:
    """path, downloaded from url first if missing; the file is kept only if its SHA-256 matches. Each download
    writes its own temporary file next to path, so processes downloading the same file do not collide."""
    if path.is_file():
        return path
    print(f"downloading {url}", file=sys.stderr, flush=True)
    part = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        h = hashlib.sha256()
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", suffix=".part", delete=False) as f:
            part = Path(f.name)
            with urllib.request.urlopen(url, timeout=60) as r:
                while chunk := r.read(1 << 20):
                    h.update(chunk)
                    f.write(chunk)
        if h.hexdigest() != sha256:
            raise DownloadError(f"the download of {url} is damaged (SHA-256 mismatch); run the command again")
        os.replace(part, path)
    except PermissionError:
        raise DownloadError(f"cannot write to {path.parent}: set KINGLET_CACHE to a folder you can write to") from None
    except (OSError, http.client.HTTPException) as e:  # URLError, timeouts and dropped connections included
        raise DownloadError(f"the download of {url} failed ({getattr(e, 'reason', None) or e}); check the "
                            "connection and run again, or run `kinglet download` where there is one") from None
    finally:
        if part and part.exists():
            part.unlink()
    return path


def _read_names(lines, column: str) -> tuple[dict[int, str], dict[str, str]]:
    """({vocab index: name}, {Perch label: name}) from a names table; '#' lines are its notes."""
    rows = csv.reader(line for line in lines if not line.startswith("#"))
    head = next(rows)
    if column not in head:
        langs = ", ".join(h for h in head if h not in ("vocab_index", "label", "source"))
        raise ValueError(f"no names in {column!r}; the names file has: {langs}")
    k = head.index(column)
    by_index, by_label = {}, {}
    for r in rows:
        if r[k]:
            by_index[int(r[0])] = by_label[r[1]] = r[k]
    return by_index, by_label


def common_names(lang: str = "en", path: str | Path | None = None) -> tuple[dict[int, str], dict[str, str]]:
    """({vocab index: common name}, {Perch label: common name}) in a language. "en" is the table bundled with
    the package. Other languages (ja, de, fr, ...) come from the multilingual file: `path`, else NAMES_FILE in
    cache_dir(), downloaded on first use; where it has no name for a class, the English name is kept. If the
    file cannot be had, warns in one line and returns English. Raises ValueError for a language it lacks."""
    with resources.files("kinglet").joinpath("names_en.csv.gz").open("rb") as raw, \
            gzip.open(raw, "rt", encoding="utf-8") as f:  # gzip does not close a file object it was given
        by_index, by_label = _read_names(f, "common_name")
    if lang == "en":
        return by_index, by_label
    try:
        path = Path(path) if path else _download(f"{NAMES_URL}/{NAMES_FILE}", cache_dir() / NAMES_FILE,
                                                 SHA256[NAMES_FILE])
        with gzip.open(path, "rt", encoding="utf-8", newline="") as f:
            idx, lab = _read_names(f, lang)
    except (OSError, DownloadError) as e:  # missing or damaged file, failed download, no network
        reason = str(e).replace(", or run `kinglet download` where there is one", "")  # that hint is for models
        warnings.warn(f"common names in {lang!r} are not available ({reason}); using English names "
                      "(--names-file takes a local copy)", stacklevel=2)
        return by_index, by_label
    return by_index | idx, by_label | lab


def load(model: str = "s", species: str | Path | list[dict] | None = None, threads: int = 4,
         names: str = "en", names_file: str | Path | None = None) -> "Kinglet":
    """A released model (s, xs or b), downloaded on first use. species: None reports every class the model
    knows (the 14,795 classes of Perch 2.0; sound classes through their groups), "JP" the 317 Japanese species
    that ship with the package, a path to a species CSV (columns: kinglet.pack.read_species_csv), or a list of
    such rows. names, names_file: the language of the common names (see common_names); a common_name given in
    the species list is kept."""
    if model not in TIERS:
        raise ValueError(f"model must be one of {', '.join(TIERS)}; "
                         "load your own files with Kinglet(model_path, pack_path)")
    if isinstance(species, str) and species.upper() == "JP":
        species = JP_LIST
    if isinstance(species, (str, Path)):
        species = read_species_csv(species)
    pack, report = fold(fetch(f"kinglet-{model}-{MODEL_VERSION}.headpack.npz"), species)
    if report["duplicates"]:
        warnings.warn(f"listed more than once, kept once: {', '.join(report['duplicates'])}", stacklevel=2)
    if report["unmatched"]:
        warnings.warn(f"{len(report['unmatched'])} species are not in the model's vocabulary and are never "
                      f"detected: {', '.join(report['unmatched'])}", stacklevel=2)
    return Kinglet(fetch(f"kinglet-{model}-{MODEL_VERSION}.power.onnx"), pack, threads, names, names_file)


def _ffmpeg(path: str | Path, ffmpeg: str, **popen) -> subprocess.Popen:
    """ffmpeg decoding `path` to mono float32 samples at 32 kHz on stdout."""
    try:
        return subprocess.Popen([ffmpeg, "-v", "error", "-nostdin", "-i", str(path),
                                 "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"], **popen)
    except FileNotFoundError:
        raise FileNotFoundError(f"ffmpeg not found. Install it ({FFMPEG_HINT}), then open a new terminal.") from None


def decode(path: str | Path, ffmpeg: str = "ffmpeg") -> np.ndarray:
    """Any audio file -> mono float32 waveform at 32 kHz (requires ffmpeg on PATH)."""
    proc = _ffmpeg(path, ffmpeg, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    out, err = proc.communicate()
    if proc.returncode != 0 or not out:
        raise RuntimeError(f"ffmpeg failed on {path}: {err.decode(errors='replace')[:200]}")
    return np.frombuffer(out, dtype=np.float32)


def stream(path: str | Path, hop_s: float = 5.0, ffmpeg: str = "ffmpeg", block: int = BLOCK):
    """Yields (start times in s, windows) for at most `block` windows at a time while ffmpeg decodes the file:
    the windows of windows(decode(path), hop_s), with memory bounded for any file length. Raises RuntimeError,
    as decode does, if ffmpeg fails (then discard the blocks already received)."""
    hop = _hop(hop_s)
    with tempfile.TemporaryFile() as err, _ffmpeg(path, ffmpeg, stdout=subprocess.PIPE, stderr=err) as proc:

        def samples():
            n = 0
            while data := proc.stdout.read(4 * block * hop):
                n += len(data)
                yield np.frombuffer(data, dtype=np.float32)
            if proc.wait() != 0 or not n:
                err.seek(0)
                raise RuntimeError(f"ffmpeg failed on {path}: {err.read(200).decode(errors='replace')}")

        yield from _blocks(samples(), hop, block)


def _hop(hop_s: float) -> int:
    """The window hop in samples; at least one sample."""
    if not int(hop_s * SR) >= 1:
        raise ValueError(f"the hop must be positive (at least 1/{SR} s), got {hop_s}")
    return int(hop_s * SR)


def _blocks(chunks, hop: int, block: int):
    """windows() over audio that arrives in pieces: the same windows, yielded at most `block` at a time."""
    buf, b0, nxt, total = np.zeros(0, np.float32), 0, 0, 0  # buf holds samples b0, b0 + 1, ...; nxt: next start

    def take(k: int) -> tuple[np.ndarray, np.ndarray]:
        nonlocal nxt
        s = nxt + hop * np.arange(k)
        nxt += k * hop
        return s / SR, np.stack([buf[i - b0 : i - b0 + WIN] for i in s])

    for c in chunks:
        buf, total = np.concatenate([buf, c]), total + len(c)
        while (b0 + len(buf) - WIN - nxt) // hop + 1 >= block:
            yield take(block)
        drop = min(nxt - b0, len(buf))
        buf, b0 = buf[drop:], b0 + drop
    if (k := (b0 + len(buf) - WIN - nxt) // hop + 1) > 0:
        yield take(k)
    elif total < WIN:
        yield np.zeros(1), np.pad(buf, (0, WIN - len(buf)))[None]


def windows(audio: np.ndarray, hop_s: float = 5.0) -> tuple[np.ndarray, np.ndarray]:
    """(start times in s, stacked 5 s windows). Windows start every hop_s seconds and only full windows are
    kept, so up to the last 5 s of a recording are not analysed (the last 2 s of a 22-s file at hop 5 s);
    audio shorter than one window is zero-padded to one window."""
    if len(audio) < WIN:
        audio = np.pad(audio, (0, WIN - len(audio)))
    hop = _hop(hop_s)
    starts = np.arange(0, len(audio) - WIN + 1, hop)
    return starts / SR, np.stack([audio[s : s + WIN] for s in starts])


def power_spectrogram(wins: np.ndarray) -> np.ndarray:
    """(n, samples) float32 windows -> (n, 1 + samples // 320, 513) float32 power spectrogram
    (501 frames for a 5-s window): the torchaudio Spectrogram(n_fft=1024, hop_length=320, power=2)
    the models were trained on - centred frames with reflect padding, periodic Hann window, one-sided
    FFT. One window at a time (cache-friendly); the FFT runs in float64, which numpy computes faster
    than float32."""
    out = np.empty((len(wins), 1 + wins.shape[1] // HOP, N_FFT // 2 + 1), np.float32)
    for i, x in enumerate(wins):
        x = np.pad(x, N_FFT // 2, mode="reflect")
        z = np.fft.rfft(np.lib.stride_tricks.sliding_window_view(x, N_FFT)[::HOP] * HANN)
        np.add(np.square(z.real), np.square(z.imag), out=out[i], casting="same_kind")
    return out


def l2_normalize(emb: np.ndarray) -> np.ndarray:
    """Rows scaled to unit L2 norm: inner-product search then ranks as cosine similarity does."""
    return emb / np.linalg.norm(emb, axis=-1, keepdims=True)


def embedding_from_feature(model_path: str | Path, feature: np.ndarray, scale: float = 1.0,
                           zero_point: int = 0, normalize: bool = True) -> np.ndarray:
    """Trunk feature (n, d) -> Perch-space embedding (n, 1536) on the host.

    The embedding is one linear layer on top of the trunk feature, so a device that cannot afford
    that layer (a microcontroller build logs the int8 feature, 1 byte per dimension) loses nothing:
    this applies the layer stored in the same tier's trunk ONNX. For quantised features pass the
    feature tensor's `scale` and `zero_point`. The result is L2-normalised as `Kinglet.run` returns it;
    normalize=False gives the layer's raw output. Needs the `onnx` package (pip install kinglet-bio[mcu]).
    """
    try:
        import onnx
        from onnx import numpy_helper
    except ImportError:
        raise ImportError("embedding_from_feature needs the onnx package: pip install 'kinglet-bio[mcu]'") from None

    g = onnx.load(str(model_path)).graph
    node = next(n for n in g.node if "embedding" in n.output)
    assert node.op_type == "Gemm" and node.input[0] == "feature", \
        "not a v0.3 split model (expected embedding = Gemm(feature))"
    init = {i.name: numpy_helper.to_array(i) for i in g.initializer if i.name in node.input}
    W, b = init[node.input[1]], init[node.input[2]]
    h = (np.asarray(feature, np.float32) - zero_point) * scale
    assert h.ndim == 2 and h.shape[1] == W.shape[1], f"feature must be (n, {W.shape[1]}), got {h.shape}"
    emb = h @ W.T + b
    return l2_normalize(emb) if normalize else emb


@dataclass
class Result:
    """What Kinglet.analyze returns for one file.

    starts: (n,) window start times in s; embeddings: (n, 1536), unit length; detections: one dict per window
    and species or sound group that passes its threshold (start_s, end_s, label, scientific_name, japanese_name,
    common_name, score, group: True for a sound-group row), species best first within a window;
    group_scores: group name -> (n,) scores."""

    starts: np.ndarray
    embeddings: np.ndarray
    detections: list[dict]
    group_scores: dict[str, np.ndarray]


class Kinglet:
    """Trunk ONNX + head pack (a .npz file, or the fields kinglet.pack.fold returns). `classes` rows:
    (ebird_code, scientific_name, japanese_name); `common_names`: the species list's common_name, else the
    name in the language `names` (see common_names; "" if there is none);
    `group_thresholds` (also `groups`) maps group name -> operating threshold (or None if not calibrated)."""

    def __init__(self, model_path: str | Path, pack_path: str | Path | dict, threads: int = 4,
                 names: str = "en", names_file: str | Path | None = None):
        import onnxruntime as ort

        if not Path(model_path).is_file():
            raise FileNotFoundError(f"model file not found: {model_path}")
        opt = ort.SessionOptions()
        opt.intra_op_num_threads, opt.inter_op_num_threads = threads, 1
        self.sess = ort.InferenceSession(str(model_path), opt, providers=["CPUExecutionProvider"])
        assert [o.name for o in self.sess.get_outputs()] == ["embedding", "feature"], \
            "not a v0.3 split model (expected outputs: embedding, feature)"
        self.input = self.sess.get_inputs()[0].name
        assert self.input in ("power", "waveform"), f"unexpected model input {self.input!r}"
        p = load_pack(pack_path)
        n = p["n_species"]
        self.W, self.b, self.n_species = np.asarray(p["W"], np.float32), p["b"], n
        self.cols = p.get("cols")  # exact pack: full-head column of every pack row but "other"
        self.classes = list(zip([str(c) for c in p["codes"][:n]],
                                [str(s) for s in p["scientific_name"]],
                                [str(j) for j in p["japanese_name"]]))
        by_index, by_label = common_names(names, names_file)
        full = self.cols is not None and len(self.W) == VOCAB + 1  # exact pack over the Perch 2.0 head
        vocab = self.cols if full else [-1] * n  # its column is each row's vocabulary index
        self.common_names = [str(own) or by_index.get(int(v)) or by_label.get(sci, "")
                             for own, v, (_, sci, _) in zip(p.get("common_name", [""] * n), vocab, self.classes)]
        self.group_cols = p["group_cols"]
        self.groups = self.group_thresholds = p["group_thresholds"]

    def analyze(self, path: str | Path, hop_s: float = 5.0, top_k: int = 3, min_score: float = 0.1) -> Result:
        """Decode, window and score one audio file, a block of windows at a time. Detections: per window the
        top_k species scoring at least min_score (0.1, the operating point of the Perch ecosystem and of the
        Kinglet evaluations), then each sound group whose score passes its own threshold (groups without one
        are not reported). Raises RuntimeError if ffmpeg cannot read the file."""
        starts, embs, rows, gscores = [], [], [], {g: [] for g in self.group_cols}
        if self.cols is None:
            matched = np.flatnonzero(self.b[:self.n_species] != DEAD_BIAS)
        else:
            matched = np.flatnonzero(self.cols[:self.n_species] != len(self.W) - 1)
        for st, wins in stream(path, hop_s):
            emb, scores, gs = self.run(wins)
            starts.append(st)
            embs.append(emb)
            for g in gscores:
                gscores[g].append(gs[g])
            top = matched[np.argsort(-scores[:, matched], axis=1)[:, :top_k]]
            for i, t in enumerate(st.tolist()):
                for j in top[i]:
                    if scores[i, j] < min_score:
                        break
                    code, sci, ja = self.classes[j]
                    rows.append({"start_s": t, "end_s": t + 5.0, "label": code, "scientific_name": sci,
                                 "japanese_name": ja, "common_name": self.common_names[j],
                                 "score": float(scores[i, j]), "group": False})
                for g, thr in self.group_thresholds.items():
                    if thr is not None and gs[g][i] >= thr:
                        rows.append({"start_s": t, "end_s": t + 5.0, "label": g, "scientific_name": "",
                                     "japanese_name": "", "common_name": "", "score": float(gs[g][i]),
                                     "group": True})
        return Result(np.concatenate(starts), np.concatenate(embs), rows,
                      {g: np.concatenate(v) for g, v in gscores.items()})

    def run(self, wins: np.ndarray, batch: int = 64,
            normalize: bool = True) -> tuple[np.ndarray, np.ndarray, dict]:
        """(n, 160000) float32 windows -> (embeddings (n, 1536), species scores (n, n_species),
        {group: scores (n,)}): softmax probabilities over the pack rows (exact pack: over the full
        head, read at the pack columns); the background/"other" channel is not returned.
        Embeddings are L2-normalised unless normalize=False (the trunk's raw "embedding" output)."""
        embs, probs = [], []
        for i in range(0, len(wins), batch):
            x = wins[i : i + batch]
            e, h = self.sess.run(None, {self.input: power_spectrogram(x) if self.input == "power" else x})
            lg = h @ self.W.T + self.b
            p = np.exp(lg - lg.max(axis=1, keepdims=True))
            p /= p.sum(axis=1, keepdims=True)
            if self.cols is not None:
                p = p[:, self.cols]
            embs.append(e)
            probs.append(p)
        emb, p = np.concatenate(embs), np.concatenate(probs)
        if normalize:
            emb = l2_normalize(emb)
        gscores = {g: p[:, cols].sum(axis=1) for g, cols in self.group_cols.items()}
        return emb, p[:, : self.n_species], gscores
