"""Seeded generator of two synthetic "languages" with a controlled amount of shared world.

Generative model: Arora, Li, Liang, Ma, Risteski (2016), "A Latent Variable Model Approach to
PMI-based Word Embeddings", TACL, arXiv 1502.03520, section 2 ("Model details"):
  * each word w has a latent vector v_w = s * v_hat_w, v_hat_w ~ N(0, I_d) (spherical Gaussian),
    s a scalar with expectation tau = Theta(1); here s = tau for every word (constant);
  * a discourse vector c_t does a slow random walk whose stationary distribution is uniform on
    the unit sphere, with steps of l2 size about eps2 / sqrt(d) (paper: "at most eps2/sqrt(d)");
    "occasional big jumps ... are allowed" -- here a jump to a fresh uniform draw starts a new
    document, document lengths geometric with mean DOC_MEAN_LEN;
  * the word at time t is emitted with Pr[w | c_t] proportional to exp(<v_w, c_t>)   (eq. 2.1).
Implementation of the walk: x_t = rho x_{t-1} + sqrt(1 - rho^2) xi_t, xi_t ~ N(0, I/d), whose
stationary law is N(0, I/d); c_t = x_t / |x_t| is then uniform on the sphere. A step has
|x_t - x_{t-1}| ~= sqrt(2 (1 - rho)), so rho = 1 - eps2^2 / (2 d) gives steps of ~eps2/sqrt(d).
With these, Theorem 2.2 gives PMI(w, w') ~= <v_w, v_w'> / d.

Additions to the paper (the dials):
  * frequency skew: a Zipf-like bias term b_w = -zipf_skew * log(rank_w) is added to the logit,
    Pr[w | c] ∝ exp(<v_w, c> + b_w). rank is a random permutation of concepts, drawn once per
    world and SHARED by both languages (how often a concept is talked about is treated as a
    property of the concept). zipf_skew = 0 removes the bias.
  * structural agreement alpha in [0, 1]. Concept i has latent direction a_i ~ N(0, I_d) in
    world A, and in world B
        b_i = sqrt(alpha) * a_i + sqrt(1 - alpha) * g_i,   g_i ~ N(0, I_d) independent of a.
    So b_i has the same N(0, I_d) prior as a_i; alpha = 1 gives b = a exactly; alpha = 0 gives
    b independent of a. Exact meaning: for i != j,
        Corr(<a_i, a_j>, <b_i, b_j>) = alpha,
    i.e. alpha is the expected Pearson correlation between the two worlds' latent PMI matrices
    (by eq. 2.5 PMI = <v, v'>/d). (Per concept, E cos(a_i, b_i) -> sqrt(alpha) for large d.)
  * coverage in [0, 1]. Each language names exactly n_vocab concepts. Of A's n_vocab concepts,
    n_shared = round(coverage * n_vocab) are also named by B; the rest of each language's
    vocabulary are concepts only it names. The world therefore has 2*n_vocab - n_shared concepts.
    coverage = n_shared / n_vocab (the fraction of either language's words that have a
    counterpart). A language emits only the concepts it names (the softmax runs over them).
    Symbols are private: A's word for concept i is "a<k>" and B's is "b<m>" with k, m drawn from
    independent random permutations, so symbol identity carries no information.
  * domain_shift m in [0, 1], language B only: B's discourse is
        c_B = normalize((1 - m) * c + m * u),   c the walk above, u a fixed random unit vector,
    so m = 0 gives B the same discourse distribution as A, m = 1 confines B to one discourse u.
  * n_vocab and n_tokens (tokens per language).

Truth (the dials, the seed, the latent vectors, the concept <-> symbol maps) is returned
separately from the observations (the two corpora) and written to its own sealed JSON.
Embeddings are trained from a corpus alone (`train_embeddings` takes no truth).
"""
from dataclasses import dataclass, asdict, field
import json
import zlib

import numpy as np
from scipy.signal import lfilter

# defaults: unmeasured
WALK_EPS2 = 0.1          # walk step = eps2/sqrt(d) (paper's eps2 is "small"); settled by: S1 rerun at eps2 0.05/0.2
DOC_MEAN_LEN = 1000      # mean tokens between discourse jumps; settled by: ceiling diagnostic at 100/1000/10000
ZIPF_SKEW = 1.0          # bias exponent; settled by: comparing the realised rank-frequency slope with natural text (~1, Piantadosi 2014, Psychon Bull Rev 21:1112)
EMIT_CHUNK = 20_000      # tokens per vectorised emission chunk (memory only, no effect on output law); settled by: memory profile
W2V_WINDOW = 5           # gensim default; settled by: ceiling diagnostic at window 2/5/10
W2V_NEGATIVE = 5         # gensim default (Mikolov et al. 2013 suggest 5-20 for small data); settled by: ceiling diagnostic
W2V_EPOCHS = 5           # gensim default; settled by: ceiling diagnostic at 5/10 epochs
W2V_SAMPLE = 1e-3        # gensim default frequent-word downsampling; settled by: ceiling diagnostic with sample=0

# measured
# LATENT_DIM, SCALE_TAU: the pair with the highest latent-vs-embedding 10-NN recovery among 8 configs
# (d in 10/25/50, tau in 1/2/3, 2M and 8M tokens; alpha=1, seed 1, 2026-12-11, scratchpad explore.py):
# d=50,tau=1: 0.10 (2M); d=25,tau=1: 0.29; d=25,tau=2: 0.52 (2M), 0.61 (8M); d=10,tau=2: 0.55.
# d=10 recovers slightly more but was set aside as a choice (too few dimensions for 1000 words).
# Still open: S1 rerun at d=50 to check the verdict does not depend on d.
LATENT_DIM = 25
SCALE_TAU = 2.0          # s = tau for every word (paper: tau = Theta(1))
GENSIM_MAX_SENTENCE = 10_000  # gensim.models.word2vec MAX_WORDS_IN_BATCH: longer sentences are truncated (gensim 4.4.0 source)

# choice
W2V_MIN_COUNT = 1        # every named concept must get a vector so the pairing is complete


@dataclass
class Dials:
    seed: int
    alpha: float = 1.0
    coverage: float = 1.0
    n_vocab: int = 1000
    n_tokens: int = 2_000_000
    zipf_skew: float = ZIPF_SKEW
    domain_shift: float = 0.0
    latent_dim: int = LATENT_DIM
    scale_tau: float = SCALE_TAU
    walk_eps2: float = WALK_EPS2
    doc_mean_len: int = DOC_MEAN_LEN

    def to_dict(self):
        return asdict(self)


@dataclass
class Language:
    """What one language's emission process needs: never handed to the embedding step."""
    concepts: np.ndarray      # (n_vocab,) concept ids this language names
    vectors: np.ndarray       # (n_vocab, d) latent v_w = s * v_hat for those concepts
    bias: np.ndarray          # (n_vocab,) Zipf-like logit bias
    symbols: list             # (n_vocab,) private symbol strings, aligned with `concepts`
    shift: float = 0.0
    shift_dir: np.ndarray = None


@dataclass
class World:
    dials: Dials
    lang_a: Language
    lang_b: Language
    shared: np.ndarray        # concept ids named by both
    latent_a: np.ndarray      # (n_concepts, d) v_hat in world A
    latent_b: np.ndarray      # (n_concepts, d) v_hat in world B
    rank: np.ndarray          # (n_concepts,) frequency rank, 1-based


def _streams(seed):
    names = ["world", "mix", "rank", "naming", "sym_a", "sym_b", "shift", "corpus_a", "corpus_b"]
    return dict(zip(names, (np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(len(names)))))


def make_world(dials: Dials) -> World:
    """Draw the latent worlds, the naming and the symbols (everything but the corpora)."""
    if not 0.0 <= dials.alpha <= 1.0 or not 0.0 <= dials.coverage <= 1.0:
        raise ValueError("alpha and coverage must lie in [0, 1]")
    r = _streams(dials.seed)
    v, d = dials.n_vocab, dials.latent_dim
    n_shared = int(round(dials.coverage * v))
    n_concepts = 2 * v - n_shared
    latent_a = r["world"].standard_normal((n_concepts, d))
    g = r["mix"].standard_normal((n_concepts, d))
    latent_b = np.sqrt(dials.alpha) * latent_a + np.sqrt(1.0 - dials.alpha) * g
    rank = r["rank"].permutation(n_concepts) + 1
    order = r["naming"].permutation(n_concepts)
    shared = np.sort(order[:n_shared])
    only_a = order[n_shared:v]
    only_b = order[v:]
    concepts_a = np.sort(np.concatenate([shared, only_a]))
    concepts_b = np.sort(np.concatenate([shared, only_b]))
    u = r["shift"].standard_normal(d)
    u /= np.linalg.norm(u)

    def lang(concepts, latent, sym_rng, prefix, shift):
        codes = sym_rng.permutation(len(concepts))
        return Language(concepts=concepts, vectors=dials.scale_tau * latent[concepts],
                        bias=-dials.zipf_skew * np.log(rank[concepts]),
                        symbols=[f"{prefix}{c}" for c in codes], shift=shift, shift_dir=u)

    return World(dials=dials,
                 lang_a=lang(concepts_a, latent_a, r["sym_a"], "a", 0.0),
                 lang_b=lang(concepts_b, latent_b, r["sym_b"], "b", dials.domain_shift),
                 shared=shared, latent_a=latent_a, latent_b=latent_b, rank=rank)


def emit_concepts(lang: Language, dials: Dials, rng) -> list:
    """Arora et al. emission: returns documents as arrays of indices into lang.concepts."""
    d = lang.vectors.shape[1]
    rho = 1.0 - dials.walk_eps2 ** 2 / (2 * d)
    sig = np.sqrt(1.0 - rho ** 2)
    V = lang.vectors.astype(np.float32)
    b = lang.bias.astype(np.float32)
    docs, total = [], 0
    while total < dials.n_tokens:
        # collect a chunk of documents' discourse vectors, then emit them in one vectorised step
        lens, cs = [], []
        chunk = 0
        while chunk < EMIT_CHUNK and total + chunk < dials.n_tokens:
            L = min(int(rng.geometric(1.0 / dials.doc_mean_len)), dials.n_tokens - total - chunk)
            x0 = rng.standard_normal(d) / np.sqrt(d)
            xi = rng.standard_normal((L, d)) / np.sqrt(d)
            x = lfilter([sig], [1.0, -rho], xi, axis=0, zi=(rho * x0)[None, :])[0]
            c = x / np.linalg.norm(x, axis=1, keepdims=True)
            if lang.shift:
                c = (1.0 - lang.shift) * c + lang.shift * lang.shift_dir
                c /= np.linalg.norm(c, axis=1, keepdims=True)
            lens.append(L)
            cs.append(c)
            chunk += L
        C = np.concatenate(cs).astype(np.float32)
        logits = C @ V.T + b
        u = rng.random(logits.shape, dtype=np.float32)
        with np.errstate(divide="ignore"):   # u == 0 (p = 2^-24) gives -inf: that entry is never chosen
            tok = np.argmax(logits - np.log(-np.log(u)), axis=1)   # Gumbel-max sample
        docs.extend(np.split(tok, np.cumsum(lens)[:-1]))
        total += chunk
    return docs


def to_symbols(docs, lang: Language) -> list:
    """Map concept-index documents to symbol sentences (split at gensim's sentence limit)."""
    sym = np.array(lang.symbols, dtype=object)
    out = []
    for doc in docs:
        for s in range(0, len(doc), GENSIM_MAX_SENTENCE):
            out.append(sym[doc[s:s + GENSIM_MAX_SENTENCE]].tolist())
    return out


def generate(dials: Dials):
    """Returns (corpus_a, corpus_b, world). The corpora are the only observations."""
    world = make_world(dials)
    r = _streams(dials.seed)
    corpus_a = to_symbols(emit_concepts(world.lang_a, dials, r["corpus_a"]), world.lang_a)
    corpus_b = to_symbols(emit_concepts(world.lang_b, dials, r["corpus_b"]), world.lang_b)
    return corpus_a, corpus_b, world


def truth_dict(world: World) -> dict:
    a, b = world.lang_a, world.lang_b
    sym_a = dict(zip(a.concepts.tolist(), a.symbols))
    sym_b = dict(zip(b.concepts.tolist(), b.symbols))
    return {
        "generator": "Arora et al. 2016 random-walk log-linear model (shared_world/synth.py)",
        "dials": world.dials.to_dict(),
        "seed": world.dials.seed,
        "concept_to_symbol_a": {str(k): v for k, v in sym_a.items()},
        "concept_to_symbol_b": {str(k): v for k, v in sym_b.items()},
        "pairing": [[sym_a[c], sym_b[c]] for c in world.shared.tolist()],
        "rank": world.rank.tolist(),
        "latent_vectors": "not stored (size); make_world(Dials(**dials)) reproduces them exactly from the seed",
    }


def write_truth(world: World, path):
    with open(path, "w") as f:
        json.dump(truth_dict(world), f)


def read_pairing(path):
    """The pairing the scoring pipeline is declared to know: list of (symbol_a, symbol_b)."""
    with open(path) as f:
        return [tuple(p) for p in json.load(f)["pairing"]]


def _crc_hash(s):
    return zlib.crc32(str(s).encode())


def train_embeddings(corpus, dim, seed, window=W2V_WINDOW, negative=W2V_NEGATIVE,
                     epochs=W2V_EPOCHS, sample=W2V_SAMPLE):
    """Skip-gram with negative sampling on one corpus alone. Single worker + crc32 hashing so the
    result is a deterministic function of (corpus, hyper-parameters, seed)."""
    from gensim.models import Word2Vec
    m = Word2Vec(sentences=corpus, vector_size=dim, window=window, negative=negative, sg=1,
                 min_count=W2V_MIN_COUNT, sample=sample, epochs=epochs, seed=seed, workers=1,
                 hashfxn=_crc_hash)
    return m.wv
