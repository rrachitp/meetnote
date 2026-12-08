import numpy as np

from meetnote.core.audio import Segment, Word
from meetnote.core.cluster import cluster, cosine_distances, cut, linkage_average
from meetnote.core.diarize import YOU, assign, channel_split, der, diarize
from meetnote.core.embeddings import MfccEmbedder


def brute_average_linkage(x):
    """Naive O(n^3) reference implementation."""
    d = cosine_distances(x)
    clusters = [[i] for i in range(len(x))]
    heights = []
    while len(clusters) > 1:
        best = None
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                v = np.mean([d[a, b] for a in clusters[i] for b in clusters[j]])
                if best is None or v < best[0]:
                    best = (v, i, j)
        v, i, j = best
        heights.append(v)
        clusters[i] = clusters[i] + clusters[j]
        clusters.pop(j)
    return heights


def test_nn_chain_matches_naive_linkage():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(25, 6)) + np.repeat(rng.normal(size=(3, 6)) * 4, [9, 8, 8], axis=0)
    merges = linkage_average(cosine_distances(x))
    assert np.allclose([m[2] for m in merges], brute_average_linkage(x))
    labels = cut(merges, 25, k=3)
    assert len(set(labels[:9])) == 1 and len(set(labels[9:17])) == 1 and len(set(labels)) == 3


def test_cluster_threshold_and_cap():
    rng = np.random.default_rng(0)
    centres = rng.normal(size=(4, 16)) * 5
    x = np.repeat(centres, 10, axis=0) + rng.normal(size=(40, 16)) * 0.3
    assert len(set(cluster(x, threshold=0.5))) == 4
    assert len(set(cluster(x, threshold=0.5, max_k=2))) == 2
    assert len(set(cluster(x, k=4))) == 4


def test_der_perfect_and_label_permutation():
    ref = [(0, 2, "a"), (2.5, 5, "b"), (5.5, 8, "a")]
    assert der(ref, ref)["der"] == 0
    renamed = [(s, e, {"a": "X", "b": "Y"}[k]) for s, e, k in ref]
    assert der(ref, renamed)["der"] == 0
    all_one = [(s, e, "X") for s, e, _ in ref]
    d = der(ref, all_one)
    assert 0.2 < d["confusion"] < 0.5 and d["miss"] == 0


def test_diarize_synthetic_voices(conversation):
    audio, turns = conversation
    segs = [Segment(s, e, f"turn {i}") for i, (s, e, _) in enumerate(turns)]
    res = diarize(audio, segs, MfccEmbedder(), threshold=1.0)
    hyp = [(s.start, s.end, s.speaker) for s in res.segments]
    d = der(turns, hyp)
    assert d["der"] < 0.1, d
    assert len(res.speakers) == 3
    known = diarize(audio, segs, MfccEmbedder(), threshold=1.0, num_speakers=3)
    assert der(turns, [(s.start, s.end, s.speaker) for s in known.segments])["der"] < 0.1


def test_assign_splits_segment_at_speaker_change():
    frames = np.array([0] * 300 + [1] * 300)  # 0-3 s speaker 0, 3-6 s speaker 1
    words = [Word(0.2 + i * 0.5, 0.6 + i * 0.5, f" w{i}") for i in range(11)]
    out = assign([Segment(0.2, 5.6, "x", "", words)], frames)
    assert [s.speaker for s in out] == ["0", "1"]
    assert out[0].text.startswith("w0") and out[1].end == words[-1].end


def test_channel_split_marks_you():
    rng = np.random.default_rng(0)
    n = 16000 * 6
    mic = rng.normal(0, 1e-4, n).astype(np.float32)
    system = rng.normal(0, 1e-4, n).astype(np.float32)
    mic[:16000 * 3] += rng.normal(0, 0.1, 16000 * 3).astype(np.float32)       # you talk first
    system[16000 * 3:] += rng.normal(0, 0.1, 16000 * 3).astype(np.float32)    # then the call
    out = channel_split([Segment(0.2, 2.8, "mine"), Segment(3.2, 5.8, "theirs")], mic, system)
    assert out[0].speaker == YOU and out[1].speaker == ""
