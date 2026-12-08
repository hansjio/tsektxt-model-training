"""Text-only duplicate screens used by audit_primary_text.py."""
import json
import re
import unicodedata
from collections import Counter, defaultdict
from array import array
from difflib import SequenceMatcher
from functools import lru_cache

import numpy as np
from scipy.sparse import csr_matrix


def tokens(text):
    return re.findall(r"[^\W_]+", unicodedata.normalize("NFC", text).casefold())


def shingles(words):
    return {" ".join(words[i:i+5]) for i in range(len(words)-4)}


def emit(stream, **fields):
    stream.write(json.dumps(fields, ensure_ascii=True) + "\n")


def index_texts(texts):
    # Column IDs identify whole five-word strings; no hash approximation.
    vocabulary = {}
    cols = array("i")
    offsets = array("i", [0])
    for text in texts:
        for gram in shingles(tokens(text)):
            cols.append(vocabulary.setdefault(gram, len(vocabulary)))
        offsets.append(len(cols))
    matrix = csr_matrix((np.ones(len(cols), dtype=np.int32), np.asarray(cols), np.asarray(offsets)),
                        shape=(len(offsets)-1, len(vocabulary)))
    matrix.sort_indices()
    return matrix


def audit_overlap(docs, supplementary, output):
    counts = Counter()
    groups = defaultdict(list)
    for key in sorted(docs):
        groups[docs[key][0]].append(key)
    members = {ids[0]:ids for ids in groups.values()}
    labels = {rep:{docs[k][1] for k in ids} for rep, ids in members.items()}
    corpora = {rep:{docs[k][2] for k in ids} for rep, ids in members.items()}
    with (output/"exact_groups.jsonl").open("x", encoding="utf-8") as stream:
        for rep, ids in members.items():
            if len(ids) > 1:
                counts["exact_groups"] += 1
                counts["exact_members"] += len(ids)
                counts["exact_mixed_label_groups"] += len(labels[rep]) > 1
                counts["exact_cross_source_groups"] += len(corpora[rep]) > 1
                emit(stream, representative=rep, members=[dict(worksheet_row=k, label=docs[k][1],
                     corpus=docs[k][2]) for k in ids], mixed_labels=len(labels[rep]) > 1)

    @lru_cache(maxsize=350)
    def primary_features(rep):
        words = tokens(docs[rep][0])
        return words, shingles(words)

    reps = sorted(members)
    rids = sorted(supplementary)
    matrix = index_texts([docs[k][0] for k in reps] + [supplementary[k][1] for k in rids])
    transposed = matrix.transpose().tocsr()
    sizes = np.diff(matrix.indptr)
    external = {}
    short_posts = {}
    for rid, (row, text) in supplementary.items():
        words = tokens(text)
        grams = shingles(words)
        external[rid] = (words, grams)
        if not grams and words:
            short_posts[rid] = " " + " ".join(words) + " "
        elif not words:
            counts["supplementary_without_word_tokens"] += 1
    parent = {rep:rep for rep in members}

    def root(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    short_primary = defaultdict(list)
    near_reps = set()
    with (output/"near_pairs.jsonl").open("x", encoding="utf-8") as near, (output/"supplementary_overlap.jsonl").open("x", encoding="utf-8") as ext:
        for pos, rep in enumerate(reps):
            if pos % 128 == 0:
                block = matrix[pos:min(pos+128,len(reps))] @ transposed
            off = pos % 128
            lo, hi = block.indptr[off:off+2]
            ix = block.indices[lo:hi]
            n_shared = block.data[lo:hi]
            small = np.minimum(sizes[ix], sizes[pos])
            union = sizes[ix] + sizes[pos] - n_shared
            eligible = ((n_shared == union) | ((5*n_shared >= 4*union) & (n_shared >= 5)) |
                        ((20*n_shared >= 17*small) & (n_shared >= 20)) |
                        ((20*n_shared >= 13*small) & (n_shared >= 40)))
            hits = [reps[i] for i in ix[(ix < pos) & eligible]]
            external_hits = {rids[i-len(reps)]:int(n) for i,n in zip(ix, n_shared) if i >= len(reps)}
            words, grams = primary_features(rep)
            if not grams and words:
                short_key = tuple(words)
                hits.extend(short_primary[short_key])
                short_primary[short_key].append(rep)
            for prev in sorted(hits):
                other, old = primary_features(prev)
                shared = grams & old
                union_count = len(grams) + len(old) - len(shared)
                jac = len(shared)/union_count if union_count else 0
                minimum = min(len(old), len(grams))
                coverage = len(shared)/minimum if minimum else 0
                if words == other:
                    kind = "same word sequence"
                elif jac >= 0.80 and len(shared) >= 5:
                    kind = "near duplicate candidate"
                elif coverage >= 0.85 and len(shared) >= 20:
                    kind = "containment candidate"
                elif coverage >= 0.65 and len(shared) >= 40:
                    kind = "partial article candidate"
                else:
                    continue
                near_reps.update((prev, rep))
                parent[root(rep)] = root(prev)
                conflict = len(labels[prev] | labels[rep]) > 1
                counts[kind] += 1
                counts["mixed_label_candidate_edges"] += conflict
                counts["cross_source_candidate_edges"] += len(corpora[prev] | corpora[rep]) > 1
                match = SequenceMatcher(None,other,words,autojunk=False).find_longest_match()
                emit(near, left=prev, right=rep, kind=kind, mixed_labels=conflict,
                     left_labels=sorted(labels[prev]), right_labels=sorted(labels[rep]),
                     left_sources=sorted(corpora[prev]), right_sources=sorted(corpora[rep]),
                     left_words=len(other), right_words=len(words), shared_5grams=len(shared),
                     jaccard=round(jac,5), shorter_coverage=round(coverage,5),
                     longest_shared_run_words=match.size,
                     shared_example=" ".join(other[match.a:match.a+min(24,match.size)]))
            joined = " " + " ".join(words) + " "
            for rid, phrase in short_posts.items():
                if phrase in joined:
                    external_hits[rid] = 0
            for rid in sorted(external_hits):
                other, extgrams = external[rid]
                n = external_hits[rid]
                fraction = n/len(extgrams) if extgrams else 0
                if docs[rep][0] == supplementary[rid][1]:
                    kind = "exact"
                elif words == other:
                    kind = "same word sequence"
                elif rid in short_posts:
                    kind = "short phrase in primary"
                elif fraction >= 0.7 or n >= 8 and n/max(1,len(grams)) >= 0.8:
                    kind = "possible reused post or article"
                elif n >= 8:
                    kind = "shared passage"
                else:
                    continue
                counts["supplementary " + kind] += 1
                emit(ext, primary_representative=rep, primary_ids=members[rep], review_id=rid,
                     supplementary_tab_row=supplementary[rid][0], kind=kind, shared_5grams=n,
                     post_coverage=round(fraction,5), article_coverage=round(n/max(1,len(grams)),5),
                     shared_example=min(grams & extgrams,default=" ".join(other)))
    components = defaultdict(list)
    for rep in sorted(near_reps):
        components[root(rep)].extend(members[rep])
    with (output/"near_components.jsonl").open("x", encoding="utf-8") as stream:
        for ids in sorted(components.values(), key=min):
            emit(stream, component=min(ids), worksheet_rows=sorted(ids),
                 mixed_labels=len({docs[k][1] for k in ids}) > 1)
    counts["candidate_components"] = len(components)
    counts["candidate_component_members"] = sum(map(len,components.values()))
    counts["primary_distinct_exact_texts"] = len(members)
    return dict(counts)
