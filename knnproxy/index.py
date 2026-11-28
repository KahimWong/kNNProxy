"""Build and query a FAISS datastore of final-FFN keys and next-token IDs."""

import hashlib
import json
from pathlib import Path

import faiss
import numpy as np
import torch

from .corpus import read_rows, windows


def build_index(corpus, output, proxy, max_length=1024, kind="ivfpq", nlist=4096,
                pq_m=64, train_size=200000, nprobe=32, seed=42):
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite nonempty directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    examples = [example for row in read_rows(corpus)
                for example in windows(row, proxy.tokenizer, max_length)]
    count = sum(len(targets) for _, targets in examples)
    if not count:
        raise ValueError("The corpus has no assistant response tokens to index")
    dim = proxy.model.config.hidden_size
    keys = np.memmap(output / "keys.tmp", mode="w+", dtype="float16", shape=(count, dim))
    values = np.lib.format.open_memmap(output / "values.npy", mode="w+", dtype="int32", shape=(count,))
    cursor = 0
    for ids, targets in examples:
        _, hidden = proxy.forward_ids(ids)
        positions = torch.tensor(targets, device=proxy.device)
        n = len(targets)
        keys[cursor:cursor+n] = hidden[positions - 1].cpu().numpy().astype("float16")
        values[cursor:cursor+n] = np.asarray(ids, dtype="int32")[targets]
        cursor += n
    keys.flush()
    values.flush()
    if kind == "flat":
        index = faiss.IndexFlatL2(dim)
    else:
        if dim % pq_m:
            raise ValueError(f"PQ code size {pq_m} must divide hidden size {dim}")
        nlist = min(nlist, max(1, count // 40))
        index = faiss.IndexIVFPQ(faiss.IndexFlatL2(dim), dim, nlist, pq_m, 8)
        rng = np.random.default_rng(seed)
        sample = rng.choice(count, size=min(train_size, count), replace=False)
        index.train(np.asarray(keys[np.sort(sample)], dtype="float32"))
        index.nprobe = min(nprobe, nlist)
    for begin in range(0, count, 32768):
        index.add(np.asarray(keys[begin:begin+32768], dtype="float32"))
    faiss.write_index(index, str(output / "index.faiss"))
    del keys, values
    (output / "keys.tmp").unlink()
    digest = hashlib.sha256()
    with open(corpus, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    metadata = {"model": proxy.model_name, "adapter": proxy.adapter, "tokens": count,
                "dimension": dim, "index": kind, "max_length": max_length,
                "corpus_sha256": digest.hexdigest(), "seed": seed,
                "nlist": nlist if kind == "ivfpq" else None,
                "pq_m": pq_m if kind == "ivfpq" else None,
                "representation": "input to final FFN; value is successor token",
                "nprobe": min(nprobe, nlist) if kind == "ivfpq" else None}
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return metadata


class Datastore:
    def __init__(self, path, gpu_device=None):
        path = Path(path)
        self.metadata = json.loads((path / "metadata.json").read_text())
        self.index = faiss.read_index(str(path / "index.faiss"))
        self.values = np.load(path / "values.npy", mmap_mode="r")
        if self.index.ntotal != len(self.values):
            raise ValueError("Index and value array have different lengths")
        if self.metadata["nprobe"] is not None:
            self.index.nprobe = self.metadata["nprobe"]
        self.gpu_resources = None
        if gpu_device is not None:
            if not hasattr(faiss, "StandardGpuResources"):
                raise RuntimeError("FAISS GPU support is not installed")
            self.gpu_resources = faiss.StandardGpuResources()
            self.index = faiss.index_cpu_to_gpu(self.gpu_resources, gpu_device, self.index)

    def search(self, queries, k):
        if k < 1 or k > self.index.ntotal:
            raise ValueError(f"k must be in [1, {self.index.ntotal}]")
        distances, indices = self.index.search(np.asarray(queries, dtype="float32"), k)
        valid = indices >= 0
        token_ids = self.values[np.maximum(indices, 0)].astype("int64")
        distances[~valid] = np.inf
        return distances, token_ids, valid
