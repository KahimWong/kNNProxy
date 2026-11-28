"""Command-line entry points for datastore construction and text scoring."""

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

from .corpus import read_rows
from .detectors import score_distributions
from .index import Datastore, build_index
from .model import ProxyModel


def parser():
    root = argparse.ArgumentParser(prog="knnproxy")
    commands = root.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build", help="Build an assistant-response FAISS datastore")
    build.add_argument("--corpus", required=True, help="JSONL with prompt/response or messages")
    build.add_argument("--output", required=True)
    build.add_argument("--model", required=True, help="Scorer and key-encoder HF model")
    build.add_argument("--adapter", help="Optional PEFT LoRA adapter")
    build.add_argument("--device", default="cuda:0")
    build.add_argument("--dtype", choices=["float16", "bfloat16", "float32"], default="bfloat16")
    build.add_argument("--max-length", type=int, default=1024)
    build.add_argument("--index-type", choices=["flat", "ivfpq"], default="ivfpq")
    build.add_argument("--nlist", type=int, default=4096)
    build.add_argument("--pq-m", type=int, default=64)
    build.add_argument("--nprobe", type=int, default=32)
    build.add_argument("--train-size", type=int, default=200000)
    score = commands.add_parser("score", help="Score text with three zero-shot detectors")
    score.add_argument("--input", required=True, help='JSONL rows with a "text" field')
    score.add_argument("--output", required=True, help="Output JSONL")
    score.add_argument("--index", required=True)
    score.add_argument("--faiss-gpu-device", type=int,
                       help="Optional FAISS GPU ID; requires a GPU-enabled FAISS installation")
    score.add_argument("--model", required=True, help="Same model used to build the index")
    score.add_argument("--adapter", help="Same LoRA adapter used to build the index")
    score.add_argument("--reference-model", help="Required for Fast-DetectGPT and Binoculars")
    score.add_argument("--device", default="cuda:0")
    score.add_argument("--reference-device", default="cuda:1")
    score.add_argument("--dtype", choices=["float16", "bfloat16", "float32"], default="bfloat16")
    score.add_argument("--prompt", default="", help="Optional fixed detection prefix")
    score.add_argument("--prompt-file", help="Read the detection prefix from a UTF-8 file")
    score.add_argument("--k", type=int, default=1024)
    score.add_argument("--temperature", type=float, default=1.0)
    score.add_argument("--knn-weight", type=float, default=0.2,
                       help="Fixed kNN mass, or ceiling when --adaptive")
    score.add_argument("--adaptive", action="store_true", help="Within-document median gate")
    score.add_argument("--clip", type=float, default=-8.0,
                       help="Lower bound on observed and Fast-DetectGPT log probabilities")
    score.add_argument("--no-clip", action="store_true")
    score.add_argument("--fast-source", choices=["aligned", "proxy"], default="aligned")
    score.add_argument("--bino-denominator", choices=["aligned", "proxy"], default="aligned")
    score.add_argument("--max-length", type=int, default=1024)
    return root


def main():
    args = parser().parse_args()
    proxy = ProxyModel(args.model, args.adapter, args.device, args.dtype)
    if args.command == "build":
        try:
            print(json.dumps(build_index(args.corpus, args.output, proxy, args.max_length,
                                         args.index_type, args.nlist, args.pq_m,
                                         args.train_size, args.nprobe), indent=2))
        finally:
            proxy.close()
        return
    datastore = Datastore(args.index, args.faiss_gpu_device)
    if datastore.metadata["model"] != args.model or datastore.metadata.get("adapter") != args.adapter:
        raise ValueError("Index key encoder differs from the scoring model")
    reference = None
    if args.reference_model:
        from transformers import AutoTokenizer
        reference_tokenizer = AutoTokenizer.from_pretrained(args.reference_model, trust_remote_code=True)
        if reference_tokenizer.get_vocab() != proxy.tokenizer.get_vocab():
            raise ValueError("Reference and scorer token IDs differ; use a tokenizer-matched pair")
        dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16,
                 "float32": torch.float32}[args.dtype]
        reference = AutoModelForCausalLM.from_pretrained(
            args.reference_model, torch_dtype=dtype, trust_remote_code=True
        ).to(args.reference_device).eval()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    prompt = Path(args.prompt_file).read_text(encoding="utf-8") if args.prompt_file else args.prompt
    try:
        with output.open("w", encoding="utf-8") as stream:
            for row in read_rows(args.input):
                scores = score_distributions(
                    proxy, datastore, row["text"], reference=reference, prompt=prompt,
                    k=args.k, temperature=args.temperature, knn_weight=args.knn_weight,
                    adaptive=args.adaptive, clip=None if args.no_clip else args.clip,
                    fast_source=args.fast_source, bino_denominator=args.bino_denominator,
                    max_length=args.max_length,
                )
                stream.write(json.dumps({**row, **scores}, ensure_ascii=False) + "\n")
    finally:
        proxy.close()
