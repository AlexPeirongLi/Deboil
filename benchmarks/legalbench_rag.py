"""Soft BM25 against plain BM25 on LegalBench-RAG-mini (English contracts).

    python benchmarks/legalbench_rag.py PATH --chunking naive

PATH is a local copy of the official data (the folder with benchmarks/ and corpus/),
downloaded from the link in github.com/zeroentropy-ai/legalbenchrag.
"""

from __future__ import annotations

import argparse

from deboil import Deboil, SoftBM25
from deboil.eval import compare, load_legalbench_rag


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("path")
    parser.add_argument("--chunking", default="naive", choices=["naive", "rcts"])
    parser.add_argument("--weight", type=float, default=0.2)
    parser.add_argument("--length", default="plain", choices=["plain", "content"])
    arguments = parser.parse_args()

    benchmark = load_legalbench_rag(arguments.path, arguments.chunking)
    sizes = f"{len(benchmark.sections)} chunks, {len(benchmark.questions)} questions"
    print(f"{benchmark.name}: {sizes}")
    model = Deboil().fit(benchmark.sections)
    print(f"threshold {model.threshold} ({model.threshold_reason})")
    plain = SoftBM25(model, weight=1.0).index(benchmark.sections)
    soft = SoftBM25(model, weight=arguments.weight, length=arguments.length)
    soft.index(benchmark.sections)

    print(f"{'metric':<14}{'plain':>8}{'soft':>8}{'diff':>8}  95% CI            p")
    metrics = ["charrecall@1", "charrecall@8", "charrecall@64", "document@1"]
    for result in compare(plain, soft, benchmark, metrics):
        test = result.test
        print(
            f"{result.metric:<14}{result.baseline:>8.4f}{result.system:>8.4f}"
            f"{test.mean_difference:>+8.4f}  [{test.ci_low:+.4f}, {test.ci_high:+.4f}]"
            f"  {test.p_value:.4f}"
        )


if __name__ == "__main__":
    main()
