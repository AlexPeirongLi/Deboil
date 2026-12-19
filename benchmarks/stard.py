"""Soft BM25 against plain BM25 on STARD (Chinese statute retrieval).

    python benchmarks/stard.py --split dev

The corpus has 55,348 articles; indexing takes a few minutes.
"""

from __future__ import annotations

import argparse

from deboil import Deboil, SoftBM25
from deboil.eval import compare, load_stard


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", default="dev", choices=["dev", "train"])
    parser.add_argument("--weight", type=float, default=0.2)
    parser.add_argument("--length", default="plain", choices=["plain", "content"])
    arguments = parser.parse_args()

    benchmark = load_stard(arguments.split)
    sizes = f"{len(benchmark.sections)} articles, {len(benchmark.questions)} questions"
    print(f"{benchmark.name}: {sizes}")
    model = Deboil().fit(benchmark.sections)
    print(f"threshold {model.threshold} ({model.threshold_reason})")
    plain = SoftBM25(model, weight=1.0).index(benchmark.sections)
    soft = SoftBM25(model, weight=arguments.weight, length=arguments.length)
    soft.index(benchmark.sections)

    print(f"{'metric':<12}{'plain':>8}{'soft':>8}{'diff':>8}  95% CI            p")
    metrics = ["recall@10", "recall@30", "recall@100", "mrr@10"]
    for result in compare(plain, soft, benchmark, metrics):
        test = result.test
        print(
            f"{result.metric:<12}{result.baseline:>8.4f}{result.system:>8.4f}"
            f"{test.mean_difference:>+8.4f}  [{test.ci_low:+.4f}, {test.ci_high:+.4f}]"
            f"  {test.p_value:.4f}"
        )


if __name__ == "__main__":
    main()
