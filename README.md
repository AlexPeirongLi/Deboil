# deboil

Repeated boilerplate wording (penalty clauses, contract templates, standard notes)
makes keyword search and clustering treat unrelated sections as near-duplicates.
deboil finds the wording that repeats across a collection and turns it down in
BM25 scoring, or removes it for clustering and embeddings. Your LLM still gets the
original text.

Status: early development. The design is in [docs/DESIGN.md](docs/DESIGN.md).

## License

Apache License 2.0. See [LICENSE](LICENSE).
