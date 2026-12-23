# CAZyMiner software and reference versions

## Documentation update, 23 December 2026

This update corrects the feature dimensions, identifies the scope of the six-class CLI and records the hosted workflow. The CLI code and checkpoint files are unchanged.

| Component | Identifier | Scope |
| --- | --- | --- |
| Local CLI | [1.0.0 source snapshot](https://github.com/chsmiss/CAZyMiner/tree/7939d65a87e24e3594f08876190f0a3a7006ecb8) | Binary and six-class protein prediction |
| Web service | `CAZyMiner_web_catalog_20261111` | Release identified in the [web guide](https://cazyminer.bjmu.edu.cn/docs) |
| Built-in reference library | `cazyminer_reference_retrieval_20261110_v1` | 5,184 distinct references and 37 substrate or activity terms |

Version identifiers refer to different components. For a specific analysis, use the versions and hashes in the job download. Shared encoder dimensions alone do not establish checkpoint equivalence.

## Hosted annotation

The encoders supply 1,152 ESMC-600M and 1,024 ProstT5 features per residue. The binary model and six-class head use attention pooling. The numbered-family and formal-subfamily heads use mean-pooled features. Protein predictions cover 29–1,851 residues. Check the module status before interpreting a missing call.

| Export field group | Decision rule |
| --- | --- |
| `binary` | Score strictly above the job threshold. The default is 0.7764620780944824, displayed as 0.7765. |
| `coarse` | Each of six scores above 0.5 yields a class call. A fallback suggestion is labelled separately. |
| `family` | Mean score above 0.15 for each of 439 numbered families. |
| `subfamily` | Mean score above 0.35 and a called parent family. The vocabulary covers 256 children in 28 parent families. |

The default binary threshold was selected under a 1% empirical false-positive rate cap on a screened background. The error rate on a new sample depends on its composition. Job-specific threshold changes leave the catalogue unchanged.

## Hosted substrate results

CAZyMiner (`cazyminer_attention`) and TM-Vec (`tmvec`) return separate results. CAZyMiner uses the pooled binary representation. Query and reference vectors are normalized, centred on the normalized public reference mean and normalized again. TM-Vec uses uncentred cosine similarity.

* **Reference matches** in `retrieval.tsv` are ordered by cosine similarity, with up to 20 matches per method and query.
* **Substrate terms** in `substrates.tsv` are ranked by summed support. Up to eight nearest references receive softmax weights at temperature 0.07. A reference divides its weight equally across its distinct terms. The download lists up to five terms.
* **Max similarity** on the results page is the largest cosine similarity among the supporting neighbours for a displayed term. The page shows up to three terms in support order. Multiple moderate matches can outweigh a single closer match.
* **Custom screening** in `candidate_matches.tsv` ranks up to 50 candidates per reference and method by cosine similarity.

Use these scores to prioritize hypotheses. They do not quantify activity, yield or sequence identity. The separate catalogue sequence search uses DIAMOND.

## Record a run

For the CLI, retain the Git commit, checkpoint hashes, dependency versions, input file and command. For web jobs, keep the downloaded archive, including `run.json`, `retrieval_run.json` when applicable, and the output tables. Record the selected modules, threshold, reference source and date. Retain custom reference labels with the original inputs.
