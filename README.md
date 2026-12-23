# CAZyMiner

CAZyMiner helps researchers identify carbohydrate-active enzymes (CAZymes) and examine reference evidence for candidate substrates.

[Open the web server](https://cazyminer.bjmu.edu.cn/) · [Examples](https://cazyminer.bjmu.edu.cn/examples) · [User guide](https://cazyminer.bjmu.edu.cn/docs) · [Version notes](VERSIONS.md)

## Choose a workflow

| Task | Hosted service | Local CLI 1.0.0 |
| --- | --- | --- |
| Screen protein FASTA for candidate CAZymes | Yes | `--task binary` |
| Assign GH, GT, PL, CE, AA and CBM classes | Yes | `--task family` |
| Predict numbered families and formal subfamilies | Yes | Unavailable |
| Annotate assembled bacterial genomes | [Genomes](https://cazyminer.bjmu.edu.cn/genomes) | Unavailable |
| Inspect substrate hypotheses or screen against custom references | [Substrates](https://cazyminer.bjmu.edu.cn/substrates) | Unavailable |
| Search the human gut protein catalogue | [Database](https://cazyminer.bjmu.edu.cn/database) | Unavailable |

The website accepts guest submissions. The local program uses the historical option name `family` for **six-class** prediction. For labels such as GH13 and GH13_11, use the web server. This repository contains the CLI and its two prediction heads. The full hosted application and its model bundle are available for use through the online service.

## Run the local CLI

Use an isolated Python environment (Python 3.10 or 3.11) and [Git LFS](https://git-lfs.com/) for the weight files. Install a PyTorch build compatible with your hardware. Allow network access on first use for the ESMC-600M and ProstT5 encoders. Follow any access requirements from the model providers.

```bash
git lfs install
git clone https://github.com/chsmiss/CAZyMiner.git
cd CAZyMiner
git lfs pull
python -m pip install -r requirements.txt
python model/CAZyMiner_v1.py --help
```

Supply a protein FASTA file or a directory containing `.faa` files. The default task runs both heads.

```bash
python model/CAZyMiner_v1.py -i input.faa -o results/ --task both
python model/CAZyMiner_v1.py -i fasta_dir/ -o results/ --task binary
python model/CAZyMiner_v1.py -i input.faa -o results/ --task family
```

The default GPU index is 0. Use `--gpu_id -1` to select CPU and `--batch_size` to adjust the default batch size of 16. If a checkpoint appears as a short text pointer, run `git lfs pull` before inference.

| Checkpoint | Per-input TSV | Contents |
| --- | --- | --- |
| `weights/CAZyMiner_binary_weights.pth` | `<prefix>_binary_predictions.tsv` | Protein ID, binary score and length |
| `weights/CAZyMiner_family_weights.pth` | `<prefix>_multilabel_predictions.tsv` | Protein ID, length, six class flags and class scores |

The CLI combines 1,152 ESMC-600M features and 1,024 ProstT5 features per residue. Both prediction heads take 2,176 features. See [version notes](VERSIONS.md) before comparing local and hosted results.

## Software and data

The [MIT license](LICENSE) covers CAZyMiner software. Third-party models, data and dependencies retain their original terms. See the [service license](https://cazyminer.bjmu.edu.cn/license) and [data policy](https://cazyminer.bjmu.edu.cn/docs#privacy) before uploading data.

Use [GitHub issues](https://github.com/chsmiss/CAZyMiner/issues) for CLI questions or [contact the service team](https://cazyminer.bjmu.edu.cn/contact) for web jobs. Keep private sequences and job links out of public issues.
