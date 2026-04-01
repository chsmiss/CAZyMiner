# CAZyMiner - Deep Learning-based CAZyme Prediction Tool

CAZyMiner is a deep learning-based tool for predicting carbohydrate-active enzyme (CAZyme) functions in protein sequences. It ships a unified script that supports both binary classification and multi-label family prediction.

## Features

- **Dual-mode prediction**: Binary classification and multi-label classification
- **Advanced embeddings**: ESMC (1280-dim) + ProstT5 (1024-dim) protein representations
- **Attention-based pooling**: Deep learning architecture with attention mechanisms
- **GPU support**: Optional CUDA acceleration for faster inference
- **Easy to use**: Simple command-line interface

## Installation

### Requirements
- Python 3.10+
- CUDA 11.8+ (optional, for GPU acceleration)

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Core Dependencies (requirements.txt)
- torch >= 2.1.0
- transformers == 4.46.3
- esm == 3.1.3, fair-esm == 2.0.0
- numpy == 1.26.0, pandas == 1.5.3
- scipy == 1.15.1, scikit-learn == 1.6.1
- h5py >= 3.13.0, biopython >= 1.84
- huggingface-hub >= 0.27.0, einops >= 0.8.0
- pyyaml >= 6.0, tqdm >= 4.67.0

## Model Weights

The repository includes pre-trained model weights:

- `weights/CAZyMiner_binary_weights.pth` – Binary classification
- `weights/CAZyMiner_family_weights.pth` – Multi-label family prediction

ProstT5 encoder weights are fetched automatically from Hugging Face (`Rostlab/ProstT5`) on first run and cached locally. If you prefer an offline setup, pre-download with:

```python
from huggingface_hub import snapshot_download
snapshot_download("Rostlab/ProstT5", repo_type="model", local_dir="weights/ProstT5")
```

## Usage

### Unified Script (binary + family)

Script options (see `--help` for full list):

- `-i/--input_path` (required): FASTA file or directory containing `.faa` files
- `-o/--output_dir` (required): directory to save results
- `--task`: `binary`, `family`, or `both` (default `both`)
- `--batch_size`: default 16
- `--gpu_id`: GPU id (default 0). Use `-1` for CPU.

Examples:
- Binary only:
  ```bash
  python model/CAZyMiner_v1.py -i input.faa -o results/ --task binary
  ```
- Multi-label only:
  ```bash
  python model/CAZyMiner_v1.py -i input.faa -o results/ --task family 
  ```
- Both tasks (default):
  ```bash
  python model/CAZyMiner_v1.py -i ./fasta_dir -o results/
  ```

## Output Format

Results are written per input file as TSVs:

- Binary: `<prefix>_binary_predictions.tsv` with columns `protein_id`, `probability`, `length`
- Multi-label: `<prefix>_multilabel_predictions.tsv` with columns `protein_id`, `length`, six family flags (`GT`, `GH`, `AA`, `CBM`, `CE`, `PL`), and per-family probabilities (`GT_prob`, ... , `PL_prob`)

## Model Architecture

- **Input**: Protein amino acid sequences (FASTA format)
- **Embeddings**: 
  - ESMC: 1280-dimensional representations
  - ProstT5: 1024-dimensional representations
  - Combined: 2304-dimensional feature vector
- **Architecture**: Attention-based multi-layer perceptron (MLP)
- **Output**:
  - Binary mode: Sigmoid activation (CAZyme / Non-CAZyme)
  - Multi-label mode: Softmax activation (CAZyme families)

## Project Structure

```
CAZyMiner/
├── README.md
├── requirements.txt
├── LICENSE
├── config/
│   └── default_config.yaml
├── model/
│   └── CAZyMiner_v1.py
└── weights/
    ├── CAZyMiner_binary_weights.pth
    └── CAZyMiner_family_weights.pth
```

## Examples

### Basic usage with GPU

```bash
python model/CAZyMiner_v1.py -i proteins.faa -o results/ --task both --gpu_id 0
```

### Multi-label only with custom batch size

```bash
python model/CAZyMiner_v1.py -i proteins.faa -o results/ --task family --batch_size 64
```

### Batch processing (directory input)

```bash
python model/CAZyMiner_v1.py -i ./fasta_dir -o results/ --task both
```

## Frequently Asked Questions

**Q: What are the computational requirements?**
A: Minimum 8GB RAM. GPU (CUDA 11.8+) recommended for faster inference. CPU mode supported but slower.

**Q: How long does prediction take?**
A: Depends on sequence length and quantity. Roughly 1-5 seconds per sequence on GPU.

**Q: Can I use my own trained models?**
A: Yes, replace the `.pth` files in `weights/` directory with your own models.

**Q: What input formats are supported?**
A: FASTA format for protein sequences (.faa, .fa, .fasta extensions).

**Q: How do I interpret the confidence scores?**
A: Scores range from 0 to 1. Higher values indicate higher confidence in the prediction.

## License

MIT License - see [LICENSE](LICENSE) file for details.

## Related Resources

- [ESMC Model](https://github.com/microsoft/protein-research)
- [ProstT5 Model](https://huggingface.co/mheinzinger/ProstT5)
- [CAZy Database](https://www.cazy.org/)
- [Transformers Library](https://huggingface.co/docs/transformers/)

## Citation

If you use CAZyMiner in your research, please cite:
```bibtex
@software{cazyminer2026,
  title={CAZyMiner: Deep Learning-based CAZyme Prediction Tool},
  author={Contributors},
  year={2026},
  url={https://github.com/chsmiss/CAZyMiner}
}
```

## Contact & Support

For issues, questions, or suggestions, please open an issue on GitHub or contact the maintainers.

---

**Maintainers**: CAZyMiner Contributors
**Last Updated**: 2026-03-31
**Version**: 1.0.0
