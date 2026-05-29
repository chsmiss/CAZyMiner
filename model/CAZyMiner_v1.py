import argparse
import sys
from pathlib import Path

# ==========================================
# 1.
# ==========================================


BASE_DIR = Path(__file__).resolve().parent.parent

parser = argparse.ArgumentParser(description="Unified script for CAZyme binary and multi-label family prediction.")
parser.add_argument("-i", "--input_path", type=str, required=True, help="Path to input FASTA file or directory.")
parser.add_argument("-o", "--output_dir", type=str, required=True, help="Directory to save the prediction results.")
parser.add_argument("--gpu_id", type=int, default=0, help="GPU ID. Default 0. Set -1 for CPU.")
parser.add_argument("--batch_size", type=int, default=16, help="Batch size. Default 16.")
parser.add_argument("--memory_check_interval", type=int, default=50, help="Check GPU memory every N batches.")
parser.add_argument("--task", type=str, choices=['binary', 'family', 'both'], default='both',
                    help="Choose which prediction task to run: 'binary', 'family', or 'both'.")
parser.add_argument("--binary_model_path", type=str, 
                    default=str(BASE_DIR / 'weights' / 'CAZyMiner_binary_weights.pth'),
                    help="Path to the trained binary classification model.")
parser.add_argument("--family_model_path", type=str, 
                    default=str(BASE_DIR / 'weights' / 'CAZyMiner_family_weights.pth'),
                    help="Path to the trained multi-label family model.")

if __name__ == "__main__":
    args = parser.parse_args()
else:
    args = None

# ==========================================
# 2.  (Delayed Imports)
# ==========================================

import logging
import gc
import os
import re
from typing import Generator, Tuple, List

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence

from esm.models.esmc import ESMC
from esm.sdk.api import ESMProtein, LogitsConfig
from transformers import T5Tokenizer, T5EncoderModel

logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(levelname)s - %(message)s',
                    datefmt='%Y-%m-%d %H:%M:%S')

# ==========================================
# 3. (Model & Functions)
# ==========================================

class AttentionPooling(nn.Module):
    """注意力池化层"""
    def __init__(self, embed_dim):
        super(AttentionPooling, self).__init__()
        self.attention_proj = nn.Linear(embed_dim, embed_dim)
        self.attention_scalar = nn.Linear(embed_dim, 1)

    def forward(self, x, mask=None):
        attn_logits = self.attention_scalar(torch.tanh(self.attention_proj(x)))  
        attn_logits = attn_logits.squeeze(-1)  
        if mask is not None:
            attn_logits = attn_logits.masked_fill(mask, -1e9)
        attn_weights = torch.softmax(attn_logits, dim=-1)  
        weighted_avg = torch.bmm(attn_weights.unsqueeze(1), x).squeeze(1)  
        return weighted_avg, attn_weights

class mlp_classfier_with_attention(nn.Module):
    def __init__(self, embed_dim, out_dim, device, dtype, drop_out=0.1):
        super(mlp_classfier_with_attention, self).__init__()
        self.attention_pooling = AttentionPooling(embed_dim).to(device)
        self.fc1 = nn.Linear(embed_dim, embed_dim*2, dtype=dtype, device=device)
        self.ln1 = nn.LayerNorm(embed_dim*2, dtype=dtype, device=device)
        self.fc2 = nn.Linear(embed_dim*2, embed_dim, dtype=dtype, device=device)
        self.ln2 = nn.LayerNorm(embed_dim, dtype=dtype, device=device)
        self.fc3 = nn.Linear(embed_dim, out_dim, dtype=dtype, device=device)
        self.dropout = nn.Dropout(p=drop_out)
        self.device = device

    def forward(self, x, mask=None):
        x, _ = self.attention_pooling(x, mask)
        x = self.dropout(self.ln1(self.fc1(x)))
        x = torch.relu(x)
        x = self.dropout(self.ln2(self.fc2(x)))
        x = torch.relu(x)
        x = self.fc3(x)
        return x

class MultiTaskModel(nn.Module):
    def __init__(self, embed_dim, out_dim, proj_dim=128, drop_out=0.1, hidden_dim_ratio=4):
        super(MultiTaskModel, self).__init__()
        self.attention_pooling = AttentionPooling(embed_dim)
        hidden_dim = embed_dim * hidden_dim_ratio
        self.encoder = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(drop_out),
            nn.Linear(hidden_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.ReLU(),
            nn.Dropout(drop_out) 
        )
        self.classification_head = nn.Linear(embed_dim, out_dim)
        self.projection_head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, proj_dim) 
        )

    def forward(self, x, mask=None, mode='all'):
        x_pooled, _ = self.attention_pooling(x, mask)
        shared_features = self.encoder(x_pooled)
        if mode == 'inference':
            logits = self.classification_head(shared_features)
            return logits
        if mode == 'project':
            projections = self.projection_head(shared_features)
            projections = F.normalize(projections, p=2, dim=1) 
            return projections
        logits = self.classification_head(shared_features)
        projections = self.projection_head(shared_features)
        projections = F.normalize(projections, p=2, dim=1)
        return logits, projections

def esmc_embedding_seq(seq, embedder, device):
    with torch.no_grad():
        protein = ESMProtein(sequence=seq)
        protein_tensor = embedder.encode(protein)
        logits_output = embedder.logits(protein_tensor, LogitsConfig(sequence=True, return_embeddings=True))
    seq_embedding = logits_output.embeddings.squeeze(0).detach().clone()
    return seq_embedding.to(device)

@torch.no_grad()
def prostt5_embedding_seq(seq, tok, embedder):
    clean = re.sub(r"[UZOB]", "X", seq)
    spaced = " ".join(list(clean))
    text = "<AA2fold> " + spaced
    ids = tok.batch_encode_plus([text], add_special_tokens=True, padding=False, return_tensors='pt')
    ids = {k: v.to(embedder.device) for k, v in ids.items()}
    out = embedder(input_ids=ids["input_ids"], attention_mask=ids["attention_mask"])
    L = len(clean)
    hidden = out.last_hidden_state[0]
    emb = hidden[1:L+1].detach().clone()
    return emb.float()

def read_fasta(file_path: str) -> Generator[Tuple[str, str], None, None]:
    try:
        with open(file_path, 'r') as f:
            seq_id = None
            seq_parts = []
            for line in f:
                line = line.strip()
                if not line: continue
                if line.startswith('>'):
                    if seq_id is not None:
                        yield seq_id, "".join(seq_parts)
                    seq_id = line[1:].strip()
                    seq_parts = []
                else:
                    if seq_id is not None:
                        seq_parts.append(line)
            if seq_id is not None:
                yield seq_id, "".join(seq_parts)
    except Exception as e:
        print(f"Error reading file: {e}")

def get_gpu_memory_info(device):
    if device.type == 'cuda':
        return torch.cuda.memory_allocated(device), torch.cuda.memory_reserved(device)
    return 0, 0

def process_unified_file(fasta_file: Path, output_dir: Path, embedder, prost_model, prost_tokenizer, 
                         binary_model, family_model, device: torch.device, 
                         batch_size: int, memory_check_interval: int, tasks: list):
    file_prefix = fasta_file.stem
    run_binary = 'binary' in tasks
    run_family = 'family' in tasks
    
    binary_out_file = output_dir / f"{file_prefix}_binary_predictions.tsv" if run_binary else None
    family_out_file = output_dir / f"{file_prefix}_multilabel_predictions.tsv" if run_family else None
    categories = ['GT', 'GH', 'AA', 'CBM', 'CE', 'PL']
    
    processed_binary_ids, processed_family_ids = set(), set()
    
    if run_binary and binary_out_file.exists():
        try:
            df = pd.read_csv(binary_out_file, sep='\t')
            processed_binary_ids = set(df['protein_id'].astype(str))
        except Exception: pass
        
    if run_family and family_out_file.exists():
        try:
            df = pd.read_csv(family_out_file, sep='\t')
            processed_family_ids = set(df['protein_id'].astype(str))
        except Exception: pass

    all_sequences = list(read_fasta(str(fasta_file)))
    seqs_to_process = []
    for seq_id, seq in all_sequences:
        needs_binary = run_binary and (seq_id not in processed_binary_ids)
        needs_family = run_family and (seq_id not in processed_family_ids)
        if needs_binary or needs_family:
            seqs_to_process.append((seq_id, seq))
            
    if not seqs_to_process:
        logging.info(f"No new sequences to process in {fasta_file.name}. Skipping.")
        return

    f_bin = None
    f_fam = None
    try:
        f_bin = open(binary_out_file, 'a') if run_binary else None
        f_fam = open(family_out_file, 'a') if run_family else None

        if f_bin and len(processed_binary_ids) == 0:
            f_bin.write("protein_id\tprobability\tlength\n")
        if f_fam and len(processed_family_ids) == 0:
            pred_headers = '\t'.join(categories)
            prob_headers = '\t'.join([f"{cat}_prob" for cat in categories])
            f_fam.write(f"protein_id\tlength\t{pred_headers}\t{prob_headers}\n")

        for i in range(0, len(seqs_to_process), batch_size):
            batch_items = seqs_to_process[i:i+batch_size]
            valid_ids, valid_seqs = [], []
            batch_esm_embeddings, batch_prost_embeddings = [], []

            for seq_id, seq in batch_items:
                try:
                    esm_emb = esmc_embedding_seq(seq, embedder, device)
                    prost_emb = prostt5_embedding_seq(seq, prost_tokenizer, prost_model)
                    L = min(esm_emb.size(0), prost_emb.size(0))
                    if L == 0: raise ValueError("Zero-length after alignment")
                    batch_esm_embeddings.append(esm_emb[:L])
                    batch_prost_embeddings.append(prost_emb[:L])
                    valid_ids.append(seq_id)
                    valid_seqs.append(seq)
                except Exception as e:
                    logging.error(f"Failed to embed protein '{seq_id}'. Error: {e}")
                    continue

            if not batch_esm_embeddings:
                continue

            padded_esm = pad_sequence(batch_esm_embeddings, batch_first=True, padding_value=0.0)
            padded_prost = pad_sequence(batch_prost_embeddings, batch_first=True, padding_value=0.0)
            fused_batch = torch.cat([padded_esm, padded_prost], dim=-1)
            del padded_esm, padded_prost, batch_esm_embeddings, batch_prost_embeddings

            if run_binary:
                with torch.no_grad():
                    logits_bin = binary_model(fused_batch)
                    probs_bin = torch.sigmoid(logits_bin.squeeze(-1)).cpu().numpy()
                for j, seq_id in enumerate(valid_ids):
                    if seq_id not in processed_binary_ids:
                        f_bin.write(f"{seq_id}\t{probs_bin[j]:.6f}\t{len(valid_seqs[j])}\n")

            if run_family:
                with torch.no_grad():
                    logits_fam = family_model(fused_batch, mode='inference')
                    probs_fam = torch.sigmoid(logits_fam).cpu().numpy()
                    preds_fam = (probs_fam > 0.5).astype(int)
                for j, seq_id in enumerate(valid_ids):
                    if seq_id not in processed_family_ids:
                        pred_str = '\t'.join(map(str, preds_fam[j]))
                        prob_str = '\t'.join([f"{p:.3f}" for p in probs_fam[j]])
                        f_fam.write(f"{seq_id}\t{len(valid_seqs[j])}\t{pred_str}\t{prob_str}\n")

            del fused_batch

            if (i // batch_size + 1) % memory_check_interval == 0:
                if device.type == 'cuda':
                    total_memory = torch.cuda.get_device_properties(device).total_memory
                    allocated, cached = get_gpu_memory_info(device)
                    if cached > total_memory * 0.85:
                        gc.collect()
                        torch.cuda.empty_cache()
                logging.info(f"Processed {min(i + batch_size, len(seqs_to_process))} / {len(seqs_to_process)} remaining sequences...")
    finally:
        if f_bin: f_bin.close()
        if f_fam: f_fam.close()
    if device.type == 'cuda':
        gc.collect()
        torch.cuda.empty_cache()
        
    logging.info(f"Finished processing {fasta_file.name}.")

# ==========================================
# 4.  (Main Execution)
# ==========================================

def main():
    global args
    
    input_path = Path(args.input_path).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.batch_size <= 0:
        logging.error("batch_size must be a positive integer.")
        return

    fasta_files = list(input_path.glob('*.faa')) if input_path.is_dir() else [input_path] if input_path.exists() else []
    if not fasta_files:
        logging.error(f"No valid FASTA files found at {input_path}")
        return

    device = torch.device(f"cuda:{args.gpu_id}" if args.gpu_id >= 0 and torch.cuda.is_available() else "cpu")
    logging.info(f"Using device: {device} | Task: {args.task.upper()}")

    try:
        os.chdir(BASE_DIR)
        os.environ["INFRA_PROVIDER"] = "True"
        logging.info("Loading ESMC & ProstT5 Feature Extractors...")
        embedder = ESMC.from_pretrained("esmc_600m", device=device)
        prost_tokenizer = T5Tokenizer.from_pretrained('Rostlab/ProstT5', do_lower_case=False)
        prost_model = T5EncoderModel.from_pretrained("Rostlab/ProstT5").to(device)
        prost_model.half()
        embedder.eval()
        prost_model.eval()
    except Exception as e:
        logging.error(f"Failed to initialize embedding extractors. Error: {e}")
        return

    binary_model = None
    family_model = None
    tasks_to_run = ['binary', 'family'] if args.task == 'both' else [args.task]

    try:
        if 'binary' in tasks_to_run:
            logging.info("Loading Binary Classification Model...")
            binary_model = mlp_classfier_with_attention(embed_dim=2176, out_dim=1, device=device, dtype=torch.float32)
            binary_checkpoint = torch.load(args.binary_model_path, map_location=device, weights_only=True)
            binary_model.load_state_dict(binary_checkpoint['model_state_dict'])
            binary_model.eval()

        if 'family' in tasks_to_run:
            logging.info("Loading Multi-label Family Classification Model...")
            family_model = MultiTaskModel(embed_dim=2176, out_dim=6, proj_dim=128, hidden_dim_ratio=2).to(device)
            family_model.load_state_dict(torch.load(args.family_model_path, map_location=device, weights_only=True))
            family_model.eval()
            
    except Exception as e:
        logging.error(f"Failed to load specific task models. Ensure paths are correct. Error: {e}")
        return

    for fasta_file in fasta_files:
        logging.info(f"--- Processing File: {fasta_file.name} ---")
        process_unified_file(
            fasta_file=fasta_file,
            output_dir=output_dir,
            embedder=embedder,
            prost_model=prost_model,
            prost_tokenizer=prost_tokenizer,
            binary_model=binary_model,
            family_model=family_model,
            device=device,
            batch_size=args.batch_size,
            memory_check_interval=args.memory_check_interval,
            tasks=tasks_to_run
        )
    logging.info("Pipeline execution completed successfully.")

if __name__ == "__main__":
    main()