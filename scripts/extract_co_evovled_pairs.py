import os
import traceback
from itertools import combinations
from typing import List
import esm
import numpy as np
import pandas as pd
import torch
from scipy.spatial.distance import cdist
from Bio import SeqIO
import string
import argparse

deletekeys = dict.fromkeys(string.ascii_lowercase)
deletekeys["."] = None
deletekeys["*"] = None
translation = str.maketrans(deletekeys)

def parse_a3m_file(a3m_file: str) -> List[str]:
    """
    Parses an A3M file and returns a list of sequences with insertion characters
    (lowercase letters) removed.
    """
    seqs = []
    a3m_file = os.path.expanduser(a3m_file)
    for record in SeqIO.parse(a3m_file, "fasta"):
        seq = str(record.seq).translate(translation)
        seqs.append(seq)
    return seqs


# Define the set of residues to consider for coevolution and the maximum allowed chain length.
CHED = {'C', 'H', 'E', 'D'}
max_chain_length = 1023


def load_msa_transformer(cuda: int):
    """
    Loads the pretrained ESM-MSA transformer (esm_msa1b_t12_100M_UR50S).
    If a CUDA device index is provided, the model is moved to that GPU.
    """
    msa_transformer, msa_alphabet = esm.pretrained.esm_msa1b_t12_100M_UR50S()
    if cuda is not None:
        device = torch.device(f"cuda:{cuda}")
        msa_transformer = msa_transformer.eval().to(device)
    else:
        msa_transformer = msa_transformer.eval()
    msa_batch_converter = msa_alphabet.get_batch_converter()
    return msa_transformer, msa_batch_converter


@torch.no_grad()
def get_coevo_matrix(seqs: List[str], msa_transformer, msa_batch_converter, use_gpu: bool) -> torch.Tensor:
    """
    Converts the MSA sequences into a batch and computes the coevolution (contact prediction)
    matrix using the transformer.
    """
    input_data = [("_", s) for s in seqs]
    _, _, msa_batch_tokens = msa_batch_converter(input_data)
    if use_gpu:
        msa_batch_tokens = msa_batch_tokens.to(next(msa_transformer.parameters()).device)
        msa_coevo_matrix = msa_transformer.predict_contacts(msa_batch_tokens)[0].cpu()
    else:
        msa_coevo_matrix = msa_transformer.predict_contacts(msa_batch_tokens)[0]
    return msa_coevo_matrix


def get_coevo_pairs(ref_seq: str, msa_coevo_matrix: torch.Tensor, coevo_threshold: float) -> pd.DataFrame:
    """
    Iterates over all residue pairs (excluding adjacent ones) in the reference sequence.
    Only pairs with a coevolution value above the threshold and both residues in CHED are retained.
    Returns the result as a pandas DataFrame.
    """
    result = []
    for i, j in combinations(range(len(ref_seq)), 2):
        if abs(i - j) == 1:
            continue  # Skip adjacent residues.
        coevo_value = msa_coevo_matrix[i][j]
        if coevo_value < coevo_threshold:
            continue
        resi_seq_posi_1 = i
        resi_seq_posi_2 = j
        resi_1 = ref_seq[i]
        resi_2 = ref_seq[j]
        if resi_1 not in CHED or resi_2 not in CHED:
            continue
        result.append({
            "resi_1": resi_1,
            "resi_seq_posi_1": resi_seq_posi_1,
            "resi_2": resi_2,
            "resi_seq_posi_2": resi_seq_posi_2,
            "coevo_value": float(coevo_value)
        })
    df = pd.DataFrame(result, columns=["resi_1", "resi_seq_posi_1", "resi_2", "resi_seq_posi_2", "coevo_value"])
    return df


def filter_msa_by_max_hamming(seqs: List[str], num_retained: int) -> List[str]:
    """
    Filters the input list of MSA sequences based on maximum pairwise Hamming distances.
    This method selects up to 'num_retained' sequences.
    """
    if len(seqs) <= num_retained:
        return seqs

    array = np.array([list(seq) for seq in seqs], dtype=np.bytes_).view(np.uint8)
    optfunc = np.argmax
    all_indices = np.arange(len(seqs))
    indices = [0]
    pairwise_distances = np.zeros((0, len(seqs)))
    for _ in range(num_retained - 1):
        dist = cdist(array[indices[-1:]], array, "hamming")
        pairwise_distances = np.concatenate([pairwise_distances, dist])
        shifted_distance = np.delete(pairwise_distances, indices, axis=1).mean(0)
        shifted_index = optfunc(shifted_distance)
        index = np.delete(all_indices, indices)[shifted_index]
        indices.append(index)
    indices = sorted(indices)
    return [seqs[idx] for idx in indices]


def filter_msa(msa_file: str, num_seq: int) -> List[str]:
    """
    Reads an MSA file (in A3M format) and filters the sequences using a Hamming-based method.
    """
    aln = parse_a3m_file(msa_file)
    aln = filter_msa_by_max_hamming(aln, num_seq)
    return aln


def extract_coevolved_pairs(msa_folder: str, output_pairs: str, num_seq: int = 64,
                            coevo_threshold: float = 0.1, cuda: int = None) -> None:
    """
    Computes coevolved residue pairs for all protein sequences in the given MSA folder and saves the result.
    
    This function:
      - Reads all MSA files (A3M format) from msa_folder.
      - Filters the MSA sequences using a maximum Hamming distance method.
      - Uses the ESM-MSA transformer to predict a coevolution matrix.
      - Extracts residue pairs with coevolution values above 'coevo_threshold' where both residues are in CHED.
      - Saves the results (including the derived seq_id) as a single tab-separated file to output_pairs.
    
    Args:
        msa_folder (str): Path to the folder containing input MSA files.
        output_pairs (str): Path where the coevolved pairs will be saved (TSV format).
        num_seq (int): Maximum number of MSA sequences to retain (default: 64).
        coevo_threshold (float): Coevolution threshold (default: 0.1).
        cuda (int): GPU device index to use; if None, CPU is used.
    """
    all_pairs = []

    for msa_file in os.listdir(msa_folder):
        if not msa_file.endswith(".a3m"):
            continue

        msa_file_path = os.path.join(msa_folder, msa_file)
        seq_id = os.path.basename(msa_file).split('.')[0]

        try:
            aln = filter_msa(msa_file_path, num_seq)
        except Exception as e:
            print(f"Failed parsing MSA file {msa_file_path}: {e}")
            traceback.print_exc()
            continue

        if not aln:
            print(f"No sequences found in MSA file {msa_file_path}")
            continue

        target_seq = aln[0]
        if len(target_seq) > max_chain_length:
            print(f"Sequence too long (>1023) for {seq_id} with length {len(target_seq)}.")
            continue

        msa_transformer, msa_batch_converter = load_msa_transformer(cuda)
        use_gpu = True if cuda is not None else False

        coevo_mtx = None
        attempt_times = 3
        while attempt_times > 0:
            try:
                coevo_mtx = get_coevo_matrix(aln, msa_transformer, msa_batch_converter, use_gpu)
                break
            except Exception as e:
                print(f"Regenerating coevo matrix for {seq_id}: {e}")
                attempt_times -= 1
                num_msa_reduced = int(len(aln) / 4) * 2
                aln = aln[:num_msa_reduced]
        if coevo_mtx is not None:
            df_pairs = get_coevo_pairs(target_seq, coevo_mtx, coevo_threshold)
            df_pairs['seq_id'] = seq_id
            df_pairs['resi_seq_posi_1'] = df_pairs['resi_seq_posi_1'].astype(int)
            df_pairs['resi_seq_posi_2'] = df_pairs['resi_seq_posi_2'].astype(int)
            all_pairs.append(df_pairs)
        else:
            print(f"Failed generating coevo matrix for {seq_id}")

    if all_pairs:
        final_df = pd.concat(all_pairs, ignore_index=True)
        final_df.to_csv(output_pairs, sep="\t", index=False)
        print(f"All coevolved pairs saved to {output_pairs}")
    else:
        print("No coevolved pairs were generated.")

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Extract coevolved residue pairs from MSA files.")
    parser.add_argument("--msa_folder", type=str, help="Path to the folder containing input MSA files.")
    parser.add_argument("--output_pairs", type=str, help="Path where the coevolved pairs will be saved (TSV format).")
    parser.add_argument("--num_seq", type=int, default=64, help="Maximum number of MSA sequences to retain (default: 64).")
    parser.add_argument("--coevo_threshold", type=float, default=0.1, help="Coevolution threshold (default: 0.1).")
    parser.add_argument("--cuda", type=int, default=None, help="GPU device index to use; if None, CPU is used.")

    args = parser.parse_args()

    extract_coevolved_pairs(
        msa_folder=args.msa_folder,
        output_pairs=args.output_pairs,
        num_seq=args.num_seq,
        coevo_threshold=args.coevo_threshold,
        cuda=args.cuda
    )