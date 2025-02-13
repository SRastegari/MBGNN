import os
import argparse
from Bio import SeqIO
from scripts.msa import compute_msa
from scripts.extract_co_evovled_pairs import extract_coevolved_pairs
from scripts.esm2 import compute_esm2
from scripts.construct_graphs import construct_co_evolved_graphs
from scripts.metal_binding_predictor import metal_binding_predictor
from scripts.metal_type_predictor import metal_type_predictor


def main():
    parser = argparse.ArgumentParser(description='Process a FASTA file.')
    parser.add_argument('input_fasta', type=str, help='Path to the input FASTA file')
    args = parser.parse_args()

    input_fasta = args.input_fasta
    run_folder = f'run_{os.path.basename(input_fasta).split(".")[0]}'
    os.makedirs(run_folder, exist_ok=True)

    msa_file = os.path.join(run_folder, f'{os.path.basename(input_fasta).split(".")[0]}_msa.a3m')
    coevolved_pairs_file = os.path.join(run_folder, f'{os.path.basename(input_fasta).split(".")[0]}_coevolved_pairs.tsv')
    embedding_file = os.path.join(run_folder, f'{os.path.basename(input_fasta).split(".")[0]}_embedding.pt')
    co_evolved_graphs_file = os.path.join(run_folder, f'{os.path.basename(input_fasta).split(".")[0]}_co_evolved_graphs.pt')
    co_evolved_metal_binding_graphs_file = os.path.join(run_folder, f'{os.path.basename(input_fasta).split(".")[0]}_co_evolved_metal_binding_graphs.pt')
    metal_binding_file = os.path.join(run_folder, f'{os.path.basename(input_fasta).split(".")[0]}_metal_binding_result.tsv')
    metal_type_file = os.path.join(run_folder, f'{os.path.basename(input_fasta).split(".")[0]}_metal_type_result.tsv')

    root = os.path.dirname(os.path.realpath(__file__))
    metal_binding_predictors_path = os.path.join(root, 'model_weights/metal_binding_predictor')
    metal_type_predictor_path = os.path.join(root, 'model_weights/metal_type_predictor')


    # Step 1: Compute MSA using compute_msa from utils_msa
    print("Computing MSA...")
    compute_msa(input_fasta, msa_file)
    print("MSA computed and saved to", msa_file)


    # Step 2: Extract coevolved pairs
    print("Extracing co-evolved pairs...")
    extract_coevolved_pairs(msa_file, coevolved_pairs_file, num_seq=64, coevo_threshold=0.1, cuda=0)
    print("Coevolved pairs extracted and saved to", coevolved_pairs_file)

    # Step 3: Compute embedding
    print("Deriving ESM2 embedding...")
    compute_esm2(input_fasta, embedding_file)
    print("ESM2 embedding computed and saved to", embedding_file)

    # Step 4: Construct Co-evolved graphs
    print("Constructing graphs...")
    construct_co_evolved_graphs(coevolved_pairs_file, embedding_file, co_evolved_graphs_file)
    

    # Step 5: Metal binding prediction
    print("Predicting metal binding residues...")
    metal_binding_predictor(co_evolved_graphs_file, metal_binding_predictors_path, metal_binding_file)
    print("Metal binding residues predicted and saved to", metal_binding_file)
   

    # Step 6: Construct Co-evolved Metal-binding graphs
    print("Constructing co-evolved metal-binding graphs...")
    construct_co_evolved_graphs(coevolved_pairs_file, embedding_file, co_evolved_metal_binding_graphs_file, metal_binding_file)
    print("Co-evolved metal-binding graphs constructed and saved to", co_evolved_graphs_file)

    # Step 7: Metal type prediction
    print("Predicting metal types...")
    metal_type_predictor(co_evolved_metal_binding_graphs_file, metal_type_predictor_path, metal_type_file)
    print("Metal types predicted and saved to", metal_type_file)
    

if __name__ == '__main__':
    main()
    
