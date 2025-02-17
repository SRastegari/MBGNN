import os
import os.path as osp
import torch
from esm import pretrained, Alphabet, FastaBatchedDataset

def compute_esm2(input_fasta: str,
                 output_embedding_folder: str,
                 esm2_model: str = "esm2_t33_650M_UR50D",
                 toks_per_batch: int = 4096,
                 truncation_seq_length: int = 2700) -> None:
    """
    Computes ESM2 embeddings (per-token representations) for the protein sequences in the given FASTA file.
    
    This function integrates the functionality of the original esm2.py script using hard-coded defaults:
      - It extracts only per-token representations from the last layer.
      - Sequences are truncated to a maximum length of `truncation_seq_length` (default 2700).
      - GPU is used if available.
    
    The resulting embeddings are saved to `output_embedding_folder` with filenames corresponding to sequence names.
    
    Args:
        input_fasta (str): Path to the input FASTA file (assumed to contain multiple sequences).
        output_embedding_folder (str): Directory where the resulting embeddings (.pt files) will be saved.
        esm2_model (str): Path to the ESM2 model file. Default is "~/database/model/esm2_t33_650M_UR50D.pt".
        toks_per_batch (int): Maximum tokens per batch (default: 4096).
        truncation_seq_length (int): Maximum sequence length (default: 2700).
    """
    
    # ensure oytput_embedding_folder exists
    os.makedirs(output_embedding_folder, exist_ok=True)
    
    # Load model and alphabet.
    model, alphabet = pretrained.load_model_and_alphabet(esm2_model)
    model.eval()
    
    # Use GPU if available.
    use_gpu = torch.cuda.is_available()
    if use_gpu:
        model = model.cuda()
        print("Transferred model to GPU")
    
    # Load the dataset from the input FASTA.
    dataset = FastaBatchedDataset.from_file(input_fasta)
    batches = dataset.get_batch_indices(toks_per_batch, extra_toks_per_seq=1)
    data_loader = torch.utils.data.DataLoader(
        dataset,
        collate_fn=alphabet.get_batch_converter(truncation_seq_length),
        batch_sampler=batches
    )
    print(f"Read {input_fasta} with {len(dataset)} sequences")
    
    # Ensure the output directory exists.
    if not os.path.exists(output_embedding_folder):
        os.makedirs(output_embedding_folder)
    
    # Always extract per-token representations from the last layer.
    repr_layers = [model.num_layers]
    
    # Process each batch.
    for batch_idx, (labels, strs, toks) in enumerate(data_loader):
        print(f"Processing batch {batch_idx+1} of {len(batches)} (batch size: {toks.size(0)})")
        if use_gpu:
            toks = toks.to(device="cuda", non_blocking=True)
    
        with torch.no_grad():
            out = model(toks, repr_layers=repr_layers, return_contacts=False)
    
        # Convert representations to CPU.
        representations = {layer: t.to("cpu") for layer, t in out["representations"].items()}
    
        # Save each sequence's per-token representation.
        for i, label in enumerate(labels):
            # Truncate to the minimum of the provided truncation length and the actual sequence length.
            truncate_len = min(truncation_seq_length, len(strs[i]))
            result = {"label": label, "representations": {}}
            result["representations"] = {
                layer: t[i, 1:truncate_len + 1].clone()
                for layer, t in representations.items()
            }
            
            output_file = osp.join(output_embedding_folder, f"{label}.pt")
            torch.save(result, output_file)
            print(f"Saved embedding for {label} to {output_file}")
