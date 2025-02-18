import os
import os.path as osp
import tarfile
import time
import random
import requests
from Bio import SeqIO
import argparse


def run_mmseqs2(seq: str, prefix: str, host_url: str = "https://api.colabfold.com") -> None:
    """
    Run MMseqs2 via the ColabFold API to generate an MSA for the input protein sequence.
    This implementation uses only the uniref settings (hard-coded defaults).

    It creates a temporary directory named `<prefix>_env` where the MSA results are downloaded
    and extracted. One of the extracted files is 'uniref.a3m', which will later be copied as the output.

    Args:
        seq (str): The protein sequence.
        prefix (str): Prefix to name the temporary working directory (typically the sequence ID).
        host_url (str): The API endpoint for ColabFold (default is "https://api.colabfold.com").
    """
    mode = "env"
    work_dir = f"{prefix}_{mode}"
    if not osp.isdir(work_dir):
        os.mkdir(work_dir)
    tar_gz_file = osp.join(work_dir, "out.tar.gz")
    N = 101

    def submit(seq: str, mode: str, N: int):
        query = f">{N}\n{seq}\n"
        while True:
            try:
                res = requests.post(
                    f'{host_url}/ticket/msa',
                    data={'q': query, 'mode': mode},
                    timeout=6.02
                )
            except requests.exceptions.Timeout:
                print("Timeout while submitting to MSA server. Retrying...")
                continue
            except Exception as e:
                print(f"Error while submitting to MSA server: {e}. Retrying...")
                time.sleep(5)
                continue
            break
        try:
            out = res.json()
        except ValueError:
            print(f"Server didn't reply with json: {res.text}")
            out = {"status": "ERROR"}
        return out

    def status(ticket_id: str):
        while True:
            try:
                res = requests.get(f'{host_url}/ticket/{ticket_id}', timeout=6.02)
            except requests.exceptions.Timeout:
                print("Timeout while checking status from MSA server. Retrying...")
                continue
            except Exception as e:
                print(f"Error while checking status from MSA server: {e}. Retrying...")
                time.sleep(5)
                continue
            break
        try:
            out = res.json()
        except ValueError:
            print(f"Server didn't reply with json: {res.text}")
            out = {"status": "ERROR"}
        return out

    def download(ticket_id: str, out_path: str):
        while True:
            try:
                res = requests.get(f'{host_url}/result/download/{ticket_id}', timeout=6.02)
            except requests.exceptions.Timeout:
                print("Timeout while downloading result from MSA server. Retrying...")
                continue
            except Exception as e:
                print(f"Error while downloading result from MSA server: {e}. Retrying...")
                time.sleep(5)
                continue
            break
        with open(out_path, "wb") as out_f:
            out_f.write(res.content)

    # Submit the job
    response = submit(seq, mode, N)
    while response["status"] in ["UNKNOWN", "RATELIMIT"]:
        t = 5 + random.randint(0, 5)
        print(f"Sleeping for {t}s. Reason: {response['status']}")
        time.sleep(t)
        response = submit(seq, mode, N)
    if response["status"] == "ERROR":
        raise Exception("MMseqs2 API error: please confirm your input is a valid protein sequence.")
    if response["status"] == "MAINTENANCE":
        raise Exception("MMseqs2 API is undergoing maintenance. Try again later.")
    ticket_id = response["id"]
    total_time = 0
    while response["status"] in ["UNKNOWN", "RUNNING", "PENDING"]:
        t = 5 + random.randint(0, 5)
        print(f"Sleeping for {t}s. Current status: {response['status']}")
        time.sleep(t)
        total_time += t
        response = status(ticket_id)
    if response["status"] != "COMPLETE":
        raise Exception("MMseqs2 API did not complete successfully.")
    # Download and extract results
    download(ticket_id, tar_gz_file)
    uniref_a3m = osp.join(work_dir, "uniref.a3m")
    if not osp.exists(uniref_a3m):
        with tarfile.open(tar_gz_file) as tar:
            tar.extractall(path=work_dir)
    # The resulting files are now available in work_dir.
    return


def search_msa(seq_id: str, seq: str, output_file: str) -> None:
    """
    Searches for the MSA using MMseqs2 and saves the uniref result to output_file.
    This function calls run_mmseqs2 (which creates a temporary working directory),
    then copies the 'uniref.a3m' file to the specified output and cleans up.

    Args:
        seq_id (str): The sequence identifier (used to name the temporary folder).
        seq (str): The protein sequence.
        output_file (str): Path where the resulting MSA (a3m format) will be saved.
    """
    # Run MMseqs2 using the provided sequence; the temporary folder will be <seq_id>_env
    run_mmseqs2(seq, prefix=f"{seq_id}")
    msa_dir = f"{seq_id}_env"
    uniref_path = osp.join(msa_dir, "uniref.a3m")
    # Copy the uniref MSA file to the desired output location
    os.system(f"cp {uniref_path} {output_file}")
    # Remove any null characters from the file (if present)
    os.system(f'sed "s/\\x00//g" -i {output_file}')
    # Clean up temporary MSA directory
    os.system(f"rm -rf {msa_dir}")


def compute_msa(input_fasta: str, output_msa_folder: str) -> None:
    """
    Computes the MSA for the protein sequences in the given FASTA file and saves the results.

    The MSA is computed using the ColabFold MMseqs2 API and the
    resulting alignments (in a3m format) are saved to the output_msa_folder.

    Args:
        input_fasta (str): Path to the input FASTA file containing protein sequences.
        output_msa_folder (str): Path to the folder where the MSA results will be saved.
    """
    os.makedirs(output_msa_folder, exist_ok=True)
    
    for record in SeqIO.parse(input_fasta, "fasta"):
        seq_id = record.id
        seq = str(record.seq)
        output_file = osp.join(output_msa_folder, f"{seq_id}.a3m")
        search_msa(seq_id, seq, output_file)

    print(f"MSA for each sequence saved in {output_msa_folder}")


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Compute MSA for protein sequences in a FASTA file.")
    parser.add_argument("--input_fasta", type=str, help="Path to the input FASTA file containing protein sequences.")
    parser.add_argument("--output_msa_folder", type=str, help="Path to the folder where the MSA results will be saved.")
    
    args = parser.parse_args()
    
    compute_msa(args.input_fasta, args.output_msa_folder)


    