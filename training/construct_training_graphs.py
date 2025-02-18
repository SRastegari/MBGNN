import os
import copy
import networkx as nx
import pandas as pd
import torch
from torch_geometric.data import Data
from torch_geometric.transforms import ToUndirected
import argparse

def construct_co_evolved_traingin_graphs(
    coevolved_pairs_file: str,
    esm2_embeddings_folder: str,
    output_graph_file: str,
    metal_binding_annoataion_file: str = None,
    mode: str = "metal_binding"
) -> None:
    """
    Constructs PyG graphs from the coevolved pairs and the ESM2 embedding file for training.
    
    The function:
      - Reads the coevolved pairs TSV file.
      - Uses `metal_binding_annotation_file` to label nodes.
      - Builds a networkx graph and extracts connected components.
      - Donverts each component to a PyG graph.
      - labels the nodes with metal-binding annotations.
      - Loads the ESM2 embedding (a .pt file) and uses per-token representation from layer 33.
      - Saves the resulting PyG graphs to `output_graph_file`.

    Args:
        coevolved_pairs_file (str): Path to the TSV file containing coevolved residue pairs.
        esm2_embedding_folder (str): Path to the folder containing ESM2 embeddings.
        output_graph_file (str): Path where the resulting PyG graphs will be saved.
        metal_binding_annotation_file (str): Path to the TSV file with metal-binding residues annotations.
        mode (str): Mode of the graph construction. Options: "metal_binding" or "metal_type".
    """
    # Read coevolved pairs TSV file.
    coevo_df = pd.read_csv(coevolved_pairs_file, sep="\t")

    # Read metal-binding annotations.

    metal_binding_res = pd.read_csv(metal_binding_annoataion_file, sep="\t")

    component_results = {}

    # Process each unique seq_id.
    for seq_id in coevo_df['seq_id'].unique():
        # Subset the data for this seq_id.
        subset = coevo_df[coevo_df['seq_id'] == seq_id]
        pairs = subset[['resi_1', 'resi_seq_posi_1', 'resi_2', 'resi_seq_posi_2', 'coevo_value']]
        
        G = nx.Graph()

        annotated_res = metal_binding_res[metal_binding_res['seq_id'] == seq_id]

        for _, row in pairs.iterrows():
            node1 = f"{row['resi_1']}_{row['resi_seq_posi_1']}_{seq_id}"
            node2 = f"{row['resi_2']}_{row['resi_seq_posi_2']}_{seq_id}"
            
            # If filtering by metal-binding residues, only keep edges where both residues are metal-binding.
            if metal_binding_res is not None:
                if (
                    row['resi_seq_posi_1'] in annotated_res['resi_seq_posi'].values and
                    row['resi_seq_posi_2'] in annotated_res['resi_seq_posi'].values
                ):
                    G.add_edge(node1, node2, weight=row['coevo_value'])
            else:
                G.add_edge(node1, node2, weight=row['coevo_value'])
        
        # Find connected components.
        components = [G.subgraph(c).copy() for c in nx.connected_components(G)]
        if components:
            component_results[seq_id] = copy.deepcopy(components)
    
    # For each component, create node-to-index mappings.
    for seq_id, components in component_results.items():
        for i, component in enumerate(components):
            node_to_num = {node: idx for idx, node in enumerate(component.nodes())}
            num_to_node = {idx: node for node, idx in node_to_num.items()}
            components[i] = (component, node_to_num, num_to_node)
    
    pyg_graphs = []
    
    # Convert each connected component into a PyG graph.
    for seq_id, components in component_results.items():
        # Load the ESM2 embedding for this seq_id.
        esm2_embedding_file = os.path.join(esm2_embeddings_folder, f"{seq_id}.pt")
        seq_embedding = torch.load(esm2_embedding_file)
        seq_embedding = seq_embedding['representations'][33]
        
        for component, node_to_num, num_to_node in components:
            edge_index = []
            for edge in component.edges():
                idx1 = node_to_num[edge[0]]
                idx2 = node_to_num[edge[1]]
                edge_index.append([idx1, idx2])
            if not edge_index:
                continue
            edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
            
            # Create node features.
            x_list = []
            for i in sorted(num_to_node.keys()):
                node_name = num_to_node[i]
                parts = node_name.split('_')
                res_pos = int(parts[1])
                x_list.append(seq_embedding[res_pos])
            x = torch.stack(x_list)
            
            # Create PyG graph.
            pyg_graph = Data(x=x, edge_index=edge_index)
            pyg_graph = ToUndirected()(pyg_graph)
            
            if mode == "metal_binding":
                y = torch.zeros(x.size(0), dtype=torch.long)
                for i, node_name in num_to_node.items():
                    parts = node_name.split('_')
                    resi_seq_posi = parts[1]
                    if resi_seq_posi in annotated_res['resi_seq_posi'].values:
                        y[i] = 1
                pyg_graph.y = y

            elif mode == "metal_type":
                metal_types = ['CA', 'CO', 'CU', 'F3S', 'FE', 'FES', 'MG', 'MN', 'NI', 'SF4', 'ZN']
                y = torch.zeros(x.size(0), dtype=torch.long)
                for i, node_name in num_to_node.items():
                    parts = node_name.split('_')
                    resi_seq_posi = parts[1]
                    if resi_seq_posi in annotated_res['resi_seq_posi'].values:
                        metal = annotated_res[annotated_res['resi_seq_posi'] == resi_seq_posi]['metal'].values[0]
                        y[i] = metal_types.index(metal)

                pyg_graph.y = y

            
            pyg_graphs.append(pyg_graph)
    
    torch.save(pyg_graphs, output_graph_file)
    print(f"Saved Co-evolved graphs to {output_graph_file}")


if __name__ == "__main__":
    
    parser = argparse.ArgumentParser(description="Construct co-evolved training graphs.")
    parser.add_argument("--coevolved_pairs_file", type=str, required=True, help="Path to the TSV file containing coevolved residue pairs.")
    parser.add_argument("--esm2_embeddings_folder", type=str, required=True, help="Path to the folder containing ESM2 embeddings.")
    parser.add_argument("--output_graph_file", type=str, required=True, help="Path where the resulting PyG graphs will be saved.")
    parser.add_argument("--metal_binding_annotation_file", type=str, required=False, help="Path to the TSV file with metal-binding residues annotations.")
    parser.add_argument("--mode", type=str, choices=["metal_binding", "metal_type"], default="metal_binding", help="Mode of the graph construction.")

    args = parser.parse_args()

    construct_co_evolved_traingin_graphs(
        coevolved_pairs_file=args.coevolved_pairs_file,
        esm2_embeddings_folder=args.esm2_embeddings_folder,
        output_graph_file=args.output_graph_file,
        metal_binding_annoataion_file=args.metal_binding_annotation_file,
        mode=args.mode
    )