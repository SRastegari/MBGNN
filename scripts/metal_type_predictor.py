import os
import torch
import torch.nn.functional as F
import numpy as np
import pandas as pd
from scripts.gnn_model import GNNClassifier
import argparse

def metal_type_predictor(co_evolved_graphs_file, models_path, output_file):
    """
    Loads pretrained GNN models and uses ensemble inference to predict metal types for residues.
    For each PyG graph, it averages softmax probabilities from each model and selects the metal type
    with the highest probability. The predictions are saved as a TSV file with columns:
    seq_id, resi, resi_seq_posi, pred.
    
    Args:
        co_evolved_graphs_file (str): Path to the file containing co-evolved graphs.
        models_path (str): Path to the directory containing the pretrained GNN models.
        output_file (str): Path to save the metal type predictions TSV.
        
    """

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pyg_graphs = torch.load(co_evolved_graphs_file)
    metal_types= ['CA', 'CO', 'CU', 'F3S', 'FE', 'FES', 'MG', 'MN', 'NI', 'SF4', 'ZN']

    num_models = 6
    models = []
    for i in range(num_models):
        model = GNNClassifier(input_dim=1280, hidden_dim=512, output_dim=11, num_layers=4)
        models.append(model)
        

    for i, model in enumerate(models):
        model_path = os.path.join(models_path, f"model_{i}.pt")
        # print(f"Loading model {i+1} from {model_path}")
        state = torch.load(model_path, map_location=device)
        model.load_state_dict(state)
        model.to(device)
        model.eval()
   
    
    results = []
    
    # Ensemble inference: average softmax probabilities from all models.
    with torch.no_grad():
        for graph in pyg_graphs:
            graph.x = graph.x.float().to(device)
            graph.edge_index = graph.edge_index.to(device)
            if hasattr(graph, 'edge_attr') and graph.edge_attr is not None:
                graph.edge_attr = graph.edge_attr.to(device)
                
            outputs = []
            for model in models:
                logits = model(graph)
                probs = F.softmax(logits, dim=1)  # convert to probabilities
                outputs.append(probs.cpu().numpy())
            
            outputs = np.array(outputs)  # Shape: (num_models, num_nodes, 2)
            avg_probs = np.mean(outputs, axis=0)  # Shape: (num_nodes, 2)
            preds = np.argmax(avg_probs, axis=1)   # Shape: (num_nodes,)
            
            for i, pred in enumerate(preds):
                # Expect node names in graph.num_to_node with format "resi_seqpos_seqid"
                parts = graph.num_to_node[i].split('_')
                resi = parts[0]
                resi_seq_posi = parts[1]
                seq_id = graph.seq_id
                metal = metal_types[pred]
                results.append([seq_id, resi, resi_seq_posi, metal])

                

    results_df = pd.DataFrame(results, columns=['seq_id', 'resi', 'resi_seq_posi', 'pred'])
    results_df.to_csv(output_file, sep='\t', index=False)
    print(f"Metal-type predictions saved to {output_file}")
    
    
if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Predict metal types for residues using pretrained GNN models.")
    parser.add_argument("co_evolved_graphs_file", type=str, help="Path to the file containing co-evolved graphs.")
    parser.add_argument("models_path", type=str, help="Path to the directory containing the pretrained GNN models.")
    parser.add_argument("output_file", type=str, help="Path to save the metal type predictions TSV.")
    
    args = parser.parse_args()
    
    metal_type_predictor(args.co_evolved_graphs_file, args.models_path, args.output_file)