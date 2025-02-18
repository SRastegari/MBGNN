# Co-evolution-based Metal-binding Residue Prediction with Graph Neural Networks


[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1TR0f0S0OVBni7aN8wUdtZi2-pUooBdQq?usp=sharing)

<!-- [![DOI]()]() -->

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## Table of Contents
1. [Introduction](#introduction) 
2. [Method Overview](#method-overview) 
3. [Requirements](#installation--requirements)  
4. [Usage](#usage)   
5. [Repository Structure](#repository-structure)
6. [Acknowledgements](#acknowledgements)
<!-- 7. [Citation](#citation)    -->

## Introduction

In this repository, we provide the code for our paper [Co-evolution-based Metal-binding Residue Prediction with Graph Neural Networks](), which introduces MBGNN, a novel method that utilizes
the co-evolved residue network and effectively captures dependencies within protein structures via graph neural networks to enhance the prediction of co-evolved metal-binding residues and their associated metal types.

## Method Overview

<p align="center">
  <img src="./image/MBGNN.png" width="600" alt="MBGNN Abstract Figure" />
</p>


## Requirements

The source code is implemented using Python 3.11, Pytorch 2.3.0, and Pytorch Geometric 2.6.1. All the required packages are given below.

```
torch=2.3.0
torch-geometric=2.6.1
networkx>=3.3
biopython>=1.85
esm=2.0.1
numpy>=1.26.2
scikit-learn>=1.4.2
pandas>=2.2
```
## Usage

### Perform prediction for a ‍‍‍‍‍‍‍```.fasta``` file containing arbitrary protein sequences

For predicting metal-binding residues and their associated metal types for arbitrary protein sequences in a ```.fasta``` file, you need to clone the repository first as follows:

``` bash
$ git clone https://github.com/SRastegari/MBGNN.git
```

Then, all you have to do is to pass the path to the ```.fasta``` file containing the protein sequences to the `main.py` scrip as follows:

``` bash
$ cd MBGNN
$ python main.py path_to_fasta_file
```

you can run the mentioned command on the provided example fasta file, `example.fasta`, as follows:

``` bash
$ python main.py example.fasta
```

All the predicted metal-binding residues and their associated metal types, as well as intermediate results, will be saved in the `run_{fasta_file_name}` directory.


Alternatively, you can use the provided Colab notebook to upload arbitrary protein sequences and run the prediction. The Colab notebook is available [here](https://colab.research.google.com/drive/1TR0f0S0OVBni7aN8wUdtZi2-pUooBdQq?usp=sharing).


### Training the models

To train the models from scratch, use can protein_sequence and metal-binding residue datasets provided in the `data` directory, and consturct training graphs by following the steps required for preparing the data provided in `main.py` file. make sure to set ```train_graphs=True``` for the `construct_graphs.py` script.


Then you can train metal-binding residue prediction model by using the `train_metal_binding_predictors.ipynb` provided in the `training` directory.
Moreover, you can train the metal type prediction model by using the `train_metal_type_predictors.ipynb` provided in the same directory.


## Repository Structure

The repository structure as well as the description of the main files and directories are given below:

``` bash
.
├── compare_results  # Results of the comparison between MBGNN and other methods
│   ├── compare_metal_binding_prediction_results.ipynb # For comparing the results of metal-binding prediction
│   ├── compare_metal_type_prediciton_results.ipynb  # For comparing the results of metal type prediction
│   ├── LMetalSite  # Results of LMetalSite method
│   ├── MBGNN_metal-binding_preds.tsv # Predicted metal-binding residues by MBGNN
│   ├── MBGNN_metal_type_preds.tsv  # Predicted metal types by MBGNN
│   ├── MetalNet # Results of MetalNet and MetalNet2 methods
│   └── M_Ionic # Rsults of M_Ionic method
├── data # Raw data required for training and testing the models and extracted co-evolved pairs
│   ├── metal_chains.fasta
│   ├── README.md
│   ├── test_coevolved_pairs.csv
│   ├── test_residues.tsv
│   ├── train_coevolved_pairs.csv
│   └── train_residues.tsv
├── example.fasta # Example fasta file containing arbitrary protein sequences from the test set
├── image
│   └── MBGNN.png
├── LICENSE
├── main.py
├── model_weights # Trained models weights
│   ├── metal_binding_predictor
│   └── metal_type_predictor
├── README.md
├── scripts # Scripts required for the prediction, each script can be run independently
│   ├── construct_graphs.py
│   ├── esm2.py
│   ├── extract_co_evovled_pairs.py
│   ├── gnn_model.py
│   ├── metal_binding_predictor.py
│   ├── metal_type_predictor.py
│   └── msa.py
└── training # Directory containing the Jupyter notebooks for training the models
    ├── train_metal_binding_predictors.ipynb
    └── train_metal_type_predictors.ipynb


```

## Acknowledgements

Some of part of the codes in this repository are adapted from the [MetalNet2](https://github.com/wangchulab/MetalNet2/tree/main) repository. 
We  would like to thank the authors for their valuable work.

<!-- ## Citation

If you find this repository useful in your research, please cite the following paper:

``` bibtex
 @article{ ,
      title   = {},
      author  = {},
      journal = {},
      year    = {},
      publisher={},
      doi     = {}
    }
``` -->





