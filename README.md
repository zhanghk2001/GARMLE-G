# GARMLE-G

English | [中文](README.zh-CN.md)

This repository provides the source code for the paper:

**Refine Medical Diagnosis Using Generation Augmented Retrieval and Clinical Practice Guidelines**  
Wenhao Li, Hongkuan Zhang, Hongwei Zhang, Zhengxu Li, Zengjie Dong, Yafan Chen, Niranjan Bidargaddi, and Hong Liu  
*IEEE Journal of Biomedical and Health Informatics*, 2025  
DOI: [10.1109/JBHI.2025.3641931](https://doi.org/10.1109/JBHI.2025.3641931)

## Overview

GARMLE-G is a Generation-Augmented Retrieval framework designed to refine medical diagnosis using electronic health records (EHRs) and clinical practice guidelines (CPGs). The code in this repository implements the core retrieval and evaluation workflow used in the paper, with hypertension-related EHR textualization and CPG guideline chunk retrieval as the example scenario.

The workflow first converts raw EHR notes into structured textual JSON files, then uses a fine-tuned BioClinicalBERT model to generate diagnosis labels from those JSON files. The diagnosis-augmented EHR JSON files are then encoded with BGE-M3 and used to retrieve relevant CPG chunks from a local ChromaDB guideline index. Retrieved results are evaluated against manually annotated ground truth guideline chunk IDs.

## Repository Structure

```text
.
├── ehr_text_extractor.py  # Convert raw EHR CSV files into structured EHR JSON files
├── diagnosis_generator.py # Generate diagnosis labels with fine-tuned BioClinicalBERT
├── GARMLE-G.py            # Retrieve CPG chunks and evaluate retrieval performance
├── requirements.txt       # Python dependencies
├── README.md              # English documentation
└── README.zh-CN.md        # Chinese documentation
```

## Workflow

```text
Raw EHR CSV files
        |
        v
ehr_text_extractor.py
        |
        v
Structured EHR JSON files
        |
        v
diagnosis_generator.py
        |
        v
Diagnosis-augmented EHR JSON files
        |
        v
GARMLE-G.py
        |
        v
CPG guideline retrieval results and evaluation metrics
```

## Step 1: EHR Textualization

`ehr_text_extractor.py` reads raw EHR CSV files and extracts key clinical sections from the `text` column, including age, sex, chief complaint, history of present illness, past medical history, family history, and physical exam.

Before running the script, update:

```python
input_dir = "path/to/input_csv_folder"
output_dir = "path/to/output_json_folder"
```

Run:

```bash
python ehr_text_extractor.py
```

## Step 2: Diagnosis Generation

`diagnosis_generator.py` loads the structured EHR JSON files generated in Step 1 and uses a fine-tuned BioClinicalBERT sequence classification model to generate a diagnosis label and prediction score. The script writes the results back to each JSON file as `diagnosis` and `possibility`.

The fine-tuned BioClinicalBERT diagnosis model used in this workflow has been released at [Thehk02/multi_diagnosis_Bio_ClinicalBERT](https://huggingface.co/Thehk02/multi_diagnosis_Bio_ClinicalBERT). Users can download the model from this repository or use a local copy as `MODEL_PATH`.

Before running the script, update:

```python
MODEL_PATH = "path/to/finetuned/bioclinicalbert"
LABEL_NAMES = ["label_1", "label_2", "label_3"]
input_folder = "path/to/ehr_json_folder"
```

`LABEL_NAMES` should match the label order used when fine-tuning the BioClinicalBERT diagnosis classifier.

Run:

```bash
python diagnosis_generator.py
```

## Step 3: Guideline Retrieval and Evaluation

`GARMLE-G.py` loads the diagnosis-augmented EHR JSON files, encodes the EHR text using BGE-M3, retrieves relevant CPG guideline chunks from a local ChromaDB database, and evaluates the retrieval results against the ground truth annotations.

Before running the script, update:

```python
MODEL_NAME = "BAAI/bge-m3"
CHROMA_DB_PATH = "path/to/your/chromadb"
input_folder = "path/to/ehr_json_folder"
ground_truth_path = "path/to/ground_truth.json"
output_csv = "path/to/retrieval_evaluation_results.csv"
```

Run:

```bash
python GARMLE-G.py
```

The output CSV contains retrieval metrics including Precision@1, Precision@3, Precision@5, Precision@10, HITS@3, and Mean Reciprocal Rank.

## Installation

Install the required third-party packages:

```bash
pip install -r requirements.txt
```

## Data and Index Preparation

This repository contains the source code for the workflow. Before running the retrieval script, users need to prepare:

- Raw EHR CSV files with a `text` column. The EHR notes used in the paper are derived from the MIMIC-IV-Note database; the original clinical data are not included in this repository and should be obtained according to the database access requirements.
- A local ChromaDB database containing indexed CPG guideline chunks.
- A ground truth JSON file mapping each EHR sample to relevant CPG chunk IDs.

## Citation

If you use this code, please cite the paper:

```bibtex
@article{li2025garmleg,
  title={Refine Medical Diagnosis Using Generation Augmented Retrieval and Clinical Practice Guidelines},
  author={Li, Wenhao and Zhang, Hongkuan and Zhang, Hongwei and Li, Zhengxu and Dong, Zengjie and Chen, Yafan and Bidargaddi, Niranjan and Liu, Hong},
  journal={IEEE Journal of Biomedical and Health Informatics},
  year={2025},
  doi={10.1109/JBHI.2025.3641931}
}
```

## Note

This code is released for research and reproducibility purposes. It is not intended for direct clinical use without independent validation.
