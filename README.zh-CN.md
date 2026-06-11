# GARMLE-G

[English](README.md) | 中文

本仓库提供以下论文的源码：

**Refine Medical Diagnosis Using Generation Augmented Retrieval and Clinical Practice Guidelines**  
Wenhao Li, Hongkuan Zhang, Hongwei Zhang, Zhengxu Li, Zengjie Dong, Yafan Chen, Niranjan Bidargaddi, and Hong Liu  
*IEEE Journal of Biomedical and Health Informatics*, 2025  
DOI: [10.1109/JBHI.2025.3641931](https://doi.org/10.1109/JBHI.2025.3641931)

## 项目简介

GARMLE-G 是一种 Generation-Augmented Retrieval 框架，用于结合电子健康记录（EHR）和临床实践指南（CPGs）来优化医学诊断。该仓库实现了论文中的核心检索与评估流程，并以高血压相关 EHR textualization 和 CPG guideline chunk 检索作为示例场景。

整体流程先将原始 EHR 临床记录转换为结构化 JSON 文本，然后使用微调后的 BioClinicalBERT 基于这些 JSON 文件生成诊断标签。随后，带有诊断信息的 EHR JSON 文件会通过 BGE-M3 生成文本向量，并基于本地 ChromaDB 中已索引的指南片段进行检索。最后，检索结果会与人工标注的 ground truth guideline chunk IDs 进行对比评估。

## 仓库结构

```text
.
├── ehr_text_extractor.py  # 将原始 EHR CSV 文件转换为结构化 EHR JSON 文件
├── diagnosis_generator.py # 使用微调后的 BioClinicalBERT 生成诊断标签
├── GARMLE-G.py            # 检索 CPG guideline chunks 并评估检索效果
├── requirements.txt       # Python 依赖包
├── README.md              # 英文说明文档
└── README.zh-CN.md        # 中文说明文档
```

## 工作流

```text
原始 EHR CSV 文件
        |
        v
ehr_text_extractor.py
        |
        v
结构化 EHR JSON 文件
        |
        v
diagnosis_generator.py
        |
        v
带诊断信息的 EHR JSON 文件
        |
        v
GARMLE-G.py
        |
        v
CPG guideline 检索结果与评估指标
```

## 第一步：EHR 文本结构化

`ehr_text_extractor.py` 会读取原始 EHR CSV 文件，并从 `text` 字段中提取关键临床信息，包括年龄、性别、主诉、现病史、既往史、家族史和体格检查。

运行前需要修改：

```python
input_dir = "path/to/input_csv_folder"
output_dir = "path/to/output_json_folder"
```

运行：

```bash
python ehr_text_extractor.py
```

## 第二步：诊断生成

`diagnosis_generator.py` 会读取第一步生成的结构化 EHR JSON 文件，并使用微调后的 BioClinicalBERT 序列分类模型生成诊断标签和预测分数。脚本会将结果写回每个 JSON 文件中的 `diagnosis` 和 `possibility` 字段。

本流程中使用的微调 BioClinicalBERT 诊断模型已开源至 [Thehk02/multi_diagnosis_Bio_ClinicalBERT](https://huggingface.co/Thehk02/multi_diagnosis_Bio_ClinicalBERT)。用户可以从该仓库下载模型，或将本地模型路径填写为 `MODEL_PATH`。

运行前需要修改：

```python
MODEL_PATH = "path/to/finetuned/bioclinicalbert"
LABEL_NAMES = ["label_1", "label_2", "label_3"]
input_folder = "path/to/ehr_json_folder"
```

`LABEL_NAMES` 需要与微调 BioClinicalBERT 诊断分类模型时使用的标签顺序保持一致。

运行：

```bash
python diagnosis_generator.py
```

## 第三步：指南片段检索与评估

`GARMLE-G.py` 会读取带有诊断信息的 EHR JSON 文件，使用 BGE-M3 对 EHR 文本进行向量编码，从本地 ChromaDB 数据库中检索相关 CPG guideline chunks，并基于 ground truth 标注文件评估检索结果。

运行前需要修改：

```python
MODEL_NAME = "BAAI/bge-m3"
CHROMA_DB_PATH = "path/to/your/chromadb"
input_folder = "path/to/ehr_json_folder"
ground_truth_path = "path/to/ground_truth.json"
output_csv = "path/to/retrieval_evaluation_results.csv"
```

运行：

```bash
python GARMLE-G.py
```

输出 CSV 文件包含 Precision@1、Precision@3、Precision@5、Precision@10、HITS@3 和 Mean Reciprocal Rank 等检索评估指标。

## 安装依赖

安装所需第三方包：

```bash
pip install -r requirements.txt
```

## 数据与索引准备

本仓库提供论文相关工作流源码。运行检索脚本前，用户需要自行准备：

- 包含 `text` 字段的原始 EHR CSV 文件。论文中使用的 EHR notes 来源于 MIMIC-IV-Note 数据库；本仓库不包含原始临床数据，用户需根据该数据库的数据访问要求自行获取。
- 已切分并建立索引的本地 ChromaDB CPG guideline chunks 数据库。
- 将每个 EHR 样本映射到相关 CPG chunk IDs 的 ground truth JSON 文件。

## 引用

如果使用本仓库代码，请引用论文：

```bibtex
@article{li2025garmleg,
  title={Refine Medical Diagnosis Using Generation Augmented Retrieval and Clinical Practice Guidelines},
  author={Li, Wenhao and Zhang, Hongkuan and Zhang, Hongwei and Li, Zhengxu and Dong, Zengjie and Chen, Yafan and Bidargaddi, Niranjan and Liu, Hong},
  journal={IEEE Journal of Biomedical and Health Informatics},
  year={2025},
  doi={10.1109/JBHI.2025.3641931}
}
```

## 说明

本代码仅用于科研复现与方法参考，未经独立验证不应用于直接临床决策。
