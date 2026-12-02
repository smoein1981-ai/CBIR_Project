# Content-Based Image Retrieval (CBIR) Using Deep Learning

## 1. Project Overview

This project implements a Content-Based Image Retrieval (CBIR) system using deep learning models. The main goal is to retrieve visually similar images based on their extracted feature representations rather than relying on text descriptions or image filenames.

The project consists of three main parts:

1. Custom Convolutional Neural Networks (CNNs) trained on Caltech-101.
2. Image retrieval using pretrained CNN architectures and ResNet50 fine-tuning.
3. Face recognition and face image retrieval experiments using ArcFace on a selected subset of the Labeled Faces in the Wild (LFW) dataset.

## 2. Project Objectives

- Develop a custom CNN with and without Batch Normalization.
- Extract deep visual features from images.
- Implement image retrieval using Cosine Similarity and Euclidean Distance.
- Compare different pretrained CNN architectures.
- Fine-tune ResNet50 for image classification and retrieval.
- Extract 512-dimensional face embeddings using ArcFace.
- Perform face verification and face identification.
- Perform Top-10 face image retrieval using ArcFace embeddings and Cosine Similarity.
- Evaluate models using standard retrieval and recognition metrics.

## 3. Datasets

### 3.1 Caltech-101

Caltech-101 is used for image classification and image retrieval experiments.

Dataset statistics:

| Description | Number |
|---|---:|
| Original images | 9,144 |
| Original folders | 102 |
| Selected categories | 101 |
| Images after excluding BACKGROUND_Google | 8,677 |

Dataset split:

| Split | Images |
|---|---:|
| Training | 6,026 |
| Validation | 1,301 |
| Testing | 1,350 |
| Total | 8,677 |

Training and validation images are used as the retrieval database, while test images are used as queries.

### 3.2 Labeled Faces in the Wild (LFW)

LFW is used for face verification, face identification, and face image retrieval.

Original dataset statistics:

- Total images: 13,233
- Total identities: 5,749

For computational efficiency, a balanced subset was selected for ArcFace experiments:

- Selected identities: 100
- Images per identity: 5
- Total images: 500
- Embedding dimension: 512

**Important:** The ArcFace experiments use a custom subset of LFW and do not follow the official LFW benchmark protocol.

## 4. Methodology

### 4.1 Custom CNN

Two custom CNN architectures were implemented:

- Custom CNN without Batch Normalization
- Custom CNN with Batch Normalization

Both models were trained on Caltech-101. Their learned feature representations were extracted and used for image retrieval.

### 4.2 Pretrained CNN Models

Three pretrained architectures were evaluated:

| Model | Feature Dimension |
|---|---:|
| ResNet50 | 2,048 |
| EfficientNet-B0 | 1,280 |
| MobileNetV3 | 960 |

Image retrieval was performed using:

- Cosine Similarity
- Euclidean Distance

### 4.3 ResNet50 Fine-Tuning

The pretrained ResNet50 model was fine-tuned on Caltech-101 by training Layer4 and the final classification layer.

The original pretrained model and fine-tuned model were compared to evaluate the effect of domain-specific training on image retrieval performance.

### 4.4 ArcFace Face Recognition

A pretrained ArcFace model from InsightFace (`buffalo_l`) was used to extract 512-dimensional face embeddings.

Two recognition tasks were performed.

**Face Verification**

The objective is to determine whether two face images belong to the same person.

- Validation identities: 50
- Test identities: 50
- Validation pairs: 1,000
- Test pairs: 1,000
- Decision threshold selected using validation data

**Face Identification**

The objective is to identify a person by comparing a query face against a gallery of known identities.

- Gallery images: 50
- Query images: 200
- Test identities: 50

### 4.5 ArcFace Image Retrieval

An additional image retrieval experiment was implemented using ArcFace face embeddings.

The objective is to retrieve the most similar face images for a given query image.

Experimental setup:

- Gallery images: 50 (one image per identity)
- Query images: 200 (four images per identity)
- Number of retrieved images: Top-10
- Feature dimension: 512
- Similarity measure: Cosine Similarity

The query image is selected from the query set and is not included in the gallery.

The system compares the query embedding with gallery embeddings and retrieves the 10 most similar face images.

The results include the query image, retrieved images, and their similarity scores.

## 5. Evaluation Metrics

### Image Retrieval

- **Precision@K:** Proportion of relevant images among the top K retrieved images.
- **Recall@K:** Proportion of all relevant database images retrieved within the top K results.
- **mAP@K:** Mean Average Precision at K.

### Face Verification

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Equal Error Rate (EER)

### Face Identification

- Rank-1 Accuracy
- Rank-5 Accuracy
- Rank-10 Accuracy
- Cumulative Match Characteristic (CMC) curve

## 6. Experimental Results

### 6.1 Comparison of Four Retrieval Models

The following results were obtained using Cosine Similarity at K=10.

| Model | Precision@10 | Recall@10 | mAP@10 |
|---|---:|---:|---:|
| Custom CNN | 0.5270 | 0.0444 | 0.4908 |
| ResNet50 | 0.8782 | 0.1181 | 0.8491 |
| EfficientNet-B0 | 0.8685 | 0.1161 | 0.8368 |
| MobileNetV3 | 0.8523 | 0.1127 | 0.8138 |

ResNet50 achieved the best overall retrieval performance among the four models in this experiment.

### 6.2 ResNet50 Fine-Tuning Results

Comparison at K=10:

| Distance | Model | Precision@10 | Recall@10 | mAP@10 |
|---|---|---:|---:|---:|
| Cosine | Pretrained ResNet50 | 0.8782 | 0.1181 | 0.8491 |
| Cosine | Fine-Tuned ResNet50 | 0.9641 | 0.1330 | 0.9564 |
| Euclidean | Pretrained ResNet50 | 0.8620 | 0.1149 | 0.8336 |
| Euclidean | Fine-Tuned ResNet50 | 0.9607 | 0.1320 | 0.9530 |

Fine-tuning improved all three reported retrieval metrics for both distance measures.

### 6.3 ArcFace Face Verification Results

Test-set performance:

| Metric | Result |
|---|---:|
| Accuracy | 98.00% |
| Precision | 100.00% |
| Recall | 96.00% |
| F1-score | 97.96% |
| ROC-AUC | 98.37% |
| EER | 1.20% |

The decision threshold was selected using the validation set.

Test confusion matrix:

| | Predicted Different | Predicted Same |
|---|---:|---:|
| Actual Different | 500 | 0 |
| Actual Same | 20 | 480 |

### 6.4 ArcFace Face Identification Results

| Metric | Accuracy |
|---|---:|
| Rank-1 | 97.00% |
| Rank-5 | 97.00% |
| Rank-10 | 97.00% |
| Rank-20 | 97.00% |
| Rank-50 | 100.00% |

These results were obtained using the selected 100-identity LFW subset, not the official LFW benchmark.

### 6.5 ArcFace Top-10 Face Image Retrieval

A separate image retrieval experiment was conducted using ArcFace embeddings.

One query image was selected from the query set and compared against a gallery containing 50 face images, with one image per identity.

The system retrieved the 10 most similar face images using Cosine Similarity.

The highest similarity score was 0.538560, corresponding to a retrieved image of the same identity as the query.

The query image was not included in the gallery.

## 7. Results and Visualizations

### 7.1 Retrieval Model Comparison

**Precision@K**

![Four Models Precision](results/figures/four_models_precision_k.png)

**Recall@K**

![Four Models Recall](results/figures/four_models_recall_k.png)

**mAP@K**

![Four Models mAP](results/figures/four_models_map_k.png)

### 7.2 ResNet50 Fine-Tuning

**Precision@K**

![ResNet50 Fine-Tuning Precision](results/figures/resnet50_finetuning_precision_at_k.png)

**Recall@K**

![ResNet50 Fine-Tuning Recall](results/figures/resnet50_finetuning_recall_at_k.png)

**mAP@K**

![ResNet50 Fine-Tuning mAP](results/figures/resnet50_finetuning_map_at_k.png)

### 7.3 ArcFace Evaluation

**ROC Curve**

![ArcFace ROC Curve](results/figures/arcface_verification_roc.png)

**Confusion Matrix**

![ArcFace Confusion Matrix](results/figures/arcface_verification_confusion_matrix.png)

**CMC Curve**

![ArcFace CMC Curve](results/figures/arcface_cmc_curve.png)

**ArcFace Top-10 Face Image Retrieval**

![ArcFace Top-10 Retrieval](results/figures/arcface_top10_retrieval.png)

Additional figures and evaluation tables are available in the `results/figures/` and `results/tables/` directories.

## 8. Project Structure

```text
CBIR_Project/
│
├── data/                         # Datasets (not included in Git)
├── models/                       # Model weights (not included in Git)
│
├── src/
│   ├── data_preparation/
│   │   └── 01_dataset_inspection.py
│   │
│   └── custom_cnn/
│       └── 08_custom_cnn.py
│
├── results/
│   ├── figures/                  # Generated visualizations
│   ├── tables/                   # Evaluation tables
│   └── embeddings/               # Extracted embeddings (not included in Git)
│
├── reports/
│
├── 02_dataset_statistics.py
├── 03_dataset_distribution.py
├── ...
├── 44_arcface_final_comparison.py
├── 45_arcface_image_retrieval.py
│
├── requirements.txt
├── .gitignore
└── README.md
```

## 9. Installation and Usage

### 9.1 Clone the Repository

```bash
git clone https://github.com/smoein1981-ai/CBIR_Project.git
cd CBIR_Project
```

### 9.2 Create a Virtual Environment

```bash
python -m venv .venv
```

Activate the environment on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 9.3 Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 9.4 Prepare the Datasets

Download Caltech-101 and LFW separately.

Place the extracted datasets in the expected directory structure under `data/`.

Dataset files, trained model weights, and large embedding arrays are excluded from this repository.

### 9.5 Run the Experiments

Run the numbered Python scripts from the project root in the intended experimental order.

Some scripts require datasets, model weights, or feature files generated by previous scripts.

## 10. Technologies Used

- Python
- PyTorch
- TorchVision
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Seaborn
- OpenCV
- InsightFace
- ONNX Runtime

## 11. Limitations

- Experiments were conducted using CPU execution.
- ArcFace experiments use a custom balanced LFW subset rather than the official benchmark protocol.
- Dataset files, model weights, and large embedding arrays are not included in the repository.
- Retrieval results depend on the dataset split and relevance definition.
- The ArcFace Top-10 retrieval visualization demonstrates one query example.
- Reported results describe this experimental setup and should not be interpreted as universal model rankings.

## 12. Project Status

**Core implementation and experimental evaluation completed.**

The repository includes Python scripts, selected evaluation tables, generated figures, and dependency specifications.

## 13. Author

**Soroor Moein**

GitHub: [@smoein1981-ai](https://github.com/smoein1981-ai)

Project Repository: [CBIR_Project](https://github.com/smoein1981-ai/CBIR_Project)
