# **Investigating Task Relationships and Knowledge Transfer in Multi-Task Deep Visual Learning**

**Research Area:** Computer Vision · Multi-Task Learning · Deep Learning

**Framework:** PyTorch

**Primary Dataset:** NYU Depth V2

---

## 1. Overview

Deep learning models are commonly trained to perform individual tasks, with each model learning its own set of visual representations. However, many computer vision tasks rely on overlapping visual information.

For example, understanding an indoor scene involves recognizing objects, estimating their distances, and understanding the orientation of surfaces. Although these are different prediction tasks, they all require the model to extract meaningful information from the same visual environment.

This raises an important question:

**Can a neural network improve its understanding of visual scenes by learning multiple related tasks simultaneously, or can sharing representations between tasks introduce interference that reduces performance?**

TaskRelate investigates this question through Multi-Task Learning (MTL), a deep learning approach in which a single model learns multiple related tasks using shared representations and task-specific prediction modules.

The research focuses on understanding task relationships, knowledge transfer, positive transfer, and negative transfer in deep visual learning.

Rather than assuming that learning more tasks automatically improves a model, this research investigates how the relationships between tasks influence their individual performance and overall learning efficiency.

## 2. Research Motivation

Consider an autonomous system observing an indoor environment.

From a single RGB image, the system may need to:

- Identify objects and classify individual pixels.
- Estimate the distance between the camera and different surfaces.
- Understand the orientation of surfaces within the environment.

These objectives require different forms of visual understanding. However, they also share underlying information about shapes, boundaries, spatial arrangements, and scene structures.

Training independent models for these objectives means learning separate visual representations, even when some of the underlying information may be useful across tasks.

Multi-Task Learning offers an alternative by allowing multiple tasks to share a common feature extraction network while maintaining separate prediction heads.

However, shared learning introduces another challenge: not all tasks are necessarily compatible.

Some tasks may reinforce one another, while others may compete for shared network parameters. Consequently, joint training can improve one task while reducing the performance of another.

This research investigates these relationships to better understand when shared visual learning is beneficial and when task interference becomes a limitation.

## 3. Research Problem

The central problem addressed in this research is the uncertainty surrounding knowledge transfer between visual tasks in shared deep learning architectures.

Although Multi-Task Learning enables multiple objectives to be optimized within a common network, the benefits of joint learning depend on how the tasks interact.

In particular, there are three possible outcomes:

### Positive Transfer

Learning one task improves the representation or performance of another task.

### Negative Transfer

Learning one task interferes with another, causing a reduction in performance compared with independent training.

### Neutral Transfer

Joint learning produces little or no meaningful improvement or deterioration.

Understanding the conditions that produce these outcomes is important for designing effective multi-task computer vision systems.

## 4. Research Aim

The primary aim of this research is to investigate how relationships between visual tasks influence knowledge transfer, optimization, and predictive performance in shared deep learning architectures.

### Research Objectives

1. Investigate whether jointly learning multiple visual tasks improves performance compared with independently trained models.
2. Examine how task similarity influences knowledge transfer between visual objectives.
3. Identify task combinations that demonstrate positive transfer, negative transfer, or neutral transfer.
4. Investigate how shared representations and task-specific feature learning influence task interference.
5. Evaluate the relationship between multi-task performance, computational efficiency, and model complexity.
6. Explore whether relationship-aware feature sharing can reduce negative transfer while preserving the benefits of joint learning.

## 5. Research Questions

The research is guided by the following questions:

**RQ1:** Does joint training improve visual task performance compared with independently trained models?

**RQ2:** How does task similarity influence knowledge transfer between visual tasks?

**RQ3:** Which combinations of visual tasks experience positive or negative transfer?

**RQ4:** Can task-specific feature learning reduce interference between visual tasks?

**RQ5:** What is the relationship between model efficiency and performance in multi-task visual learning?

## 6. Research Scope

The initial investigation focuses on three dense prediction tasks:

| Task | Description | Prediction |
|---|---|---|
| Semantic Segmentation | Assigns a semantic category to each image pixel. | Segmentation map |
| Depth Estimation | Estimates the distance of scene surfaces from the camera. | Depth map |
| Surface Normal Estimation | Predicts the orientation of surfaces in 3D space. | Surface normal map |

All three tasks operate on the same RGB input image.

This provides a controlled setting for investigating how different visual objectives interact when learning shared representations.

The research initially focuses on indoor scene understanding using the NYU Depth V2 dataset.

## 7. Dataset

### NYU Depth V2

The primary experimental dataset is **NYU Depth V2**, a widely used indoor scene understanding dataset containing RGB images, depth information, and semantic annotations.

Dataset: https://cs.nyu.edu/~silberman/datasets/nyu_depth_v2.html

The dataset provides useful supervision for studying multiple visual prediction tasks using a common image input.

The research will use the available annotations to construct training and evaluation targets for:

- Semantic segmentation.
- Depth estimation.
- Surface normal estimation.

### Dataset Preparation

The preprocessing pipeline will include:

- RGB image loading and normalization.
- Depth map processing and invalid-value handling.
- Semantic label preprocessing.
- Surface normal target preparation.
- Consistent image resizing and geometric transformations.
- Training, validation, and test partitioning.

All transformations must preserve the spatial correspondence between input images and their respective supervision maps.

Dataset partitions and preprocessing procedures will be kept consistent across experiments to ensure fair comparisons.

## 8. Proposed Methodology

The research adopts an experimental approach based on shared-encoder multi-task learning.

The main architecture consists of:

1. A shared feature extraction network.
2. Task-specific prediction decoders.
3. Individual task loss functions.
4. A combined multi-task optimization objective.

### 8.1 Shared Encoder

A ResNet-18 architecture will initially serve as the shared encoder.

Its responsibility is to extract visual features from the input RGB image.

These features are then provided to the individual task decoders.

The shared encoder allows all tasks to benefit from representations learned during joint training.

### 8.2 Task-Specific Decoders

Separate decoders will process the shared features and produce predictions for their respective objectives.

**Segmentation Decoder:** Produces pixel-level semantic predictions.

**Depth Decoder:** Produces a dense depth estimation map.

**Surface Normal Decoder:** Produces a dense three-dimensional surface orientation prediction.

The decoders maintain task-specific prediction pathways while sharing the underlying visual feature extractor.

### 8.3 Proposed Architecture

```text
                 RGB IMAGE
                     |
                     |
              SHARED ENCODER
                 ResNet-18
                     |
              Shared Features
                     |
          +----------+----------+
          |          |          |
          v          v          v
      Segmentation  Depth     Surface
       Decoder     Decoder    Normal Decoder
          |          |          |
          v          v          v
     Segmentation  Depth     Surface Normal
        Map         Map          Map
```

### 8.4 Multi-Task Optimization

Each prediction task uses an appropriate loss function.

The overall training objective combines the individual losses:

\[
L_{\text{total}} =
\lambda_{\text{seg}}L_{\text{seg}}+
\lambda_{\text{depth}}L_{\text{depth}}+
\lambda_{\text{normal}}L_{\text{normal}}
\]

Where:

- \(L_{\text{seg}}\) represents the semantic segmentation loss.
- \(L_{\text{depth}}\) represents the depth estimation loss.
- \(L_{\text{normal}}\) represents the surface normal estimation loss.
- \(\lambda\) represents the weighting assigned to each objective.

The initial implementation will use fixed task weights as a baseline.

Additional experiments may investigate alternative task weighting and optimization strategies.

## 9. Experimental Design

The research will compare multiple training configurations to understand how different task relationships influence model performance.

### Experiment A: Independent Task Learning

Train three separate models, with each model dedicated to one visual task.

This establishes the individual performance baselines.

### Experiment B: Joint Multi-Task Learning

Train a single model with one shared encoder and three task-specific decoders.

Compare its performance with the independently trained models.

### Experiment C: Pairwise Task Learning

Investigate the relationships between individual task combinations.

The experiments will include:

- Semantic Segmentation + Depth Estimation.
- Semantic Segmentation + Surface Normal Estimation.
- Depth Estimation + Surface Normal Estimation.

This makes it possible to investigate whether certain combinations produce more beneficial knowledge transfer than others.

### Experiment D: Relationship-Aware Feature Sharing

Investigate an alternative sharing strategy that allows task-specific feature learning to complement shared representations.

The objective is to determine whether reducing interference between tasks can improve the overall performance of the multi-task model.

The specific architecture and optimization strategy will be selected after evaluating the baseline experiments and reviewing relevant literature.

## 10. Evaluating Task Relationships

A central component of this research is understanding how tasks influence one another during training.

Model performance alone may not fully explain why a particular task combination succeeds or fails.

Therefore, the investigation will also examine task interaction at the optimization level.

### Gradient Similarity

Gradient cosine similarity will be used to investigate alignment between task gradients.

For two task gradients \(g_i\) and \(g_j\):

\[
\text{CosSim}(g_i,g_j)=
\frac{g_i \cdot g_j}
{\|g_i\|\|g_j\|}
\]

Interpretation:

- Positive similarity suggests that the gradients are generally aligned.
- Negative similarity indicates conflicting optimization directions.
- Similarity close to zero indicates weak directional alignment.

Gradient similarity will be analyzed alongside changes in task-specific evaluation performance.

This distinction is important because gradient alignment alone does not establish that one task improves another.

### Transfer Analysis

The performance of each jointly trained task will be compared against its independent baseline.

This will help identify:

- Positive transfer.
- Negative transfer.
- Neutral transfer.

The analysis will consider both individual task performance and overall multi-task behavior.

## 11. Evaluation Metrics

Different evaluation metrics will be used according to the requirements of each prediction task.

### Semantic Segmentation

| Metric | Purpose |
|---|---|
| Mean Intersection over Union (mIoU) | Measures overlap between predicted and ground-truth semantic regions. |
| Pixel Accuracy | Measures the proportion of correctly classified pixels. |

### Depth Estimation

| Metric | Purpose |
|---|---|
| Absolute Relative Error (AbsRel) | Measures relative differences between predicted and ground-truth depth. |
| Root Mean Squared Error (RMSE) | Measures the magnitude of depth prediction errors. |

### Surface Normal Estimation

| Metric | Purpose |
|---|---|
| Mean Angular Error | Measures angular differences between predicted and ground-truth surface normals. |

### Computational Evaluation

The following measurements will also be considered:

- Total trainable parameters.
- Training time.
- Inference time.
- GPU memory consumption.
- Performance relative to independent models.

## 12. Technology Stack

| Technology | Application |
|---|---|
| Python | Main implementation language |
| PyTorch | Deep learning and model training |
| Torchvision | Model architectures and image transformations |
| ResNet-18 | Shared feature extraction backbone |
| NumPy | Numerical operations |
| Pillow | Image preprocessing support |
| Matplotlib | Visualization and result analysis |
| Scikit-learn | Supporting statistical analysis |
| TensorBoard | Training monitoring and experiment tracking |

## 13. Repository Structure

The project is organized into modular components to separate dataset processing, model architecture, training, evaluation, and research analysis.

```text
taskrelate/
│
├── configs/
│   ├── baseline.yaml
│   ├── multitask.yaml
│   └── pairwise.yaml
│
├── data/
│   ├── README.md
│   └── processed/
│
├── models/
│   ├── encoder.py
│   ├── decoders.py
│   ├── multitask_model.py
│   └── independent_model.py
│
├── datasets/
│   ├── nyu_depth_v2.py
│   ├── transforms.py
│   └── preprocessing.py
│
├── losses/
│   ├── segmentation_loss.py
│   ├── depth_loss.py
│   ├── normal_loss.py
│   └── multitask_loss.py
│
├── training/
│   ├── train_single_task.py
│   ├── train_multitask.py
│   └── trainer.py
│
├── evaluation/
│   ├── segmentation_metrics.py
│   ├── depth_metrics.py
│   ├── normal_metrics.py
│   └── evaluate.py
│
├── experiments/
│   ├── independent/
│   ├── joint_training/
│   ├── pairwise/
│   └── relationship_aware/
│
├── analysis/
│   ├── gradient_similarity.py
│   ├── transfer_analysis.py
│   └── visualization.py
│
├── results/
│   ├── figures/
│   ├── tables/
│   └── checkpoints/
│
├── notebooks/
│   └── exploratory_analysis.ipynb
│
├── scripts/
│   ├── download_data.py
│   ├── preprocess_data.py
│   └── run_experiments.py
│
├── tests/
├── utils/
│   └── config.py
│
├── requirements.txt
├── requirements-dev.txt
├── .gitignore
└── Readme.md
```

## 14. Installation

### Prerequisites

- Python 3.10 or later.
- PyTorch.
- Git.
- A compatible NVIDIA GPU is recommended for training.

### Clone the Repository

```bash
git clone https://github.com/akanjiolayinka/Investigating-Task-Relationships-and-Knowledge-Transfer-in-Multi-Task-Deep-Visual-Learning.git

cd Investigating-Task-Relationships-and-Knowledge-Transfer-in-Multi-Task-Deep-Visual-Learning
```

### Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Linux or macOS:

```bash
source venv/bin/activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Verify PyTorch Installation

```python
import torch

print("PyTorch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
```

### Dataset and first run

The loader reads the MATLAB v7.3 file directly; the dataset is not copied into
the repository. By default, `../nyu_depth_v2_labeled.mat` is expected beside
the repository. Change `data.path` in a config file to use another location.
The supplied file has 894 raw semantic classes, and the configs use those
native labels. For standard NYU-40 results, provide `labels40` or a class map
and set `num_classes: 40`. See [data/README.md](./data/README.md) for details.

Create deterministic train/validation/test splits before training:

```bash
python -m scripts.preprocess_data --config configs/multitask.yaml
```

Train the joint model and evaluate its held-out test split:

```bash
python -m training.train_multitask --config configs/multitask.yaml
python -m evaluation.evaluate \
  --config configs/multitask.yaml \
  --checkpoint results/checkpoints/joint/best.pt \
  --output results/tables/joint_test.json
```

Run the independent and pairwise baselines with
`python -m scripts.run_experiments --mode all`. This runs all experiments
sequentially and may take substantial GPU time. For task-gradient similarity
and transfer comparisons, run:

```bash
python -m analysis.gradient_similarity \
  --checkpoint results/checkpoints/joint/best.pt
python -m analysis.transfer_analysis \
  --independent results/tables/independent_test.json \
  --joint results/tables/joint_test.json
```

Checkpoints, split files, logs, and generated results are ignored by Git.

## 15. Reproducibility

Reproducibility is an important consideration throughout the research.

The experiments will follow consistent procedures to make comparisons meaningful.

These include:

- Fixed random seeds where applicable.
- Consistent dataset partitions.
- Documented preprocessing configurations.
- Clearly specified model architectures.
- Recorded optimization parameters.
- Consistent evaluation procedures.
- Saved training configurations and checkpoints.
- Multiple training runs where computational resources permit.

Experimental results will be reported with sufficient implementation details to support independent reproduction.

## 16. Expected Research Contributions

The research aims to provide experimental insights into the relationships between visual tasks in shared deep learning architectures.

The expected contributions include:

1. An empirical comparison of independent and jointly trained visual prediction models.
2. An investigation of how different visual task combinations influence knowledge transfer.
3. An analysis of positive and negative transfer using both performance measurements and gradient interactions.
4. An evaluation of how task-specific feature learning affects interference between visual objectives.
5. An investigation into the performance and computational trade-offs associated with different multi-task learning configurations.

These are research objectives rather than established findings. Conclusions will be based on the actual experimental results.

## 17. Related Research

The following works provide important foundations for this investigation.

1. **Which Tasks Should Be Learned Together in Multi-task Learning?** (Standley et al., 2020).

2. **Multi-Task Learning Using Uncertainty to Weigh Losses for Scene Geometry and Semantics** (Kendall, Gal and Cipolla, 2018).

3. **GradNorm: Gradient Normalization for Adaptive Loss Balancing in Deep Multitask Networks** (Chen et al., 2018).

4. **Gradient Surgery for Multi-Task Learning** (Yu et al., 2020).

5. **Multi-Task Learning as Multi-Objective Optimization** (Sener and Koltun, 2018).

These works provide background on task grouping, loss balancing, gradient conflicts, and multi-objective optimization.

## 18. Research Philosophy

The central assumption of this research is that sharing information between tasks should not automatically be considered beneficial.

Two visual tasks may operate on the same image while requiring different representations and optimization objectives.

Understanding these relationships is therefore just as important as measuring the final prediction accuracy.

The objective is not simply to build a model that performs multiple tasks, but to investigate the conditions under which learning multiple tasks together becomes an advantage.

## 19. Citation

If this research is referenced, please cite the repository using its GitHub URL:

```text
TaskRelate: Investigating Task Relationships and
Knowledge Transfer in Multi-Task Deep Visual Learning.

GitHub: https://github.com/akanjiolayinka/Investigating-Task-Relationships-and-Knowledge-Transfer-in-Multi-Task-Deep-Visual-Learning
```

A formal academic citation will be provided when the research manuscript and publication details are available.

---

**Research Focus:** Understanding how task relationships influence knowledge transfer, optimization, and performance in multi-task deep visual learning.

**Author:** Olayinka Akanji
