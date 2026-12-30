# DCIT313 AI Semester Project — Nexora

**Working title:** Design and Evaluation of an Intelligent Rule-Based Waste Sorting Agent for Appropriate Waste Disposal and Recycling in Ghana.

## 1. Project Overview

Nexora is an intelligent waste-management decision-support agent designed to help users identify appropriate waste-disposal and recycling options through structured input, image-based material classification, knowledge representation and rule-based reasoning.

The system combines a Convolutional Neural Network (CNN) for waste-image classification with a knowledge base and decision-making mechanisms that generate appropriate recommendations. It also incorporates input validation, uncertainty handling, safety considerations and outcome logging.

The project aims to demonstrate how intelligent-agent techniques can support more informed household-waste sorting and disposal decisions within a defined Ghanaian context.

## 2. Project Scope

The initial operational prototype covers six selected household-waste categories:

1. Organic waste
2. Plastics
3. Paper and cardboard
4. Glass
5. Metals
6. Residual waste

Potentially hazardous, unidentified, contradictory or unsupported cases must be referred for clarification or appropriate human/specialist verification.

The six categories define the agent's initial operational scope. They do not imply that all waste types in Ghana or every local recycling service are covered.

### CNN Classification Scope

The initial CNN baseline was developed using the Multi-Class Waste Classification Dataset (MWCD), with nine classification labels:

- Battery
- Cardboard
- Glass
- Metal
- Organic
- Paper
- Plastic
- Textile
- Trash

The nine-class CNN output and the six-category operational scope are distinct. The agent's reasoning layer must interpret predictions according to its supported categories and safety rules rather than automatically treating every CNN prediction as an actionable disposal recommendation.

## 3. Input Approach

The planned agent accepts structured user selections, including:

- Material or waste category.
- Subtype, where known.
- Physical condition.
- Contamination status and type.
- Service area, only when required for a verified local recommendation.
- Image input for CNN-assisted material classification.

The system should validate inputs, identify incomplete or contradictory information, and request clarification or refer uncertain cases where necessary.

## 4. Technical Architecture

Nexora follows a knowledge-based intelligent-agent approach with the following major components:

- **Input handling:** Receives and validates user-provided information and image inputs.
- **CNN perception:** Uses a ResNet18-based model to classify waste images.
- **Knowledge base:** Represents waste categories, properties, disposal guidance and relevant decision information.
- **Reasoning and decision engine:** Applies defined rules to interpret available information and determine appropriate recommendations.
- **Action handling:** Produces disposal guidance, recycling recommendations or referrals.
- **Safety and uncertainty handling:** Prevents unsupported or potentially hazardous cases from receiving inappropriate automatic recommendations.
- **Logging and evaluation:** Records decisions and outcomes for testing and performance assessment.

## 5. Repository Structure

```text
nexora-waste-agent/
│
├── data/
│   ├── manifests/          # Dataset audit and cleaning reports
│   ├── splits/             # Train, validation and test manifests
│   ├── raw/                # Original dataset (not committed)
│   └── processed/          # Cleaned images (not committed)
│
├── src/                    # Intelligent-agent implementation
│   ├── agent.py
│   ├── input_handler.py
│   ├── input_validator.py
│   ├── knowledge_base.py
│   ├── rule_engine.py
│   ├── decision_engine.py
│   ├── action_handler.py
│   ├── environment.py
│   └── utils.py
│
├── training/
│   ├── notebooks/           # CNN development notebook
│   ├── configs/             # Model training configuration
│   ├── audit_dataset.py
│   ├── audit_image_quality.py
│   ├── audit_exact_duplicates.py
│   ├── audit_near_duplicates.py
│   ├── prepare_clean_dataset.py
│   ├── create_dataset_splits.py
│   └── preprocess_dataset.py
│
├── models/                  # Trained model checkpoints (Git LFS)
│
├── tests/                   # Unit and edge-case tests
│
├── evaluation/              # Evaluation runner and metrics
│
├── results/
│   ├── baseline_training_history.csv
│   ├── baseline_test_metrics.csv
│   ├── baseline_classification_report.csv
│   ├── baseline_confusion_matrix.csv
│   └── failure_analysis.md
│
├── docs/
│   └── evidence/            # Dataset audit and baseline freeze evidence
│
├── research/                # Literature, references and research materials
│
├── frontend/                # React frontend
│
├── ai_use_log.md
├── .gitignore
└── README.md
```

## 6. Dataset Preparation and CNN Baseline

The initial dataset preparation and baseline development have been completed.

### Dataset preparation

The MWCD dataset underwent:

- Archive integrity verification.
- Category and label validation.
- Image-quality auditing.
- Exact duplicate detection.
- Cross-category duplicate investigation.
- Near-duplicate detection.
- Dataset cleaning and manifest generation.
- Stratified, group-aware train/validation/test splitting.

**Dataset summary:**

| Item | Result |
|---|---:|
| Original images | 35,168 |
| Retained images | 32,673 |
| Exact same-category duplicates removed | 2,483 |
| Cross-category conflict files quarantined | 12 |
| Training images | 23,337 |
| Validation images | 4,667 |
| Test images | 4,669 |

The original and processed image datasets are not stored in this repository. Dataset manifests, split CSVs and audit evidence are version-controlled.

### CNN baseline

The initial baseline uses a fine-tuned ResNet18 architecture with nine output classes.

**Test-set results:**

| Metric | Result |
|---|---:|
| Accuracy | 94.75% |
| Precision (macro) | 93.47% |
| Recall (macro) | 93.89% |
| Macro-F1 | 93.57% |
| Test images | 4,669 |

The best baseline checkpoint was selected using validation Macro-F1.

These results represent the initial CNN classification experiment, not the performance of the complete intelligent agent.

Further evaluation, uncertainty handling, failure analysis and agent-level testing remain necessary.

## 7. Development Status

| Development area | Status |
|---|---|
| Repository and environment setup | Completed |
| Dataset acquisition and integrity audit | Completed |
| Dataset quality and duplicate analysis | Completed |
| Dataset cleaning and preparation | Completed |
| Dataset splitting | Completed |
| CNN preprocessing pipeline | Completed |
| ResNet18 architecture and configuration | Completed |
| Baseline CNN training | Completed |
| Baseline test evaluation | Completed |
| Baseline checkpoint and evidence freeze | Completed |
| Intelligent-agent integration | Pending |
| Knowledge-based reasoning integration | Pending |
| Full agent evaluation | Pending |
| React and backend integration | Pending |
| Final system testing and demonstration | Pending |

Development status should be updated only when the corresponding work has genuinely been implemented and verified.

## 8. Setup and Reproducibility

### Requirements

- Python environment compatible with the project's dependencies.
- Git.
- Git LFS for downloading the trained model checkpoints.
- Appropriate Python packages for the relevant project components.
- Google Colab or another suitable GPU environment for reproducing CNN training.

### Clone the repository

```bash
git clone https://github.com/rexyy18/nexora-waste-agent.git
cd nexora-waste-agent
```

### Retrieve model checkpoints

```bash
git lfs install
git lfs pull
```

The trained model checkpoints are managed through Git LFS.

### Dataset availability

The original MWCD images and cleaned image files are not included in the repository. Reproducing training or image-based evaluation therefore requires obtaining the dataset and preparing the expected directory structure using the documented manifests and training scripts.

The frozen baseline checkpoint is intended to support inference without requiring the lecturer or evaluator to retrain the CNN.

Training and inference dependencies and execution instructions will be documented as the application integration stage is completed.

## 9. Evidence and Evaluation

Relevant development evidence is maintained in:

- `data/manifests/` — dataset auditing, duplicate analysis and cleaning records.
- `data/splits/` — dataset split manifests.
- `docs/evidence/` — visual dataset audit evidence and baseline freeze manifest.
- `results/` — actual CNN training and test evaluation outputs.
- `training/notebooks/` — original CNN development notebook.

Further evaluation will cover normal cases, incomplete or ambiguous inputs, unsupported cases, unsafe scenarios and classification failures.

## 10. Team

Add confirmed team members, assigned roles and contribution records here.

## 11. Academic and Responsible AI Considerations

Nexora is an academic decision-support prototype. Its recommendations should be based on documented knowledge and defined rules, with appropriate safeguards for uncertain and potentially hazardous cases.

CNN predictions are not treated as infallible. Classification performance, limitations, failure cases and the distinction between model perception and agent reasoning must be considered during evaluation.

Substantive AI assistance and human verification should be recorded in `ai_use_log.md`.

## 12. Project Documentation

The `research/` and `docs/` directories contain supporting research, architecture, design and project documentation. These materials will be expanded as the remaining development milestones are completed.