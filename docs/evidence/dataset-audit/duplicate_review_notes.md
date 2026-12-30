# MWCD Cross-Category Duplicate Review

**Project:** Nexora Waste Classification Agent  
**Dataset:** Merged Waste Classification Dataset (MWCD)  
**Review activity:** Visual inspection of exact cross-category duplicates

## Findings

The exact duplicate audit identified three groups of identical image files appearing under different waste-category labels. Each group contains four file entries.

- Group 1: Glass and Metal.
- Group 2: Glass and Plastic.
- Group 3: Glass and Plastic.

## Visual observations

The first group contains a circular object whose material cannot be confidently established from the available photograph.

The second and third groups contain transparent bottle-like objects. Their material cannot be conclusively distinguished from the available visual evidence.

## Decision

All three groups are provisionally quarantined from the primary supervised training dataset pending verification against the original source records or more reliable ground-truth information.

No original image has been deleted, renamed or modified.

## Research significance

Contradictory labels for identical image contents may introduce inconsistent supervision and data leakage if duplicate copies are distributed across training, validation and testing subsets.

The groups will therefore be excluded from the primary training and evaluation partitions unless their labels can be independently verified.

## Evidence

- `exact_duplicate_audit.json`
- `exact_duplicate_groups.csv`
- `cross_category_duplicate_review.png`
- `cross_category_duplicate_review.csv`

**Review status:** Provisional; source-level verification remains outstanding.