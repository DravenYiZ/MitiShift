# Method Overview

MitiShift studies black-box data contamination detection. The detector can query a target LLM and observe generated text, but it cannot access logits, token probabilities, hidden states, gradients, parameters, training logs, or the full pre-training corpus.

## Feature-Based Black-Box Detection

Feature-based detectors such as VeilProbe and DPDLLM convert an input-output pair into membership features. A classifier then maps the membership features to a score, where larger scores indicate stronger evidence that the input text appeared in pre-training.

MitiShift keeps this detector interface unchanged. It does not modify the target model, the detection-time input format, the feature extractor, or the classifier family.

## Post-Training Shift

Post-training can change response style, length, structure, and instruction-following behavior. These output changes can shift membership features even when the input text is a known non-training text. If the shifted features increase the detection score for known non-training texts, they create false-positive pressure.

## Probing Views

A probing view is a calibration-only input wrapper, such as `Text:\n{text}` or `Passage:\n{text}`. Views are used to expose feature shifts on known non-training texts. They are not used at detection time.

## Candidate View Selection

MitiShift starts from a view bank and selects ten dataset-aware candidate probing views using dataset-level information such as genre and surface form. This step is a cost-control step before target-model calibration.

## False-Positive Pressure

For a known non-training text `s`, let `q(z_s,0)` be the original-format score and `q(z_s,e)` be the score under probing view `e`. The view-level false-positive pressure is:

```text
FPP(e) = mean_s max(0, q(z_s,e) - q(z_s,0)).
```

Positive score shifts on known non-training texts are treated as harmful because they move non-training texts toward the member side of the detector.

## Top-3 Views and Shift Sample Matrix

MitiShift ranks the ten candidates by FPP and keeps the Top-3 views. For each selected view and calibration text, it forms a score-weighted feature shift:

```text
h_s,e = max(0, q(z_s,e) - q(z_s,0)) * (z_s,e - z_s,0).
```

The nonzero rows form the shift sample matrix.

## Shared-Shift Basis

MitiShift applies SVD to the shift sample matrix and keeps the right singular vectors that explain the configured amount of shift energy. These vectors form the shared-shift basis. The SVD basis is not itself the correction matrix.

## Bounded Linear Correction

From the shared-shift basis `B`, MitiShift constructs a projection `P = B B^T` and a bounded correction:

```text
A = I - lambda P.
```

Original-format membership features are corrected as:

```text
z' = z A.
```

The classifier is then trained and evaluated with the same recipe on corrected features.

The paper configuration uses `tau = 0.95`, a maximum retained-rank cap of `16`, and `lambda = 0.9`. The hard projection variant with `lambda = 1` is reserved for ablations.

## No Extra Detection-Time Queries

Probing views are used only during calibration on known non-training texts. At detection time, each input is queried only in the original format, so MitiShift adds no target-model query overhead to deployment.
