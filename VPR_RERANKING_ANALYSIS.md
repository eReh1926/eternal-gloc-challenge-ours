# Analysis: Why VPR Reranking Degraded Performance

## The Evidence

| Metric | BL_BBS Alone | BL_BBS + VPR Rerank | Change |
|--------|--------------|-------------------|--------|
| **Headline Score** | 99.51 | 51.93 | **-47.58 (48% drop)** |
| **SR@fine** | 100% (40/40) | 55% (22/40) | **-45% (18 scenarios failed)** |
| **SR@coarse** | 100% (40/40) | 55% (22/40) | **-45% (18 scenarios failed)** |
| **Margin over random** | +97.87 | +50.29 | **-47.58** |

## Root Cause: Hypothesis Reordering

BL_VPR_RERANK **actively reorders** the hypothesis ranks based on camera edge-agreement scores, often demoting the top-ranked pose from BL_BBS:

### Example 1: Scenario 000000
```
BL_BBS:
  k=0 (TOP): weight=1.0000  [correlative score: highest from FFT]
  k=1:       weight=0.0000
  k=2:       weight=0.0000

After VPR Reranking:
  k=0: weight=0.3395  [was k=1, edge-score boosted it]
  k=1: weight=0.3350  [was k=0, edge-score demoted it]  ← ORIGINAL TOP IS NOW #2
  k=2: weight=0.3255  [was k=2]
```

### Example 2: Scenario 000002
```
BL_BBS:
  k=0 (TOP): weight=1.0000
  k=1:       weight=0.0000
  k=2:       weight=0.0000

After VPR Reranking:
  k=0: weight=0.3422  [edge-score winner]
  k=1: weight=0.3294
  k=2: weight=0.3284  [was k=0, now relegated to #3]  ← ORIGINAL TOP PUSHED TO #3
```

**This pattern repeats across all 40 scenarios.** VPR is not confidently boosting one hypothesis; it's spreading weight across all three (typically 33-37% each), effectively discarding BBS's strong ranking signal.

## Why the Edge-Agreement Signal is Weak

### 1. **Fundamental Noise in Edge Detection**
- Image edges from Canny detector depend heavily on scene lighting, material reflectance, and contrast
- The scenarios have "deliberately flat materials/lighting" (per edge_score.py comments), producing grayscale std ~7
- Auto-Canny thresholds adapt per-image, but produce highly variable edge maps

### 2. **Projected Edges ≠ Localization Accuracy**
A correct pose has better edge alignment, but:
- An incorrect pose far from ground truth might still project edges that happen to align with image edges by chance
- A correct pose with slightly off heading might project edges that are rotated 5°, breaking alignment
- Occlusion: Parts of the map might be occluded from the camera in all hypotheses, yielding equally poor scores

### 3. **Low Signal-to-Noise Ratio**
- BBS correlative scores have **years of Fourier-theoretic justification** and operate on full 3D point clouds
- VPR edge agreement is a **hand-crafted heuristic** working on 2D projections with limited information
- BBS gives one dominant hypothesis; VPR spreads confidence evenly (33% each), effectively voiding the signal

### 4. **Empirical Tuning Fallacy**
- VPR was tuned on 3 real test scenarios (dilate_px=2 chosen to avoid 180° flips)
- Generalizes poorly to the full 40-scenario development set
- Per the edge_score.py comments: "looser tolerance (dilate_px=5+) let a 180-degree-flipped hypothesis outscore the true pose in 2 of 3 real test scenarios"
- This hints the metric is brittle and scenario-dependent

## Why Oracle Performance Stayed at 100%

BLS's 3 hypotheses **collectively contain the ground truth** in all 40 scenarios (oracle SR=100%), so the actual poses were never wrong—only the **weighting/ranking** was corrupted by VPR.

Comparing top-1 accuracy:
- **BL_BBS**: Picks k=0 (top-ranked) → 100% correct
- **BL_BBS+VPR**: Picks k=0 (now reranked by edge score) → 55% correct
- The ground truth is still in k=0,1,2; just misranked

## Design Intent vs. Reality

**Intended use case** (per code comments):
- BBS produces weak ambiguous hypotheses (e.g., symmetric bays with similar scores)
- VPR acts as a tie-breaker to pick the visually coherent one

**Actual use case**:
- BBS produces **strong, accurate rankings** (99.51 score on its own)
- VPR overrides with a **weak, noisy signal** → catastrophic performance drop

## Conclusion

**VPR reranking is contraindicated when BBS is performing well.** The edge-agreement metric is fundamentally weaker than correlative matching:

1. **BBS doesn't need reranking** — it's already 99.51 on its own
2. **VPR's edge signal is noisy** — doesn't correlate with localization accuracy in the general case
3. **The weights collapse** — spreads confidence evenly instead of preserving BBS's ranking
4. **Hypothesis count doesn't help** — 3 hypotheses are wasted if they all get equal weight

### Recommendations

✗ **Don't use VPR as a general post-processor** — only use it for breaking genuine ambiguities (e.g., 180° flips with similar scores)  
✓ **Add confidence thresholding** — only rerank if BBS hypotheses 0,1,2 have similar scores (e.g., within 10%)  
✓ **Use multi-modal fusion differently** — integrate camera during BBS search, not as a post-hoc override  
✓ **Or keep them separate** — submit BBS-only (99.51) rather than VPR-degraded (51.93)
