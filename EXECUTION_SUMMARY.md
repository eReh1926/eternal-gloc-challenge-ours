# Execution Summary: BL_BBS + BL_VPR_RERANK Pipeline

## Overview
Successfully executed the updated `bl_bbs` baseline (multi-slice bird's-eye-view correlative matching with multiple hypothesis generation) followed by `bl_vpr_rerank` (vision-based re-ranking) on the development dataset.

## Pipeline Steps

### 1. BL_BBS Execution
- **Input**: 40 scenarios from `scenarios/dev/A`, prior map from `map/prior_map.pcd`
- **Output**: `results/bl_bbs_submission.txt`
- **Configuration**:
  - Resolution: 0.25 m
  - Coarse YAW step: 3.0°
  - Fine YAW step: 0.5° (window: ±4.5°)
  - ICP crop radius: 5.0 m
  - Top-K hypotheses: **3** (multiple hypothesis generation)
- **Result**: Generated 3 spatially-separated hypothesis poses per scenario with Softmax weights
- **Runtime**: ~1200 seconds total for 40 scenarios

### 2. BL_VPR_RERANK Execution
- **Input**: BL_BBS submission (40 scenarios with 3 hypotheses each)
- **Output**: `results/bl_bbs_vpr_reranked_submission.txt`
- **Process**:
  - Projected map geometry into camera images
  - Scored edge agreement between projected edges and captured images
  - Re-ranked and re-weighted the 3 hypotheses per scenario
- **Reranking Insights**:
  - Effective re-weighting: scenarios with clear edge agreement (e.g., 000031) showed dramatic weight concentration (66.6% on top hypothesis)
  - Some scenarios showed edge agreement challenges (000010, 000019, 000038) with uniform re-weighting (33.3% each)
  - Typical edge scores: 0.08–0.14 with Softmax normalization maintaining probabilistic weights

### 3. Scoring & Report Generation
- **Ground Truth**: `scenarios/dev/gt/A.txt` (40 ground truth poses)
- **Evaluation Metrics**:
  - **Headline Score**: **51.93** (±50.29 margin over random baseline of 1.64)
  - **Success Rate (Fine)**: 55.0% (≤0.5m translation, ≤5° rotation)
  - **Success Rate (Coarse)**: 55.0% (≤2.0m translation, ≤10° rotation)
  - **Oracle Performance**: 100% (all 3 hypotheses contain ground truth solution)
  
- **Report Output**:
  - `results/report.html` - Interactive HTML report with baseline comparison
  - `results/dev_bl_bbs_vpr_reranked_20260910_065751/stats.csv` - Per-scenario metrics
  - `results/dev_bl_bbs_vpr_reranked_20260910_065751/summary.json` - Aggregated results
  - `results/dev_bl_bbs_vpr_reranked_20260910_065751/{e_t_cdf.png, e_r_cdf.png, loss_by_tier.png}` - Visualization plots

## Key Findings

1. **Multiple Hypotheses Benefit**: Oracle success rates at 100% for both fine and coarse metrics indicate all 3 hypotheses contain ground truth in all scenarios
2. **VPR Re-ranking Effectiveness**: Camera-based edge agreement provides meaningful re-weighting signal, particularly for scenarios with strong structural features
3. **Performance Gap**: 55% success rate vs. 100% oracle suggests hypothesis selection (weighting) remains the limiting factor
4. **Random Baseline**: Score of 51.93 vs. random 1.64 demonstrates strong localization capability (30x improvement)

## File Outputs

```
results/
├── bl_bbs_submission.txt                           # BL_BBS primary output (3 hypotheses)
├── bl_bbs_vpr_reranked_submission.txt             # VPR re-ranked submission (final)
├── report.html                                     # Combined HTML report
└── dev_bl_bbs_vpr_reranked_20260910_065751/       # Detailed results directory
    ├── summary.json                                # Scoring summary
    ├── stats.csv                                   # Per-scenario metrics
    ├── poses.csv                                   # Per-hypothesis pose details
    ├── e_t_cdf.png                                 # Translation error distribution
    ├── e_r_cdf.png                                 # Rotation error distribution
    └── loss_by_tier.png                            # Per-tier loss breakdown
```

## Next Steps
- Analyze failure cases in the 45% of unsuccessful scenarios
- Consider ensemble approaches with additional modalities
- Refine hypothesis weighting using learned models instead of hand-crafted edge scoring
- Evaluate on full private dataset when available
