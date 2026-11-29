# When 100% Accuracy Is Not Enough: Inside CRX Labs' First Synthetic ML Benchmark

A model that achieves perfect accuracy may still be unreliable outside its training support. In CRX-TR-2026-001, CRX Labs explores that gap through a small, deliberately controlled experiment inspired by the original AI Shadow Profiler engineering article.

Four learned classifiers reproduced a deterministic mapping on eight possible binary input combinations, achieving 100% clean holdout accuracy. But when a combination was excluded from training, accuracy fell to 25–50%. When 30% of input bits were independently corrupted, accuracy fell to 57.51%. The experiment also found that models making identical decisions could assign very different confidence scores.

An exact Bayesian reference helps separate information lost through simulated corruption from avoidable decision error. All seven unit tests passed on a fresh replay, and all seven benchmark CSVs matched archived results byte-for-byte.

The lesson: evaluate support coverage, robustness and probability quality together. The study uses only synthetic binary proxies and does not validate human behaviour, emotion or physiology. It is an independent technical report, not peer-reviewed research. The author-approved v1.0 is prepared for public archival publication; deposit and DOI registration remain pending.
