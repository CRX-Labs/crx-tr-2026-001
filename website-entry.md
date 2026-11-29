# AI Shadow Profiler

**CRX-TR-2026-001 | v1.0 | Independent technical report**

Shreyansh Srivastava · CRX Labs, India · November 2026

## When perfect accuracy is not enough

A controlled experiment on three binary synthetic feature proxies shows why classification accuracy alone cannot establish model reliability. Across 30 random seeds and 1,680 main evaluations, four learned classifiers achieved 100% clean accuracy but only 25–50% accuracy when individual binary patterns were withheld. At 30% simulated bit corruption, accuracy dropped to 57.51%. Exact finite-state enumeration separates information loss from decision error. Under combined shift and corruption, Bernoulli and Gaussian Naive Bayes have identical accuracy but different Brier scores (0.377 vs. 0.471).

Fresh verification: 7/7 unit tests passed; 7/7 benchmark CSVs matched archived results byte-for-byte. This is a synthetic engineering case study, not validated human profiling or clinical research. Not peer reviewed.

Publication status: author-approved v1.0, ready for public deposit. No DOI or verified public artifact URL is assigned yet. The report and original figures and synthetic data are CC BY 4.0; original code is Apache-2.0, subject to applicable third-party rights.
