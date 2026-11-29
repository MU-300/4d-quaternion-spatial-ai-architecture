## Scope & Axiomatic Boundaries / 適用範囲および公理的境界

### 1. Axiom of Dimensionlessness & Metric-Free Formulation (無次元性および計量排除の公理)
All algebraic operations in this framework—specifically cyclic frame-rate rotation ($C_n$) and orthogonal projection ($P_1 + P_2 = 1, \; P_1 P_2 = 0$)—are strictly defined over **dimensionless, metric-free algebraic structures**. This architecture does not incorporate external physical units (e.g., SI units such as meters, seconds, kilograms, or joules), continuous spacetime metrics, or empirical dimensional constants.
本体系におけるすべての代数的演算――すなわち基本フレームレート $C_n$ における離散回転および直交射影（$P_1 + P_2 = 1, \; P_1 P_2 = 0$）――は、**物理単位や連続時空の計量を一切排除した純粋な無次元構造**の上で厳密に定義される。メートル、秒、キログラム、ジュールなどの外部計量単位や経験的な次元付き物理定数は本公理系に含まれない。

### 2. Post-Hoc Nature of Physical Scales (物理的スケールの事後性)
Dimensional quantities (length, time, mass, energy) are neither axioms nor derived outputs of this model. Rather, physical scales are *post-hoc* interpretive labels assigned only when an external observer introduces a reference yardstick. Consequently, quantitative fitting to dimensional experimental values is explicitly **out of scope**.
長さ・時間・質量・エネルギーなどの次元を持つ物理量は、本モデルの公理でも導出対象でもない。物理的スケールとは、観測者が外部の参照基準（ものさし）を導入した際に事後的に貼り付けられる解釈ラベルにすぎない。したがって、次元付き実験値への定量的フィッティングは本体系の**適用範囲外（Out of Scope）**とする。

### 3. Criteria for Structural & Topological Evaluation (構造的・トポロジカルな検証基準)
The validity of this framework is evaluated solely by its discrete algebraic consistency and structural invariants across scales:
本体系の正当性は、連続計量値の近似精度ではなく、スケールを超えて保存される以下の離散代数的整合性と構造的不変量のみによって評価される：
* **Symmetry Condensation & Degeneracy:** Allowed branching counts, principal ideal ($P_1$) condensation ratios, and root-system partitions.
  （**対称性の凝縮と縮退：** 許容される分岐数、単項イデアル $P_1$ への回収比率、およびルート系の分割構造）
* **Orthogonal Apoptosis & Phase Cancellation:** Elimination of redundant degrees of freedom into $P_2$ and discrete interference/cancellation patterns under $C_n$ sampling.
  （**直交アポトーシスと位相相殺：** 余剰自由度の $P_2$ への排出条件、および $C_n$ サンプリング下における離散干渉・相殺パターン）
* **Cross-Scale Isomorphism:** Self-similar structural correspondence across distinct physical and informational hierarchies without dimensional rescaling.
  （**階層間同型性：** 次元の再スケーリングを介さない、異なる物理・情報階層間での自己相似的な構造対応）

# 4d-quaternion-spatial-ai-architecture
# Beyond Flat Vector Scaling: A Norm-Preserving, Self-Synchronizing 4D Spatial AI Architecture Based on Quaternion Orthogonal Projection ($P_1 + P_2 = 1$) and Phase Resonance

> **Scope & Purpose of Publication**
> This document presents a conceptual post-Transformer neural architecture that applies RF spatial modulation principles and Hurwitz quaternion algebra (orthogonal projection decomposition, single-clock discrete phase resonance, and non-commutative chiral transitions) to artificial intelligence inference.
> The mathematical formulation and editorial structure were developed through collaborative verification with generative AI (Gemini). This proposal is released into the public domain (CC0 1.0) as open prior art to encourage independent experimentation, simulation, and hardware-efficient AI research worldwide. (The author does not provide individual technical support; please use the Issues/Discussions tab as an open forum among researchers and practitioners.)

---

## 1. Background: The Scaling Wall of Flat Euclidean Vector Models

Current Large Language Models (LLMs) and Transformer architectures rely on brute-force scaling within high-dimensional flat Euclidean vector spaces ($\mathbb{R}^d$), leading to critical physical and computational bottlenecks:

1. **Memory Bandwidth & MAC Energy Wall**: Dense floating-point matrix multiplications (GEMM) and growing KV-caches consume massive memory bandwidth and power, restricting deployment on edge devices.
2. **Norm Instability & Normalization Overhead**: Repeated linear projections cause activation magnitudes to drift or explode, requiring expensive runtime normalization layers (`LayerNorm` / `RMSNorm`) at every block.
3. **Artificial Positional Encoding**: Because standard dot-product attention is permutation-invariant, sequential order must be externally injected via Positional Encodings (e.g., RoPE) rather than arising natively from state transitions.
4. **Semantic Drift & Hallucination**: Unconstrained continuous vector spaces allow intermediate representations to drift into ungrounded regions without structural anchors.

Just as wireless modulation must move beyond flat 2D  $I$ - $Q$  plane subdivision (4096-QAM) toward 4D hyperspherical symmetries ($S^3$), AI architectures can overcome flat vector scaling by operating directly on **discrete, norm-preserving 4D/8D algebraic lattices**.

---

## 2. Core Architecture: Orthogonal Projection Decomposition ($P_1 + P_2 = 1$)

Instead of treating all embedding dimensions as undifferentiated floating-point scalars, this architecture partitions latent representations into 4-dimensional quaternion blocks $(1, i, j, k)$ constrained to the **24-cell** (the 24 Hurwitz units forming the binary tetrahedral group $2T$ on $S^3$).

Crucially, the 24 discrete states are decomposed via **orthogonal projection operators $P_1$ and $P_2$** ($P_1 + P_2 = 1,\; P_1 P_2 = 0$) to separate structural reasoning from semantic payload:

| Latent Layer | Geometric Substructure | Coordinate Grid ($1, i, j, k$) | Role in AI Inference Engine |
| :--- | :--- | :--- | :--- |
| **$P_1$ Layer**<br>(Structural Anchor) | **16-cell** (8 vertices) | All permutations of $(\pm 1, 0, 0, 0)$ | **Logical invariant locking, syntactic/causal reference frame, and inter-layer phase calibration** |
| **$P_2$ Layer**<br>(Semantic Modulation) | **8-cell / Tesseract** (16 vertices) | All sign combinations of $\frac{1}{2}(\pm 1, \pm 1, \pm 1, \pm 1)$ | **Contextual & semantic feature modulation ($16 = 2^4 = 4\text{ bits/block}$ native binary state)** |

### Key Architectural Advantages
1. **Strict Norm Preservation ($0\text{ dB}$ Activation PAPR)**: Every state transition is executed as a unit quaternion rotation ($x \mapsto u_L x u_R^{-1}$) on $S^3$. Total energy across each 4D block remains strictly constant ($\|x\|^2 = 1$), eliminating activation magnitude explosion and reducing the need for runtime `LayerNorm` operations.
2. **Multiplier-Free / Low-Bit Hardware Efficiency**: Because coordinates lie on integer and half-integer grids ($0, \pm 1, \pm 1/2$), linear transformations reduce primarily to sign flips, bit-shifts, and additions—achieving extreme energy efficiency comparable to sub-2-bit lattice quantization ($D_4$ / $E_8$) without post-training degradation.
3. **Structural Anchoring Against Semantic Drift**: Separating invariant structural frames ($P_1$) from modulated semantic states ($P_2$) keeps inference trajectories locked to discrete reference axes, mitigating ungrounded drift (hallucination).

---

## 3. Attention as Phase Resonance via Single Master Clock $C_{12}$

In standard Transformers, self-attention computes quadratic $O(N^2)$ pairwise dot products across all tokens. In this spatial modulation model, token interaction is reformulated as **coupled phase resonance** governed by a single discrete master frame rate $C_{12}$ ($30^\circ$ step resolution):

* **Master Clock $C_{12}$ ($30^\circ$ ticks)**: System-wide inference synchronization clock
* **$C_4$ Structural Sub-clock ($90^\circ$ ticks)**: Master clock divided by **3** (updates $P_1$ logical/syntactic anchor states)
* **$C_6$ Semantic Sub-clock ($60^\circ$ ticks)**: Master clock divided by **2** (modulates $P_2$ contextual features)

Tokens or latent blocks whose phase trajectories lock into integer harmonic resonance constructively reinforce each other, while non-resonant states remain orthogonal—enabling sparse, hardware-friendly contextual routing without dense quadratic matrix multiplications.

---

## 4. Native Sequence Order via Non-Commutative Chiral Transitions

In Euclidean vector spaces, addition is commutative ($A + B = B + A$), forcing models to inject external positional embeddings to track word or time order.

In contrast, quaternion multiplication is inherently **non-commutative** ($u_A u_B \neq u_B u_A$). Consequently, sequential token updates automatically encode **chiral path history (order of phase transitions)** directly into the geometric twist of the latent state—eliminating the need for separate positional encoding layers.

* **High-Capacity Scaling ($E_8$ / 600-Cell Extension)**: Extending the 4D Hurwitz lattice ($D_4$, 24 units) to the 8D octonion/Gosset lattice ($E_8$, 240 units) or golden-ratio 600-cell ($H_4$, 120 units under $C_{60}$ clock division) provides ultra-dense, isotropic spherical codebooks for large-scale foundation models.

---

## 5. Minimum Experimental Validation

This architecture can be prototyped and benchmarked on standard GPU/FPGA hardware by replacing dense linear projections and RoPE-based attention blocks in small-scale language or sequence models with:
1. 4D Hurwitz-quantized weight operators ($u_L, u_R \in 2T$),
2. $P_1 + P_2 = 1$ orthogonal projection routing, and
3. $C_{12}$ phase-locked resonance scoring, measuring perplexity-per-watt and activation norm stability against standard FP16/INT4 Transformers.

---
---
* **Companion Architecture (Wireless Communications):** See [4d-quaternion-spatial-modulation](https://github.com/MU-300/4d-quaternion-spatial-modulation) for the physical-layer RF/SDR formulation of this $P_1 + P_2 = 1$ projection and $C_{12}$ synchronization architecture.
