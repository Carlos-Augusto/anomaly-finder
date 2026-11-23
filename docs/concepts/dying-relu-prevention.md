# Dying ReLU Mitigation & Network Stability

## 1. Overview of the Dying ReLU Phenomenon

The **dying ReLU** problem is a failure mode in deep neural networks using Rectified Linear
Unit $(\text{ReLU} (z) = \max (0, z))$ activations. It occurs when a neuron's pre-activation
value $z = \mathbf{w}^T \mathbf{x} + b$ evaluates to a negative value for all samples across the operational data
distribution.

Because the derivative of ReLU satisfies:

$$
\frac{d}{dz}\text{ReLU} (z) = \begin{cases} 1 & \text{if } z > 0 \\ 0 & \text{if } z \le 0 \end{cases}
$$

the gradient evaluated at that neuron is identically zero during backpropagation:

$$
\frac{\partial L}{\partial \mathbf{w}} = \frac{\partial L}{\partial a} \cdot \frac{\partial a}{\partial z} \cdot \mathbf{x} = 0 \quad (\text{when } z \le 0)
$$

When weights or biases are driven into a regime where $z < 0$ across all inputs, the neuron ceases to receive gradient
updates, rendering it permanently inactive ("dead"). This diminishes overall model capacity, degrades reconstruction
fidelity, and wastes computational resources.

---

## 2. Key Mechanisms Preventing Dying Neurons in This System

In this architecture (`src/anomaly_finder/ml/model.py`, `src/anomaly_finder/ml/preprocess.py`, `src/anomaly_finder/ml/train.py`), several design choices work
together to maintain neuron viability and gradient flow.

### 2.1. Feature Normalization & Preprocessing Pipeline (`src/anomaly_finder/ml/preprocess.py`)

- **`StandardScaler` Normalization:** All 11 model inputs are standardized to zero mean $(\mu = 0)$ and unit
  variance $(\sigma = 1)$. This eliminates scale disparities across disparate telemetry features (e.g., raw session
  duration in seconds vs. failed login counts), preventing high-magnitude features from overwhelming initial linear
  combinations $\mathbf{w}^T \mathbf{x} + b$.
- **Logarithmic Compression (`log1p`):** Geolocation distance exhibits heavy-tailed, exponential behavior.
  Applying $\log (1 + x)$ squashes extreme outliers into a compact dynamic range, preventing severe loss spikes that
  would trigger catastrophic gradient updates and push biases deep into negative territory.
- **Continuous Cyclic Encodings:** Temporal features (`hour` $\in [0, 24)$ and `day_of_week` $\in [0, 6]$) are encoded
  into sine and cosine pairs bounded in $[-1, 1]$. This prevents artificial discontinuities and steep boundary steps.

### 2.2. Batch Normalization Layer (`nn.BatchNorm1d`)

- In `src/anomaly_finder/ml/model.py`, the entry dense layer includes Batch Normalization immediately following the first linear
  transformation and activation:
  ```python
  self.encoder = nn.Sequential(
      nn.Linear(input_dim, 32),
      nn.ReLU(),
      nn.BatchNorm1d(32),
      nn.Dropout(dropout_rate),
      nn.Linear(32, 16),
      nn.ReLU(),
      nn.Linear(16, latent_dim),
      nn.ReLU(),
  )
  ```
- Batch Normalization dynamically normalizes intermediate layer outputs over each mini-batch. Re-centering activation
  distributions prevents systematic negative drift and helps keep a portion of inputs in the active
  positive regime $(z > 0)$.

### 2.3. Adaptive Optimization & Controlled Learning Rate (`src/anomaly_finder/ml/train.py`)

- **Adam Optimizer (`torch.optim.Adam`):** Adaptive moment estimation scales updates by tracking exponential moving
  averages of past gradients ($m_t$) and squared gradients ($v_t$). This individual parameter scaling dampens sudden
  parameter oscillations and prevents catastrophic single-batch gradient surges that typically cause dying neurons under
  unconstrained Stochastic Gradient Descent (SGD).
- **Conservative Learning Rate $(10^{-3})$:** Maintains steady parameter convergence without excessive step sizes.
- **$L_2$ Weight Decay $(10^{-5})$:** Applies regularizing weight shrinkage to prevent unbounded weight growth.

### 2.4. Architectural Sizing & Unbounded Linear Output

- **Compact Depth Hierarchy $(32 \to 16 \to 6 \to 16 \to 32)$:** With only 2 hidden layers in the encoder and decoder,
  gradient propagation distances are short, preventing gradient dissipation.
- **Linear Output Activation (Identity, Architectural Decision Record (ADR) ADR-004):** The output layer uses unconstrained identity activation rather than
  Sigmoid or Tanh. Under Mean Squared Error (MSE), the reconstruction error gradient:

$$
\frac{\partial L}{\partial \hat{\mathbf{y}}} = 2 (\hat{\mathbf{y}} - \mathbf{y})
$$

flows directly into the network with full signal strength without saturating, providing clear error signals back through
the latent bottleneck and encoder layers.

### 2.5. Fan-In Scaled Weight Initialization

- PyTorch defaults to Kaiming (He) Uniform initialization for `nn.Linear` layers ($U (-\sqrt{k}, \sqrt{k})$
  where $k = 1 / \text{inFeatures}$). This scales weight variance inversely with layer fan-in, ensuring initial
  activations are well-distributed across the zero boundary rather than biased into negative saturation.

### 2.6. Dropout Regularization (`Dropout(0.15)`)

- Randomly disabling 15% of active nodes during training prevents co-adaptation and forces distributed representations
  across all available units, maximizing functional utility across the entire layer capacity.

---

## 3. Summary of System Safeguards

| Component                                    | Safeguard Mechanism                                   | Direct Benefit on Neuron Viability                                        |
|:---------------------------------------------|:------------------------------------------------------|:--------------------------------------------------------------------------|
| **`src/anomaly_finder/ml/preprocess.py`**    | `StandardScaler`, `log1p`, cyclic sine/cosine         | Bounds input domain, prevents outlier-induced negative bias drift         |
| **`src/anomaly_finder/ml/model.py`**         | `BatchNorm1d(32)`                                     | Dynamically re-centers hidden layer distribution around zero              |
| **`src/anomaly_finder/ml/model.py`**         | Linear output activation                              | Eliminates saturation; preserves full gradient flow back through network  |
| **`src/anomaly_finder/ml/train.py`**         | Adam optimizer $(\text{lr}=10^{-3}, \lambda=10^{-5})$ | Dampens gradient spikes; prevents overshoot into permanently negative $z$ |
| **PyTorch Core**        | Kaiming uniform initialization                        | Balances initial variance to avoid premature zero-gradient states         |
