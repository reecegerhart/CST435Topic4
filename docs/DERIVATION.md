# Scaled-dot-product attention: derivation, worked example, and saturation

Every number below is produced by `shared/derivation.py` and checked in `tests/test_attention_block.py`. The Concepts tab in the UI shows the same tables.

## 1. From the recurrent step to attention
An LSTM reads the 48 hours in order, `h_t = f(h_{t-1}, x_t)`. Information from hour 1 reaches the forecast only through 47 gated updates. Self-attention instead lets hour *i* look at every hour *j* directly.

Embed each hour and add a sinusoidal position code, giving `X ∈ R^{48×d}`. Three learned projections give a query, key and value per hour:

    Q = X W_Q,   K = X W_K,   V = X W_V        (each 48 × d, here d = d_k = 32)

Hour *i*'s query is compared with every key by a dot product, a row-wise softmax turns the scores into weights, and the output is the weighted sum of values:

    S = Q Kᵀ / √d_k          (48 × 48 scores)
    A = softmax_row(S)       A_ij = exp(S_ij) / Σ_k exp(S_ik),  each row sums to 1
    Attention(Q, K, V) = A V

The forecast is read from the last hour's output row, so row 48 of `A` is the explanation we persist with each prediction.

## 2. Worked numerical example (3 hours, d_k = 2)
Let `Q = K = [[1,0],[0,1],[1,1]]` (identity projections) and `V = [[1,2],[3,4],[5,6]]`.

    QKᵀ        = [[1,0,1],[0,1,1],[1,1,2]]
    QKᵀ / √2   = [[0.7071, 0, 0.7071],[0, 0.7071, 0.7071],[0.7071, 0.7071, 1.4142]]
    A          = [[0.4011, 0.1978, 0.4011],[0.1978, 0.4011, 0.4011],[0.2483, 0.2483, 0.5035]]
    A V        = [[3.0000, 4.0000],[3.4067, 4.4067],[3.5105, 4.5105]]

Row 1 by hand: `exp(0.7071) = 2.028`, `exp(0) = 1`, sum `5.056`; weights `(0.4011, 0.1978, 0.4011)`; output `0.4011·(1,2) + 0.1978·(3,4) + 0.4011·(5,6) = (3.000, 4.000)`. Hours 1 and 3 share the weight because they match query 1 equally well, and row 3 puts the most weight on hour 3 because its key matches its own query best.

## 3. Why divide by √d_k (numerical justification)
If the entries of `q` and `k` are independent with mean 0 and variance 1, then `q·k = Σ_{m=1}^{d_k} q_m k_m` is a sum of `d_k` terms with variance 1, so `Var(q·k) = d_k` and the standard deviation is `√d_k`. Without the divisor, wide models get huge scores. Softmax of huge scores is almost one-hot, and the softmax Jacobian `diag(p) − ppᵀ` is then almost zero, so almost no gradient reaches `W_Q` and `W_K` (saturation). Dividing by `√d_k` restores unit variance at every width.

Measured over 48 keys (our window), 300 random queries, seed 0:

| d_k | score std raw | score std scaled | largest weight raw | largest weight scaled | gradient size raw | gradient size scaled |
|---|---|---|---|---|---|---|
| 4 | 1.98 | 0.99 | 0.30 | 0.13 | 0.27 | 0.20 |
| 64 | 7.95 | 0.99 | 0.80 | 0.12 | 0.21 | 0.20 |
| 512 | 22.57 | 1.00 | 0.94 | 0.13 | 0.08 | 0.21 |

At `d_k = 512` the unscaled row is 94% one-hot and its gradient is about 2.6 times smaller; the scaled row stays spread out (0.13) with a constant gradient. "Gradient size" is the Frobenius norm of the softmax Jacobian. (Our model uses `d_k = 32`; the UI table also includes 32 and 128.)

## 4. Comparison with the recurrent step

| | LSTM step | Scaled-dot-product attention |
|---|---|---|
| Core operation | `h_t = f(h_{t-1}, x_t)` with four gates | `softmax(QKᵀ/√d_k)V` over all pairs |
| Path from hour 1 to the output | 47 sequential steps | 1 step |
| Parallel over time | No (step t needs step t-1) | Yes (one matrix multiply) |
| Order information | Implicit in the update order | Must be added (positional encoding) |
| Cost per window | O(T·d²) | O(T²·d) |
| Parameters here (d = 32) | 4,513 | 3,233 |
| Built-in explanation | None (opaque hidden state) | The 48×48 weight matrix A |
