# lorenz-rnn

A recurrent neural network (RNN) in plain NumPy, trained with hand-written backpropagation through time (BPTT) to predict the Lorenz system.
## Files

| File | What it does |
|---|---|
| `rnn.py` | Plain Python module for a tanh RNN, $h_t=\tanh(W_h h_{t-1}+W_x x_t+b)$, $\hat y_t=W_y h_t$, on batches of shape `(B, T, d)`. It has the forward pass, BPTT, Adam, the closed loop, and the closed-loop Jacobian. |
| `toy-exercise.py` | marimo notebook. A scalar linear RNN on the data 1, 2, 3, 4, with BPTT derived by hand, gradient checks by finite differences, and gradient descent. It also checks `rnn.py` against finite differences. |
| `lorenz.py` | marimo notebook. Simulates Lorenz ($\sigma=10,\ \rho=28,\ \beta=8/3$, RK4 with $dt=0.01$) and trains the RNN for next-step prediction. It then lets the RNN run freely and estimates its largest Lyapunov exponent from Jacobian products. |

## Running it

```bash
conda env create -f environment.yml
conda activate lorenz-rnn-env
marimo edit lorenz.py                 # or toy-exercise.py
```

`python lorenz.py` runs the whole notebook as a script, in about 15 s.

## Results (`lorenz.py`, $d_h=32$)

![Truth and RNN free run](results.png)

From left to right: the true trajectory, the RNN running freely after a 100-step warm-up on real data, and $x(t)$ for both. The dashed line marks where the error first exceeds 0.5.

| | |
|---|---|
| One-step error on held-out data (RMSE, normalized units) | 0.0024, compared with 0.075 for predicting "no change" |
| Free run tracks the true trajectory for | about 220 steps, or 2 Lyapunov times |
| Free-run attractor | the butterfly, with both lobes |
| Largest Lyapunov exponent | RNN 0.0087 per step, Lorenz 0.0091 per step |

(README.md written by Claude Opus 5.5)