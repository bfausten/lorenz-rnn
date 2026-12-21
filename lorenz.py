import marimo

__generated_with = "0.25.2"
app = marimo.App()


@app.cell
def _():
    import numpy as np, matplotlib.pyplot as plt, marimo as mo, rnn

    return np, plt, rnn


@app.cell
def _(np):
    # lorenz system
    # sigma = 10, rho = 28, beta = 8/3
    SIGMA, RHO, BETA = 10, 28, 8/3

    # dynamical system
    def lorenz_rhs(state):
        x,y,z = state
        return np.array([SIGMA*(y-x), x*(RHO-z)-y, x*y-BETA*z])

    # 4th-order runge-kutta step
    def lorenz_data(initial_condition, dt=0.01, steps=10000):
        trajectory = np.zeros((steps+1, 3))
        trajectory[0] = initial_condition
        for step in range(steps):
            k1 = lorenz_rhs(trajectory[step])
            k2 = lorenz_rhs(trajectory[step] + dt/2 * k1)
            k3 = lorenz_rhs(trajectory[step] + dt/2 * k2)
            k4 = lorenz_rhs(trajectory[step] + dt * k3)
            trajectory[step+1] = trajectory[step] + dt/6 * (k1 + 2*k2 + 2*k3 + k4)
        return trajectory

    # normalise over time
    def normalise(trajectory):
        mean = trajectory.mean(axis=0)
        std = trajectory.std(axis=0)
        trajectory = (trajectory - mean) / std
        return trajectory, mean, std

    return lorenz_data, normalise


@app.cell
def _(lorenz_data, normalise):
    # data: lorenz system (10000 steps)
    initial_condition = [1,1,1]
    data = lorenz_data(initial_condition)
    data = data[1000:] # focus on attractor dynamics
    data, mean, std = normalise(data)
    return (data,)


@app.cell
def _(data, plt):
    ax = plt.figure().add_subplot(projection='3d')
    ax.plot(data[:, 0], data[:, 1], data[:, 2], lw=0.5)
    ax
    return


@app.cell
def _(data):
    # split data
    train_data = data[:8000]
    test_data  = data[8000:]
    return test_data, train_data


@app.cell
def _(np):
    # cut data into chunks for training (y_t = x_t+1)
    def prepare_data(train_data, T):
        N = (len(train_data) - 1) // T
        chunks = np.stack([train_data[i*T : i*T + T + 1] for i in range(N)])
        x = chunks[:, :-1]
        y = chunks[:, 1:]
        return x, y

    return (prepare_data,)


@app.cell
def _(np, prepare_data, train_data):
    # training chunks of length T
    T = 50
    x_train, y_train = prepare_data(train_data, T)
    # checks
    print(x_train.shape, y_train.shape)
    print(np.array_equal(y_train[0, 0], x_train[0, 1]))
    print(np.array_equal(y_train[0, -1], x_train[1, 0]))
    return x_train, y_train


@app.cell
def _(np, rnn):
    # training loop: mini-batches, mean loss, gradient clipping, adam
    def train(params, x_train, y_train, rng, lr=3e-3, lr_end=3e-5, steps=10000, B=32, clip=1.0):
        N, T, _ = x_train.shape
        state = rnn.adam_init(params)
        losses = np.zeros(steps)
        for i in range(1, steps+1):
            # random mini-batch of B chunks
            idx = rng.choice(N, B, replace=False)
            x, y = x_train[idx], y_train[idx]
            # forward and backward, as a mean over all B*T predictions
            h, y_hat = rnn.forward(params, x)
            losses[i-1] = rnn.loss(y_hat, y) / (B*T)
            grads = rnn.backward(params, x, h, y_hat, y)
            grads = {k: g / (B*T) for k, g in grads.items()}
            # clipping: if the total norm is above clip, scale all gradients down together (claude)
            norm = np.sqrt(sum(np.sum(g**2) for g in grads.values()))
            if norm > clip:
                grads = {k: g * clip / norm for k, g in grads.items()}
            # learning rate shrinks exponentially from lr to lr_end (claude)
            lr_i = lr * (lr_end / lr) ** (i / steps)
            # i starts at 1 for the bias correction in adam (claude)
            rnn.adam_step(params, grads, state, lr_i, i)
        return params, losses

    return (train,)


@app.cell
def _(np, rnn, train, x_train, y_train):
    # training (about 15 s)
    _rng = np.random.default_rng(0)
    params = rnn.init_params(3, 32, 3, _rng) # dh=32
    params, losses = train(params, x_train, y_train, _rng) # trained parameters
    return losses, params


@app.cell
def _(losses, plt):
    # training loss
    plt.figure()
    plt.plot(losses)
    plt.yscale('log')
    plt.xlabel('iteration')
    plt.ylabel('training loss (mean over B*T)')
    plt.gca()
    return


@app.cell
def _(np, params, rnn, test_data):
    # one-step error on the test stretch: the rnn always gets the true state as input
    _, _y_hat = rnn.forward(params, test_data[None, :-1])
    rmse_rnn = np.sqrt(np.mean((_y_hat[0] - test_data[1:])**2))
    # baseline: predict no change, x_t+1 = x_t
    rmse_still = np.sqrt(np.mean((test_data[:-1] - test_data[1:])**2))
    print(f'one-step RMSE on test data: rnn {rmse_rnn:.4f}, no change {rmse_still:.4f}')
    return


@app.cell
def _(np, params, rnn, test_data):
    # closed loop rnn for generating
    # warm up on the first 100 true states of test_data, then let the rnn run freely
    n_warm, n_free = 100, 900
    h_free, y_free = rnn.closed_loop(params, test_data[:n_warm], n_free)
    y_true = test_data[n_warm:n_warm+n_free]
    # tracking time: first step where the error is above 0.5 (the attractor has std 1)
    _err = np.linalg.norm(y_free - y_true, axis=1)
    k_track = int(np.argmax(_err > 0.5)) if np.any(_err > 0.5) else n_free
    print(f'tracks the truth for {k_track} steps = {k_track*0.01:.2f} time units = {k_track*0.01*0.9:.1f} Lyapunov times')
    return h_free, k_track, y_free, y_true


@app.cell
def _(k_track, plt, y_free, y_true):
    # attractors of truth and free run, and x(t) for the first 600 steps (claude)
    _fig = plt.figure(figsize=(12, 4))
    _ax = _fig.add_subplot(1, 3, 1, projection='3d')
    _ax.plot(y_true[:, 0], y_true[:, 1], y_true[:, 2], lw=0.4)
    _ax.set_title('truth')
    _ax = _fig.add_subplot(1, 3, 2, projection='3d')
    _ax.plot(y_free[:, 0], y_free[:, 1], y_free[:, 2], lw=0.4, color='C1')
    _ax.set_title('rnn, free run')
    _ax = _fig.add_subplot(1, 3, 3)
    _ax.plot(y_true[:600, 0], label='truth')
    _ax.plot(y_free[:600, 0], label='rnn, free run')
    _ax.axvline(k_track, color='gray', ls='--')
    _ax.set_xlabel('steps after warm-up')
    _ax.set_ylabel('x (normalised)')
    _ax.legend()
    _fig.tight_layout()
    _fig
    return


@app.cell
def _(h_free, np, params, rnn):
    # jacobian products along the free run
    # log_norms[T] = log ||d h_T / d h_0||, the product J_T-1 ... J_0 built up one step at a time
    _M = np.eye(h_free.shape[1])
    log_norms = np.zeros(len(h_free))
    for _t in range(len(h_free) - 1):
        _M = rnn.closed_loop_jacobian(params, h_free[_t+1]) @ _M
        # rescale to norm 1 and add up the logs of the factors:
        # gives the same numbers as the plain product, but cannot overflow on long runs (claude)
        _n = np.linalg.norm(_M, 2)
        log_norms[_t+1] = log_norms[_t] + np.log(_n)
        _M = _M / _n
    # slope of a straight-line fit = largest lyapunov exponent per step
    lam, lam_offset = np.polyfit(np.arange(len(log_norms)), log_norms, 1)
    print(f'lambda_max: rnn {lam:.4f} per step = {lam/0.01:.2f} per time unit, lorenz 0.0091 per step = 0.91 per time unit')
    return lam, lam_offset, log_norms


@app.cell
def _(lam, lam_offset, log_norms, np, plt):
    # log norm of the jacobian product against T, with the fitted line and the lorenz slope
    _T = np.arange(len(log_norms))
    plt.figure()
    plt.plot(_T, log_norms, label='rnn: log ||dh_T / dh_0||')
    plt.plot(_T, lam * _T + lam_offset, '--', label=f'fit: slope {lam:.4f}')
    plt.plot(_T, 0.0091 * _T, ':', color='gray', label='lorenz: slope 0.0091')
    plt.xlabel('T (steps)')
    plt.ylabel('log norm')
    plt.legend()
    plt.gca()
    return


if __name__ == "__main__":
    app.run()
