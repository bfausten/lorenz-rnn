import numpy as np

# initialise parameters
def init_params(dx, dh, dy, rng):
    # x  : (B, T, dx)    B chunks of length T
    # h  : (B, T+1, dh)  includes h0 = 0
    # y  : (B, T, dy)
    # Wx : (dh, dx)
    # Wh : (dh, dh)
    # Wy : (dy, dh)
    Wx = 0.1 * rng.normal(0,1,(dh, dx))
    Wh = 0.1 * rng.normal(0,1,(dh, dh))
    Wy = 0.1 * rng.normal(0,1,(dy, dh))
    b  = np.zeros((dh,))
    return {'Wx': Wx, 'Wh': Wh, 'Wy': Wy, 'b': b}

# forward pass
def forward(params, x):
    # get shapes for h and y
    B, T, _ = x.shape
    dh = params['Wh'].shape[1]
    dy = params['Wy'].shape[0]
    # initialise h : (B, T+1, dh)
    h = np.zeros((B, T+1, dh))
    # initialise y : (B, T, dy)
    y_hat = np.zeros((B, T, dy))
    # forward pass, all B chunks at once
    # each row of h[:, t] is one chunk
    for t in range(1, T+1):
        # compute hidden states
        h[:, t] = np.tanh(h[:, t-1] @ params['Wh'].T + x[:, t-1] @ params['Wx'].T + params['b'])
        # compute outputs
        y_hat[:, t-1] = h[:, t] @ params['Wy'].T
    return h, y_hat

# mse loss
def loss(y_hat, y):
    return 1/2 * np.sum((y_hat - y) ** 2)

# bptt
def backward(params, x, h, y_hat, y):
    # initialise with 0s
    g   = np.zeros_like(h)
    d   = np.zeros_like(h)
    dWx = np.zeros_like(params['Wx'])
    dWh = np.zeros_like(params['Wh'])
    dWy = np.zeros_like(params['Wy'])
    db  = np.zeros_like(params['b'])
    e   = y_hat - y
    T = x.shape[1]
    for t in range(T, 0, -1):
        g[:, t-1] = e[:, t-1] @ params['Wy'] + d[:, t] @ params['Wh']
        d[:, t-1] = g[:, t-1] * (1 - h[:, t]**2)
        dWx += d[:, t-1].T @ x[:, t-1]
        dWh += d[:, t-1].T @ h[:, t-1]
        dWy += e[:, t-1].T @ h[:, t]
        db  += d[:, t-1].sum(axis=0)
    return {'Wx': dWx, 'Wh': dWh, 'Wy': dWy, 'b': db}

# adam optimiser (by claude)
def adam_init(params):
    # running averages of the gradient (m) and of the squared gradient (v), one per weight
    return {'m': {k: np.zeros_like(p) for k, p in params.items()},
            'v': {k: np.zeros_like(p) for k, p in params.items()}}

def adam_step(params, grads, state, lr, i, beta1=0.9, beta2=0.999, eps=1e-8):
    # updates params and state in place; i counts the steps, starting at 1
    for k in params:
        state['m'][k] = beta1 * state['m'][k] + (1 - beta1) * grads[k]
        state['v'][k] = beta2 * state['v'][k] + (1 - beta2) * grads[k]**2
        # m and v start at 0, so early on they are too small: divide that out
        m_hat = state['m'][k] / (1 - beta1**i)
        v_hat = state['v'][k] / (1 - beta2**i)
        # each entry takes a step of about size lr, in the direction of its averaged gradient
        params[k] -= lr * m_hat / (np.sqrt(v_hat) + eps)


# one rnn step, for a single state (dh,) or a batch (B, dh)
def step(params, h, x):
    h = np.tanh(h @ params['Wh'].T + x @ params['Wx'].T + params['b'])
    y_hat = h @ params['Wy'].T
    return h, y_hat

# closed loop rnn
def closed_loop(params, x_warm, n_steps):
    # warm-up on the true states x_warm (W, dx), so that h carries the right memory
    h, y_hat = forward(params, x_warm[None])
    h, y = h[0, -1], y_hat[0, -1]  # last hidden state, and its prediction of the next true state
    # free run: ys[t] is the prediction for x_warm's continuation at step t, hs[t] the state behind it
    hs = np.zeros((n_steps, len(h)))
    ys = np.zeros((n_steps, len(y)))
    for t in range(n_steps):
        hs[t], ys[t] = h, y
        h, y = step(params, h, y)
    return hs, ys

# jacobian of one closed-loop step h_t -> h_t+1, given h_t+1
def closed_loop_jacobian(params, h_next):
    # in the closed loop the input is y_t = Wy h_t, so h_t+1 = tanh((Wh + Wx Wy) h_t + b)
    # chain rule: diag(1 - h_t+1^2) (Wh + Wx Wy); [:, None] scales row i by entry i, like diag
    return (1 - h_next**2)[:, None] * (params['Wh'] + params['Wx'] @ params['Wy'])
