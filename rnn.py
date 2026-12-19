import numpy as np

# initialise parameters
def init_params(dx, dh, dy, rng):
    # x  : (T, dx)
    # h  : (T, dh)
    # y  : (T, dy)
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
    T = x.shape[0]
    dh = params['Wh'].shape[1]
    dy = params['Wy'].shape[0]
    # initialise h : (T+1, dh)
    h = np.zeros((T+1, dh))
    # initialise y : (T, dy)
    y_hat = np.zeros((T, dy))
    # forward pass
    for t in range(1, T+1):
        # compute hidden states
        h[t] = np.tanh(params['Wh'] @ h[t-1] + params['Wx'] @ x[t-1] + params['b'])
        # compute outputs
        y_hat[t-1] = params['Wy'] @ h[t]
    return h, y_hat

# mse loss
def loss(y_hat, y):
    return 1/2 * np.sum((y_hat - y) ** 2)