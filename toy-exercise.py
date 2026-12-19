import marimo

__generated_with = "0.25.2"
app = marimo.App()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## A toy exercise
    """)
    return


@app.cell
def _():
    import numpy as np, matplotlib.pyplot as plt, marimo as mo

    return mo, np, plt


@app.cell
def _(np):
    # forward pass
    # output is id(h)
    def forward(W, U, x):
        h = np.array([0]) # h includes h0 = 0
        for xt in x:
            h = np.append(h, W*h[-1]+U*xt)
        return h

    return (forward,)


@app.cell
def _(np):
    # loss
    def loss(h, y):
        return 1/2 * np.sum((h[1:] - y)**2)

    return (loss,)


@app.cell
def _(forward, loss):
    # toy data (rule is y = x + 1)
    W, U = 0.5, 1
    data = range(1,5)
    x, y = data[0: 3], data[1:4]
    h = forward(W,U,x)
    l = loss(h,y)
    print('h: ', h, 'loss: ', l)
    return U, W, h, x, y


@app.cell
def _(np):
    # backward pass
    def backward(W, U, x, h, y):
        g = np.zeros_like(h)
        for i in range(len(g)-1, 0, -1):
            g[i-1] = (h[i] - y[i-1]) + W * g[i]
        dw = np.sum(h[:-1] * g[:-1])
        du = np.sum(x * g[:-1])
        return dw, du

    return (backward,)


@app.cell
def _(forward, loss):
    # grad check
    def grad_check(W, U, x, y, eps=1e-5):
        lw = (loss(forward(W+eps, U,x),y) - loss(forward(W-eps, U, x), y)) / (2*eps)
        lu = (loss(forward(W, U+eps,x),y) - loss(forward(W, U-eps, x), y)) / (2*eps)
        return lw, lu

    return (grad_check,)


@app.cell
def _(U, W, backward, grad_check, h, np, x, y):
    # compare backward with grad check
    b = np.array(backward(W,U,x,h,y))
    g = np.array(grad_check(W,U,x,y))
    d = b-g
    print('backward: ', b, 'grad_check: ', g, 'difference: ', d)
    return


@app.cell
def _(U, W, backward, forward, loss, np, x, y):
    # training loop
    def train(W, U, x, y, lr=0.01, steps=1000):
        losses = np.array([])
        for step in range(steps):
            # forward pass
            h = forward(W,U,x)
            # loss
            l = loss(h, y)
            if step % 100 == 0:
                print('step: ', step, 'loss: ', l)
            losses = np.append(losses, l)
            # backward pass
            dw, du = backward(W,U,x,h,y)
            W, U = W - lr * dw, U - lr * du
        return W, U, losses
    losses_per_lr = {0.001: 0, 0.01: 0, 0.1: 0, 0.2: 0}
    for lr in losses_per_lr.keys():
        _,_,losses_per_lr[lr] = train(W,U,x,y,lr=lr)
    return (losses_per_lr,)


@app.cell
def _(losses_per_lr, plt):
    # plot different learning rules
    for _lr, _losses in losses_per_lr.items():
        plt.plot(_losses, label=f'lr={_lr}')
    plt.yscale('log')
    plt.ylim(0.04, 10)
    plt.xlabel('step')
    plt.ylabel('loss')
    plt.legend()
    plt.gca()
    return


@app.cell
def _(np):
    # small test of rnn.py
    import rnn
    # shape test
    _rng = np.random.default_rng(0)
    _dx, _dy, _dh, _T = 3, 3, 5, 7
    _x = _rng.normal(0,1,(_T, _dx))
    _params = rnn.init_params(_dx,_dh,_dy,_rng)
    _h, _y_hat = rnn.forward(_params, _x)
    print(_h.shape, _y_hat.shape)

    # result test
    _params = {'Wh': np.array([[0.5]]), 'Wx': np.array([[0.001]]), 'Wy': np.array([[1000]]), 'b': np.array([0])}
    _x = [[1],[2],[3]]
    print(rnn.forward(_params, _x))
    return


if __name__ == "__main__":
    app.run()
