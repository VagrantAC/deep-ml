import numpy as np

def batch_iterator(X, y=None, batch_size=64):
    n = X.shape[0]
    result = []
    for i in range(int((n+batch_size-1) / batch_size)):
        l = i * batch_size
        r = np.min([l + batch_size, n])
        res = [X[l:r]]
        if y is not None:
            res.append(y[l:r])
        result.append(res)
    return result