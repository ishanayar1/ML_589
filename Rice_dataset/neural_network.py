import numpy as np
import multiprocessing


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def forward(thetas, x):
    zs = []
    acts = []
    a = np.append(1, x)
    acts.append(a)
    for k in range(len(thetas)):
        z = np.dot(thetas[k], a)
        a = sigmoid(z)
        if k < len(thetas) - 1:
            a = np.append(1, a)
        zs.append(z)
        acts.append(a)
    return zs, acts


def cost(thetas, X, Y, lam, show):
    n = len(X)
    J = 0
    for i in range(n):
        zs, acts = forward(thetas, X[i])
        f = acts[-1]
        f = np.clip(f, 1e-10, 1 - 1e-10)
        Ji = np.sum(-Y[i] * np.log(f) - (1 - Y[i]) * np.log(1 - f))
        J = J + Ji
        if show:
            print("Instance", i + 1)
            print("  a1:", acts[0])
            for k in range(len(zs)):
                print("  z" + str(k + 2) + ":", zs[k])
                print("  a" + str(k + 2) + ":", acts[k + 1])
            print("  f(x):", acts[-1])
            print("  y:", Y[i])
            print("  J of this instance:", Ji)
    J = J / n
    S = 0
    for t in thetas:
        S = S + np.sum(t[:, 1:] ** 2)
    S = lam / (2 * n) * S
    if show:
        print("Final regularized J", J + S)
    return J + S


def gradients(thetas, X, Y, lam, show):
    n = len(X)
    D = []
    for t in thetas:
        D.append(np.zeros(t.shape))
    for i in range(n):
        zs, acts = forward(thetas, X[i])
        deltas = []
        delta = acts[-1] - Y[i]
        deltas.append(delta)
        for k in range(len(thetas) - 1, 0, -1):
            delta = np.dot(thetas[k].T, delta) * acts[k] * (1 - acts[k])
            delta = delta[1:]
            deltas.append(delta)
        deltas.reverse()
        for k in range(len(thetas)):
            D[k] = D[k] + np.outer(deltas[k], acts[k])
        if show:
            print("Instance", i + 1)
            for k in range(len(deltas) - 1, -1, -1):
                print("  delta" + str(k + 2) + ":", deltas[k])
            for k in range(len(thetas) - 1, -1, -1):
                print("  Gradients of Theta" + str(k + 1) + " for this instance:")
                print(np.outer(deltas[k], acts[k]))
    for k in range(len(thetas)):
        P = lam * thetas[k]
        P[:, 0] = 0
        D[k] = (D[k] + P) / n
    if show:
        print("Final regularized gradients:")
        for k in range(len(thetas)):
            print("  Theta" + str(k + 1) + ":")
            print(D[k])
    return D


def init_weights(layers):
    thetas = []
    for k in range(len(layers) - 1):
        thetas.append(np.random.uniform(-1, 1, (layers[k + 1], layers[k] + 1)))
    return thetas


def train(X, Y, layers, lam, alpha, iters):
    thetas = init_weights(layers)
    for it in range(iters):
        D = gradients(thetas, X, Y, lam, False)
        for k in range(len(thetas)):
            thetas[k] = thetas[k] - alpha * D[k]
    return thetas


def predict(thetas, x):
    zs, acts = forward(thetas, x)
    if acts[-1][0] > 0.5:
        return 1
    return 0


def encode(X, types):
    cols = []
    num = []
    for v in range(len(types)):
        if types[v] == "num":
            cols.append(X[:, v].astype(float))
            num.append(True)
        else:
            for val in np.unique(X[:, v]):
                cols.append((X[:, v] == val).astype(float))
                num.append(False)
    return np.array(cols).T, num


def normalize(Xtr, Xte, num):
    Xtr = Xtr.copy()
    Xte = Xte.copy()
    for v in range(len(num)):
        if num[v]:
            mn = np.min(Xtr[:, v])
            mx = np.max(Xtr[:, v])
            if mx > mn:
                Xtr[:, v] = (Xtr[:, v] - mn) / (mx - mn)
                Xte[:, v] = (Xte[:, v] - mn) / (mx - mn)
    return Xtr, Xte


def make_folds(Y, k):
    folds = []
    for i in range(k):
        folds.append([])
    for c in np.unique(Y):
        rows = np.where(Y == c)[0]
        np.random.shuffle(rows)
        for i in range(len(rows)):
            folds[i % k].append(rows[i])
    return folds


def scores(ytrue, ypred, pos):
    tp = 0
    fp = 0
    fn = 0
    tn = 0
    for i in range(len(ytrue)):
        if ytrue[i] == pos and ypred[i] == pos:
            tp += 1
        elif ytrue[i] != pos and ypred[i] == pos:
            fp += 1
        elif ytrue[i] == pos and ypred[i] != pos:
            fn += 1
        else:
            tn += 1
    acc = (tp + tn) / (tp + fp + fn + tn)
    if tp == 0:
        return acc, 0, 0, 0
    prec = tp / (tp + fp)
    rec = tp / (tp + fn)
    f1 = 2 * prec * rec / (prec + rec)
    return acc, prec, rec, f1


def macro_scores(ytrue, ypred):
    f1s = []
    for c in np.unique(ytrue):
        acc, prec, rec, f1 = scores(ytrue, ypred, c)
        f1s.append(f1)
    acc, prec, rec, f1_pos = scores(ytrue, ypred, 1)
    return acc, np.mean(f1s), f1_pos


def cross_val(X, Y, num, folds, layers, lam, alpha, iters):
    accs = []
    f1s = []
    f1s_pos = []
    for i in range(len(folds)):
        test_rows = folds[i]
        train_rows = []
        for j in range(len(folds)):
            if j != i:
                train_rows = train_rows + folds[j]
        Xtr, Xte = normalize(X[train_rows], X[test_rows], num)
        Ytr = Y[train_rows].reshape(len(train_rows), 1)
        thetas = train(Xtr, Ytr, layers, lam, alpha, iters)
        Y_pred = []
        for x in Xte:
            Y_pred.append(predict(thetas, x))
        acc, f1, f1_pos = macro_scores(Y[test_rows], Y_pred)
        accs.append(acc)
        f1s.append(f1)
        f1s_pos.append(f1_pos)
    return (np.mean(accs), np.std(accs, ddof=1), np.mean(f1s), np.std(f1s, ddof=1),
            np.mean(f1s_pos), np.std(f1s_pos, ddof=1))


def run_one(task):
    X, Y, num, folds, hid, lam, alpha, iters, seed = task
    np.random.seed(seed)
    layers = [X.shape[1]] + hid + [1]
    return cross_val(X, Y, num, folds, layers, lam, alpha, iters)


def run_configs(X, Y, num, folds, archs, lams, alpha, iters, procs, seed):
    tasks = []
    for hid in archs:
        for lam in lams:
            tasks.append((X, Y, num, folds, hid, lam, alpha, iters, seed + len(tasks)))
    results = []
    with multiprocessing.Pool(procs) as pool:
        i = 0
        for res in pool.imap(run_one, tasks):
            hid = tasks[i][4]
            lam = tasks[i][5]
            acc, acc_std, f1, f1_std, f1_pos, f1_pos_std = res
            row = [hid, lam, acc, acc_std, f1, f1_std, f1_pos, f1_pos_std]
            results.append(row)
            print("hidden layers:", hid, "  lambda:", lam, "  accuracy:", acc, "  std:", acc_std, "  F1:", f1, "  std:", f1_std,
                  "  simple F1:", f1_pos, "  std:", f1_pos_std)
            i = i + 1
    return results


def best_config(results):
    best = 0
    for i in range(len(results)):
        if results[i][4] > results[best][4]:
            best = i
    print("best: hidden layers:", results[best][0], "  lambda:", results[best][1],
          "  accuracy:", results[best][2], "  F1:", results[best][4])
    return results[best]


def lc_one(task):
    Xtr, Ytr, Xte, Yte, rows, layers, lam, alpha, iters, seed = task
    np.random.seed(seed)
    thetas = train(Xtr[rows], Ytr[rows], layers, lam, alpha, iters)
    return cost(thetas, Xte, Yte, 0, False)


def learning_curve(X, Y, num, folds, layers, lam, alpha, iters, sizes, repeats, procs, seed):
    test_rows = folds[0]
    train_rows = []
    for j in range(1, len(folds)):
        train_rows = train_rows + folds[j]
    Xtr, Xte = normalize(X[train_rows], X[test_rows], num)
    Ytr = Y[train_rows].reshape(len(train_rows), 1)
    Yte = Y[test_rows].reshape(len(test_rows), 1)
    tasks = []
    for s in sizes:
        for r in range(repeats):
            order = np.arange(len(train_rows))
            np.random.shuffle(order)
            rows = order[:s]
            tasks.append((Xtr, Ytr, Xte, Yte, rows, layers, lam, alpha, iters, seed + len(tasks)))
    means = []
    stds = []
    Js = []
    with multiprocessing.Pool(procs) as pool:
        i = 0
        for J in pool.imap(lc_one, tasks):
            Js.append(J)
            if len(Js) == repeats:
                s = sizes[i]
                means.append(np.mean(Js))
                stds.append(np.std(Js, ddof=1))
                print("training examples:", s, "  J on test set:", np.mean(Js), "  std:", np.std(Js, ddof=1))
                Js = []
                i = i + 1
    return means, stds
