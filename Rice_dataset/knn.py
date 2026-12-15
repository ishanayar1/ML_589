import numpy as np
from neural_network import macro_scores


def normalize(X_train, X_test):
    min_d = X_train.min(axis=0)
    max_d = X_train.max(axis=0)

    X_train_norm= (X_train - min_d)/(max_d - min_d)
    X_test_norm = (X_test - min_d)/(max_d - min_d)

    return X_train_norm, X_test_norm


def knn(X_train, Y_train, X, K):
    distance = np.sqrt(np.sum((X_train - X)**2, axis=1))

    closest = np.argsort(distance)[:K]

    near_point = Y_train[closest]
    if np.sum(near_point == 1) > np.sum(near_point == 0):
        return 1
    else:
        return 0


def cross_val(X, Y, folds, K):
    accs = []
    f1s = []
    f1s_pos = []
    for i in range(len(folds)):
        test_rows = folds[i]
        train_rows = []
        for j in range(len(folds)):
            if j != i:
                train_rows = train_rows + folds[j]
        X_train, X_test = normalize(X[train_rows], X[test_rows])
        Y_train = Y[train_rows]
        Y_pred = []
        for x in X_test:
            Y_pred.append(knn(X_train, Y_train, x, K))
        acc, f1, f1_pos = macro_scores(Y[test_rows], Y_pred)
        accs.append(acc)
        f1s.append(f1)
        f1s_pos.append(f1_pos)
    return (np.mean(accs), np.std(accs, ddof=1), np.mean(f1s), np.std(f1s, ddof=1),
            np.mean(f1s_pos), np.std(f1s_pos, ddof=1))
