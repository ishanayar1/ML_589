import numpy as np
import multiprocessing
from neural_network import macro_scores


def info_gain(X_col, Y):
    info = 0
    for i in np.unique(X_col):
        iv = Y[X_col == i]
        info = info + len(iv) / len(Y) * entropy(iv)
    return entropy(Y) - info


def entropy(Y):
    t = 0
    for e in np.unique(Y):
        p = np.sum(Y == e) / len(Y)
        t = t - p * np.log2(p)
    return t


def maj(Y):
    classes, counts = np.unique(Y, return_counts = True)
    return classes[np.argmax(counts)]


def decision_tree(X,Y,attribute_values,types,values,m,min_size):
    if len(np.unique(Y))==1:
        return Y[0]

    if len(attribute_values) == 0:
        return maj(Y)

    if len(Y) < min_size:
        return maj(Y)

    if len(attribute_values) > m:
        pick = np.random.choice(attribute_values, m, replace=False)
    else:
        pick = attribute_values

    gain = []
    for v in pick:
        if types[v] == "num":
            gain.append(info_gain_num(X[:,v].astype(float),Y))
        else:
            gain.append(info_gain(X[:,v],Y))
    largest_gain = pick[np.argmax(gain)]

    if max(gain) <= 0:
        return maj(Y)

    leftover = []
    for v in attribute_values:
        if v != largest_gain or types[v] == "num":
            leftover.append(v)

    if types[largest_gain] == "num":
        col = X[:, largest_gain].astype(float)
        t = np.mean(col)
        left = col <= t
        right = col > t
        node = {"attribute_values":largest_gain,"threshold":t,"branches":{}}
        node["branches"]["<="] = decision_tree(X[left], Y[left], leftover, types, values, m, min_size)
        node["branches"][">"] = decision_tree(X[right], Y[right], leftover, types, values, m, min_size)
        return node

    node = {"attribute_values":largest_gain,"branches":{}}
    for v in values[largest_gain]:
        rows = X[:, largest_gain] == v
        if np.sum(rows) == 0:
            node["branches"][v] = maj(Y)
        else:
            node["branches"][v] = decision_tree(X[rows], Y[rows], leftover, types, values, m, min_size)
    return node


def predict(tree, X):
    while isinstance(tree, dict):
        if "threshold" in tree:
            if float(X[tree["attribute_values"]]) <= tree["threshold"]:
                tree = tree["branches"]["<="]
            else:
                tree = tree["branches"][">"]
        else:
            tree = tree["branches"][X[tree["attribute_values"]]]
    return tree


def info_gain_num(X_col, Y):
    t = np.mean(X_col)
    left = Y[X_col <= t]
    right = Y[X_col > t]
    info = len(left) / len(Y) * entropy(left) + len(right) / len(Y) * entropy(right)
    return entropy(Y) - info


def forest(X, Y, types, values, ntree, m, min_size):
    trees = []
    for i in range(ntree):
        rows = np.random.randint(0, len(Y), len(Y))
        tree = decision_tree(X[rows], Y[rows], list(range(X.shape[1])), types, values, m, min_size)
        trees.append(tree)
    return trees


def vote(trees, x):
    votes = []
    for tree in trees:
        votes.append(predict(tree, x))
    return maj(np.array(votes))


def cross_val(X, Y, types, values, folds, ntree, m, min_size):
    accs = []
    f1s = []
    f1s_pos = []
    for i in range(len(folds)):
        test_rows = folds[i]
        train_rows = []
        for j in range(len(folds)):
            if j != i:
                train_rows = train_rows + folds[j]
        trees = forest(X[train_rows], Y[train_rows], types, values, ntree, m, min_size)
        Y_pred = []
        for r in test_rows:
            Y_pred.append(vote(trees, X[r]))
        acc, f1, f1_pos = macro_scores(Y[test_rows], Y_pred)
        accs.append(acc)
        f1s.append(f1)
        f1s_pos.append(f1_pos)
    return (np.mean(accs), np.std(accs, ddof=1), np.mean(f1s), np.std(f1s, ddof=1),
            np.mean(f1s_pos), np.std(f1s_pos, ddof=1))


def run_one(task):
    X, Y, types, values, folds, ntree, m, min_size, seed = task
    np.random.seed(seed)
    return cross_val(X, Y, types, values, folds, ntree, m, min_size)


def run_settings(X, Y, types, values, folds, settings, procs, seed):
    tasks = []
    for st in settings:
        tasks.append((X, Y, types, values, folds, st[0], st[1], st[2], seed + len(tasks)))
    out = []
    with multiprocessing.Pool(procs) as pool:
        i = 0
        for res in pool.imap(run_one, tasks):
            acc, acc_std, f1, f1_std, f1_pos, f1_pos_std = res
            out.append([acc, acc_std, f1, f1_std, f1_pos, f1_pos_std])
            print("ntree:", settings[i][0], "  m:", settings[i][1], "  min_size:", settings[i][2],
                  "  accuracy:", acc, "  std:", acc_std, "  F1:", f1, "  std:", f1_std,
                  "  simple F1:", f1_pos, "  std:", f1_pos_std)
            i = i + 1
    return out
