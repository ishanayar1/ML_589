import numpy as np
import random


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


def gini(Y):
    counter = 0
    for y in np.unique(Y):
        p = np.sum(Y == y) / len(Y)
        counter = counter + p**2
    return 1 - counter


def gini_index(X_col, Y):
    counter = 0
    for x in np.unique(X_col):
        y = Y[X_col == x]
        counter = counter + len(y) / len(Y) * gini(y)
    return counter


def info_gain_num(X_col, Y):
    t = np.mean(X_col)
    left = Y[X_col <= t]
    right = Y[X_col > t]
    info = len(left) / len(Y) * entropy(left) + len(right) / len(Y) * entropy(right)
    return entropy(Y) - info


def gini_num(X_col, Y):
    t = np.mean(X_col)
    left = Y[X_col <= t]
    right = Y[X_col > t]
    g = len(left) / len(Y) * gini(left) + len(right) / len(Y) * gini(right)
    return gini(Y) - g


def numerical_information_gain(value,y):
    thresholds= sorted(list(dict.fromkeys(value)))
    threshold_list=[]
    for i in range(len(thresholds)-1):
        mid= (thresholds[i]+ thresholds[i+1])/2
        threshold_list.append(mid)
    best_threshold= None
    best_info_gain= -float('inf')
    for threshold in threshold_list:
        left_thresh= value<=threshold
        right_thresh= value> threshold
        left_entropy= (sum(left_thresh)/len(y))*entropy(y[left_thresh])
        right_entropy= (sum(right_thresh)/len(y))*entropy(y[right_thresh])
        gain= entropy(y)- left_entropy- right_entropy
        if gain> best_info_gain:
            best_info_gain= gain
            best_threshold= threshold
    return best_threshold, best_info_gain


def gini_mid(value,y):
    thresholds= sorted(list(dict.fromkeys(value)))
    threshold_list=[]
    for i in range(len(thresholds)-1):
        mid= (thresholds[i]+ thresholds[i+1])/2
        threshold_list.append(mid)
    best_threshold= None
    best_gain= -float('inf')
    for threshold in threshold_list:
        left_thresh= value<=threshold
        right_thresh= value> threshold
        left_gini= (sum(left_thresh)/len(y))*gini(y[left_thresh])
        right_gini= (sum(right_thresh)/len(y))*gini(y[right_thresh])
        gain= gini(y)- left_gini- right_gini
        if gain> best_gain:
            best_gain= gain
            best_threshold= threshold
    return best_threshold, best_gain


def decision_tree(X,Y,attribute_values,types,values,m,min_size,crit,thr,pur):
    if len(np.unique(Y))==1:
        return Y[0]

    if len(attribute_values) == 0:
        return maj(Y)

    if len(Y) < min_size:
        return maj(Y)

    major = maj(Y)
    if np.sum(Y == major) / len(Y) >= pur:
        return major

    if len(attribute_values) > m:
        pick = np.random.choice(attribute_values, m, replace=False)
    else:
        pick = attribute_values

    gain = []
    cuts = []
    for v in pick:
        if types[v] == "num":
            col = X[:,v].astype(float)
            if thr == "mean":
                t = np.mean(col)
                if crit == "entropy":
                    g = info_gain_num(col,Y)
                else:
                    g = gini_num(col,Y)
            else:
                if crit == "entropy":
                    t, g = numerical_information_gain(col,Y)
                else:
                    t, g = gini_mid(col,Y)
            gain.append(g)
            cuts.append(t)
        else:
            if crit == "entropy":
                gain.append(info_gain(X[:,v],Y))
            else:
                gain.append(gini(Y) - gini_index(X[:,v],Y))
            cuts.append(0)
    best = np.argmax(gain)
    largest_gain = pick[best]

    if max(gain) <= 0:
        return maj(Y)

    leftover = []
    for v in attribute_values:
        if v != largest_gain or types[v] == "num":
            leftover.append(v)

    if types[largest_gain] == "num":
        col = X[:, largest_gain].astype(float)
        t = cuts[best]
        left = col <= t
        right = col > t
        node = {"attribute_values":largest_gain,"threshold":t,"branches":{}}
        node["branches"]["<="] = decision_tree(X[left], Y[left], leftover, types, values, m, min_size, crit, thr, pur)
        node["branches"][">"] = decision_tree(X[right], Y[right], leftover, types, values, m, min_size, crit, thr, pur)
        return node

    node = {"attribute_values":largest_gain,"branches":{}}
    for v in values[largest_gain]:
        rows = X[:, largest_gain] == v
        if np.sum(rows) == 0:
            node["branches"][v] = maj(Y)
        else:
            node["branches"][v] = decision_tree(X[rows], Y[rows], leftover, types, values, m, min_size, crit, thr, pur)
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


def accuracy(tree, X_eva, Y_eva):
    counter = 0
    for i in range(len(X_eva)):
        if predict(tree, X_eva[i]) == Y_eva[i]:
            counter = counter + 1
    return counter / len(X_eva)


def count_splits(tree):
    if not isinstance(tree, dict):
        return 0
    n = 1
    for b in tree["branches"]:
        n = n + count_splits(tree["branches"][b])
    return n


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


def k_fold(X,y,k):
    y= np.asarray(y).ravel()
    unique_classes = list(dict.fromkeys(y))
    folds= [[] for _ in range(k)]
    for label in unique_classes:
        label_index= np.where(y==label)[0].tolist()
        random.shuffle(label_index)
        for i in range(k):
            folds[i].extend(label_index[i::k])
    return folds
def stratified_k_fold(X,y,k=10):
    random.seed(42)
    folds= k_fold(X,y,k)
    return [np.asarray(fold,dtype=int) for fold in folds]


def cross_val(X, Y, types, values, folds, crit, thr, min_size, pur):
    accs = []
    f1s = []
    f1s_pos = []
    sps = []
    for i in range(len(folds)):
        test_rows = folds[i]
        train_rows = []
        for j in range(len(folds)):
            if j != i:
                train_rows = train_rows + list(folds[j])
        tree = decision_tree(X[train_rows], Y[train_rows], list(range(X.shape[1])), types, values, X.shape[1], min_size, crit, thr, pur)
        Y_pred = []
        for r in test_rows:
            Y_pred.append(predict(tree, X[r]))
        acc, f1, f1_pos = macro_scores(Y[test_rows], Y_pred)
        accs.append(acc)
        f1s.append(f1)
        f1s_pos.append(f1_pos)
        sps.append(count_splits(tree))
    return (np.mean(accs), np.std(accs, ddof=1), np.mean(f1s), np.std(f1s, ddof=1),
            np.mean(f1s_pos), np.std(f1s_pos, ddof=1), np.mean(sps))
