from sklearn.preprocessing import MinMaxScaler

from neural_network import calculate_results, stratified_k_fold
import numpy as np

def euclidean_distance(X_test,X_train):
    dists = np.zeros((X_test.shape[0], X_train.shape[0]))
    for i in range(X_test.shape[0]):
      for j in range(X_train.shape[0]):
        distance = np.sqrt(np.sum((X_test[i]-X_train[j])**2))
        dists[i][j]= distance
    return dists


def predict_label(y_train,k,distance):
    num_test = distance.shape[0]
    y_pred= np.zeros(num_test)
    for i in range(num_test):
        k_closest_points = np.argsort(distance[i])[:k]
        closest_y= y_train[k_closest_points]
        
        label_vote_map= {}
        for label in closest_y:
            if label in label_vote_map:
                label_vote_map[label] += 1
            else:
                label_vote_map[label]= 1
        common_label= None
        maximum_count= 0 
        for label, count in label_vote_map.items():
          if count > maximum_count:
            common_label = label
            maximum_count = count
          elif count == maximum_count and (common_label is None or label < common_label):
            common_label = label
        y_pred[i]= common_label
    
    return y_pred

def evaluate_knn(X,y,k_vals,n_folds=10,normalise=True):
    X= np.asarray(X,dtype=float)
    y= np.asarray(y,dtype=int)
    folds= stratified_k_fold(X,y,n_folds)
    results=[]
    all_index=np.arange(len(y))
    for fold,val_index in enumerate(folds):
        train_index= np.setdiff1d(all_index,val_index)
        X_val,y_val= X[val_index],y[val_index]
        X_train,y_train= X[train_index],y[train_index]
        if normalise:
            scaler= MinMaxScaler()
            X_train= scaler.fit_transform(X_train)
            X_val= scaler.transform(X_val)
        distance=euclidean_distance(X_val,X_train)
        for k in k_vals:
            y_pred= predict_label(y_train,k,distance)
            accuracy,f1=calculate_results(y_pred,y_val)
            results.append({"fold": fold+1, "k": k, "accuracy": accuracy, "f1_score": f1})
    return results
