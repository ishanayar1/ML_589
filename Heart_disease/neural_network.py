#!/usr/bin/env python
# coding: utf-8

# In[1]:


import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import random
import matplotlib.pyplot as plt
np.set_printoptions(precision=5)
pd.set_option("display.precision", 5)


# In[2]:


def sigmoid_function(z):
    z = np.clip(z, -30, 30)
    sigmoid= 1.0/(1.0+ np.exp(-z))
    return sigmoid


# In[3]:


def forward_propagation(x,thetas):
    x= np.atleast_2d(np.asarray(x,dtype=float))
    activation= [x]
    z_vals=[]
    a= x
    for theta in thetas:
        a_biased= np.hstack([np.ones((a.shape[0],1)),a])        
        z= np.dot(a_biased,theta.T)
        a= sigmoid_function(z)
        z_vals.append(z)
        activation.append(a) 
    return activation,z_vals


# In[4]:


def predict_probabilities(x,thetas):
    activation,z_vals= forward_propagation(x,thetas)
    return activation[-1]


# In[5]:


def cost_function(x,y,thetas):
    y= np.asarray(y,dtype=float)
    h= predict_probabilities(x,thetas)
    h= np.clip(h,1e-10,1-1e-10)
    cost= -np.sum(y*np.log(h)+(1-y)*np.log(1-h))
    return cost


# In[6]:


def regularization_cost(thetas,lambdareg,m):
    reg= sum(np.sum(np.square(theta[:,1:])) for theta in thetas)
    reg_cost= (lambdareg/(2*m))*reg
    return reg_cost


# In[7]:


def backpropagation(x,y,thetas,regularize):
    x=np.atleast_2d(np.asarray(x,dtype=float))
    y = np.asarray(y, dtype=float)
    m=x.shape[0]
    if y.ndim==0: y=y.reshape(1,1)
    elif y.ndim==1: 
        if m==1:
            y=y.reshape(1,-1)
        else:
            y=y.reshape(-1,1)
    activation,z_vals=forward_propagation(x,thetas)
    y_predict=activation[-1]
    h = np.clip(y_predict, 1e-10, 1 - 1e-10)
    cost= -np.sum(y*np.log(h)+(1-y)*np.log(1-h))/m
    reg_cost=regularization_cost(thetas,regularize,m)
    total_cost=cost+reg_cost
    gradients=[np.zeros_like(theta) for theta in thetas]
    deltas=[None]*len(thetas)
    delta= y_predict-y
    for i in reversed(range(len(thetas))):
        deltas[i]=delta
        a_prev=activation[i]
        a_prev_biased=np.hstack([np.ones((m,1)),a_prev])
        gradients[i]=(delta.T @ a_prev_biased)/m
        gradients[i][:,1:]+= (regularize/m)*thetas[i][:,1:]
        if i>0:
            delta= activation[i]*(1-activation[i])*(delta@thetas[i][:,1:])
        
    return activation,z_vals,deltas,gradients


# In[8]:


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


# In[9]:


def initialize_weights(layer_size,random_state=None):
    rng=np.random.default_rng(random_state)
    thetas=[]
    for i in range(len(layer_size)-1):
        n_in=layer_size[i]
        n_out=layer_size[i+1]
        theta=rng.uniform(-1,1,size=(n_out,n_in+1))
        thetas.append(theta)
    return thetas


# In[10]:


def train_neural_network(X_train,y_train,layer_size,reg=0.01,alpha=0.01,epochs=500,batch_size=32,random_state=42):
    X_train=np.asarray(X_train,dtype=float)
    y_train=np.asarray(y_train,dtype=float)
    if y_train.ndim==1:
        if layer_size[-1]==1:
            y_train=y_train.reshape(-1,1)
        else:
            y_train=np.eye(layer_size[-1])[y_train.astype(int)]
    ran= np.random.default_rng(random_state)
    thetas=initialize_weights(layer_size,random_state)
    n= X_train.shape[0]
    cost_history=[]
    for epoch in range(epochs):
        index=ran.permutation(n)
        X_shuffled=X_train[index]
        y_shuffled=y_train[index]
        for i in range(0,n,batch_size):
            end_idx=min(n,i+batch_size)
            X_batch=X_shuffled[i:end_idx]
            y_batch=y_shuffled[i:end_idx]
            gradients=backpropagation(x=X_batch,y=y_batch,thetas=thetas,regularize=reg)[3]
            for j in range(len(thetas)):
                thetas[j]= thetas[j]-alpha*gradients[j]
        epoch_cost= (cost_function(X_train,y_train,thetas))/n+regularization_cost(thetas,reg,n)
        cost_history.append(epoch_cost)
    return thetas,cost_history


# In[11]:


def predict(X,thetas):
    probabilities= predict_probabilities(X,thetas)
    predictions = np.argmax(probabilities, axis=1)
    return predictions


# In[12]:


def cross_entropy(X,y,thetas):
    y= np.asarray(y)
    y=np.eye(thetas[-1].shape[0])[y.astype(int)]
    return cost_function(X,y,thetas)/len(y)
    


# In[13]:


def evaluate_model(X,y,layer_size,reg=0.01,alpha=0.01,epochs=500,batch_size=32,k=10,random_state=42):
    X= np.asarray(X,dtype=float)
    y= np.asarray(y,dtype=int).ravel()
    folds= stratified_k_fold(X,y,k)
    indexes=np.arange(len(y))
    fold_row=[]
    for fold_idx, validation_idx in enumerate(folds):
        train_idx=np.setdiff1d(indexes,validation_idx)
        X_train,y_train= X[train_idx],y[train_idx]
        X_val,y_val= X[validation_idx],y[validation_idx]
        scaler= MinMaxScaler()
        X_train=scaler.fit_transform(X_train)
        X_val=scaler.transform(X_val)
        thetas,cost_hist= train_neural_network(X_train,y_train,layer_size,reg,alpha,epochs,batch_size,random_state+fold_idx)
        y_pred= predict(X_val,thetas)
        accuracy, f1= calculate_results(y_pred, y_val)
        fold_row.append({"fold": fold_idx+1,"final_train_cost": cost_hist[-1], "accuracy": accuracy, "f1_score": f1})
    return pd.DataFrame(fold_row)


# In[14]:


def summarize_cv(fold_results):
    metrics = ["accuracy", "f1_score"]
    summary = {}
    for metric in metrics:
        summary[f"mean_{metric}"] = fold_results[metric].mean()
        summary[f"std_{metric}"] = fold_results[metric].std(ddof=1)
    return summary


# In[15]:



def tune_neural_network(X,y,reg_values,alpha_values,hidden_layers_list,epochs_list,batch_size_list,k=10,random_state=42):
    results=[]
    input_size= X.shape[1]
    X = np.asarray(X)
    y = np.asarray(y).reshape(-1)
    n_classes = len(np.unique(y))
    for reg in reg_values:
        for alpha in alpha_values:
            for hidden_layers in hidden_layers_list:
                for epochs in epochs_list:
                    for batch_size in batch_size_list:
                        layer_size=[input_size,*hidden_layers,n_classes]
                        fold_results= evaluate_model(X,y,layer_size,reg,alpha,epochs,batch_size,k,random_state)
                        summary=summarize_cv(fold_results)
                        print(f"Reg: {reg}, Alpha: {alpha}, Hidden Layers: {hidden_layers}, Epochs: {epochs}, Batch Size: {batch_size} => Mean F1 Score: {summary['mean_f1_score']:.4f}")
                        results.append({
                            "lambda_reg": reg,
                            "alpha": alpha,
                            "hidden_layers": hidden_layers,
                            "epochs": epochs,
                            "batch_size": batch_size,
                            **summary
                        })
    return pd.DataFrame(results).sort_values(
        "mean_f1_score", ascending=False
    ).reset_index(drop=True)

def calculate_results(prediction, actual):
    prediction=np.asanyarray(prediction)
    actual=np.asanyarray(actual)
    accuracy= np.mean(prediction==actual)
    f1_scores= []
    for label in np.unique(actual):
        true_positive=np.sum((prediction==label) & (actual==label))
        false_positive=np.sum((prediction==label)& (actual!=label))
        false_negative=np.sum((prediction!=label)& (actual==label))

        precision= true_positive/(true_positive+false_positive) if (true_positive+false_positive)>0 else 0
        recall= true_positive/(true_positive+false_negative) if (true_positive+false_negative)>0 else 0
        f1= 2*precision*recall/(precision+recall) if (precision+recall)>0 else 0
        f1_scores.append(f1)
    mean_f1= np.mean(f1_scores)
    return accuracy, mean_f1

def learning_curve(X,y,hidden,reg,size,repeats,alpha,name,epochs,batch_size,k=10,random_state=42,):
    X=np.asarray(X,dtype=float)
    y=np.asarray(y,dtype=int)
    fold= stratified_k_fold(X,y,k)
    test_index= fold[0]
    pool_index=np.setdiff1d(np.arange(len(y)),test_index) 
    y_test=y[test_index]
    layer=[X.shape[1], *hidden, len(np.unique(y))]
    randomseed=np.random.default_rng(random_state)
    sizes= [n for n in size if n<=len(pool_index)]
    mean,std=[],[]
    for s in sizes:
        J_cost=[]
        for i in range(repeats):
            index=randomseed.choice(pool_index,s,False)
            scaler=MinMaxScaler().fit(X[index])
            X_train=scaler.transform(X[index])
            X_test=scaler.transform(X[test_index])
            thetas,cost= train_neural_network(X_train,y[index],layer,reg,alpha,epochs,batch_size,random_state+ i)
            J_cost.append(cross_entropy(X_test,y_test,thetas))
        mean.append(np.mean(J_cost))
        std.append(np.std(J_cost))
        print(f"Size: {s}, Mean Cost: {mean[-1]:.5f}, Std Dev: {std[-1]:.5f}")
        
    plt.figure(figsize=(10,6))
    plt.errorbar(sizes, mean, yerr=std, fmt='-o')
    plt.xlabel('Training examples')
    plt.ylabel('Cost J for test set')
    plt.title(f'Learning Curve for hidden layers {hidden}, alpha={alpha} on dataset {name}')
    plt.grid()
    plt.show()
    return sizes,np.array(mean),np.array(std)
    