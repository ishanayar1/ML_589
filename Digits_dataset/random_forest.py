import random
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from neural_network import  stratified_k_fold,calculate_results

def entropy(y):
    count_map = {}
    for class_col in y:
        if class_col not in count_map:
            count_map[class_col] = 0
        count_map[class_col] += 1
        
    entropy= 0.0   
    for label_count in count_map:
        probability= count_map[label_count]
        probability/= len(y)
        entropy-= probability* math.log2(probability)
    return entropy
        
def information_gain(attribute, y):
    original_entropy = entropy(y)
    
    attribute_entropy= 0.0
    attribute_value = list(dict.fromkeys(attribute))
    for value in attribute_value:
        subset_attribute = y[attribute== value]
        subset_entropy = entropy(subset_attribute)
        attribute_entropy+= (len(subset_attribute)/len(y))* subset_entropy
        
    information_gain = original_entropy- attribute_entropy
    return information_gain

def random_attribute(attributes, m):
    selected_attributes= random.sample(list(attributes),m)
    return selected_attributes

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

class DecisionNode:
    def __init__(self,attribute,majority_class,threshold=None,numerical=False):
        self.attribute= attribute
        self.childNode= {}
        self.majority = majority_class
        self.threshold = threshold
        self.numerical = numerical
class Leaf:
    def __init__(self,label):
        self.label = label
        
def majority_classes(label):
    values, counts = np.unique(label, return_counts=True)
    majority_class = values[np.argmax(counts)]
    return majority_class
        
def decision_tree(X,y,attribute,m,numerical_attri,min_samples_split=2,max_depth=10,depth=0,min_gain=0.01):
    best_attribute= None
    best_information_gain= -float('inf')
    best_threshold= None
    
    unique_classes= list(dict.fromkeys(y))
    if(len(unique_classes))==1:
        return Leaf(y[0])
    if len(y)<min_samples_split or depth>=max_depth:
        return Leaf(majority_classes(y))
    if(len(attribute)==0):
        return Leaf(majority_classes(y))
    chosen_attributes= random_attribute(attribute,min(len(attribute),m))
    for attri in chosen_attributes:
        if attri in numerical_attri:
            threshold, attribute_gain= numerical_information_gain(X[:,attri],y)
        else:
            attribute_value= X[:,attri]
            attribute_gain = information_gain(attribute_value,y)
            threshold= None
        if attribute_gain> best_information_gain:
            best_information_gain= attribute_gain
            best_attribute= attri
            best_threshold= threshold
    if best_attribute is None or best_information_gain<=min_gain:
        return Leaf(majority_classes(y))

    child_node = DecisionNode(best_attribute,majority_classes(y),best_threshold,best_attribute in numerical_attri)
    if best_attribute in numerical_attri:
        left_child= X[:,best_attribute]<= best_threshold
        right_child= X[:,best_attribute]> best_threshold
        if not any(left_child) or not any(right_child):
            return Leaf(majority_classes(y))
        child_node.childNode['left'] = decision_tree(X[left_child],y[left_child], attribute,m,numerical_attri,min_samples_split,max_depth,depth+1,min_gain)
        child_node.childNode['right'] = decision_tree(X[right_child],y[right_child],attribute,m,numerical_attri,min_samples_split,max_depth,depth+1,min_gain)
    else:
        best_attribute_values= np.unique(X[:,best_attribute])
        for value in best_attribute_values:
            best_attribut_col = X[:,best_attribute] == value
            X_child_subset= X[best_attribut_col]
            y_child_subsets= y[best_attribut_col]
            
            other_attributes= []
            for attri in attribute:
                if attri!= best_attribute:
                    other_attributes.append(attri)
            child_node.childNode[value] = decision_tree(X_child_subset,y_child_subsets,other_attributes,m,numerical_attri,min_samples_split,max_depth,depth+1,min_gain)
    
    return child_node

def predict_subtree(Node, instance):
    if isinstance(Node, Leaf):
        return Node.label
    attribute = Node.attribute
    value = instance[attribute]
    if Node.numerical:
        if value> Node.threshold:
            ChildNode = Node.childNode['right']
        else:
            ChildNode = Node.childNode['left']
    else:
        if value not in Node.childNode:
            return Node.majority
        ChildNode = Node.childNode[value]
    return predict_subtree(ChildNode, instance)

def predict_majority(tree,instance):
    votes= []
    for t in tree:
        prediction= predict_subtree(t,instance)
        votes.append(prediction)
    values, counts = np.unique(votes, return_counts=True)
    return values[np.argmax(counts)]
def predict(Node, X):
    predictions= []
    for i in X:
        predict= predict_majority(Node,i)
        predictions.append(predict)
    return predictions
def sampling_bootstrap(training_data):
    bootstrap_dataset =[]
    for _ in range(len(training_data)):
        replacement= random.choice(training_data)
        bootstrap_dataset.append(replacement)
    return bootstrap_dataset
def random_forest(X,y,attribute,m,numerical_attribute,num_tree,min_samples_split=2,max_depth=10,min_gain=0.01):
    forest=[]
    for _ in range(num_tree):
        bootstrap_data= sampling_bootstrap(list(zip(X,y)))
        feature= np.array([ins[0] for ins in bootstrap_data])
        labels= np.array([ins[1] for ins in bootstrap_data])
        tree= decision_tree(feature,labels,attribute,m,numerical_attribute,min_samples_split=min_samples_split,max_depth=max_depth,depth=0,min_gain=min_gain)
        forest.append(tree)
    return forest

def evaluate_rf_cv(X,y,attributes,m,numerical_attributes,ntree_values,k=10,min_samples_split=2,max_depth=10,min_gain=0.01,seed=42):
    X= np.asarray(X,dtype=float)
    y= np.asarray(y,dtype=int).ravel()
    folds= stratified_k_fold(X,y,k)  
    random.seed(seed)
    all_index= np.arange(len(y))
    rows= []
    for fold,val_index in enumerate(folds):
        train_index= np.setdiff1d(all_index,val_index)
        X_train,y_train= X[train_index],y[train_index]
        X_val,y_val= X[val_index],y[val_index]
        forest= random_forest(X_train,y_train,attributes,m,numerical_attributes,max(ntree_values),
                              min_samples_split,max_depth,min_gain)
        for n in ntree_values:
            y_pred= predict(forest[:n],X_val)
            accuracy,f1= calculate_results(y_pred,y_val)
            rows.append({"ntree": n,"fold": fold+1,"accuracy": accuracy,"f1_score": f1})
    return rows
min_samples_value = [2, 5, 10, 20]
min_gain_value = [0.0, 0.001, 0.01, 0.05]
max_depth_value = [3, 5, 10, 15]
tuning_n_trees = [10]