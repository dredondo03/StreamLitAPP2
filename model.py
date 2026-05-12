import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import AgglomerativeClustering
from sklearn.cluster import KMeans
#from sklearn_extra.cluster import KMedoids
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA

def preprocessing(df,features):
    X = df[features].copy()
    numerical = X.select_dtypes(include=['int64', 'float64']).columns
    categorical = X.select_dtypes(include=['object']).columns

    encoder = LabelEncoder()
    scaler = StandardScaler()

    X[numerical] = scaler.fit_transform(X[numerical])
    for col in categorical:
        X[col] = encoder.fit_transform(X[col])
    return X, numerical, categorical

def hierarchical(X,n_cluster,linkage):
    hierarchical = AgglomerativeClustering(n_clusters=n_cluster, linkage=linkage)
    labels = hierarchical.fit_predict(X)
    return hierarchical, labels

def kmeans(X,n_cluster):
    kmeans = KMeans(n_clusters=n_cluster)
    labels = kmeans.fit_predict(X)
    return kmeans, labels

"""
def kmedoids(X,n_cluster, metric):    
    kmedoids = KMedoids(n_clusters=n_cluster, metric=metric)
    labels = kmedoids.fit_predict(X)
    return kmedoids, labels
"""

def dbscan(X,eps,min_samples):
    dbscan = DBSCAN(eps=eps, min_samples=min_samples)
    labels = dbscan.fit_predict(X)
    return dbscan, labels

def pca(X,n_components):
    pca = PCA(n_components=n_components)
    X_pca = pca.fit_transform(X)
    return X_pca

