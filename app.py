import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from model import preprocessing, hierarchical, kmeans, dbscan, pca

st.title("Clustering App")

file = st.file_uploader("Upload your dataset", type=["csv"])
if file is not None:
    df = pd.read_csv(file)
else:
    st.stop()

st.subheader("Dataset Preview")
st.dataframe(df.head())


st.sidebar.header("Model Parameters")
model_type = st.selectbox("Select model", ["kmeans", "dbscan", "hierarchical"])

if model_type == "kmeans":
    n_clusters = st.sidebar.slider("Number of clusters", 2, 10, 3)
elif model_type == "hierarchical":
    n_clusters = st.sidebar.slider("Number of clusters", 2, 10, 3)
    linkage = st.sidebar.selectbox("Linkage", ["ward", "complete", "average", "single"])
elif model_type == "dbscan":
    eps = st.sidebar.slider("Epsilon (eps)", 0.1, 5.0, 0.5)
    min_samples = st.sidebar.slider("Min Samples", 1, 20, 5)


X, numerical, categorical = preprocessing(df, df.columns)
X_reduced = pca(X[numerical], n_components=2)
df_pca = pd.DataFrame(X_reduced, columns=['PC1', 'PC2'])

#modelo
if st.button("Run Clustering"):
    if model_type == "kmeans":
        model_inst, labels = kmeans(X_reduced, n_clusters)
    elif model_type == "hierarchical":
        model_inst, labels = hierarchical(X_reduced, n_clusters, linkage)
    elif model_type == "dbscan":
        model_inst, labels = dbscan(X_reduced, eps, min_samples)

    df_pca['Cluster'] = labels

 
    st.subheader(f"Resultados de {model_type.upper()}")
    
    fig, ax = plt.subplots()
    scatter = ax.scatter(df_pca['PC1'], df_pca['PC2'], c=df_pca['Cluster'], cmap='viridis')
    ax.set_xlabel("Principal Component 1")
    ax.set_ylabel("Principal Component 2")
    plt.colorbar(scatter, label='Cluster ID')
    
    st.pyplot(fig)


    if len(set(labels)) > 1:
        from sklearn.metrics import silhouette_score
        score = silhouette_score(X_reduced, labels)
        st.write(f"**Silhouette Score:** {score:.3f}")