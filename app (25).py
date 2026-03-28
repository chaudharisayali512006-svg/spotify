import streamlit as st
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

# Title of the application
st.title("Credit Card Customer Segmentation App")

# Background info from the sources [1]
st.write("""
This app develops **customer segmentation** to define **marketing strategies** 
based on the behavior of approximately **9,000 active credit card holders** 
over the last 6 months.
""")

def load_data():
    # Loading the dataset defined in the sources [1, 2]
    df = pd.read_csv('CC GENERAL.csv')
    return df

def preprocess_data(df):
    # Drop CUST_ID as it is a categorical identifier not used for clustering [1]
    data = df.drop('CUST_ID', axis=1)
    
    # Handling missing values (e.g., MINIMUM_PAYMENTS and CREDIT_LIMIT) [2, 3]
    # Filling missing values with the median to avoid errors during modeling
    data = data.fillna(data.median())
    
    # Scaling variables like BALANCE and PURCHASES to normalize the data [1]
    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(data)
    return scaled_data, data

try:
    # 1. Load Data
    df = load_data()
    
    # 2. Preprocess Data
    scaled_data, raw_numeric_data = preprocess_data(df)
    
    # 3. Sidebar for User Inputs
    st.sidebar.header("Segmentation Settings")
    num_clusters = st.sidebar.slider("Select number of clusters (Segments)", 2, 10, 4)
    
    # 4. Model Building
    # Using KMeans to define segments based on the 18 behavioral variables [1]
    kmeans = KMeans(n_clusters=num_clusters, random_state=42)
    clusters = kmeans.fit_predict(scaled_data)
    raw_numeric_data['Cluster'] = clusters
    
    # 5. Display Results
    st.subheader(f"Segmented Data (First 10 Rows for {num_clusters} Clusters)")
    st.write(raw_numeric_data.head(10))
    
    # 6. Visualize Clusters
    st.subheader("Cluster Distribution")
    cluster_counts = raw_numeric_data['Cluster'].value_counts()
    st.bar_chart(cluster_counts)

    # 7. Insights by Cluster (Marketing Strategy) [1]
    st.subheader("Segment Analysis (Mean Values)")
    st.write(raw_numeric_data.groupby('Cluster').mean())

except FileNotFoundError:
    st.error("Error: 'CC GENERAL.csv' not found. Please ensure the data file is in the script directory.")
except Exception as e:
    st.error(f"An unexpected error occurred: {e}")