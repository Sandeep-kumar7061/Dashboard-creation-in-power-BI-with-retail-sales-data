import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

# STEP 1: DATA COLLECTION & PRE-PROCESSING:-


def load_and_clean_data(filepath):
    """
    Reads the raw data, handles missing values, duplicates, and standardizes formats.
    """
    # Load dataset
    df = pd.read_csv(filepath)
    
    # 1. Data Cleaning
    # Drop rows with missing values
    df.dropna(inplace=True)
    
    # Remove duplicate transactions
    df.drop_duplicates(inplace=True)
    
    # 2. Standardize Formats
    # Convert Date column to datetime objects
    df['Date'] = pd.to_datetime(df['Date'])
    
    # Verify/Recalculate Total Amount to ensure accuracy (Quantity * Price)
    df['Total Amount'] = df['Quantity'] * df['Price per Unit']
    
    return df

def feature_engineering(df):
    """
    Creates derived columns for Age Groups and Time-based features.
    """
    # 1. Age Groups (Categorical)
    # Bins defined as: 18-25, 26-35, 36-50, 50+
    bins = [18, 25, 35, 50, 100]
    labels = ['18-25', '26-35', '36-50', '50+']
    df['Age Group'] = pd.cut(df['Age'], bins=bins, labels=labels, right=False)
    
    # 2. Time Features
    df['Month'] = df['Date'].dt.month
    df['Year'] = df['Date'].dt.year
    df['Month_Name'] = df['Date'].dt.month_name()
    df['Day_of_Week'] = df['Date'].dt.day_name()
    
    return df

# STEP 2: PREDICTIVE ANALYTICS:-


def perform_clustering(df):
    """
    Segments customers using K-Means clustering based on Spending and Frequency.
    """
    # Aggregate data by Customer ID
    customer_data = df.groupby('Customer ID').agg({
        'Total Amount': 'sum',
        'Transaction ID': 'count'
    }).rename(columns={'Total Amount': 'Total_Spend', 'Transaction ID': 'Frequency'})
    
    # Normalize features
    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(customer_data)
    
    # Apply K-Means (k=3 for Low, Mid, High value segments)
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    customer_data['Cluster'] = kmeans.fit_predict(scaled_data)
    
    # Label the clusters (Logic: Higher spend = High Value)
    cluster_means = customer_data.groupby('Cluster')['Total_Spend'].mean().sort_values()
    
    # Map sorted clusters to labels
    label_map = {
        cluster_means.index[0]: 'Low Value',
        cluster_means.index[1]: 'Medium Value',
        cluster_means.index[2]: 'High Value'
    }
    customer_data['Customer Segment'] = customer_data['Cluster'].map(label_map)
    
    return customer_data

def forecast_sales(df):
    """
    Simple sales forecasting using Linear Regression on monthly aggregates.
    """
    # Aggregate sales by time index (Year-Month)
    monthly_sales = df.groupby(['Year', 'Month'])['Total Amount'].sum().reset_index()
    
    # Create a time index (0, 1, 2, ...) for regression
    monthly_sales['Time_Index'] = np.arange(len(monthly_sales))
    
    X = monthly_sales[['Time_Index']]
    y = monthly_sales['Total Amount']
    
    # Train Linear Regression Model
    model = LinearRegression()
    model.fit(X, y)
    
    # Predict for the existing range (Trend Line)
    predictions = model.predict(X)
    
    # Calculate RMSE
    rmse = np.sqrt(mean_squared_error(y, predictions))
    print(f"Sales Forecasting Model RMSE: {rmse:.2f}")
    
    return monthly_sales, predictions


# MAIN EXECUTION:-

if __name__ == "__main__":
    # Load File
    file_path = 'Retail_Sales_Dataset_(1) (1).csv' 
    print("Loading data...")
    df = load_and_clean_data(file_path)
    
    # Transform
    print("Performing feature engineering...")
    df = feature_engineering(df)
    
    # Analytics - Segmentation
    print("Segmenting customers...")
    customer_segments = perform_clustering(df)
    
    # Analytics - Forecasting
    print("Forecasting sales trends...")
    monthly_sales, trend_predictions = forecast_sales(df)
    
    # Merge Segmentation back to main data for Dashboard
    final_df = df.merge(customer_segments[['Customer Segment']], on='Customer ID', how='left')
    
    # Export for Dashboard Tools Power BI
    output_filename = 'cleaned_sales_data.csv'
    final_df.to_csv(output_filename, index=False)
    print(f"Success! Processed data saved as '{output_filename}'.")