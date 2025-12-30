import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Set style
sns.set(style="whitegrid")

# Create a directory for plots
if not os.path.exists('plots'):
    os.makedirs('plots')

# Load the dataset
try:
    df = pd.read_csv('titanic.csv')
    print("Dataset loaded successfully.")
except FileNotFoundError:
    print("Error: titanic.csv not found.")
    exit()

# Open a file to write the summary
with open('eda_summary.txt', 'w') as f:
    f.write("Exploratory Data Analysis Report: Titanic Dataset\n")
    f.write("===============================================\n\n")

    # 1. Basic Info
    f.write("1. Data Overview\n")
    f.write("----------------\n")
    f.write(f"Shape of the dataset: {df.shape}\n")
    f.write("\nFirst 5 rows:\n")
    f.write(df.head().to_string())
    f.write("\n\nData Info:\n")
    
    # Capture df.info() output
    import io
    buffer = io.StringIO()
    df.info(buf=buffer)
    f.write(buffer.getvalue())
    
    f.write("\n\nSummary Statistics:\n")
    f.write(df.describe().to_string())
    f.write("\n\n")

    # 2. Missing Values
    f.write("2. Missing Values\n")
    f.write("-----------------\n")
    missing = df.isnull().sum()
    f.write(missing[missing > 0].to_string())
    f.write("\n\n")

    # 3. Data Cleaning (Basic)
    # Fill Age with median suited for visualization of distribution later (though we might drop for some plots)
    # For this analysis, we will just note them.
    
    # 4. Visualizations
    
    # Figure 1: Survival Count
    plt.figure(figsize=(6, 4))
    sns.countplot(x='Survived', data=df, palette='viridis')
    plt.title('Distribution of Survival')
    plt.savefig('plots/survival_count.png')
    plt.close()
    
    # Figure 2: Survival by Sex
    plt.figure(figsize=(6, 4))
    sns.countplot(x='Survived', hue='Sex', data=df, palette='viridis')
    plt.title('Survival by Sex')
    plt.savefig('plots/survival_by_sex.png')
    plt.close()

    # Figure 3: Survival by Pclass
    plt.figure(figsize=(6, 4))
    sns.countplot(x='Survived', hue='Pclass', data=df, palette='viridis')
    plt.title('Survival by Passenger Class')
    plt.savefig('plots/survival_by_pclass.png')
    plt.close()

    # Figure 4: Age Distribution across Survival
    plt.figure(figsize=(10, 6))
    sns.histplot(data=df, x='Age', hue='Survived', kde=True, element="step", palette='viridis')
    plt.title('Age Distribution by Survival Status')
    plt.savefig('plots/age_distribution_survival.png')
    plt.close()

    # Figure 5: Correlation Heatmap
    # Select only numeric columns for correlation
    numeric_df = df.select_dtypes(include=[np.number])
    plt.figure(figsize=(10, 8))
    sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm', fmt=".2f")
    plt.title('Correlation Matrix')
    plt.savefig('plots/correlation_heatmap.png')
    plt.close()

    f.write("3. Key Findings from Visualizations\n")
    f.write("-----------------------------------\n")
    f.write("- Plots have been saved in the 'plots' directory.\n")
    
    # We can programmatically infer some things, but for a general script, we describe what was plotted.
    f.write("- Survival Count: Visualizes the balance between survivors and non-survivors.\n")
    f.write("- Survival by Sex: Shows the impact of gender on survival chances.\n")
    f.write("- Survival by Pclass: Shows the impact of socio-economic class (Ticket Class) on survival.\n")
    f.write("- Age Distribution: Compares age profiles of survivors vs non-survivors.\n")
    f.write("- Correlation Matrix: Highlights relationships between numerical variables.\n")

    print("Analysis complete. Report generated in 'eda_summary.txt' and plots in 'plots/' folder.")
