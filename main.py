import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
import plotly.express as px

# --- 1. DATA INGESTION MODULE ---
def ingest_data(file_path):
    """Loads the dataset with error handling for missing files."""
    try:
        print(f"[*] Ingesting data from {file_path}...")
        df = pd.read_csv(file_path)
        print(f"[+] Successfully loaded {df.shape[0]} rows.")
        return df
    except FileNotFoundError:
        print(f"[-] ERROR: The file {file_path} was not found.")
        return None
    except Exception as e:
        print(f"[-] CRITICAL ERROR during ingestion: {e}")
        return None

# --- 2. DATA CLEANING MODULE ---
def clean_data(df):
    """Handles missing values, removes duplicates, and corrects data types."""
    try:
        print("[*] Initiating data cleaning protocols...")
        initial_rows = df.shape[0]
        
        # Strip hashtags and spaces from column headers
        df.columns = df.columns.str.replace('#', '', regex=False).str.strip()
        
        # Remove duplicate records
        df = df.drop_duplicates()
        
        # Purge zero-variance and corrupted columns
        dead_columns = ['fan_speed', 'memory_clock', 'latency_ms', 'mem_total', 'mem_used']
        available_dead_cols = [c for c in dead_columns if c in df.columns]
        df = df.drop(columns=available_dead_cols, errors='ignore')
        
        # Correct data types for the working dataset
        working_metrics = ['gpu_util', 'temperature', 'power_watts', 'core_clock']
        for col in working_metrics:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')
                
        # Drop nulls from the critical telemetry columns
        available_working = [c for c in working_metrics if c in df.columns]
        df = df.dropna(subset=available_working)
        
        print(f"[+] Cleaning complete. Retained {df.shape[0]} valid rows.")
        return df
    except Exception as e:
        print(f"[-] ERROR during data cleaning: {e}")
        return df

# --- 3. UNIQUE DATA FILTER MODULE ---
def filter_data(df):
    """Applies the approved unique mathematical filter for Topic AIP-02."""
    try:
        print("[*] Applying unique topic filter: gpu_util >= 90 AND temperature >= 55...")
        filtered_df = df[(df['gpu_util'] >= 90) & (df['temperature'] >= 55)].copy()
        print(f"[+] Filtering complete. Unique dataset contains {filtered_df.shape[0]} records.")
        return filtered_df
    except KeyError as e:
        print(f"[-] ERROR: Required column missing for filtering: {e}")
        return df
    except Exception as e:
        print(f"[-] ERROR during filtering: {e}")
        return df

# --- 4. ENGINEERING ANALYTICS MODULE ---
def compute_statistics(df, target_column):
    """Computes engineering metrics strictly using the NumPy library."""
    try:
        if target_column not in df.columns:
            return None
            
        print(f"\n--- Statistical Telemetry for: {target_column.upper()} ---")
        clean_data_array = df[target_column].to_numpy()
        
        mean_val = np.mean(clean_data_array)
        median_val = np.median(clean_data_array)
        std_dev = np.std(clean_data_array)
        variance = np.var(clean_data_array)
        
        print(f"Mean:               {mean_val:.2f}")
        print(f"Median:             {median_val:.2f}")
        print(f"Standard Deviation: {std_dev:.2f}")
        print(f"Variance:           {variance:.2f}")
        
        return mean_val, median_val, std_dev, variance
    except Exception as e:
        print(f"[-] ERROR computing statistics for {target_column}: {e}")
        return None

# --- 5. VISUALIZATION & ANIMATION MODULE ---
def generate_visualizations(df):
    """Generates 4 static plots and 2 complex animations for the IEEE paper."""
    try:
        print("\n[*] Initializing Analytical Visualization sequence...")
        os.makedirs('outputs', exist_ok=True)
        
        # FIX: Keep timestamp as native Datetime objects for Matplotlib/Plotly X-Axes
        df = df.copy()
        if 'timestamp' in df.columns:
            df['time_sequence'] = pd.to_datetime(df['timestamp'])
        else:
            df['time_sequence'] = range(len(df))
        
        # ---------------------------------------------------------
        # SECTION A: STATIC GRAPHS
        # ---------------------------------------------------------
        
        # Plot 1: Histogram
        plt.figure(figsize=(8, 5))
        plt.hist(df['temperature'], bins=25, color='#e63946', edgecolor='black', alpha=0.85)
        plt.title('Plot 1: GPU Thermal Distribution Across Session', fontsize=12, fontweight='bold')
        plt.xlabel('Temperature (°C)')
        plt.ylabel('Frequency (Operating Time)')
        plt.grid(axis='y', linestyle='--', alpha=0.7)
        plt.tight_layout()
        plt.savefig('outputs/plot_1_temp_histogram.png', dpi=300)
        plt.close()

        # Plot 2: Scatter
        plt.figure(figsize=(8, 5))
        plt.scatter(df['temperature'], df['core_clock'], alpha=0.4, color='#1d3557', s=30)
        plt.title('Plot 2: Thermal Throttling Signature (Temp vs Core Clock)', fontsize=12, fontweight='bold')
        plt.xlabel('Temperature (°C)')
        plt.ylabel('Core Clock (MHz)')
        plt.grid(True, linestyle=':', alpha=0.6)
        plt.tight_layout()
        plt.savefig('outputs/plot_2_throttling_scatter.png', dpi=300)
        plt.close()

        # Plot 3: Correlation Heatmap
        plt.figure(figsize=(8, 6))
        cols_to_corr = ['power_watts', 'temperature', 'core_clock', 'pcie_rx_MB', 'pcie_tx_MB']
        available_cols = [c for c in cols_to_corr if c in df.columns]
        
        corr_matrix = df[available_cols].corr()
        sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt=".2f", linewidths=0.5, vmin=-1, vmax=1)
        plt.title('Plot 3: Key Telemetry Correlation Matrix', fontsize=12, fontweight='bold')
        plt.tight_layout()
        plt.savefig('outputs/plot_3_correlation_heatmap.png', dpi=300)
        plt.close()

        # Plot 4: Dual Y-Axis Time-Series (FIXED X-AXIS FORMATTING)
        fig, ax1 = plt.subplots(figsize=(10, 5))
        
        color1 = '#e63946'
        ax1.set_xlabel('Time (HH:MM)', fontweight='bold')
        ax1.set_ylabel('Temperature (°C)', color=color1, fontweight='bold')
        ax1.plot(df['time_sequence'], df['temperature'], color=color1, linewidth=1.5, alpha=0.9)
        ax1.tick_params(axis='y', labelcolor=color1)
        ax1.grid(True, alpha=0.3)
        
        # Explicitly format the X-axis for human readability if it's a timestamp
        if 'timestamp' in df.columns:
            ax1.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M:%S'))
            fig.autofmt_xdate() # Rotates the time labels so they don't overlap
        
        ax2 = ax1.twinx()
        color2 = '#1d3557'
        ax2.set_ylabel('Core Clock (MHz)', color=color2, fontweight='bold')
        ax2.plot(df['time_sequence'], df['core_clock'], color=color2, linewidth=1.5, alpha=0.8)
        ax2.tick_params(axis='y', labelcolor=color2)
        
        plt.title('Plot 4: Inverse Dynamics of Heat and Clock Speed', fontsize=12, fontweight='bold')
        fig.tight_layout()
        plt.savefig('outputs/plot_4_dual_axis_timeseries.png', dpi=300)
        plt.close()
        print("[+] Plot 4 generated (with clean datetime formatting): plot_4_dual_axis_timeseries.png")

        # ---------------------------------------------------------
        # SECTION B: ANIMATED GRAPHS
        # ---------------------------------------------------------
        
        step = max(1, len(df) // 100)
        df_anim = df.iloc[::step].copy()
        df_anim = df_anim.reset_index(drop=True)

        # Animation 1: Rolling Sliding Window
        window_size = 20
        window_frames = []
        
        for i in range(len(df_anim)):
            start_idx = max(0, i - window_size)
            window_slice = df_anim.iloc[start_idx:i+1].copy()
            window_slice['animation_frame'] = i
            window_frames.append(window_slice)
            
        df_sliding = pd.concat(window_frames)
        
        df_sliding_melted = df_sliding.melt(
            id_vars=['time_sequence', 'animation_frame'], 
            value_vars=['temperature', 'power_watts', 'core_clock'],
            var_name='Metric', value_name='Value'
        )
        
        fig1 = px.line(df_sliding_melted, x='time_sequence', y='Value', color='Metric',
                       animation_frame='animation_frame',
                       range_x=[df_anim['time_sequence'].min(), df_anim['time_sequence'].max()],
                       range_y=[df_sliding_melted['Value'].min() * 0.9, df_sliding_melted['Value'].max() * 1.1],
                       title="Animation 1: Sliding Window Hardware Dynamics")
        fig1.layout.sliders[0].currentvalue.visible = False
        fig1.write_html("outputs/animated_1_rolling_window.html")

        # Animation 2: Cumulative Progressive Scatter
        cum_frames = []
        for i in range(len(df_anim)):
            cum_slice = df_anim.iloc[:i+1].copy()
            cum_slice['animation_frame'] = i
            cum_frames.append(cum_slice)
            
        df_cumulative = pd.concat(cum_frames)
        
        fig2 = px.scatter(df_cumulative, x='temperature', y='core_clock',
                          animation_frame='animation_frame',
                          range_x=[df['temperature'].min() - 2, df['temperature'].max() + 2],
                          range_y=[df['core_clock'].min() - 50, df['core_clock'].max() + 50],
                          color='temperature', color_continuous_scale='Inferno',
                          title="Animation 2: Cumulative Throttling Signature",
                          labels={"temperature": "Temp (°C)", "core_clock": "Clock (MHz)"})
        fig2.layout.sliders[0].currentvalue.visible = False
        fig2.write_html("outputs/animated_2_cumulative_scatter.html")

        print("[SUCCESS] Section 5 visual outputs exported to 'outputs/' directory.")
        
    except Exception as e:
        print(f"[-] CRITICAL ERROR in Visualization Module: {e}")

# --- 6. PIPELINE EXECUTION MODULE ---
def run_pipeline():
    """Main execution function coordinating the pipeline flow."""
    input_file = "data/dataset_original.csv"
    output_file = "data/dataset_cleaned.csv"
    
    raw_data = ingest_data(input_file)
    
    if raw_data is not None:
        cleaned_data = clean_data(raw_data)
        final_data = filter_data(cleaned_data)
        
        os.makedirs('data', exist_ok=True)
        try:
            final_data.to_csv(output_file, index=False)
            print(f"\n[+] Final dataset successfully saved to {output_file}")
        except PermissionError:
            print(f"\n[-] PERMISSION ERROR: Could not save to {output_file}.")
            print("    Please close the CSV file and run again.")
            return 
        
        if not final_data.empty:
            compute_statistics(final_data, 'temperature')
            compute_statistics(final_data, 'power_watts')
            compute_statistics(final_data, 'core_clock')
            generate_visualizations(final_data)
        else:
            print("[-] WARNING: Filtered dataset is empty. Cannot compute statistics.")

if __name__ == "__main__":
    run_pipeline()