import pandas as pd
import glob
import os
import numpy as np

def analyze_sis_report(filepath):
    """
    Analyzes a single step-by-step SIS validation report.
    Handles different column names found in the logs.
    """
    try:
        df = pd.read_csv(filepath)
        
        # --- Handle different column names ---
        if 'False_I (S->I Error)' in df.columns:
            false_i_col = 'False_I (S->I Error)'
        elif 'False_I' in df.columns:
            false_i_col = 'False_I'
        else:
            print(f"Warning: Could not find False_I column in {filepath}")
            return None

        if 'False_S (I->S Error)' in df.columns:
            false_s_col = 'False_S (I->S Error)'
        elif 'False_S' in df.columns:
            false_s_col = 'False_S'
        else:
            print(f"Warning: Could not find False_S column in {filepath}")
            return None
        
        # --- Calculate overall stats ---
        avg_accuracy = df['Accuracy'].mean()
        
        # Sums of the four confusion matrix quadrants
        total_true_i = df['True_I'].sum()
        total_false_i = df[false_i_col].sum()
        total_false_s = df[false_s_col].sum()
        
        # We need True_S to calculate total observations,
        # but it's missing in some files. We can infer it.
        # Total links is the sum of all 4 outcomes.
        if 'Total_Links' in df.columns:
             total_links = df['Total_Links'].iloc[0]
        elif 'True_S' in df.columns:
             total_links = df['True_S'].iloc[0] + df['True_I'].iloc[0] + df[false_i_col].iloc[0] + df[false_s_col].iloc[0]
        else:
             # Fallback if we can't find total links
             total_links = 124 # Based on logs
        
        total_observations = len(df) * total_links
        total_true_s = total_observations - total_true_i - total_false_i - total_false_s

        # --- Calculate Key Metrics ---
        
        # Precision = True Positives / (True Positives + False Positives)
        # "Of all the times we PREDICTED congestion, how often were we right?"
        if (total_true_i + total_false_i) == 0:
            precision = 1.0 # Perfect precision if no 'I' predictions were made
        else:
            precision = total_true_i / (total_true_i + total_false_i)
            
        # Recall = True Positives / (True Positives + False Negatives)
        # "Of all the ACTUAL congestion, what percentage did we CATCH?"
        if (total_true_i + total_false_s) == 0:
            recall = 1.0 # Perfect recall if there was no actual 'I'
        else:
            recall = total_true_i / (total_true_i + total_false_s)
            
        # F1-Score = 2 * (Precision * Recall) / (Precision + Recall)
        # "The balanced score of Precision and Recall"
        if (precision + recall) == 0:
            f1_score = 0.0
        else:
            f1_score = 2 * (precision * recall) / (precision + recall)
            
        return {
            "File": os.path.basename(filepath),
            "Avg. Accuracy": f"{avg_accuracy:.2%}",
            "Precision": f"{precision:.2%}",
            "Recall": f"{recall:.2%}",
            "F1-Score": f"{f1_score:.2%}",
            "Total False 'I'": total_false_i,
            "Total False 'S'": total_false_s,
        }
        
    except Exception as e:
        print(f"Error processing {filepath}: {e}")
        return None

def analyze_seis_reports(filepaths):
    """Analyzes SEIS reports for their overall accuracy."""
    results = []
    for filepath in filepaths:
        try:
            df = pd.read_csv(filepath)
            avg_accuracy = df['Accuracy'].mean()
            results.append({
                "File": os.path.basename(filepath),
                "Avg. Accuracy": f"{avg_accuracy:.2%}"
            })
        except Exception as e:
            print(f"Error processing SEIS file {filepath}: {e}")
    return results

# --- Main Execution ---
if __name__ == "__main__":
    
    # Find all the report files
    all_files = glob.glob("step_by_step_*.csv")
    
    sis_files = [f for f in all_files if "SEIS" not in f]
    seis_files = [f for f in all_files if "SEIS" in f]
    
    # --- 1. Analyze SIS Models ---
    sis_results = []
    for f in sis_files:
        stats = analyze_sis_report(f)
        if stats:
            sis_results.append(stats)
            
    # Create a DataFrame and map to clean names
    df_sis = pd.DataFrame(sis_results)
    
    model_name_map = {
        'step_by_step_accuracy_report.csv': "Model 1: Baseline SIS",
        'step_by_step_SPATIOTEMPORAL_report.csv': "Model 2: Spatiotemporal",
        'step_by_step_SPATIOTEMPORAL_NETWORK_report.csv': "Model 3: Network-Aware (Isotropic)",
        'step_by_step_SPATIOTEMPORAL_NETWORK_WEIGHTED_report.csv': "Model 4: Network-Aware (Weighted)",
        'step_by_step_ULTIMATE_report.csv': "Model 5: Ultimate (Tuned, All Data)",
        'step_by_step_TEST_DAY_report.csv': "Model 6: FINAL (Trained 6, Test 1)",
        'step_by_step_DYNAMIC_report.csv': "Experiment: Dynamic Params"
    }
    
    df_sis['Model'] = df_sis['File'].map(model_name_map).fillna(df_sis['File'])
    df_sis = df_sis.set_index('Model').sort_index()
    df_sis = df_sis[['Avg. Accuracy', 'F1-Score', 'Precision', 'Recall', 'Total False \'I\'', 'Total False \'S\'']] # Reorder
    
    print("--- SIS Model Evolution Analysis ---")
    print(df_sis.to_markdown(floatfmt=".2f"))
    
    
    # --- 2. Analyze SEIS Models ---
    seis_results = analyze_seis_reports(seis_files)
    df_seis = pd.DataFrame(seis_results).set_index('File')
    
    print("\n\n--- SEIS Model Accuracy (Alternative Explored) ---")
    print(df_seis.to_markdown())