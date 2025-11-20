import pandas as pd
import numpy as np
import matplotlib;
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import json
import os

class DiabetesAnalysis:
    def __init__(self, data_path='data/processed/train.csv', output_dir='out'):
        """
        Initialize analysis
        
        Args:
            data_path: Path to processed training data
            output_dir: Directory for outputs
        """
        self.data_path = data_path
        self.output_dir = output_dir
        self.plots_dir = os.path.join(output_dir, 'plots')
        
        # Create output directories
        os.makedirs(self.plots_dir, exist_ok=True)
        
        # Load data
        print("📂 Loading data...")
        self.df = pd.read_csv(data_path)
        print(f"  Loaded {len(self.df)} records\n")
        
        # Set plotting style
        sns.set_style("whitegrid")
        plt.rcParams['figure.figsize'] = (12, 6)
    
    def summary_statistics(self):
        """
        1. Compute and display summary statistics
        """
        print("\n" + "="*60)
        print("📊 PART 1: Summary Statistics")
        print("="*60 + "\n")
        
        numeric_cols = ['age', 'bmi', 'HbA1c_level', 'blood_glucose_level']
        
        summary_data = []
        
        for col in numeric_cols:
            stats_dict = {
                'Feature': col,
                'Mean': self.df[col].mean(),
                'Std': self.df[col].std(),
                'Min': self.df[col].min(),
                'Median': self.df[col].median(),
                'Max': self.df[col].max(),
                '% Missing': (self.df[col].isnull().sum() / len(self.df)) * 100
            }
            summary_data.append(stats_dict)
        
        summary_df = pd.DataFrame(summary_data)
        
        # Display in tabular format
        print(summary_df.to_string(index=False))
        
        # Additional categorical statistics
        print("\n📋 Categorical Variables:")
        print(f"  Males: {(self.df['gender'] == 'Male').sum()}")
        print(f"  Females: {(self.df['gender'] == 'Female').sum()}")
        
        print("\n🚬 Smoking History Counts:")
        smoking_counts = self.df['smoking_history'].value_counts()
        for category, count in smoking_counts.items():
            print(f"  {category}: {count}")
        
        diabetes_prev = self.df['diabetes'].mean() * 100
        print(f"\n💉 Diabetes Prevalence: {diabetes_prev:.2f}%")
        
        # Save to CSV
        summary_df.to_csv(os.path.join(self.output_dir, 'summary_statistics.csv'), index=False)
        print(f"\n✅ Summary saved to: {self.output_dir}/summary_statistics.csv")
        
        return summary_df
    
    def correlation_analysis(self):
        """
        2. Compute correlations with diabetes
        """
        print("\n" + "="*60)
        print("🔗 PART 2: Correlation & Feature Insights")
        print("="*60 + "\n")
        
        numeric_cols = ['age', 'bmi', 'HbA1c_level', 'blood_glucose_level', 
                       'hypertension', 'heart_disease']
        
        # Compute Pearson correlations with diabetes
        correlations = {}
        for col in numeric_cols:
            corr, p_value = stats.pearsonr(self.df[col], self.df['diabetes'])
            correlations[col] = corr
        
        # Sort by absolute correlation (highest to lowest)
        sorted_corr = dict(sorted(correlations.items(), 
                                 key=lambda x: abs(x[1]), 
                                 reverse=True))
        
        print("Correlations with Diabetes (sorted):")
        print("-" * 40)
        for feature, corr in sorted_corr.items():
            print(f"  {feature:25s}: {corr:7.4f}")
        
        # Save to JSON
        corr_path = os.path.join(self.output_dir, 'correlation.json')
        with open(corr_path, 'w') as f:
            json.dump(sorted_corr, f, indent=2)
        print(f"\n✅ Correlations saved to: {corr_path}")
        
        # Create correlation heatmap
        plt.figure(figsize=(10, 8))
        corr_matrix = self.df[numeric_cols + ['diabetes']].corr()
        sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0,
                   fmt='.3f', square=True, linewidths=1)
        plt.title('Feature Correlation Heatmap', fontsize=16, fontweight='bold')
        plt.tight_layout()
        heatmap_path = os.path.join(self.plots_dir, 'correlation_heatmap.png')
        plt.savefig(heatmap_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  Heatmap saved to: {heatmap_path}")
        
        return sorted_corr
    
    def risk_group_analysis(self):
        """
        3. Analyze diabetes prevalence in risk groups
        """
        print("\n" + "="*60)
        print("⚠️  PART 3: Risk Group Statistics")
        print("="*60 + "\n")
        
        risk_groups = []
        
        # Elderly
        elderly_mask = self.df['age'] >= 60
        risk_groups.append({
            'Cohort': 'Elderly',
            'Condition': 'age ≥ 60',
            'N': elderly_mask.sum(),
            'Diabetes %': self.df[elderly_mask]['diabetes'].mean() * 100
        })
        
        # Overweight
        overweight_mask = self.df['bmi'] >= 30
        risk_groups.append({
            'Cohort': 'Overweight',
            'Condition': 'BMI ≥ 30',
            'N': overweight_mask.sum(),
            'Diabetes %': self.df[overweight_mask]['diabetes'].mean() * 100
        })
        
        # Hypertension
        hypertension_mask = self.df['hypertension'] == 1
        risk_groups.append({
            'Cohort': 'Hypertension',
            'Condition': 'hypertension = 1',
            'N': hypertension_mask.sum(),
            'Diabetes %': self.df[hypertension_mask]['diabetes'].mean() * 100
        })
        
        # Heart Disease
        heart_disease_mask = self.df['heart_disease'] == 1
        risk_groups.append({
            'Cohort': 'Heart Disease',
            'Condition': 'heart_disease = 1',
            'N': heart_disease_mask.sum(),
            'Diabetes %': self.df[heart_disease_mask]['diabetes'].mean() * 100
        })
        
        # High Glucose
        high_glucose_mask = self.df['blood_glucose_level'] >= 180
        risk_groups.append({
            'Cohort': 'High Glucose',
            'Condition': 'blood_glucose_level ≥ 180',
            'N': high_glucose_mask.sum(),
            'Diabetes %': self.df[high_glucose_mask]['diabetes'].mean() * 100
        })
        
        # Smokers
        smoker_categories = ['current', 'ever', 'former']
        smoker_mask = self.df['smoking_history'].isin(smoker_categories)
        risk_groups.append({
            'Cohort': 'Smokers',
            'Condition': 'smoking_history ∈ {current, ever, former}',
            'N': smoker_mask.sum(),
            'Diabetes %': self.df[smoker_mask]['diabetes'].mean() * 100
        })
        
        risk_df = pd.DataFrame(risk_groups)
        
        print(risk_df.to_string(index=False))
        
        # Save to CSV
        risk_path = os.path.join(self.output_dir, 'risk_groups.csv')
        risk_df.to_csv(risk_path, index=False)
        print(f"\n✅ Risk groups saved to: {risk_path}")
        
        return risk_df
    
    def feature_distributions(self):
        """
        4. Generate distribution plots
        """
        print("\n" + "="*60)
        print("📈 PART 4: Feature Distributions")
        print("="*60 + "\n")
        
        numeric_cols = ['age', 'bmi', 'HbA1c_level', 'blood_glucose_level']
        
        # Histograms
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        axes = axes.ravel()
        
        for idx, col in enumerate(numeric_cols):
            axes[idx].hist(self.df[col], bins=30, color='skyblue', edgecolor='black', alpha=0.7)
            axes[idx].set_title(f'Distribution of {col}', fontsize=14, fontweight='bold')
            axes[idx].set_xlabel(col, fontsize=12)
            axes[idx].set_ylabel('Frequency', fontsize=12)
            axes[idx].grid(True, alpha=0.3)
        
        plt.tight_layout()
        hist_path = os.path.join(self.plots_dir, 'histograms.png')
        plt.savefig(hist_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  Histograms saved to: {hist_path}")
        
        # Boxplots by diabetes status
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        axes = axes.ravel()
        
        for idx, col in enumerate(numeric_cols):
            self.df.boxplot(column=col, by='diabetes', ax=axes[idx])
            axes[idx].set_title(f'{col} by Diabetes Status', fontsize=14, fontweight='bold')
            axes[idx].set_xlabel('Diabetes (0=No, 1=Yes)', fontsize=12)
            axes[idx].set_ylabel(col, fontsize=12)
        
        plt.suptitle('')  # Remove default title
        plt.tight_layout()
        boxplot_path = os.path.join(self.plots_dir, 'boxplots_by_diabetes.png')
        plt.savefig(boxplot_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  Boxplots saved to: {boxplot_path}")
        
        # Smoking history vs diabetes
        smoking_diabetes = self.df.groupby('smoking_history')['diabetes'].mean() * 100
        
        plt.figure(figsize=(12, 6))
        smoking_diabetes.sort_values(ascending=False).plot(kind='bar', color='coral', edgecolor='black')
        plt.title('Diabetes Prevalence by Smoking History', fontsize=16, fontweight='bold')
        plt.xlabel('Smoking History', fontsize=14)
        plt.ylabel('Diabetes Prevalence (%)', fontsize=14)
        plt.xticks(rotation=45)
        plt.grid(axis='y', alpha=0.3)
        plt.tight_layout()
        smoking_path = os.path.join(self.plots_dir, 'smoking_vs_diabetes.png')
        plt.savefig(smoking_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  Smoking chart saved to: {smoking_path}")
        
        print("\n✅ All distribution plots generated")
    
    def multicollinearity_check(self):
        """
        5. Check for multicollinearity
        """
        print("\n" + "="*60)
        print("🔍 PART 5: Multicollinearity Check")
        print("="*60 + "\n")
        
        numeric_predictors = ['age', 'bmi', 'HbA1c_level', 'blood_glucose_level', 
                             'hypertension', 'heart_disease']
        
        # Compute correlation matrix
        corr_matrix = self.df[numeric_predictors].corr()
        
        # Find high correlations (> 0.8, excluding diagonal)
        warnings = []
        
        for i in range(len(corr_matrix.columns)):
            for j in range(i+1, len(corr_matrix.columns)):
                col1 = corr_matrix.columns[i]
                col2 = corr_matrix.columns[j]
                corr_value = corr_matrix.iloc[i, j]
                
                if abs(corr_value) > 0.8:
                    warning_msg = f"⚠️  High correlation detected between {col1} and {col2} (r={corr_value:.2f})"
                    warnings.append(warning_msg)
                    print(warning_msg)
        
        if not warnings:
            message = "✅ No high multicollinearity detected (all correlations < 0.8)"
            print(message)
            warnings.append(message)
        
        # Save warnings to file
        multicoll_path = os.path.join(self.output_dir, 'multicollinearity.txt')
        with open(multicoll_path, 'w', encoding='utf-8') as f:
            f.write("Multicollinearity Analysis\n")
            f.write("="*60 + "\n\n")
            for warning in warnings:
                f.write(warning + "\n")
            f.write("\n" + "="*60 + "\n")
            f.write("\nFull Correlation Matrix:\n\n")
            f.write(corr_matrix.to_string())
        
        print(f"\n✅ Multicollinearity report saved to: {multicoll_path}")
        
        return warnings
    
    def run_complete_analysis(self):
        """
        Execute all analysis parts
        """
        print("\n" + "="*80)
        print("🚀 STARTING COMPREHENSIVE DIABETES DATA ANALYSIS")
        print("="*80)
        
        # Part 1: Summary Statistics
        self.summary_statistics()
        
        # Part 2: Correlation Analysis
        self.correlation_analysis()
        
        # Part 3: Risk Group Analysis
        self.risk_group_analysis()
        
        # Part 4: Feature Distributions
        self.feature_distributions()
        
        # Part 5: Multicollinearity Check
        self.multicollinearity_check()
        
        print("\n" + "="*80)
        print("✅ ANALYSIS COMPLETE! All outputs saved to:", self.output_dir)
        print("="*80 + "\n")
        
        # Create summary report
        self._generate_summary_report()
    
    def _generate_summary_report(self):
        """
        Generate a comprehensive summary report
        """
        report_path = os.path.join(self.output_dir, 'ANALYSIS_REPORT.md')
        
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("# Diabetes Data Analysis Report\n\n")
            f.write(f"**Generated:** {pd.Timestamp.now()}\n\n")
            f.write("---\n\n")
            
            f.write("## 📊 Summary\n\n")
            f.write(f"- **Total Records Analyzed:** {len(self.df)}\n")
            f.write(f"- **Diabetes Prevalence:** {self.df['diabetes'].mean()*100:.2f}%\n")
            f.write(f"- **Features:** {len(self.df.columns)}\n\n")
            
            f.write("## 📂 Generated Files\n\n")
            f.write("1. `summary_statistics.csv` - Descriptive statistics\n")
            f.write("2. `correlation.json` - Feature correlations with diabetes\n")
            f.write("3. `risk_groups.csv` - Diabetes prevalence in risk cohorts\n")
            f.write("4. `multicollinearity.txt` - Multicollinearity analysis\n")
            f.write("5. `plots/` - All visualizations\n\n")
            
            f.write("## 📈 Key Findings\n\n")
            
            # Top correlations
            corr_path = os.path.join(self.output_dir, 'correlation.json')
            with open(corr_path, 'r') as cf:
                correlations = json.load(cf)
            
            f.write("### Strongest Predictors (by correlation):\n\n")
            top_3 = list(correlations.items())[:3]
            for feature, corr in top_3:
                f.write(f"- **{feature}**: {corr:.4f}\n")
            
            f.write("\n### High-Risk Groups:\n\n")
            risk_df = pd.read_csv(os.path.join(self.output_dir, 'risk_groups.csv'))
            risk_df_sorted = risk_df.sort_values('Diabetes %', ascending=False)
            
            for _, row in risk_df_sorted.head(3).iterrows():
                f.write(f"- **{row['Cohort']}**: {row['Diabetes %']:.1f}% diabetes rate\n")
            
            f.write("\n---\n\n")
            f.write("*For detailed analysis, refer to individual output files and visualizations.*\n")
        
        print(f"📄 Summary report generated: {report_path}")

# Run complete analysis
if __name__ == '__main__':
    analysis = DiabetesAnalysis()
    analysis.run_complete_analysis()