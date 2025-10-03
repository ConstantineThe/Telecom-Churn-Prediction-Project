from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix, roc_curve, auc
from sklearn.tree import DecisionTreeClassifier
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

class ModelEvaluator:
    def __init__(self):
        self.avg_customer_value = 50  # Average monthly revenue per customer
        self.retention_cost = 20      # Cost of retention action per customer
        self.churn_cost = 200         # Cost of losing a customer (acquisition cost)
    def compute_metrics(self, y_true, y_pred, y_prob=None):
        """Compute classification metrics and business impact."""
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, zero_division=0),
            'recall': recall_score(y_true, y_pred, zero_division=0)
        }
        
        # Calculate business metrics
        tp = sum((y_true == 1) & (y_pred == 1))  # True Positives
        fp = sum((y_true == 0) & (y_pred == 1))  # False Positives
        fn = sum((y_true == 1) & (y_pred == 0))  # False Negatives
        
        # Calculate costs and savings
        retention_cost = (tp + fp) * self.retention_cost
        saved_customers = tp
        saved_revenue = saved_customers * self.avg_customer_value * 12  # Annual revenue
        missed_opp_cost = fn * self.churn_cost
        
        metrics.update({
            'retained_customers': saved_customers,
            'annual_saved_revenue': saved_revenue,
            'retention_program_cost': retention_cost,
            'missed_opportunity_cost': missed_opp_cost,
            'net_impact': saved_revenue - retention_cost - missed_opp_cost
        })
        
        if y_prob is not None:
            fpr, tpr, _ = roc_curve(y_true, y_prob[:, 1])
            metrics['roc_auc'] = auc(fpr, tpr)
            metrics['fpr'] = fpr
            metrics['tpr'] = tpr
        
        return metrics

    def plot_roc_curves(self, models_metrics):
        """Plot ROC curves for all models."""
        plt.figure(figsize=(10, 6))
        
        for model_name, metrics in models_metrics.items():
            if 'fpr' in metrics and 'tpr' in metrics:
                plt.plot(metrics['fpr'], metrics['tpr'], 
                        label=f'{model_name} (AUC = {metrics["roc_auc"]:.2f})')
        
        plt.plot([0, 1], [0, 1], 'k--', label='Random Prediction')
        plt.xlabel('False Positive Rate (False Alarms)')
        plt.ylabel('True Positive Rate (Caught Churners)')
        plt.title('Model Performance Comparison (ROC Curves)')
        plt.legend(loc='lower right')
        plt.grid(True, alpha=0.3)
        plt.show()

    def plot_feature_importance(self, model, feature_names, model_name):
        """Plot feature importance."""
        if isinstance(model, DecisionTreeClassifier):
            importance = model.feature_importances_
        else:
            importance = np.abs(model.coef_[0])
        
        # Create feature importance dataframe
        feat_imp = pd.DataFrame({
            'Feature': feature_names,
            'Importance': importance
        }).sort_values('Importance', ascending=True)
        
        # Plot
        plt.figure(figsize=(10, 6))
        plt.barh(y=np.arange(len(feat_imp)), width=feat_imp['Importance'])
        plt.yticks(np.arange(len(feat_imp)), feat_imp['Feature'])
        plt.xlabel('Importance Score')
        plt.title(f'What Drives Customer Churn? ({model_name})')
        plt.tight_layout()
        plt.show()

    def plot_confusion_matrix(self, y_true, y_pred, model_name):
        """Plot business-friendly confusion matrix."""
        cm = confusion_matrix(y_true, y_pred)
        plt.figure(figsize=(10, 8))
        
        # Calculate percentages
        cm_percent = cm.astype('float') / cm.sum() * 100
        
        # Create annotation text with counts and percentages
        annot = np.empty_like(cm, dtype=str)
        np.fill_diagonal(annot, [f'{x}\n({y:.1f}%)' for x, y in zip(np.diag(cm), np.diag(cm_percent))])
        mask = ~np.eye(cm.shape[0], dtype=bool)
        annot[mask] = [f'{x}\n({y:.1f}%)' for x, y in zip(cm[mask], cm_percent[mask])]
        
        # Create heatmap
        sns.heatmap(cm, annot=annot, fmt='', cmap='RdYlGn_r', square=True)
        
        # Improve labels
        plt.title(f'Prediction Results - {model_name}', pad=20, size=14)
        plt.ylabel('Actual Customer Behavior', size=12)
        plt.xlabel('Model Prediction', size=12)
        
        # Improve tick labels
        plt.yticks([0.5, 1.5], ['Stayed', 'Churned'], rotation=0)
        plt.xticks([0.5, 1.5], ['Stay', 'Churn'])
        
        plt.tight_layout()
        plt.show()

    def compare_models(self, models_metrics):
        """Compare models with business-friendly visualization."""
        # Prepare metrics
        tech_metrics = pd.DataFrame({
            name: {
                'Accuracy': m['accuracy'],
                'Precision': m['precision'],
                'Recall': m['recall']
            } for name, m in models_metrics.items()
        }).T
        
        business_metrics = pd.DataFrame({
            name: {
                'Retained Customers': m['retained_customers'],
                'Annual Revenue Saved': m['annual_saved_revenue'],
                'Program Cost': m['retention_program_cost'],
                'Net Impact': m['net_impact']
            } for name, m in models_metrics.items()
        }).T
        
        # Rename index
        tech_metrics.index = [name.replace('_', ' ').title() for name in tech_metrics.index]
        business_metrics.index = tech_metrics.index
        
        # Plot technical metrics
        plt.figure(figsize=(15, 6))
        plt.subplot(1, 2, 1)
        
        bar_width = 0.25
        x = np.arange(len(tech_metrics))
        
        plt.bar(x - bar_width, tech_metrics['Accuracy'], bar_width,
                label='Accuracy', color='#2ecc71', alpha=0.8)
        plt.bar(x, tech_metrics['Precision'], bar_width,
                label='Precision', color='#3498db', alpha=0.8)
        plt.bar(x + bar_width, tech_metrics['Recall'], bar_width,
                label='Recall', color='#9b59b6', alpha=0.8)
        
        plt.title('Model Technical Performance', size=12)
        plt.xlabel('Model Type')
        plt.ylabel('Score (0-1)')
        plt.xticks(x, tech_metrics.index)
        plt.legend()
        
        # Plot business impact
        plt.subplot(1, 2, 2)
        business_plot = business_metrics[['Annual Revenue Saved', 'Program Cost', 'Net Impact']] / 1000
        business_plot.plot(kind='bar', width=0.8)
        plt.title('Business Impact (Thousands $)', size=12)
        plt.xlabel('Model Type')
        plt.ylabel('Amount ($K)')
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        
        plt.tight_layout()
        plt.show()
        
        # Print detailed report
        print("\n=== Model Performance Report ===")
        for model in tech_metrics.index:
            print(f"\n{model} Model Summary:")
            print("Technical Performance:")
            print(f"  • Accuracy: {tech_metrics.loc[model, 'Accuracy']:.1%}")
            print(f"  • Precision: {tech_metrics.loc[model, 'Precision']:.1%} of predicted churners actually churned")
            print(f"  • Recall: {tech_metrics.loc[model, 'Recall']:.1%} of actual churners were identified")
            
            print("\nBusiness Impact:")
            print(f"  • Customers Retained: {business_metrics.loc[model, 'Retained Customers']:.0f}")
            print(f"  • Annual Revenue Saved: ${business_metrics.loc[model, 'Annual Revenue Saved']:,.2f}")
            print(f"  • Retention Program Cost: ${business_metrics.loc[model, 'Program Cost']:,.2f}")
            print(f"  • Net Financial Impact: ${business_metrics.loc[model, 'Net Impact']:,.2f}")
        
        # Provide recommendations
        best_model = business_metrics.loc[business_metrics['Net Impact'].idxmax()]
        print(f"\n=== Recommendations ===")
        print(f"• Recommended Model: {business_metrics['Net Impact'].idxmax()}")
        print(f"• Expected Annual Impact: ${best_model['Net Impact']:,.2f}")
        print("• Next Steps:")
        print("  1. Implement retention program focusing on high-risk customers")
        print("  2. Monitor actual vs. predicted churn rates")
        print("  3. Refine model with actual results feedback")
        
        return tech_metrics, business_metrics
        
        # Create comparison plot
        plt.figure(figsize=(12, 6))
        
        # Plot each metric
        bar_width = 0.25
        x = np.arange(len(metrics_df))
        
        plt.bar(x - bar_width, metrics_df['Accuracy'], bar_width, 
                label='Accuracy', color='#2ecc71', alpha=0.8)
        plt.bar(x, metrics_df['Precision'], bar_width,
                label='Precision', color='#3498db', alpha=0.8)
        plt.bar(x + bar_width, metrics_df['Recall'], bar_width,
                label='Recall', color='#9b59b6', alpha=0.8)
        
        # Customize plot
        plt.title('Model Performance Comparison', pad=20, size=14)
        plt.xlabel('Model Type', size=12)
        plt.ylabel('Score (0-1)', size=12)
        plt.xticks(x, metrics_df.index)
        plt.legend(title='Metrics', title_fontsize=12)
        
        # Add value labels on bars
        for i in x:
            for j, col in enumerate(['Accuracy', 'Precision', 'Recall']):
                plt.text(i + (j-1)*bar_width, metrics_df.iloc[i][col],
                        f'{metrics_df.iloc[i][col]:.2f}',
                        ha='center', va='bottom')
        
        plt.tight_layout()
        plt.show()
        
        # Print summary table
        print("\n=== Model Performance Summary ===")
        summary_df = metrics_df.round(3) * 100
        for model in summary_df.index:
            print(f"\n{model}:")
            print(f"  • Accuracy: {summary_df.loc[model, 'Accuracy']:.1f}%")
            print(f"  • Precision: {summary_df.loc[model, 'Precision']:.1f}% of predicted churners actually churned")
            print(f"  • Recall: {summary_df.loc[model, 'Recall']:.1f}% of actual churners were identified")
        
        return metrics_df