# src/evaluator.py
import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report, 
    confusion_matrix, 
    roc_auc_score, 
    f1_score, 
    matthews_corrcoef,
    roc_curve  # Essential for mapping the metric coordinates
)

class Evaluator:
    def __init__(self, class_names=None):
        self.class_names = class_names or ['Walking', 'Running']
        self.results = {}

    def evaluate(self, model, X_test, y_test, output_dir):
        # Remove verbose to avoid logging arrays, flatten output arrays cleanly
        y_pred_prob = model.predict(X_test, verbose=0).flatten()
        y_pred = (y_pred_prob >= 0.5).astype(int)

        # Capture Keras metrics arrays correctly
        loss, accuracy = model.evaluate(X_test, y_test, verbose=0)

        self.results = {
            'accuracy': accuracy,
            'f1': f1_score(y_test, y_pred),
            'auc_roc': roc_auc_score(y_test, y_pred_prob),
            'mcc': matthews_corrcoef(y_test, y_pred),
            'loss': loss,
            'y_pred': y_pred,
            'y_pred_prob': y_pred_prob,
            'cm': confusion_matrix(y_test, y_pred)
        }

        # Build a detailed text-based classification layout report
        report_text = classification_report(
            y_test, 
            y_pred, 
            target_names=self.class_names
        )
        
        # FIX: Dynamically link save destination path using the forwarded output_dir variable
        report_path = os.path.join(output_dir, "classification_report.txt")
        with open(report_path, "w", encoding="utf-8") as f:
            f.write("=============================================\n")
            f.write("      PRODUCTION CLASSIFICATION REPORT\n")
            f.write("=============================================\n")
            f.write(report_text)

        self._print_metrics()
        return self.results

    def plot_training_history(self, history, output_dir):
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        axes[0].plot(history.history['accuracy'], label='Train')
        axes[0].plot(history.history['val_accuracy'], label='Validation')
        axes[0].set_title('Accuracy')
        axes[0].legend()

        axes[1].plot(history.history['loss'], label='Train')
        axes[1].plot(history.history['val_loss'], label='Validation')
        axes[1].set_title('Loss')
        axes[1].legend()
        plt.tight_layout()
        
        save_path = os.path.join(output_dir, 'training_history_curves.png')
        plt.savefig(save_path, bbox_inches='tight', dpi=300)
        plt.close()

    def plot_confusion_matrix(self, output_dir):
        plt.figure(figsize=(6, 5))
        cm = self.results['cm']
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=self.class_names, yticklabels=self.class_names)
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.title('Confusion Matrix')
        plt.tight_layout()
        
        save_path = os.path.join(output_dir, 'confusion_matrix.png')
        plt.savefig(save_path, bbox_inches='tight', dpi=300)
        plt.close()

    # FIX: Re-introduced the missing plot logic function layout block
    def plot_roc_curve(self, y_test, output_dir):
        """
        Generates and saves the visual Receiver Operating Characteristic (ROC) curve.
        """
        plt.figure(figsize=(6, 5))
        y_pred_prob = self.results['y_pred_prob']
        
        fpr, tpr, _ = roc_curve(y_test, y_pred_prob)
        auc_score = self.results['auc_roc']
        
        plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC Curve (AUC = {auc_score:.4f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Guessing (AUC = 0.5000)')
        
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate (FPR)')
        plt.ylabel('True Positive Rate (TPR)')
        plt.title('Receiver Operating Characteristic (ROC) Curve')
        plt.legend(loc="lower right")
        plt.tight_layout()
        
        save_path = os.path.join(output_dir, 'auc_roc_curve.png')
        plt.savefig(save_path, bbox_inches='tight', dpi=300)
        plt.close()

    def run(self, model, X_test, y_test, history, output_dir="reports"):
        # Ensure the report directory exists on disk before saving files
        os.makedirs(output_dir, exist_ok=True)
        
        # Pass output_dir parameter to isolate reports cleanly
        self.evaluate(model, X_test, y_test, output_dir)
        self.plot_training_history(history, output_dir)
        self.plot_confusion_matrix(output_dir)
        self.plot_roc_curve(y_test, output_dir)
        
        print(f"Visual report summaries exported successfully to: '{output_dir}/'")
        return self.results

    def _print_metrics(self):
        r = self.results
        print("\n" + "="*45)
        print("   MODEL EVALUATION RESULTS")
        print("="*45)
        print(f"   Accuracy  : {r['accuracy']*100:.2f}%")
        print(f"   F1-Score  : {r['f1']:.4f}")
        print(f"   AUC-ROC   : {r['auc_roc']:.4f}")
        print(f"   MCC       : {r['mcc']:.4f}")
        print(f"   Loss      : {r['loss']:.4f}")
        print("="*45)