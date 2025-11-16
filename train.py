
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import json
import pickle
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Set seaborn style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)

# Sklearn imports
from sklearn.model_selection import (
    train_test_split, cross_val_score, GridSearchCV, 
    StratifiedKFold, learning_curve
)
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    roc_curve, auc, precision_recall_curve
)

# ============================================================================
# CONFIGURATION
# ============================================================================

class Config:
    """Configuration settings"""
    RANDOM_STATE = 42
    TEST_SIZE = 0.2
    CV_FOLDS = 5
    
    # Missing value codes to replace
    MISSING_CODES = [-4, 8, 9, 88, 99, 888, 999, 8888, 9999]
    
    # Random Forest parameters
    RF_PARAMS = {
        'n_estimators': 300,
        'max_depth': 15,
        'min_samples_split': 5,
        'min_samples_leaf': 2,
        'max_features': 'sqrt',
        'bootstrap': True,
        'random_state': RANDOM_STATE,
        'n_jobs': -1,
        'class_weight': 'balanced'  # Handle imbalanced data
    }
    
    # Hyperparameter tuning grid
    PARAM_GRID = {
        'n_estimators': [100, 200, 300, 500],
        'max_depth': [10, 15, 20, 25, None],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4],
        'max_features': ['sqrt', 'log2'],
        'bootstrap': [True, False]
    }

# Set seeds
np.random.seed(Config.RANDOM_STATE)

# ============================================================================
# 1. DATA LOADING AND INITIAL EXPLORATION
# ============================================================================

class DataLoader:
    """Load and perform initial data exploration"""
    
    @staticmethod
    def load_data(filepath='Data/raw/nonmedical_features_only.csv'):
        """Load dataset"""
        print("="*80)
        print("LOADING DATA")
        print("="*80)
        
        df = pd.read_csv(filepath)
        print(f"✓ Loaded: {df.shape[0]} rows × {df.shape[1]} columns")
        
        return df
    
    @staticmethod
    def explore_data(df):
        """Initial data exploration"""
        print("\n" + "="*80)
        print("DATA EXPLORATION")
        print("="*80)
        
        print(f"\nDataset Info:")
        print(f"  Shape: {df.shape}")
        print(f"  Unique Participants: {df['NACCID'].nunique()}")
        print(f"  Total Visits: {len(df)}")
        
        print(f"\nFeatures ({len(df.columns)}):")
        for i, col in enumerate(df.columns, 1):
            print(f"  {i:2d}. {col}")
        
        # Target distribution
        if 'DEMENTED' in df.columns:
            print(f"\nTarget Variable (DEMENTED):")
            print(df['DEMENTED'].value_counts())
            print(f"\nClass Balance:")
            print(df['DEMENTED'].value_counts(normalize=True))
            
            # Check for class imbalance
            imbalance_ratio = df['DEMENTED'].value_counts().iloc[0] / df['DEMENTED'].value_counts().iloc[1]
            print(f"\nImbalance Ratio: {imbalance_ratio:.2f}:1")
            if imbalance_ratio > 3:
                print("⚠ Significant class imbalance detected!")
        
        return df

# ============================================================================
# 2. DATA PREPROCESSING
# ============================================================================

class DataPreprocessor:
    """Handle data preprocessing"""
    
    def __init__(self, missing_codes=None):
        self.missing_codes = missing_codes or Config.MISSING_CODES
        self.scaler = StandardScaler()
        self.feature_names = None
        
    def clean_missing_values(self, df):
        """Replace missing codes with NaN"""
        print("\n" + "="*80)
        print("CLEANING MISSING VALUES")
        print("="*80)
        
        df_clean = df.copy()
        
        # Replace missing codes
        for col in df_clean.columns:
            if col not in ['NACCID', 'DEMENTED']:
                if df_clean[col].dtype in ['int64', 'float64']:
                    mask = df_clean[col].isin(self.missing_codes)
                    n_replaced = mask.sum()
                    if n_replaced > 0:
                        print(f"  {col}: Replaced {n_replaced} missing codes")
                        df_clean.loc[mask, col] = np.nan
        
        # Report missing data
        missing_summary = df_clean.isnull().sum()
        missing_summary = missing_summary[missing_summary > 0]
        if len(missing_summary) > 0:
            print(f"\nMissing Data Summary:")
            for col, count in missing_summary.items():
                pct = (count / len(df_clean)) * 100
                print(f"  {col}: {count} ({pct:.1f}%)")
        
        return df_clean
    
    def impute_features(self, df):
        """Impute missing values"""
        print("\n✓ Imputing missing values...")
        
        df_imputed = df.copy()
        
        # Strategy: Use median for numeric, mode for categorical
        for col in df_imputed.columns:
            if col not in ['NACCID', 'DEMENTED']:
                if df_imputed[col].isnull().sum() > 0:
                    if df_imputed[col].dtype in ['int64', 'float64']:
                        # Use median
                        median_val = df_imputed[col].median()
                        df_imputed[col].fillna(median_val, inplace=True)
                    else:
                        # Use mode
                        mode_val = df_imputed[col].mode()[0]
                        df_imputed[col].fillna(mode_val, inplace=True)
        
        print("✓ Imputation complete")
        return df_imputed
    
    def prepare_features(self, df):
        """Prepare features for modeling"""
        print("\n" + "="*80)
        print("PREPARING FEATURES")
        print("="*80)
        
        # Separate features and target
        X = df.drop(columns=['NACCID', 'DEMENTED'])
        y = df['DEMENTED']
        
        self.feature_names = X.columns.tolist()
        
        print(f"✓ Features: {X.shape[1]}")
        print(f"✓ Samples: {X.shape[0]}")
        print(f"✓ Target classes: {y.nunique()}")
        
        return X, y
    
    def fit_transform(self, X):
        """Fit and transform features"""
        X_scaled = pd.DataFrame(
            self.scaler.fit_transform(X),
            columns=X.columns,
            index=X.index
        )
        return X_scaled
    
    def transform(self, X):
        """Transform features"""
        X_scaled = pd.DataFrame(
            self.scaler.transform(X),
            columns=X.columns,
            index=X.index
        )
        return X_scaled

# ============================================================================
# 3. MODEL TRAINING
# ============================================================================

class RandomForestModel:
    """Random Forest Classifier wrapper"""
    
    def __init__(self, params=None):
        self.params = params or Config.RF_PARAMS
        self.model = RandomForestClassifier(**self.params)
        self.is_trained = False
        
    def train(self, X_train, y_train):
        """Train the model"""
        print("\n" + "="*80)
        print("TRAINING RANDOM FOREST MODEL")
        print("="*80)
        
        print(f"\nModel Parameters:")
        for key, value in self.params.items():
            print(f"  {key}: {value}")
        
        print(f"\nTraining on {X_train.shape[0]} samples...")
        self.model.fit(X_train, y_train)
        self.is_trained = True
        
        print("✓ Training complete!")
        return self
    
    def predict(self, X):
        """Make predictions"""
        if not self.is_trained:
            raise ValueError("Model must be trained before prediction!")
        return self.model.predict(X)
    
    def predict_proba(self, X):
        """Predict probabilities"""
        if not self.is_trained:
            raise ValueError("Model must be trained before prediction!")
        return self.model.predict_proba(X)
    
    def cross_validate(self, X, y, cv=5):
        """Perform cross-validation"""
        print(f"\n✓ Performing {cv}-fold cross-validation...")
        
        cv_scores = cross_val_score(
            self.model, X, y, cv=cv, 
            scoring='roc_auc', n_jobs=-1
        )
        
        print(f"  CV AUC Scores: {cv_scores}")
        print(f"  Mean CV AUC: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
        
        return cv_scores
    
    def get_feature_importance(self, feature_names):
        """Get feature importance"""
        if not self.is_trained:
            raise ValueError("Model must be trained first!")
        
        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        return importance_df

# ============================================================================
# 4. HYPERPARAMETER TUNING
# ============================================================================

class HyperparameterTuner:
    """Hyperparameter tuning using GridSearchCV"""
    
    @staticmethod
    def tune(X_train, y_train, param_grid=None, cv=5):
        """Tune hyperparameters"""
        print("\n" + "="*80)
        print("HYPERPARAMETER TUNING")
        print("="*80)
        
        param_grid = param_grid or Config.PARAM_GRID
        
        print(f"✓ Testing {len(param_grid)} parameter combinations...")
        print(f"✓ Using {cv}-fold cross-validation")
        
        rf = RandomForestClassifier(random_state=Config.RANDOM_STATE, n_jobs=-1)
        
        grid_search = GridSearchCV(
            rf, param_grid, cv=cv, 
            scoring='roc_auc', n_jobs=-1, 
            verbose=1
        )
        
        grid_search.fit(X_train, y_train)
        
        print(f"\n✓ Best parameters found:")
        for key, value in grid_search.best_params_.items():
            print(f"  {key}: {value}")
        
        print(f"\n✓ Best CV AUC: {grid_search.best_score_:.4f}")
        
        return grid_search.best_estimator_, grid_search.best_params_

# ============================================================================
# 5. MODEL EVALUATION
# ============================================================================

class ModelEvaluator:
    """Comprehensive model evaluation"""
    
    @staticmethod
    def evaluate(model, X_test, y_test, X_train=None, y_train=None):
        """Evaluate model performance"""
        print("\n" + "="*80)
        print("MODEL EVALUATION")
        print("="*80)
        
        # Predictions
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        # Calculate metrics
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, zero_division=0),
            'recall': recall_score(y_test, y_pred, zero_division=0),
            'f1_score': f1_score(y_test, y_pred, zero_division=0),
            'roc_auc': roc_auc_score(y_test, y_pred_proba)
        }
        
        # Print metrics
        print(f"\nTest Set Performance:")
        print(f"  Accuracy:  {metrics['accuracy']:.4f}")
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Recall:    {metrics['recall']:.4f}")
        print(f"  F1-Score:  {metrics['f1_score']:.4f}")
        print(f"  AUC-ROC:   {metrics['roc_auc']:.4f}")
        
        # Classification report
        print(f"\nClassification Report:")
        print(classification_report(y_test, y_pred, target_names=['No Dementia', 'Dementia']))
        
        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        print(f"\nConfusion Matrix:")
        print(f"                Predicted")
        print(f"              No    Yes")
        print(f"Actual  No   {cm[0,0]:4d}  {cm[0,1]:4d}")
        print(f"        Yes  {cm[1,0]:4d}  {cm[1,1]:4d}")
        
        # Training set performance (if provided)
        if X_train is not None and y_train is not None:
            y_train_pred = model.predict(X_train)
            train_accuracy = accuracy_score(y_train, y_train_pred)
            print(f"\nTraining Set Accuracy: {train_accuracy:.4f}")
            
            # Check for overfitting
            overfit_gap = train_accuracy - metrics['accuracy']
            print(f"Overfit Gap: {overfit_gap:.4f}")
            if overfit_gap > 0.1:
                print("⚠ Warning: Possible overfitting detected!")
        
        return metrics, y_pred, y_pred_proba

# ============================================================================
# 6. VISUALIZATION
# ============================================================================

class Visualizer:
    """Create visualizations"""
    
    @staticmethod
    def plot_confusion_matrix(y_test, y_pred, save_path='confusion_matrix.png'):
        """Plot confusion matrix"""
        cm = confusion_matrix(y_test, y_pred)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=['No Dementia', 'Dementia'],
                    yticklabels=['No Dementia', 'Dementia'],
                    cbar_kws={'label': 'Count'})
        plt.title('Confusion Matrix\nRandom Forest Classifier', 
                 fontsize=14, fontweight='bold', pad=20)
        plt.ylabel('True Label', fontsize=12, fontweight='bold')
        plt.xlabel('Predicted Label', fontsize=12, fontweight='bold')
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved: {save_path}")
        plt.show()
    
    @staticmethod
    def plot_roc_curve(y_test, y_pred_proba, save_path='roc_curve.png'):
        """Plot ROC curve"""
        fpr, tpr, thresholds = roc_curve(y_test, y_pred_proba)
        roc_auc = auc(fpr, tpr)
        
        plt.figure(figsize=(10, 8))
        plt.plot(fpr, tpr, color='darkorange', lw=3, 
                label=f'ROC curve (AUC = {roc_auc:.4f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', 
                label='Random Classifier')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate', fontsize=12, fontweight='bold')
        plt.ylabel('True Positive Rate', fontsize=12, fontweight='bold')
        plt.title('ROC Curve - Random Forest\nDementia Prediction', 
                 fontsize=14, fontweight='bold', pad=20)
        plt.legend(loc='lower right', fontsize=11)
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved: {save_path}")
        plt.show()
    
    @staticmethod
    def plot_feature_importance(importance_df, top_n=15, save_path='feature_importance.png'):
        """Plot feature importance"""
        top_features = importance_df.head(top_n)
        
        plt.figure(figsize=(10, 8))
        colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(top_features)))
        plt.barh(top_features['feature'], top_features['importance'], 
                color=colors, edgecolor='black', alpha=0.8)
        plt.xlabel('Importance Score', fontsize=12, fontweight='bold')
        plt.ylabel('Feature', fontsize=12, fontweight='bold')
        plt.title(f'Top {top_n} Feature Importances\nRandom Forest Model', 
                 fontsize=14, fontweight='bold', pad=20)
        plt.gca().invert_yaxis()
        plt.grid(axis='x', alpha=0.3)
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved: {save_path}")
        plt.show()
    
    @staticmethod
    def plot_precision_recall_curve(y_test, y_pred_proba, save_path='precision_recall_curve.png'):
        """Plot precision-recall curve"""
        precision, recall, thresholds = precision_recall_curve(y_test, y_pred_proba)
        pr_auc = auc(recall, precision)
        
        plt.figure(figsize=(10, 8))
        plt.plot(recall, precision, color='blue', lw=3, 
                label=f'PR curve (AUC = {pr_auc:.4f})')
        plt.xlabel('Recall', fontsize=12, fontweight='bold')
        plt.ylabel('Precision', fontsize=12, fontweight='bold')
        plt.title('Precision-Recall Curve\nRandom Forest Model', 
                 fontsize=14, fontweight='bold', pad=20)
        plt.legend(loc='lower left', fontsize=11)
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved: {save_path}")
        plt.show()

# ============================================================================
# 7. MODEL PERSISTENCE
# ============================================================================

class ModelPersistence:
    """Save and load models"""
    
    @staticmethod
    def save_model(model, filepath='random_forest_model.pkl'):
        """Save trained model"""
        with open(filepath, 'wb') as f:
            pickle.dump(model, f)
        print(f"✓ Model saved: {filepath}")
    
    @staticmethod
    def load_model(filepath='random_forest_model.pkl'):
        """Load trained model"""
        with open(filepath, 'rb') as f:
            model = pickle.load(f)
        print(f"✓ Model loaded: {filepath}")
        return model
    
    @staticmethod
    def save_scaler(scaler, filepath='scaler.pkl'):
        """Save scaler"""
        with open(filepath, 'wb') as f:
            pickle.dump(scaler, f)
        print(f"✓ Scaler saved: {filepath}")
    
    @staticmethod
    def load_scaler(filepath='scaler.pkl'):
        """Load scaler"""
        with open(filepath, 'rb') as f:
            scaler = pickle.load(f)
        print(f"✓ Scaler loaded: {filepath}")
        return scaler
    
    @staticmethod
    def save_metrics(metrics, filepath='metrics.json'):
        """Save metrics to JSON"""
        with open(filepath, 'w') as f:
            json.dump(metrics, f, indent=4)
        print(f"✓ Metrics saved: {filepath}")

# ============================================================================
# 8. MAIN TRAINING PIPELINE
# ============================================================================

def main_training_pipeline(filepath='Data/raw/nonmedical_features_only.csv', tune_hyperparams=False):
    """Main training pipeline"""
    
    print("\n" + "🚀"*40)
    print("RANDOM FOREST DEMENTIA PREDICTION - TRAINING PIPELINE")
    print("🚀"*40 + "\n")
    
    # 1. Load data
    loader = DataLoader()
    df = loader.load_data(filepath)
    df = loader.explore_data(df)
    
    # 2. Preprocess
    preprocessor = DataPreprocessor()
    df_clean = preprocessor.clean_missing_values(df)
    df_imputed = preprocessor.impute_features(df_clean)
    X, y = preprocessor.prepare_features(df_imputed)
    
    # 3. Split data
    print("\n" + "="*80)
    print("SPLITTING DATA")
    print("="*80)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=Config.TEST_SIZE, 
        random_state=Config.RANDOM_STATE, stratify=y
    )
    print(f"✓ Training set: {X_train.shape[0]} samples")
    print(f"✓ Test set: {X_test.shape[0]} samples")
    
    # 4. Scale features
    print("\n✓ Scaling features...")
    X_train_scaled = preprocessor.fit_transform(X_train)
    X_test_scaled = preprocessor.transform(X_test)
    
    # 5. Train model
    if tune_hyperparams:
        # Hyperparameter tuning
        tuner = HyperparameterTuner()
        best_model, best_params = tuner.tune(X_train_scaled, y_train)
        rf_model = RandomForestModel(params=best_params)
        rf_model.model = best_model
        rf_model.is_trained = True
    else:
        # Train with default/configured parameters
        rf_model = RandomForestModel()
        rf_model.train(X_train_scaled, y_train)
    
    # 6. Cross-validation
    cv_scores = rf_model.cross_validate(X_train_scaled, y_train, cv=Config.CV_FOLDS)
    
    # 7. Evaluate
    evaluator = ModelEvaluator()
    metrics, y_pred, y_pred_proba = evaluator.evaluate(
        rf_model.model, X_test_scaled, y_test, X_train_scaled, y_train
    )
    
    # Add CV scores to metrics
    metrics['cv_auc_mean'] = cv_scores.mean()
    metrics['cv_auc_std'] = cv_scores.std()
    
    # 8. Feature importance
    print("\n" + "="*80)
    print("FEATURE IMPORTANCE ANALYSIS")
    print("="*80)
    importance_df = rf_model.get_feature_importance(X.columns)
    print("\nTop 10 Most Important Features:")
    print(importance_df.head(10).to_string(index=False))
    
    # 9. Visualizations
    print("\n" + "="*80)
    print("GENERATING VISUALIZATIONS")
    print("="*80)
    viz = Visualizer()
    viz.plot_confusion_matrix(y_test, y_pred)
    viz.plot_roc_curve(y_test, y_pred_proba)
    viz.plot_feature_importance(importance_df)
    viz.plot_precision_recall_curve(y_test, y_pred_proba)
    
    # 10. Save artifacts
    print("\n" + "="*80)
    print("SAVING MODEL ARTIFACTS")
    print("="*80)
    persistence = ModelPersistence()
    persistence.save_model(rf_model.model, 'random_forest_model.pkl')
    persistence.save_scaler(preprocessor.scaler, 'scaler.pkl')
    persistence.save_metrics(metrics, 'metrics.json')
    importance_df.to_csv('feature_importance.csv', index=False)
    print("✓ Feature importance saved: feature_importance.csv")
    
    print("\n" + "✅"*40)
    print("TRAINING PIPELINE COMPLETE!")
    print("✅"*40 + "\n")
    
    print("📁 Generated Files:")
    print("  1. random_forest_model.pkl - Trained model")
    print("  2. scaler.pkl - Feature scaler")
    print("  3. metrics.json - Performance metrics")
    print("  4. feature_importance.csv - Feature rankings")
    print("  5. confusion_matrix.png - Confusion matrix plot")
    print("  6. roc_curve.png - ROC curve")
    print("  7. feature_importance.png - Feature importance plot")
    print("  8. precision_recall_curve.png - PR curve")
    
    return rf_model, preprocessor, metrics, importance_df

# ============================================================================
# 9. PREDICTION FUNCTION
# ============================================================================

def predict_new_data(new_data_path, model_path='random_forest_model.pkl', 
                     scaler_path='scaler.pkl'):
    """Make predictions on new data"""
    print("\n" + "="*80)
    print("MAKING PREDICTIONS ON NEW DATA")
    print("="*80)
    
    # Load artifacts
    persistence = ModelPersistence()
    model = persistence.load_model(model_path)
    scaler = persistence.load_scaler(scaler_path)
    
    # Load new data
    df_new = pd.read_csv(new_data_path)
    print(f"✓ Loaded {len(df_new)} samples")
    
    # Preprocess (assuming same structure)
    X_new = df_new.drop(columns=['NACCID', 'DEMENTED'], errors='ignore')
    X_new_scaled = scaler.transform(X_new)
    
    # Predict
    predictions = model.predict(X_new_scaled)
    probabilities = model.predict_proba(X_new_scaled)
    
    # Create results dataframe
    results_df = pd.DataFrame({
        'NACCID': df_new['NACCID'],
        'Prediction': predictions,
        'Probability_No_Dementia': probabilities[:, 0],
        'Probability_Dementia': probabilities[:, 1]
    })
    
    results_df.to_csv('predictions.csv', index=False)
    print("✓ Predictions saved: predictions.csv")
    
    return results_df

# ============================================================================
# RUN PIPELINE
# ============================================================================

if __name__ == "__main__":
    # Train model
    rf_model, preprocessor, metrics, importance_df = main_training_pipeline(
        filepath='Data/raw/nonmedical_features_only.csv',
        tune_hyperparams=False  # Set to True for hyperparameter tuning
    )
    
    print("\n" + "="*80)
    print("FINAL MODEL SUMMARY")
    print("="*80)
    print(f"\n🎯 Model: Random Forest Classifier")
    print(f"📊 Test AUC-ROC: {metrics['roc_auc']:.4f}")
    print(f"📈 Test Accuracy: {metrics['accuracy']:.4f}")
    print(f"🔁 CV AUC: {metrics['cv_auc_mean']:.4f} ± {metrics['cv_auc_std']:.4f}")
    print(f"\n🏆 Top 3 Features:")
    for i, row in importance_df.head(3).iterrows():
        print(f"   {i+1}. {row['feature']}: {row['importance']:.4f}")