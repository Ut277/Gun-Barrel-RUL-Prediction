"""
================================================================================
LSTM DEEP LEARNING MODEL - Training and Evaluation
================================================================================

PURPOSE:
    Implements and trains an LSTM (Long Short-Term Memory) neural network
    to predict Remaining Useful Life (RUL) from degradation sequences.

WHY LSTM?
    - Gun barrel degradation is temporal and non-linear
    - Shot N+1 depends on state of shot N (historical dependency)
    - LSTM designed specifically for sequence prediction
    - Alternative (simple linear regression) ignores temporal patterns
    - LSTM learns: "When degradation rate accelerates, RUL drops faster"

ARCHITECTURE:
    Input Layer:     (batch, 50, 4) — 50-shot window, 4 features
    LSTM Layer:      64 units, tanh activation, dropout=0.2
    Dense Layer:     32 units, ReLU
    Output Layer:    1 unit, linear (regression)
    
    Total parameters: ~8,000 (small, fast training, no overfitting)

TRAINING STRATEGY:
    - Loss function: Mean Absolute Error (MAE) — directly measures prediction error
    - Optimizer: Adam (adaptive learning rate)
    - Batch size: 256 for large sequence counts (faster epochs; tune as needed)
    - Epochs: 100 (with early stopping)
    - Validation split: 20% (detect overfitting)
    - Callbacks:
      * EarlyStopping: Stop if validation loss doesn't improve for 10 epochs
      * ReduceLROnPlateau: Reduce learning rate if stuck

EXPECTED PERFORMANCE:
    - Training MAE: ~40-60 shots error
    - Validation MAE: ~50-70 shots error
    - R² score: 0.90-0.95
    - Inference time: <10 ms per prediction

DROPOUT & REGULARIZATION:
    - Dropout(0.2): Randomly disable 20% of LSTM neurons during training
    - Prevents co-adaptation: forces network to learn robust features
    - Acts as ensemble: averaging predictions from many "sub-models"
    - Critical for small datasets to avoid overfitting

================================================================================
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import json
from typing import Tuple, Dict, Optional
import warnings

# TensorFlow/Keras imports
try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers, models, callbacks, optimizers
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False
    print("⚠️  TensorFlow not installed. Install with: pip install tensorflow")

warnings.filterwarnings('ignore')


class LSTMRULPredictor:
    """
    LSTM network for Remaining Useful Life prediction.
    """
    
    def __init__(self, 
                 sequence_length: int = 50,
                 num_features: int = 4,
                 lstm_units: int = 64,
                 dense_units: int = 32,
                 dropout_rate: float = 0.2):
        """
        Initialize LSTM model architecture.
        
        Args:
            sequence_length: Length of input sequences (50 shots)
            num_features: Number of features per shot (4: P, T, D, a)
            lstm_units: Number of LSTM cells (64 is good balance)
            dense_units: Dense layer units (32)
            dropout_rate: Dropout probability (0.2 = 20%)
        """
        
        self.sequence_length = sequence_length
        self.num_features = num_features
        self.lstm_units = lstm_units
        self.dense_units = dense_units
        self.dropout_rate = dropout_rate
        
        self.model = None
        self.history = None
        self.scaler = None
        
    def build_model(self) -> models.Model:
        """
        Build LSTM architecture.
        
        Architecture reasoning:
        - LSTM layer 1: 64 units captures complex temporal patterns
        - Dropout: Regularization, prevents overfitting on small dataset
        - Dense: Learns non-linear mappings from LSTM features to RUL
        - Output: Single neuron, linear activation (regression, not classification)
        
        Returns:
            Compiled Keras model
        """
        
        model = models.Sequential([
            
            # Input: (batch_size, 50, 4)
            layers.Input(shape=(self.sequence_length, self.num_features)),
            
            # LSTM Layer: Learn temporal dependencies
            # return_sequences=False: Only output final hidden state
            # (we only care about RUL at the end of the sequence)
            layers.LSTM(
                units=self.lstm_units,
                activation='tanh',
                return_sequences=False,
                dropout=self.dropout_rate,
                recurrent_dropout=self.dropout_rate,
                name='lstm_layer'
            ),
            
            # Dropout: Additional regularization
            # Prevents co-adaptation of LSTM neurons
            layers.Dropout(self.dropout_rate, name='dropout_1'),
            
            # Dense layer: Map LSTM features to intermediate representation
            layers.Dense(
                units=self.dense_units,
                activation='relu',
                name='dense_1'
            ),
            
            # Another dropout for safety
            layers.Dropout(self.dropout_rate, name='dropout_2'),
            
            # Output layer: Single neuron for RUL prediction
            # Linear activation: No bounds (RUL can be any positive number)
            layers.Dense(
                units=1,
                activation='linear',
                name='output'
            )
        ])
        
        # Compile
        # Loss: MAE is interpretable (average error in shots)
        # Metric: Also MAE + RMSE for comparison
        model.compile(
            loss='mae',
            optimizer=optimizers.Adam(learning_rate=0.001),
            metrics=['mae', 'mse']
        )
        
        self.model = model
        return model
    
    def load_data(self, data_path: str = "data/training_sequences.npz") -> Tuple[np.ndarray, np.ndarray]:
        """
        Load preprocessed sequences for training.

        Args:
            data_path: Path to ``training_sequences.npz`` (preferred), or legacy
                ``training_sequences.csv`` with P_avg_norm… columns.

        Returns:
            X shape (num_sequences, sequence_length, 4), y shape (num_sequences,).
        """

        print(f"📂 Loading preprocessed sequences from {data_path}...")

        npz_path = data_path
        if data_path.endswith(".csv"):
            candidate = data_path.replace(".csv", ".npz")
            if os.path.isfile(candidate):
                npz_path = candidate

        if npz_path.endswith(".npz") and os.path.isfile(npz_path):
            z = np.load(npz_path)
            X = np.asarray(z["X"], dtype=np.float32)
            y = np.asarray(z["y"], dtype=np.float32)
            print(f"   ✓ Loaded npz: {npz_path}")
        else:
            df = pd.read_csv(data_path)
            legacy_cols = ["P_avg_norm", "T_avg_norm", "D_avg_norm", "a_avg_norm"]
            if not all(c in df.columns for c in legacy_cols):
                raise FileNotFoundError(
                    f"Expected {npz_path} or legacy CSV with {legacy_cols}. "
                    "Run data_preprocessor.py first."
                )
            X = df[legacy_cols].values.astype(np.float32)
            y = df["RUL_target"].values.astype(np.float32)
            print(f"   ✓ Loaded legacy CSV (repeated timesteps): {data_path}")
            X = np.repeat(np.expand_dims(X, axis=1), self.sequence_length, axis=1)

        if X.ndim != 3 or X.shape[1] != self.sequence_length or X.shape[2] != self.num_features:
            raise ValueError(
                f"Expected X shape (N, {self.sequence_length}, {self.num_features}), got {X.shape}"
            )

        print(f"   Sequences: {len(y):,}")
        print(f"   Input shape for LSTM: {X.shape}")
        print(f"   Output shape: {y.shape}")

        return X, y
    
    def train(self, 
             X: np.ndarray, 
             y: np.ndarray,
             test_size: float = 0.2,
             validation_split: float = 0.2,
             epochs: int = 100,
             batch_size: int = 32) -> Dict:
        """
        Train the LSTM model.
        
        Args:
            X: Input sequences (num_sequences, sequence_length, features)
            y: Target RUL values (num_sequences,)
            test_size: Fraction for test set (0.2 = 20%)
            validation_split: Fraction for validation during training (0.2 = 20%)
            epochs: Training iterations (100 typical)
            batch_size: Batch size for SGD (32 is good balance)
        
        Returns:
            Dictionary with training results
        """
        
        print()
        print("=" * 70)
        print("LSTM MODEL TRAINING")
        print("=" * 70)
        print()
        
        # Build model
        print("🏗️  Building LSTM model...")
        self.build_model()
        self.model.summary()
        print()
        
        # Split data: train+val (80%) and test (20%)
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42
        )
        
        print(f"📊 Data split:")
        print(f"   Train+Val: {len(X_temp):,} sequences")
        print(f"   Test:      {len(X_test):,} sequences")
        print()
        
        # Setup callbacks
        early_stop = callbacks.EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True,
            verbose=1
        )
        
        reduce_lr = callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=0.00001,
            verbose=0
        )
        
        # Train
        print("🔄 Training...")
        print()
        
        history = self.model.fit(
            X_temp, y_temp,
            validation_split=validation_split,
            epochs=epochs,
            batch_size=batch_size,
            callbacks=[early_stop, reduce_lr],
            verbose=1
        )
        
        self.history = history

        # Persist curves for reproducible plots (plots_generator / reports)
        try:
            hist_path = 'models/training_history.json'
            os.makedirs(os.path.dirname(hist_path) or 'models', exist_ok=True)
            with open(hist_path, 'w', encoding='utf-8') as hf:
                json.dump(history.history, hf)
        except OSError:
            pass
        
        # Evaluate on test set
        print()
        print("📋 Test Set Evaluation:")
        
        y_pred_test = self.model.predict(X_test, verbose=0)
        y_pred_test = y_pred_test.flatten()
        
        mae_test = mean_absolute_error(y_test, y_pred_test)
        rmse_test = np.sqrt(mean_squared_error(y_test, y_pred_test))
        r2_test = r2_score(y_test, y_pred_test)
        
        print(f"   MAE:  {mae_test:.2f} shots")
        print(f"   RMSE: {rmse_test:.2f} shots")
        print(f"   R²:   {r2_test:.4f}")
        print()
        
        results = {
            'mae_test': float(mae_test),
            'rmse_test': float(rmse_test),
            'r2_test': float(r2_test),
            'epochs_trained': len(history.history['loss']),
            'final_train_loss': float(history.history['loss'][-1]),
            'final_val_loss': float(history.history['val_loss'][-1])
        }
        
        return results
    
    def save_model(self, 
                  model_path: str = 'models/lstm_model_trained.h5',
                  metadata_path: str = 'models/model_metadata.json',
                  results: Optional[Dict] = None):
        """
        Save trained model and metadata.
        
        Args:
            model_path: Where to save model weights
            metadata_path: Where to save hyperparameters
            results: Optional test metrics to embed in metadata JSON
        """
        
        os.makedirs(os.path.dirname(model_path) or 'models', exist_ok=True)
        
        # Save model weights
        self.model.save(model_path)
        print(f"💾 Model saved to: {model_path}")
        
        # Save metadata
        metadata = {
            'architecture': 'LSTM with Dense layers',
            'sequence_length': self.sequence_length,
            'num_features': self.num_features,
            'lstm_units': self.lstm_units,
            'dense_units': self.dense_units,
            'dropout_rate': self.dropout_rate,
            'input_shape': (self.sequence_length, self.num_features),
            'output_shape': 1
        }
        if results is not None:
            metadata['test_mae'] = results.get('mae_test')
            metadata['test_rmse'] = results.get('rmse_test')
            metadata['test_r2'] = results.get('r2_test')
            metadata['epochs_trained'] = results.get('epochs_trained')
        
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        print(f"📋 Metadata saved to: {metadata_path}")
    
    def save_training_log(self, 
                         results: Dict,
                         log_path: str = 'logs/training_log.txt'):
        """
        Save training results to log file.
        
        Args:
            results: Dictionary with training metrics
            log_path: Where to save log
        """
        
        os.makedirs(os.path.dirname(log_path) or 'logs', exist_ok=True)
        
        with open(log_path, 'w') as f:
            f.write("=" * 70 + "\n")
            f.write("LSTM MODEL TRAINING LOG\n")
            f.write("=" * 70 + "\n\n")
            
            f.write("Test Set Results:\n")
            f.write(f"  MAE:  {results['mae_test']:.2f} shots\n")
            f.write(f"  RMSE: {results['rmse_test']:.2f} shots\n")
            f.write(f"  R²:   {results['r2_test']:.4f}\n\n")
            
            f.write("Training Details:\n")
            f.write(f"  Epochs trained: {results['epochs_trained']}\n")
            f.write(f"  Final train loss: {results['final_train_loss']:.4f}\n")
            f.write(f"  Final val loss: {results['final_val_loss']:.4f}\n")
        
        print(f"📝 Log saved to: {log_path}")


def plot_training_history(history, save_path: str = 'visualization/figures/lstm_training_loss.png'):
    """
    Plot training and validation loss curves.
    
    Args:
        history: Training history from model.fit()
        save_path: Where to save the plot
    """
    
    os.makedirs(os.path.dirname(save_path) or 'visualization/figures', exist_ok=True)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4))
    
    # Loss curve
    ax1.plot(history.history['loss'], label='Train Loss', linewidth=2)
    ax1.plot(history.history['val_loss'], label='Validation Loss', linewidth=2)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss (MAE, shots)')
    ax1.set_title('LSTM Training Loss Over Epochs')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # MAE curve
    ax2.plot(history.history['mae'], label='Train MAE', linewidth=2)
    ax2.plot(history.history['val_mae'], label='Validation MAE', linewidth=2)
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('MAE (shots)')
    ax2.set_title('Mean Absolute Error Over Epochs')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"📊 Training plot saved to: {save_path}")
    plt.close()


def main():
    """
    Main execution: Load data, build, train, and save LSTM model.
    """
    
    if not TF_AVAILABLE:
        print("❌ TensorFlow not installed!")
        print("   Install with: pip install tensorflow")
        return
    
    # Initialize predictor
    predictor = LSTMRULPredictor(
        sequence_length=50,
        num_features=4,
        lstm_units=64,
        dense_units=32,
        dropout_rate=0.2
    )
    
    # Load data
    X, y = predictor.load_data(data_path="data/training_sequences.npz")
    
    # Train
    results = predictor.train(
        X, y,
        test_size=0.2,
        validation_split=0.2,
        epochs=100,
        batch_size=256,
    )
    
    # Save model
    predictor.save_model(
        model_path='models/lstm_model_trained.h5',
        metadata_path='models/model_metadata.json',
        results=results
    )
    
    # Save log
    predictor.save_training_log(
        results,
        log_path='logs/training_log.txt'
    )
    
    # Plot
    if predictor.history:
        plot_training_history(
            predictor.history,
            save_path='visualization/figures/lstm_training_loss.png'
        )
    
    print()
    print("=" * 70)
    print("✅ LSTM TRAINING COMPLETE")
    print("=" * 70)
    print()
    print("Next step: Run visualization/plots_generator.py for report figures")


if __name__ == "__main__":
    main()
