"""
================================================================================
DATA PREPROCESSOR - Convert Raw Data to LSTM Sequences
================================================================================

PURPOSE:
    Transforms raw barrel_life_histories.csv into LSTM-ready sequences:
    
    Raw data (per barrel):
        Shot 1: [P_max, T_max, D, a, RUL]
        Shot 2: [P_max, T_max, D, a, RUL]
        ...
        Shot N: [P_max, T_max, D, a, RUL]
    
    LSTM sequences (sliding windows):
        Sequence 1: [Shots 1-50] → Target RUL = RUL at shot 50
        Sequence 2: [Shots 2-51] → Target RUL = RUL at shot 51
        Sequence 3: [Shots 3-52] → Target RUL = RUL at shot 52
        ...

WHY SLIDING WINDOWS?
    - LSTM needs fixed-length input sequences (we use 50 shots)
    - Each window captures recent degradation history
    - 1 barrel × 2500 shots → 2450 training sequences (maximize data)
    - 100 barrels → ~245k sequences for LSTM training (large, robust dataset)

WHY WINDOWING MATTERS:
    - LSTM input shape: (batch_size, sequence_length, features)
    - We need: (batch_size, 50, 4) with 4 features per shot = [P_max, T_max, D, a]
    - Sliding window ensures temporal continuity; each timestep is one shot

FEATURE NORMALIZATION:
    - MinMaxScaler fit on all values of each feature (stacked N×50 rows), then
      reshaped back to (N, 50, 4) so the LSTM sees real per-shot trajectories

OUTPUT:
    - data/training_sequences.npz — X (N,50,4), y, barrel_id, window_* (float32/int32)
    - data/training_sequences.csv — manifest only: barrel_id, window_*, RUL_target (same row order as npz)

================================================================================
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import os
from typing import List, Tuple
import pickle


class LSTMSequenceGenerator:
    """
    Converts raw barrel life histories into sliding window sequences for LSTM.
    """
    
    def __init__(self, window_size: int = 50):
        """
        Args:
            window_size: Number of shots per sequence (typically 50)
                        Larger window: more history, slower training
                        Smaller window: less context, faster training
                        50 is a good balance for rifle ballistics
        """
        self.window_size = window_size
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        self.scaler_fitted = False
        self.feature_names = ['P_max_Pa', 'T_max_K', 'bore_diameter_mm', 'crack_length_mm']
        
    def load_raw_data(self, input_path: str = 'data/barrel_life_histories.csv') -> pd.DataFrame:
        """
        Load raw barrel life history data.
        
        Args:
            input_path: Path to barrel_life_histories.csv
        
        Returns:
            DataFrame with columns: barrel_id, shot_number, P_max_Pa, T_max_K, 
                                   bore_diameter_mm, crack_length_mm, RUL
        """
        print(f"📂 Loading raw data from {input_path}...")
        df = pd.read_csv(input_path)
        print(f"   ✓ Loaded {len(df):,} shots from {df['barrel_id'].nunique()} barrels")
        return df
    
    def create_sequences_for_barrel(self, barrel_data: pd.DataFrame) -> List[dict]:
        """
        Create sliding window sequences for a single barrel.
        
        Args:
            barrel_data: DataFrame with all shots for one barrel
                        (columns: shot_number, P_max_Pa, T_max_K, bore_diameter_mm, crack_length_mm, RUL)
        
        Returns:
            List of sequence dictionaries
        """
        
        sequences = []
        barrel_id = barrel_data['barrel_id'].iloc[0]
        n_shots = len(barrel_data)
        
        # Only create sequences if barrel has enough shots
        if n_shots < self.window_size:
            return sequences
        
        # Sliding window: each window starts at position i, ends at i+window_size
        for i in range(n_shots - self.window_size + 1):
            
            window_data = barrel_data.iloc[i:i+self.window_size]
            
            # Extract features for this window
            P_window = window_data['P_max_Pa'].values.astype(np.float64)
            T_window = window_data['T_max_K'].values.astype(np.float64)
            D_window = window_data['bore_diameter_mm'].values.astype(np.float64)
            a_window = window_data['crack_length_mm'].values.astype(np.float64)

            # (window_size, 4): one row per shot in chronological order
            features = np.column_stack([P_window, T_window, D_window, a_window])

            RUL_target = float(window_data['RUL'].iloc[-1])

            sequence = {
                'barrel_id': barrel_id,
                'window_start_shot': int(window_data['shot_number'].iloc[0]),
                'window_end_shot': int(window_data['shot_number'].iloc[-1]),
                'RUL_target': RUL_target,
                'features': features,
            }
            sequences.append(sequence)
        
        return sequences
    
    def generate_all_sequences(self, df: pd.DataFrame) -> Tuple[np.ndarray, pd.DataFrame]:
        """
        Generate sequences for all barrels.

        Returns:
            features: (N, window_size, 4) raw [P, T, D, a] per shot
            meta: barrel_id, window_start_shot, window_end_shot, RUL_target
        """
        
        print()
        print("🔄 Generating sliding window sequences...")
        
        all_sequences = []
        
        # Process each barrel
        unique_barrels = df['barrel_id'].unique()
        for barrel_id in unique_barrels:
            
            barrel_data = df[df['barrel_id'] == barrel_id].copy()
            barrel_data = barrel_data.sort_values('shot_number')
            
            sequences = self.create_sequences_for_barrel(barrel_data)
            all_sequences.extend(sequences)
            
            if (barrel_id + 1) % 10 == 0:
                print(f"   {barrel_id + 1} barrels processed...", flush=True)
        
        feats = np.stack([s["features"] for s in all_sequences], axis=0)
        meta = pd.DataFrame(
            [
                {
                    "barrel_id": s["barrel_id"],
                    "window_start_shot": s["window_start_shot"],
                    "window_end_shot": s["window_end_shot"],
                    "RUL_target": s["RUL_target"],
                }
                for s in all_sequences
            ]
        )

        print(f"   ✓ Generated {len(meta):,} sequences")
        print(f"     ({len(meta) / len(unique_barrels):.0f} sequences per barrel)")
        print(f"     Raw feature tensor: {feats.shape}")

        return feats, meta

    def normalize_features(
        self, features: np.ndarray, meta: pd.DataFrame
    ) -> Tuple[np.ndarray, pd.DataFrame]:
        """
        Fit MinMaxScaler on (N*window, 4) and reshape to (N, window, 4).
        """
        print()
        print("📊 Normalizing features (per-shot, full window)...")

        n, w, fdim = features.shape
        flat = features.reshape(-1, fdim)
        flat_norm = self.scaler.fit_transform(flat)
        self.scaler_fitted = True
        X = flat_norm.reshape(n, w, fdim).astype(np.float32)

        print(f"   Normalized X shape: {X.shape}")
        print(
            f"     P column (norm): [{X[:, :, 0].min():.4f}, {X[:, :, 0].max():.4f}], "
            f"T: [{X[:, :, 1].min():.4f}, {X[:, :, 1].max():.4f}], "
            f"D: [{X[:, :, 2].min():.4f}, {X[:, :, 2].max():.4f}], "
            f"a: [{X[:, :, 3].min():.4f}, {X[:, :, 3].max():.4f}]"
        )

        return X, meta

    def save_sequences(
        self,
        X: np.ndarray,
        meta: pd.DataFrame,
        npz_path: str = "data/training_sequences.npz",
        manifest_csv_path: str = "data/training_sequences.csv",
    ) -> None:
        """
        Save compressed .npz (model input) and a slim manifest CSV (metadata + RUL).
        """
        os.makedirs(os.path.dirname(npz_path) or "data", exist_ok=True)
        y = meta["RUL_target"].values.astype(np.float32)
        np.savez_compressed(
            npz_path,
            X=X.astype(np.float32),
            y=y,
            barrel_id=meta["barrel_id"].values.astype(np.int32),
            window_start_shot=meta["window_start_shot"].values.astype(np.int32),
            window_end_shot=meta["window_end_shot"].values.astype(np.int32),
        )
        meta.to_csv(manifest_csv_path, index=False)

        print()
        print(f"💾 Saved arrays: {npz_path}")
        print(f"   npz file size: {os.path.getsize(npz_path) / 1e6:.1f} MB")
        print(f"   X: {X.shape}, y: {y.shape}")
        print(f"💾 Saved manifest: {manifest_csv_path}")
        print(f"   Rows: {len(meta):,} (barrel_id, window_*, RUL_target)")
        
    def save_scaler(self, output_path: str = 'models/scaler.pkl'):
        """
        Save the MinMaxScaler for later inference.
        
        This is critical: during inference, we need the SAME normalization
        parameters that were used during training.
        
        Args:
            output_path: Where to save the pickle file
        """
        
        os.makedirs(os.path.dirname(output_path) or 'models', exist_ok=True)
        
        with open(output_path, 'wb') as f:
            pickle.dump(self.scaler, f)
        
        print(f"💾 Scaler saved to: {output_path}")
    
    def run_pipeline(
        self,
        input_path: str = "data/barrel_life_histories.csv",
        npz_path: str = "data/training_sequences.npz",
        manifest_csv_path: str = "data/training_sequences.csv",
        scaler_path: str = "models/scaler.pkl",
    ):
        print()
        print("=" * 70)
        print("DATA PREPROCESSING PIPELINE")
        print("=" * 70)
        print()

        df = self.load_raw_data(input_path)
        raw_feats, meta = self.generate_all_sequences(df)
        X, meta_out = self.normalize_features(raw_feats, meta)
        self.save_sequences(X, meta_out, npz_path=npz_path, manifest_csv_path=manifest_csv_path)
        self.save_scaler(scaler_path)

        print()
        print("Sample manifest (first 10 rows):")
        print(meta_out.head(10).to_string())
        print()
        print("=" * 70)
        print("✅ PREPROCESSING COMPLETE")
        print("=" * 70)
        print()
        print("Next step: Run lstm_model.py to train on data/training_sequences.npz")

        return X, meta_out


def main():
    """
    Main execution: Run data preprocessing pipeline.
    """
    
    preprocessor = LSTMSequenceGenerator(window_size=50)
    
    preprocessor.run_pipeline(
        input_path="data/barrel_life_histories.csv",
        npz_path="data/training_sequences.npz",
        manifest_csv_path="data/training_sequences.csv",
        scaler_path="models/scaler.pkl",
    )


if __name__ == "__main__":
    main()
