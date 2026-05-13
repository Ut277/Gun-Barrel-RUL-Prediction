"""
================================================================================
MONTE CARLO LIFE-CYCLE SIMULATION - Digital Twin Data Generation
================================================================================

PURPOSE:
    Orchestrates the complete digital twin loop:
    1. Initialize barrel state
    2. For each shot:
       a. Call interior ballistics engine → compute P_max, T_max
       b. Call degradation laws → update bore diameter and crack length
       c. Check failure criteria → stop if barrel fails
    3. Record trajectory: [shot_num, P_max, T_max, D, a, RUL]
    4. Repeat for 100 barrels
    
    Output: barrel_life_histories.csv (~250k rows for ML training)

WHY MONTE CARLO?
    - Each barrel initialized with same parameters → identical without variability
    - Add shot-to-shot randomness: propellant mass ±2% (shot variance)
    - Results in different lifespans (~2000-3500 shots) for each barrel
    - Simulates real-world manufacturing and environmental variation
    - 100 diverse trajectories → robust LSTM training

DATA STRUCTURE (barrel_life_histories.csv):
    barrel_id | shot_number | P_max | T_max | bore_diameter | crack_length | RUL
    0         | 1           | 3.5e8 | 3400  | 7.6203        | 0.1001       | 2499
    0         | 2           | 3.48e8| 3390  | 7.6206        | 0.1003       | 2498
    ...       | ...         | ...   | ...   | ...           | ...          | ...
    99        | 2500        | 2.8e8 | 3100  | 7.7200        | 4.98         | 0

WORKFLOW:
    Step 1: Initialize 100 barrels (all identical state)
    Step 2: For each barrel i = 0 to 99:
            a. Initialize: D=7.62mm, a=0.1mm, shot_count=0
            b. Fire shots until D>D_max or a>a_critical
            c. Each shot: vary propellant ±2%, compute physics, update health
            d. Save each row to CSV
    Step 3: Output file used directly by data_preprocessor.py for LSTM training

RUNTIME: ~2-3 minutes for 100 barrels × ~2500 shots = 250,000 ballistics calcs

================================================================================
"""

import numpy as np
import pandas as pd
import os
import sys
from typing import List, Tuple
import time

# Import custom modules
from interior_ballistics import InteriorBallisticsEngine
from degradation_laws import DegradationModel, FailureDetector, BarrelMaterial


class MonteCarloSimulator:
    """
    Runs life-cycle simulation for multiple barrels with variability.
    """
    
    def __init__(self, 
                 num_barrels: int = 100,
                 max_shots_per_barrel: int = 5000,
                 propellant_jitter: float = 0.02):
        """
        Initialize Monte Carlo simulator.
        
        Args:
            num_barrels: Number of barrels to simulate (100 is standard)
            max_shots_per_barrel: Safety limit on shots per barrel
            propellant_jitter: Shot-to-shot propellant variation (±2% is realistic)
        """
        self.num_barrels = num_barrels
        self.max_shots_per_barrel = max_shots_per_barrel
        self.propellant_jitter = propellant_jitter
        
        # Initialize components
        self.ballistics_engine = InteriorBallisticsEngine()
        self.degradation_model = DegradationModel(material=BarrelMaterial())
        self.failure_detector = FailureDetector(initial_bore_D=7.62e-3)
        
        # Output buffer
        self.data_buffer = []
        
    def simulate_single_barrel(self, barrel_id: int, 
                              seed: int = None) -> List[dict]:
        """
        Simulate a single barrel from new to failure.
        
        Args:
            barrel_id: Identifier for this barrel (0-99)
            seed: Random seed for reproducibility
        
        Returns:
            List of shot records [{'shot_number': i, 'P_max': ..., ...}, ...]
        """
        
        if seed is not None:
            np.random.seed(seed + barrel_id)
        
        # Initialize barrel state
        bore_diameter = 7.62e-3      # m (7.62 mm, standard NATO)
        crack_length = 0.1e-3         # m (0.1 mm, micro-flaw)
        barrel_length = 0.55          # m (typical rifle barrel)
        
        shot_records = []
        shot_number = 0
        
        print(f"  Barrel {barrel_id:3d}: ", end='', flush=True)
        
        # Fire shots until failure
        while shot_number < self.max_shots_per_barrel:
            shot_number += 1
            
            # --- STEP 1: Apply shot-to-shot propellant variation ---
            # Real-world: manufacturing tolerances, temperature variation, humidity
            # Model: multiply propellant mass by random factor ~ N(1.0, 0.02)
            propellant_factor = np.random.normal(1.0, self.propellant_jitter / 3.0)
            propellant_factor = np.clip(propellant_factor, 1.0 - self.propellant_jitter, 
                                       1.0 + self.propellant_jitter)
            
            # --- STEP 2: Run interior ballistics for this shot ---
            try:
                df_shot = self.ballistics_engine.simulate_single_shot(
                    propellant_mass_factor=propellant_factor
                )
                
                if df_shot.empty:
                    # Failed to simulate, skip
                    continue
                
                P_max = df_shot['pressure_Pa'].max()
                T_max = df_shot['temperature_K'].max()
                
            except Exception as e:
                # Simulation error, skip this shot
                continue
            
            # --- STEP 3: Update barrel health ---
            bore_diameter, crack_length = self.degradation_model.update_barrel_health(
                P_max=P_max,
                T_max=T_max,
                L_barrel=barrel_length,
                current_bore_D=bore_diameter,
                current_crack_a=crack_length
            )
            
            # --- STEP 4: Calculate RUL (Remaining Useful Life) ---
            # RUL is determined at the end: we don't know it during simulation
            # This will be filled in after all shots are fired
            RUL = 0  # Placeholder
            
            # --- STEP 5: Record this shot ---
            record = {
                'barrel_id': barrel_id,
                'shot_number': shot_number,
                'P_max_Pa': P_max,
                'T_max_K': T_max,
                'bore_diameter_mm': bore_diameter * 1000,  # Convert to mm for readability
                'crack_length_mm': crack_length * 1000,
                'RUL': RUL  # Will update later
            }
            shot_records.append(record)
            
            # --- STEP 6: Check failure criteria ---
            has_failed, reason = self.failure_detector.is_barrel_failed(
                bore_diameter, crack_length
            )
            
            if has_failed:
                print(f"FAILED at shot {shot_number}: {reason}")
                break
            
            # Progress indicator every 500 shots
            if shot_number % 500 == 0:
                print(f"{shot_number}...", end='', flush=True)
        
        # --- STEP 7: Update RUL for all shots in this barrel ---
        # RUL = Total_Shots - Current_Shot
        total_shots = shot_number
        for record in shot_records:
            record['RUL'] = total_shots - record['shot_number']
        
        if shot_number % 500 != 0:
            print(f"{shot_number} shots", end='')
        print(" OK")
        
        return shot_records
    
    def run_simulation(self, output_path: str = 'data/barrel_life_histories.csv',
                     seed: int = 42):
        """
        Run Monte Carlo simulation for all barrels.
        
        Args:
            output_path: Where to save the CSV file
            seed: Random seed for reproducibility
        """
        
        print()
        print("=" * 70)
        print("MONTE CARLO LIFE-CYCLE SIMULATION")
        print("=" * 70)
        print()
        print(f"Parameters:")
        print(f"  Barrels to simulate: {self.num_barrels}")
        print(f"  Max shots per barrel: {self.max_shots_per_barrel}")
        print(f"  Propellant jitter: +/-{self.propellant_jitter*100:.1f}%")
        print(f"  Random seed: {seed}")
        print()
        print("Simulating barrels:")
        
        start_time = time.time()
        all_records = []
        
        # Simulate each barrel
        for barrel_id in range(self.num_barrels):
            records = self.simulate_single_barrel(barrel_id, seed=seed)
            all_records.extend(records)
        
        elapsed = time.time() - start_time
        
        # Create DataFrame
        df = pd.DataFrame(all_records)
        
        print()
        print("=" * 70)
        print("SIMULATION COMPLETE")
        print("=" * 70)
        print()
        print(f"Total shots simulated: {len(df):,}")
        print(f"Average shots per barrel: {len(df) / self.num_barrels:.0f}")
        print(f"Elapsed time: {elapsed:.1f} seconds")
        print(f"Speed: {len(df)/elapsed:.0f} shots/second")
        print()
        
        # Save to CSV
        os.makedirs(os.path.dirname(output_path) or 'data', exist_ok=True)
        df.to_csv(output_path, index=False)
        print(f"Saved to: {output_path}")
        print(f"   File size: {os.path.getsize(output_path) / 1e6:.1f} MB")
        print()
        
        # Display statistics
        print("Dataset Statistics:")
        print()
        print(f"  Bore diameter growth:")
        print(f"    Min: {df['bore_diameter_mm'].min():.4f} mm")
        print(f"    Max: {df['bore_diameter_mm'].max():.4f} mm")
        print(f"    Mean: {df['bore_diameter_mm'].mean():.4f} mm")
        print()
        
        print(f"  Crack length evolution:")
        print(f"    Min: {df['crack_length_mm'].min():.4f} mm")
        print(f"    Max: {df['crack_length_mm'].max():.4f} mm")
        print(f"    Mean: {df['crack_length_mm'].mean():.4f} mm")
        print()
        
        print(f"  Pressure range:")
        print(f"    Min: {df['P_max_Pa'].min()/1e6:.1f} MPa")
        print(f"    Max: {df['P_max_Pa'].max()/1e6:.1f} MPa")
        print(f"    Mean: {df['P_max_Pa'].mean()/1e6:.1f} MPa")
        print()
        
        print("Sample data (first 10 rows):")
        print(df.head(10).to_string())
        print()
        print("Sample data (last 10 rows):")
        print(df.tail(10).to_string())
        print()
        
        print("Monte Carlo simulation pipeline complete.")
        print("   Next step: Run data_preprocessor.py to create LSTM training sequences")
        
        return df


def main():
    """
    Main execution: Run full Monte Carlo simulation.
    """
    
    # Create simulator
    simulator = MonteCarloSimulator(
        num_barrels=100,              # Full cohort for LSTM (~150k+ rows typical)
        max_shots_per_barrel=5000,
        propellant_jitter=0.02        # ±2% shot-to-shot variation
    )
    
    # Run simulation
    df = simulator.run_simulation(
        output_path='data/barrel_life_histories.csv',
        seed=42  # For reproducibility
    )


if __name__ == "__main__":
    main()
